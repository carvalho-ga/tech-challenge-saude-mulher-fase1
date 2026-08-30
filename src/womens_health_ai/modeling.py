from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, fbeta_score, make_scorer, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from womens_health_ai.config import (
    CV_FOLDS,
    DIAGNOSIS_COLUMN,
    NUMERIC_FEATURES,
    POSITIVE_LABEL,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)

LOGISTIC_MODEL_NAME = "logistic_regression"

# Beta 2 pesa o recall o dobro da precisao: perder um caso maligno custa mais do que
# encaminhar um caso benigno para revisao, mas ainda penaliza prever tudo como maligno.
SELECTION_SCORER = make_scorer(fbeta_score, beta=2, pos_label=POSITIVE_LABEL)


@dataclass
class TrainArtifacts:
    x_train: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    models: dict[str, Pipeline]
    best_model_name: str
    best_model: Pipeline
    metrics_df: pd.DataFrame


def split_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    x = df.drop(columns=[TARGET_COLUMN, DIAGNOSIS_COLUMN])
    y = df[TARGET_COLUMN]
    return x, y


def infer_feature_types(x: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric_features = [column for column in x.columns if column in NUMERIC_FEATURES]
    categorical_features = [column for column in x.columns if column not in numeric_features]
    return numeric_features, categorical_features


def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_features,
            ),
        ],
    )


def build_models(
    numeric_features: list[str],
    categorical_features: list[str],
) -> dict[str, Pipeline]:
    classifiers = {
        LOGISTIC_MODEL_NAME: LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "random_forest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE),
        "knn": KNeighborsClassifier(n_neighbors=7),
    }

    # Cada pipeline recebe seu proprio preprocessador: o sklearn nao clona os steps,
    # entao compartilhar a instancia faria um modelo sobrescrever o ajuste do outro.
    return {
        name: Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(numeric_features, categorical_features)),
                ("classifier", classifier),
            ]
        )
        for name, classifier in classifiers.items()
    }


def cross_validate_models(
    models: dict[str, Pipeline],
    x_train: pd.DataFrame,
    y_train: pd.Series,
) -> dict[str, float]:
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    return {
        name: cross_val_score(model, x_train, y_train, cv=cv, scoring=SELECTION_SCORER).mean()
        for name, model in models.items()
    }


def evaluate_models(
    models: dict[str, Pipeline],
    x_test: pd.DataFrame,
    y_test: pd.Series,
    cv_scores: dict[str, float],
) -> pd.DataFrame:
    rows = []

    for model_name, model in models.items():
        predictions = model.predict(x_test)
        rows.append(
            {
                "model": model_name,
                "cv_f2_malignant": cv_scores[model_name],
                "accuracy": accuracy_score(y_test, predictions),
                "recall_malignant": recall_score(y_test, predictions, pos_label=POSITIVE_LABEL),
                "f1_malignant": f1_score(y_test, predictions, pos_label=POSITIVE_LABEL),
            }
        )

    return pd.DataFrame(rows).sort_values(by="cv_f2_malignant", ascending=False)


def train_models(df: pd.DataFrame) -> TrainArtifacts:
    x, y = split_features_and_target(df)
    numeric_features, categorical_features = infer_feature_types(x)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    models = build_models(numeric_features, categorical_features)

    # O modelo e escolhido por validacao cruzada no treino. O conjunto de teste so e
    # usado na avaliacao final, para nao contaminar a estimativa de desempenho.
    cv_scores = cross_validate_models(models, x_train, y_train)
    best_model_name = max(cv_scores, key=cv_scores.get)

    for model in models.values():
        model.fit(x_train, y_train)

    return TrainArtifacts(
        x_train=x_train,
        x_test=x_test,
        y_train=y_train,
        y_test=y_test,
        models=models,
        best_model_name=best_model_name,
        best_model=models[best_model_name],
        metrics_df=evaluate_models(models, x_test, y_test, cv_scores),
    )


def get_transformed_feature_names(model: Pipeline) -> list[str]:
    return model.named_steps["preprocessor"].get_feature_names_out().tolist()


def permutation_importance_df(
    model: Pipeline,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    result = permutation_importance(
        model,
        x_test,
        y_test,
        n_repeats=15,
        random_state=RANDOM_STATE,
        scoring=make_scorer(recall_score, pos_label=POSITIVE_LABEL),
    )
    return pd.DataFrame(
        {"feature": x_test.columns.tolist(), "importance": result.importances_mean}
    ).sort_values(by="importance", ascending=False)
