from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline

from womens_health_ai.config import DIAGNOSIS_COLUMN, FIGURES_DIR, POSITIVE_LABEL, REPORTS_DIR
from womens_health_ai.modeling import get_transformed_feature_names, permutation_importance_df


def save_data_preview(df: pd.DataFrame) -> None:
    df.head(10).to_csv(REPORTS_DIR / "data_preview.csv", index=False)


def save_descriptive_stats(df: pd.DataFrame) -> None:
    df.describe(include="all").T.to_csv(REPORTS_DIR / "descriptive_stats.csv")


def save_missing_values_summary(df: pd.DataFrame) -> None:
    missing_df = (
        df.isna()
        .sum()
        .reset_index()
        .rename(columns={"index": "feature", 0: "missing_values"})
        .sort_values(by="missing_values", ascending=False)
    )
    missing_df["missing_percentage"] = (missing_df["missing_values"] / len(df)) * 100
    missing_df.to_csv(REPORTS_DIR / "missing_values_summary.csv", index=False)


def plot_class_distribution(df: pd.DataFrame) -> None:
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x=DIAGNOSIS_COLUMN, hue=DIAGNOSIS_COLUMN, palette="Set2", legend=False)
    plt.title("Distribuicao dos Diagnosticos")
    plt.xlabel("Diagnostico")
    plt.ylabel("Quantidade")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "class_distribution.png", dpi=200)
    plt.close()


def plot_feature_distributions(df: pd.DataFrame) -> None:
    features = ["Age", "BI-RADS", "Shape", "Margin", "Density"]
    melted = df[features + [DIAGNOSIS_COLUMN]].melt(
        id_vars=DIAGNOSIS_COLUMN,
        var_name="feature",
        value_name="value",
    )
    grid = sns.FacetGrid(melted, col="feature", col_wrap=2, sharex=False, sharey=False, height=4)
    grid.map_dataframe(sns.histplot, x="value", hue=DIAGNOSIS_COLUMN, multiple="dodge", shrink=0.8)
    grid.add_legend()
    grid.figure.subplots_adjust(top=0.9)
    grid.figure.suptitle("Distribuicoes das Variaveis Principais")
    grid.savefig(FIGURES_DIR / "feature_distributions.png", dpi=200)
    plt.close("all")


def save_correlation_analysis(df: pd.DataFrame) -> None:
    correlation_matrix = df.select_dtypes(include="number").corr()
    correlation_matrix.to_csv(REPORTS_DIR / "correlation_matrix.csv")

    plt.figure(figsize=(8, 6))
    sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm", center=0)
    plt.title("Mapa de Correlacao das Variaveis Numericas")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "correlation_heatmap.png", dpi=200)
    plt.close()


def save_best_model_reports(
    model_name: str,
    model: Pipeline,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    predictions = model.predict(x_test)
    report = classification_report(y_test, predictions, target_names=["benign", "malignant"])
    (REPORTS_DIR / "best_model_classification_report.txt").write_text(report)

    matrix = confusion_matrix(y_test, predictions, labels=[POSITIVE_LABEL, 0])
    confusion_df = pd.DataFrame(
        matrix,
        index=["malignant", "benign"],
        columns=["malignant", "benign"],
    )
    confusion_df.to_csv(REPORTS_DIR / "confusion_matrix.csv")

    plt.figure(figsize=(6, 5))
    sns.heatmap(confusion_df, annot=True, fmt="d", cmap="Reds")
    plt.title(f"Matriz de Confusao - {model_name}")
    plt.xlabel("Previsto")
    plt.ylabel("Real")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=200)
    plt.close()


def save_feature_importance(
    model_name: str,
    model: Pipeline,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    classifier = model.named_steps["classifier"]

    if hasattr(classifier, "feature_importances_"):
        importance_df = pd.DataFrame(
            {
                "feature": get_transformed_feature_names(model),
                "importance": classifier.feature_importances_,
            }
        ).sort_values(by="importance", ascending=False)
    else:
        importance_df = permutation_importance_df(model, x_test, y_test)

    importance_df.to_csv(REPORTS_DIR / "feature_importance.csv", index=False)

    top_features = importance_df.head(15)
    plt.figure(figsize=(10, 8))
    sns.barplot(
        data=top_features,
        x="importance",
        y="feature",
        hue="feature",
        palette="viridis",
        legend=False,
    )
    plt.title(f"Importancia das Variaveis - {model_name}")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "feature_importance.png", dpi=200)
    plt.close()


def save_logistic_coefficients(model: Pipeline) -> None:
    coefficients = model.named_steps["classifier"].coef_[0]
    coefficients_df = pd.DataFrame(
        {"feature": get_transformed_feature_names(model), "coefficient": coefficients}
    ).sort_values(by="coefficient", key=lambda column: column.abs(), ascending=False)
    coefficients_df.to_csv(REPORTS_DIR / "logistic_coefficients.csv", index=False)


def _positive_class_values(shap_values) -> np.ndarray:
    # Modelos binarios retornam valores por classe em formatos diferentes conforme a
    # versao do shap. Aqui sempre isolamos a contribuicao para a classe maligna.
    if isinstance(shap_values, list):
        return shap_values[POSITIVE_LABEL]
    if shap_values.ndim == 3:
        return shap_values[:, :, POSITIVE_LABEL]
    return shap_values


def save_shap_analysis(model: Pipeline, x_train: pd.DataFrame, x_test: pd.DataFrame) -> None:
    try:
        import shap
    except ImportError:
        return

    classifier = model.named_steps["classifier"]
    preprocessor = model.named_steps["preprocessor"]
    x_train_processed = preprocessor.transform(x_train)
    x_test_processed = preprocessor.transform(x_test)

    if isinstance(classifier, RandomForestClassifier):
        explainer = shap.TreeExplainer(classifier)
        shap_values = explainer.shap_values(x_test_processed)
    elif hasattr(classifier, "coef_"):
        explainer = shap.LinearExplainer(classifier, x_train_processed)
        shap_values = explainer.shap_values(x_test_processed)
    else:
        explainer = shap.Explainer(classifier.predict_proba, x_train_processed)
        shap_values = explainer(x_test_processed).values

    plt.figure()
    shap.summary_plot(
        _positive_class_values(shap_values),
        features=x_test_processed,
        feature_names=preprocessor.get_feature_names_out(),
        show=False,
    )
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_summary.png", dpi=200, bbox_inches="tight")
    plt.close()
