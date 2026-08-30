from __future__ import annotations

from womens_health_ai.config import ensure_dirs, REPORTS_DIR
from womens_health_ai.data import load_dataset, prepare_dataset
from womens_health_ai.modeling import LOGISTIC_MODEL_NAME, train_models
from womens_health_ai.reporting import (
    plot_class_distribution,
    plot_feature_distributions,
    save_best_model_reports,
    save_correlation_analysis,
    save_data_preview,
    save_descriptive_stats,
    save_feature_importance,
    save_logistic_coefficients,
    save_missing_values_summary,
    save_shap_analysis,
)


def run_pipeline() -> None:
    ensure_dirs()

    df = prepare_dataset(load_dataset())
    save_data_preview(df)
    save_descriptive_stats(df)
    save_missing_values_summary(df)
    plot_class_distribution(df)
    plot_feature_distributions(df)
    save_correlation_analysis(df)

    artifacts = train_models(df)
    artifacts.metrics_df.to_csv(REPORTS_DIR / "model_metrics.csv", index=False)

    save_best_model_reports(
        artifacts.best_model_name,
        artifacts.best_model,
        artifacts.x_test,
        artifacts.y_test,
    )
    save_feature_importance(
        artifacts.best_model_name,
        artifacts.best_model,
        artifacts.x_test,
        artifacts.y_test,
    )
    save_logistic_coefficients(artifacts.models[LOGISTIC_MODEL_NAME])
    save_shap_analysis(artifacts.best_model, artifacts.x_train, artifacts.x_test)

    print("Melhor modelo:", artifacts.best_model_name)
    print(artifacts.metrics_df.to_string(index=False))
