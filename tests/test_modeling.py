from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from womens_health_ai.modeling import (
    build_models,
    infer_feature_types,
    split_features_and_target,
    train_models,
)


def build_training_frame(rows: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    severity = np.tile([0, 1], rows // 2)
    return pd.DataFrame(
        {
            "BI-RADS": np.where(severity == 1, 5.0, 4.0),
            "Age": rng.normal(60, 10, rows).round(),
            "Shape": np.where(severity == 1, 4.0, 1.0),
            "Margin": np.where(severity == 1, 5.0, 1.0),
            "Density": rng.choice([2.0, 3.0], rows),
            "Severity": severity,
            "diagnosis": np.where(severity == 1, "malignant", "benign"),
        }
    )


class TestFeatureSplit(unittest.TestCase):
    def test_target_and_label_are_removed_from_features(self) -> None:
        x, y = split_features_and_target(build_training_frame())

        self.assertNotIn("Severity", x.columns)
        self.assertNotIn("diagnosis", x.columns)
        self.assertEqual(y.name, "Severity")

    def test_only_age_is_treated_as_numeric(self) -> None:
        x, _ = split_features_and_target(build_training_frame())

        numeric_features, categorical_features = infer_feature_types(x)

        self.assertEqual(numeric_features, ["Age"])
        self.assertEqual(categorical_features, ["BI-RADS", "Shape", "Margin", "Density"])


class TestBuildModels(unittest.TestCase):
    def test_each_model_gets_its_own_preprocessor(self) -> None:
        models = build_models(["Age"], ["Shape"])

        preprocessors = {id(model.named_steps["preprocessor"]) for model in models.values()}

        self.assertEqual(len(preprocessors), len(models))


class TestTrainModels(unittest.TestCase):
    def test_best_model_is_fitted_and_reported_in_metrics(self) -> None:
        artifacts = train_models(build_training_frame())

        self.assertIn(artifacts.best_model_name, artifacts.models)
        self.assertEqual(len(artifacts.metrics_df), len(artifacts.models))
        self.assertEqual(
            artifacts.metrics_df.iloc[0]["model"],
            artifacts.best_model_name,
        )
        self.assertEqual(len(artifacts.best_model.predict(artifacts.x_test)), len(artifacts.y_test))


if __name__ == "__main__":
    unittest.main()
