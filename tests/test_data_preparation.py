from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from womens_health_ai.data import clean_inconsistent_values, prepare_dataset


def build_dataframe(**overrides) -> pd.DataFrame:
    data = {
        "BI-RADS": [4.0, 5.0],
        "Age": [67.0, 43.0],
        "Shape": [3.0, 1.0],
        "Margin": [5.0, 1.0],
        "Density": [3.0, 2.0],
        "Severity": [1, 0],
    }
    data.update(overrides)
    return pd.DataFrame(data)


class TestCleanInconsistentValues(unittest.TestCase):
    def test_out_of_range_birads_becomes_null(self) -> None:
        cleaned = clean_inconsistent_values(build_dataframe(**{"BI-RADS": [55.0, 5.0]}))

        self.assertTrue(np.isnan(cleaned["BI-RADS"].iloc[0]))
        self.assertEqual(cleaned["BI-RADS"].iloc[1], 5.0)

    def test_valid_birads_range_is_preserved(self) -> None:
        cleaned = clean_inconsistent_values(build_dataframe(**{"BI-RADS": [0.0, 6.0]}))

        self.assertEqual(cleaned["BI-RADS"].tolist(), [0.0, 6.0])

    def test_original_dataframe_is_not_modified(self) -> None:
        df = build_dataframe(**{"BI-RADS": [55.0, 5.0]})

        clean_inconsistent_values(df)

        self.assertEqual(df["BI-RADS"].iloc[0], 55.0)


class TestPrepareDataset(unittest.TestCase):
    def test_maps_target_to_diagnosis_label(self) -> None:
        prepared = prepare_dataset(build_dataframe())

        self.assertEqual(prepared["Severity"].tolist(), [1, 0])
        self.assertEqual(prepared["diagnosis"].tolist(), ["malignant", "benign"])

    def test_drops_rows_without_target(self) -> None:
        prepared = prepare_dataset(build_dataframe(Severity=[1, np.nan]))

        self.assertEqual(len(prepared), 1)
        self.assertEqual(prepared["diagnosis"].tolist(), ["malignant"])


if __name__ == "__main__":
    unittest.main()
