from __future__ import annotations

import numpy as np
import pandas as pd

from womens_health_ai.config import (
    BIRADS_COLUMN,
    BIRADS_VALID_RANGE,
    DIAGNOSIS_COLUMN,
    LOCAL_DATASET_PATH,
    TARGET_COLUMN,
)


def load_dataset() -> pd.DataFrame:
    if LOCAL_DATASET_PATH.exists():
        df = pd.read_csv(LOCAL_DATASET_PATH)
    else:
        from ucimlrepo import fetch_ucirepo

        dataset = fetch_ucirepo(id=161)
        df = pd.concat([dataset.data.features, dataset.data.targets], axis=1)

    df = df.replace("?", np.nan)
    return df.apply(pd.to_numeric, errors="coerce")


def clean_inconsistent_values(df: pd.DataFrame) -> pd.DataFrame:
    # A escala BI-RADS vai de 0 a 6. A base tem um registro com 55, que e erro de
    # digitacao. Viram nulos para serem tratados pelo mesmo imputador dos ausentes.
    cleaned = df.copy()
    minimum, maximum = BIRADS_VALID_RANGE
    cleaned.loc[~cleaned[BIRADS_COLUMN].between(minimum, maximum), BIRADS_COLUMN] = np.nan
    return cleaned


def prepare_dataset(df: pd.DataFrame) -> pd.DataFrame:
    prepared = clean_inconsistent_values(df).dropna(subset=[TARGET_COLUMN]).copy()
    prepared[TARGET_COLUMN] = prepared[TARGET_COLUMN].astype(int)
    prepared[DIAGNOSIS_COLUMN] = prepared[TARGET_COLUMN].map({0: "benign", 1: "malignant"})
    return prepared
