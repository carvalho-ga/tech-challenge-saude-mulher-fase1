from __future__ import annotations

import seaborn as sns

from womens_health_ai.pipeline import run_pipeline


def main() -> None:
    sns.set_theme(style="whitegrid")
    run_pipeline()
