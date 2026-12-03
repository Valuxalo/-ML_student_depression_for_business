from pathlib import Path
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset


def calculate_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    target: str = "Depression",
    output_dir: str = "reports",
):
    """
    Сравнивает reference и current выборки:
    - Data Drift — по входным признакам;
    - Target Drift — отдельно по целевой переменной.

    Сохраняет HTML-отчёты и возвращает результаты.
    """

    if target not in reference_df.columns:
        raise ValueError(f"Target '{target}' отсутствует в reference_df")

    if target not in current_df.columns:
        raise ValueError(f"Target '{target}' отсутствует в current_df")

    if set(reference_df.columns) != set(current_df.columns):
        raise ValueError("Наборы столбцов reference и current не совпадают")

    # Входные признаки без целевой переменной
    feature_columns = [
        col for col in reference_df.columns
        if col != target
    ]

    reference_features = reference_df[feature_columns]
    current_features = current_df[feature_columns]

    # 1. Data Drift
    data_drift_report = Report([
        DataDriftPreset()
    ])

    data_drift_snapshot = data_drift_report.run(
        current_features,
        reference_features,
    )

    data_drift_snapshot.save_html(
    str(output_dir / "data_drift.html")
    )

    # 2. Target Drift
    target_drift_report = Report([
        DataDriftPreset(columns=[target])
    ])

    target_drift_snapshot = target_drift_report.run(
        current_df[[target]],
        reference_df[[target]],
    )

    target_drift_snapshot.save_html(
    str(output_dir / "target_drift.html")
    )

    return {
        "data_drift": data_drift_snapshot,
        "target_drift": target_drift_snapshot,
        "data_drift_results": data_drift_snapshot.dict(),
        "target_drift_results": target_drift_snapshot.dict(),
    }