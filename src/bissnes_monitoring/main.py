from train import train_model
from drift import create_drift_dataset
from calculate_drift import calculate_drift
from calculate_fairness import calculate_fairness
from inference import predict_current_dataset, calculate_metrics
from bissnes_monitoring.monitoring.prometheus_metrics import (
    start_metrics_server,
    export_f1,
)
import pandas as pd
from pathlib import Path
import time

def find_project_root():
    current_dir = Path.cwd()
    for path in [current_dir, *current_dir.parents]:
            if (path / "pyproject.toml").exists():
                return path

    raise FileNotFoundError(
        "Не удалось найти pyproject.toml в текущей директории или родительских папках."
        )

ROOT_DIR = find_project_root()

def main(path_dataset):
    start_metrics_server(port=8000)

    df = pd.read_csv(path_dataset)
    # 1. Обучение модели
    train_result = train_model(df)

    model = train_result["model"]
    reference_df = train_result["reference"]

    print("Модель обучена.")
    print("Метрики качества Reference dataset:", train_result["metrics"])
    
    # F1 на Reference Dataset
    export_f1(
    f1=train_result["metrics"]["f1"],
    dataset="reference"
)
    # 2. Создание Current Dataset с искусственным дрейфом
    current_df = create_drift_dataset(reference_df)

    print("\nCurrent Dataset создан.")
    print(f"Размер Reference Dataset: {reference_df.shape}")
    print(f"Размер Current Dataset: {current_df.shape}")

    # 3. Расчёт Data Drift и Target Drift
    drift_result = calculate_drift(
        reference_df=reference_df,
        current_df=current_df,
        output_dir=ROOT_DIR / "reports"
    )

#     print("\nРезультаты мониторинга:")
#     print(drift_result)
    # 3. Расчёт fairness
    test_data = train_result["test_data"]
    fairness_result = calculate_fairness(
        df=test_data,
        y_true=test_data["Depression"],
        y_pred=test_data["prediction"],
        sensitive_feature="Gender",
    )

    print("Метрики по группам:")
    print(fairness_result["by_group"])

    print("\nРазница между группами:")
    print(fairness_result["differences"])

#     print("\nОтношение метрик:")
#     print(fairness_result["ratios"])

    # 4. Получение предсказания для нового датасета
    current_predictions = predict_current_dataset(
        model=train_result["model"],
        current_df=current_df,
    )

    # Рассчитываем метрики качества
    current_metrics = calculate_metrics(
        y_true=current_predictions["Depression"],
        y_pred=current_predictions["prediction"],
    )


    print("Current Dataset metrics:")
    print(pd.Series(current_metrics))

    # F1 на Current Dataset
    export_f1(
        f1=current_metrics["f1"],
        dataset="current"
    )

    print("Prometheus metrics server is running.", flush=True)

    # Не завершаем программу
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("Server stopped.")

    return {
        "model": model,
        "train_metrics": train_result["metrics"],
        "reference_df": reference_df,
        "current_df": current_df,
        "drift_result": drift_result,
        "fairness_result": fairness_result
    }


if __name__ == "__main__":

    path_dataset = ROOT_DIR / "data" / "Student_Depression_Dataset.csv"

    results = main(path_dataset)
    
