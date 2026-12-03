import pandas as pd
from inference import calculate_metrics
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
)


def train_model(
    df: pd.DataFrame,
    target: str = "Depression",
    random_state: int = 42,
):
    """
    Обучение CatBoost и оценка качества модели.

    Возвращает:
        model       — обученная модель;
        metrics     — метрики качества;
        reference   — тестовая выборка для мониторинга;
        test_data   — тестовые признаки и истинные метки.
    """

    X = df.drop(columns=[target]).copy()
    y = df[target].copy()

    # Определяем категориальные признаки
    cat_features = X.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    # 1. Отделяем тестовую выборку (20%)
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=random_state,
        stratify=y,
    )

    # 2. Отделяем validation (15% от исходного датасета)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=0.1875,
        random_state=random_state,
        stratify=y_train_val,
    )

    # 3. Создаём модель
    model = CatBoostClassifier(
        iterations=1000,
        learning_rate=0.03,
        depth=6,
        loss_function="Logloss",
        eval_metric="Logloss",
        random_seed=random_state,
        verbose=100,
        early_stopping_rounds=100,
        allow_writing_files=False,
    )

    # 4. Обучаем модель
    model.fit(
        X_train,
        y_train,
        cat_features=cat_features,
        eval_set=(X_val, y_val),
        use_best_model=True,
    )

    # 5. Предсказания на test
    y_pred = model.predict(X_test).ravel()
    y_proba = model.predict_proba(X_test)[:, list(model.classes_).index("Yes")]

    # 6. Рассчитываем метрики
    metrics = calculate_metrics(
        y_true=y_test,
        y_pred=y_pred,
    )

    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    print("\nReference Metrics:")
    for name, value in metrics.items():
        print(f"{name}: {value:.6f}")

    # 7. Формируем Reference Dataset
    reference = X_test.copy()
    reference[target] = y_test

    # Тестовые данные с предсказаниями
    test_data = X_test.copy()
    test_data[target] = y_test
    test_data["prediction"] = y_pred

    return {
        "model": model,
        "metrics": metrics,
        "reference": reference,
        "test_data": test_data,
        "cat_features": cat_features,
    }