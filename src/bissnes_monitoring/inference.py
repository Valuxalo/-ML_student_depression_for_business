import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

def predict_current_dataset(model, current_df, target="Depression"):
    X_current = current_df.drop(columns=[target])
    y_current = current_df[target]

    predictions = model.predict(X_current).ravel()

    result = current_df.copy()
    result["prediction"] = predictions

    return result



def calculate_metrics(y_true, y_pred):
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, pos_label="Yes", zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, pos_label="Yes", zero_division=0
        ),
        "f1": f1_score(
            y_true, y_pred, pos_label="Yes", zero_division=0
        ),
    }

    return metrics