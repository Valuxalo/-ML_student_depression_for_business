import pandas as pd

from fairlearn.metrics import (
    MetricFrame,
    selection_rate,
    true_positive_rate,
    false_positive_rate,
)

from sklearn.metrics import accuracy_score

def calculate_selection_rate(y_true, y_pred):
    return (pd.Series(y_pred) == "Yes").mean()

def calculate_fairness(
    df: pd.DataFrame,
    y_true,
    y_pred,
    sensitive_feature: str = "Gender",
):
    sensitive_features = df[sensitive_feature]

    metrics = {
        "selection_rate": calculate_selection_rate,

        "true_positive_rate": lambda y_true, y_pred: true_positive_rate(
            y_true, y_pred, pos_label="Yes"
        ),

        "false_positive_rate": lambda y_true, y_pred: false_positive_rate(
            y_true, y_pred, pos_label="Yes"
        ),

        "accuracy": accuracy_score,
    }

    metric_frame = MetricFrame(
        metrics=metrics,
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sensitive_features,
    )

    return {
        "by_group": metric_frame.by_group,
        "differences": metric_frame.difference(
            method="between_groups"
        ),
        "ratios": metric_frame.ratio(
            method="between_groups"
        ),
    }