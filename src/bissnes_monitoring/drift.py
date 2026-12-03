import numpy as np
import pandas as pd


def create_drift_dataset(
    reference_df: pd.DataFrame,
    age_shift: int = 10,
    age_fraction: float = 0.6,
    target_distribution: dict = {
        "No": 0.60,
        "Yes": 0.40,
    },
    target: str = "Depression",
    random_state: int = 42,
):
    """
    Создание Current Dataset с искусственным Data Drift
    и Target Drift.

    age_shift:
        На сколько лет увеличиваем возраст.

    age_fraction:
        Доля записей, у которых изменится возраст.

    target_distribution:
        Новое распределение целевой переменной.
    """

    current_df = reference_df.copy()

    rng = np.random.default_rng(random_state)

    # 1. Data Drift: изменяем возраст
    n_shift = int(len(current_df) * age_fraction)

    shift_indices = rng.choice(
        current_df.index.to_numpy(),
        size=n_shift,
        replace=False,
    )

    current_df.loc[shift_indices, "Age"] += age_shift

    # 2. Target Drift: семплирование с новым распределением классов

    # Выбираем одинаковую базу для расчёта количества записей
    target_size = min(
        int(
            (current_df[target] == cls).sum() / proportion
        )
        for cls, proportion in target_distribution.items()
    )

    sampled_groups = []

    for cls, proportion in target_distribution.items():

        n_samples = round(target_size * proportion)

        class_df = current_df[
            current_df[target] == cls
        ]

        sampled_groups.append(
            class_df.sample(
                n=n_samples,
                random_state=random_state,
            )
        )

    current_df = pd.concat(sampled_groups)

    # Перемешиваем записи
    current_df = current_df.sample(
        frac=1,
        random_state=random_state,
    ).reset_index(drop=True)

    return current_df