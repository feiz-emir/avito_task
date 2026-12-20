import pandas as pd
import numpy as np
from .metrics import price_f1, price_f1_by_vertical


def predict_dialogs(
    df: pd.DataFrame,
    candidates: pd.DataFrame,
    probabilities: np.ndarray,
    threshold: float = 0.5
) -> pd.Series:
    """Формирует итоговые предсказания на уровне диалогов.

    Для каждого диалога выбирается кандидат с максимальной
    вероятностью принадлежности к положительному классу.

    Args:
        df: Исходная таблица диалогов.
        candidates: Таблица извлечённых кандидатов.
        probabilities: Одномерный массив вероятностей положительного
            класса в порядке строк таблицы кандидатов.
        threshold: Минимальная вероятность принятия кандидата.

    Returns:
        Series с предсказанными ценами в исходном порядке диалогов.
        Для диалогов без кандидатов или с максимальной вероятностью
        ниже заданного порога возвращается строка NONE.
    """

    probabilities = np.asarray(probabilities)

    if probabilities.shape != (len(candidates),):
        raise ValueError(
            "Для каждого кандидата нужна одна вероятность"
        )

    if candidates.empty:
        return pd.Series("NONE", index=df.index, name="chat_id")

    candidates = candidates.reset_index(drop=True)
    candidates["probability"] = probabilities

    best_idx = candidates.groupby("chat_id")["probability"].idxmax()
    best_candidates = candidates.loc[best_idx].copy()

    best_candidates["prediction"] = np.where(
        best_candidates["probability"] >= threshold,
        best_candidates["candidate"],
        "NONE"
    )
    prediction_series = best_candidates.set_index("chat_id")["prediction"]
    prediction_series = df["chat_id"].map(prediction_series).fillna("NONE")

    return prediction_series


def evaluate_thresholds(
    df: pd.DataFrame,
    candidates: pd.DataFrame,
    probabilities: np.ndarray,
    thresholds: np.ndarray
) -> pd.DataFrame:
    """Оценивает качество предсказаний при различных порогах классификации.

    Args:
        df: Таблица диалогов с истинными значениями target.
        candidates: Таблица извлечённых кандидатов.
        probabilities: Вероятности принадлежности к положительному классу.
        thresholds: Набор исследуемых порогов классификации.

    Returns:
        DataFrame со значениями F1, Macro-F1 и F1 по вертикалям
        для каждого исследуемого порога
    """
    y_true = df["target"]
    verticals = df["vertical"]

    results = []

    for threshold in thresholds:
        predictions = predict_dialogs(df, candidates, probabilities, threshold)

        vertical_scores = price_f1_by_vertical(y_true, predictions, verticals)

        results.append({
            "threshold": threshold,
            "f1": price_f1(y_true, predictions),
            "macro_f1": np.mean(list(vertical_scores.values())),
            **vertical_scores
        })

    return pd.DataFrame(results)
