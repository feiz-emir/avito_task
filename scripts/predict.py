import pandas as pd
import numpy as np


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
    
    candidates = candidates.copy()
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
    