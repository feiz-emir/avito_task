import numpy as np


def price_f1(y_true: list[str], y_pred: list[str]) -> float:
    """Вычисляет F1 по точному совпадению цены
    Args:
        y_true: Истинные значения целевой цены.
        y_pred: Предсказанные значения целевой цены.

    Returns:
        Значение F1 согласно метрике задания.
        Корректно предсказанные NONE не увеличивают значение метрики.

    Raises:
        ValueError: Если размеры входных массивов различаются.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError("Ожидаются одномерные массивы")

    if y_true.size != y_pred.size:
        raise ValueError(
            f"Массивы таргетов имеют различную длину: {y_true.size} и {y_pred.size}")

    P = (y_pred != "NONE").sum()
    T = (y_true != "NONE").sum()
    C = ((y_pred == y_true) & (y_pred != "NONE")).sum()

    return 2 * C / (P + T) if (P + T) else 0.0


def price_f1_by_vertical(y_true: list[str], y_pred: list[str], verticals: list[str]) -> dict[str, float]:
    """Вычисление F1 по отдельным вертикалям
    Args:
        y_true: Истинные значения целевой цены.
        y_pred: Предсказанные значения целевой цены.
        verticals: Названия вертикалей для каждого диалога.

    Returns:
        Словарь, содержащий значение F1 для каждой вертикали.

    Raises:
        ValueError: Если размеры входных массивов различаются.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    verticals = np.asarray(verticals)

    if any(x.ndim != 1 for x in (y_true, y_pred, verticals)):
        raise ValueError("Ожидаются одномерные массивы")

    if (y_true.size != y_pred.size) or (y_true.size != verticals.size):
        raise ValueError(
            f"Массивы имеют разные длины: {y_true.size}, {y_pred.size} и {verticals.size}")

    scores = {}
    for vertical in np.unique(verticals):
        mask = vertical == verticals
        scores[vertical] = price_f1(y_true[mask], y_pred[mask])

    return scores


def macro_price_f1(y_true: list[str], y_pred: list[str], verticals: list[str]) -> float:
    """Вычисляет среднее арифметическое F1 по вертикалям.

    Каждая представленная вертикаль имеет одинаковый вес
    независимо от количества диалогов в ней.
    """
    scores = price_f1_by_vertical(y_true, y_pred, verticals)
    return np.mean(list(scores.values()))


def candidate_recall(
    y_true: list[str],
    candidates: list[list[str]]
) -> float:
    """Вычисляет полноту извлечения кандидатов.

    Args:
        y_true: Истинные значения целевой цены.
        candidates: Списки кандидатов для каждого диалога.

    Returns:
        Доля диалогов с целевой ценой, для которых среди
        кандидатов присутствует точное совпадение с ней.
    """
    found = 0
    total = 0

    for target, options in zip(y_true, candidates, strict=True):
        if target == "NONE":
            continue

        total += 1
        found += int(target in options)

    return found / total if total else 0.0
