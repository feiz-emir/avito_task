import numpy as np

def price_f1(y_true, y_pred):
    """Вычисляет F1 по точному совпадению цены."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    
    if y_true.size != y_pred.size:
        raise ValueError(f"Массивы таргетов имеют различную длину: {y_true.size} и {y_pred.size}")
    
    P = (y_pred != "NONE").sum()
    T = (y_true != "NONE").sum()
    C = ((y_pred == y_true) & (y_pred != "NONE")).sum()
    
    return 2 * C / (P + T) if (P + T) else 0.0


def price_f1_by_vertical(y_true, y_pred, verticals):
    """Вычисление F1 по отдельным вертикалям"""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    verticals = np.asarray(verticals)
    
    if (y_true.size != y_pred.size) or (y_true.size != verticals.size):
        raise ValueError(f"Массивы имеют разные длины: {y_true.size}, {y_pred.size} и {verticals.size}")
    
    scores = {}
    for vertical in np.unique(verticals):
        mask = vertical == verticals
        scores[vertical] = price_f1(y_true[mask],y_pred[mask])    

    return scores


def macro_price_f1(y_true, y_pred, verticals):
    """Вычисляет средний F1 по вертикалям."""
    scores = price_f1_by_vertical(y_true,y_pred,verticals)
    return np.mean(list(scores.values()))



            