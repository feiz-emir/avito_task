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


def macro_price_f1(y_true, y_pred, verticals):
    """Вычисляет средний F1 по вертикалям."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    verticals = np.asarray(verticals)
    
    if (y_true.size != y_pred.size) or (y_true.size != verticals.size):
        raise ValueError(f"Массивы имеют разные длины: {y_true.size}, {y_pred.size} и {verticals.size}")
    
    verticals_unique = np.unique(verticals)
    f1_list = []
    
    for vertical in verticals_unique:
        mask = vertical == verticals
        y_pred_vertical = y_pred[mask]
        y_true_vertical = y_true[mask]
        f1_vertical = price_f1(y_true_vertical,y_pred_vertical)
        f1_list.append(f1_vertical)
    
    return np.mean(f1_list)