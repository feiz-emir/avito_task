"""Формирование текстовых и табличных признаков кандидатов."""

import json
import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

from .candidates import currency, number, scale, space

TIME_RE = re.compile(r"\b(?:[01]?\d|2[0-3]):[0-5]\d\b")
DATE_RE = re.compile(
    r"(?<!\d)(?:0?[1-9]|[12]\d|3[01])\."
    r"(?:0?[1-9]|1[0-2])\."
    r"(?:\d{4}|\d{2})(?!\d)"
)
PARTS_RE = re.compile(
    rf"(?P<num>{number})"
    rf"(?:{space}(?P<unit>{scale}))?"
    rf"(?:{space}(?P<rub>{currency}))?",
    re.IGNORECASE
)


def build_candidate_text(text: str, start: int, end: int) -> str:
    """Заменяет выбранное вхождение кандидата на маркер CANDIDATE.

    Args:
        text: Исходный текст сообщения.
        start: Индекс начала кандидата включительно.
        end: Индекс конца кандидата исключительно.

    Returns:
        Текст сообщения с выделенным маркером CANDIDATE
        и сохранённым контекстом остальных вхождений
    """
    left = text[:start].rstrip()
    right = text[end:].lstrip()
    return f"{left} CANDIDATE {right}".strip()


def build_tfidf_vectorizer(
    word_ngram_range: tuple[int, int] = (1, 4),
    char_ngram_range: tuple[int, int] = (3, 5),
    min_df: int = 2
) -> FeatureUnion:
    """Создаёт объединённый словесный и символьный TF-IDF векторизатор.

    Args:
        word_ngram_range: Диапазон словесных n-грамм.
        char_ngram_range: Диапазон символьных n-грамм.
        min_df: Минимальное количество документов,
            в которых должен встречаться признак.

    Returns:
        Необученный FeatureUnion, объединяющий два
        TF-IDF векторизатора.
    """
    word_vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=word_ngram_range,
        min_df=min_df,
        lowercase=True,
        token_pattern=r"(?u)\b\w+\b",
        sublinear_tf=True
    )

    char_vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=char_ngram_range,
        min_df=min_df,
        lowercase=True,
        sublinear_tf=True
    )

    return FeatureUnion([
        ("word", word_vectorizer),
        ("char", char_vectorizer)
    ])


def build_context_features(
    df: pd.DataFrame,
    candidates: pd.DataFrame
) -> pd.DataFrame:
    """Формирует контекстные признаки для каждого кандидата.

    Args:
        df: Исходная таблица диалогов.
        candidates: Таблица извлечённых кандидатов.

    Returns:
        DataFrame с контекстными признаками и сохранением
        исходного индекса кандидатов.
    """
    dialogs = df.set_index("chat_id")["payload"].map(json.loads)

    rows = []

    for row in candidates.itertuples(index=False):
        messages = dialogs.at[row.chat_id]

        prev = messages[row.message_idx - 1] if row.message_idx > 0 else None

        text = prev["text"].lower() if prev else ""

        rows.append({
            "vertical": row.vertical,

            "only_candidate": int(
                row.message_text.strip() == row.candidate
            ),

            "prev_is_seller": int(
                bool(prev and prev["side"])
            ),

            "prev_money": int(bool(re.search(
                r"\b(?:цен\w*|бюджет\w*|сумм\w*|стоимост\w*|за сколько)\b",
                text
            ))),

            "prev_quantity": int(bool(re.search(
                r"\b(?:человек\w*|гост(?:ей|я|и|ь)|лет|возраст\w*|пробег\w*)\b",
                text
            ))),

            "prev_date": int(bool(DATE_RE.search(text))),

            "candidate_in_date": int(
                any(
                    match.start() <= row.start and row.end <= match.end()
                    for match in DATE_RE.finditer(row.message_text)
                )
            ),
            "prev_time": int(bool(TIME_RE.search(text))),

            "candidate_in_time": int(
                any(
                    match.start() <= row.start and row.end <= match.end()
                    for match in TIME_RE.finditer(row.message_text)
                )
            ),
        })

    return pd.DataFrame(rows, index=candidates.index)


def build_numeric_features(candidates: pd.DataFrame) -> pd.DataFrame:
    """Формирует числовые признаки и признаки формата записи цены.

    Args:
        candidates: Таблица извлечённых кандидатов.

    Returns:
        DataFrame с числовыми признаками и сохранением
        исходного индекса кандидатов.
    """
    rows = []

    for candidate in candidates["candidate"]:
        match = PARTS_RE.fullmatch(candidate)

        if match is None:
            raise ValueError(f"Не удалось разобрать кандидата {candidate!r}")

        raw = match["num"]
        unit = (match["unit"] or "").lower()

        digits = re.sub(r"\D", "", raw)

        decimal = bool(re.search(r"[.,]\d{1,2}$", raw))

        if decimal:
            value = float(raw.replace(",", "."))
        else:
            value = float(digits)

        million = unit.startswith("м")
        thousand = bool(unit) and not million

        multiplier = 1

        if million:
            multiplier = 1_000_000
        elif thousand:
            multiplier = 1_000

        rows.append({
            "numeric_value": value * multiplier,
            "n_digits": len(digits),
            "has_currency": int(bool(match["rub"]) or "р" in unit),
            "has_thousand": int(thousand),
            "has_million": int(million),
            "has_decimal": int(decimal),
            "has_grouping": int(not decimal and raw != digits),
            "ends_with_00": int(digits.endswith("00") and not decimal)
        })

    return pd.DataFrame(rows, index=candidates.index)


def build_position_features(candidates: pd.DataFrame) -> pd.DataFrame:
    """Формирует позиционные признаки кандидатов.

    Args:
        candidates: Таблица извлечённых кандидатов.

    Returns:
        DataFrame с характеристиками положения кандидата
        в сообщении и диалоге.
    """
    features = pd.DataFrame(index=candidates.index)

    chat = candidates.groupby("chat_id")["candidate_idx"]

    message = candidates.groupby(
        ["chat_id", "message_idx"]
    )["start"]

    features["message_idx"] = candidates["message_idx"]
    features["candidate_idx"] = candidates["candidate_idx"]

    features["chat_count"] = chat.transform("size")
    features["message_count"] = message.transform("size")

    features["is_first"] = (
        candidates["candidate_idx"] == 0
    ).astype(int)

    features["is_last"] = (
        candidates["candidate_idx"] == chat.transform("max")
    ).astype(int)

    features["is_last_in_message"] = (
        candidates["start"] == message.transform("max")
    ).astype(int)

    features["message_length"] = candidates["message_text"].str.len()

    features["chars_before"] = candidates["start"]

    features["chars_after"] = (
        features["message_length"] - candidates["end"]
    )

    return features


def build_lexical_features(candidates: pd.DataFrame) -> pd.DataFrame:
    """Формирует лексические признаки в окрестности кандидата.

    Args:
        candidates: Таблица извлечённых кандидатов.

    Returns:
        DataFrame с бинарными признаками наличия определённых
        слов и конструкций в контексте кандидата.
    """
    rows = []

    for row in candidates.itertuples(index=False):
        left = row.message_text[
            max(0, row.start - 40):row.start
        ].lower()

        right = row.message_text[
            row.end:row.end + 40
        ].lower()

        near = left + " " + right

        rows.append({
            "after_za": bool(re.search(
                r"\bза\s*$", left
            )),

            "after_limit": bool(re.search(
                r"\b(?:до|максимум|не более|около)\s*$",
                left
            )),

            "offer_near": bool(re.search(
                r"\b(?:забер|возьм|куплю|предлага|отдад|уступ|готов)\w*",
                near
            )),

            "price_near": bool(re.search(
                r"\b(?:цен|бюджет|стоимост|торг)\w*",
                near
            )),

            "extra_near": bool(re.search(
                r"\b(?:доставк|доплат|скидк)\w*",
                near
            )),

            "unit_after": bool(re.match(
                r"\s*(?:час\w*|минут\w*|мин|чел\w*|шт\w*|кг|км|см|мм|лет|гостя|гостей)\b",
                right
            )),

            "question_after": right.lstrip().startswith("?"),

            "range_start": bool(re.match(
                r"\s*[-\u2013\u2014]\s*\d", right
            )),

            "range_end": bool(re.search(
                r"\d\s*[-\u2013\u2014]\s*$", left
            )),

            "attached_letter": (
                left[-1:].isalpha() or right[:1].isalpha()
            )
        })

    return pd.DataFrame(rows, index=candidates.index).astype(int)


def build_catboost_features(
    df: pd.DataFrame,
    candidates: pd.DataFrame
) -> pd.DataFrame:
    """Формирует итоговую матрицу признаков для CatBoost.

    Args:
        df: Исходная таблица диалогов.
        candidates: Таблица извлечённых кандидатов.

    Returns:
        DataFrame с контекстными, числовыми,
        позиционными и лексическими признаками.
    """
    context = build_context_features(df, candidates)
    numeric = build_numeric_features(candidates)
    position = build_position_features(candidates)
    lexical = build_lexical_features(candidates)

    return pd.concat(
        [context, numeric, position, lexical],
        axis=1
    )
