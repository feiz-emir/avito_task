"""Извлечение кандидатов на целевую цену из сообщений покупателя."""

import json
import re

import pandas as pd

import re
import pandas as pd
import json

space = r"[ \u00a0\u202f]?"

number = (
    r"\d{1,3}(?:[ .,\u00a0\u202f]\d{3})+(?!\d)"
    r"|\d+(?:[,.]\d{1,2}(?!\d))?"
)

thousand = rf"т\.{space}р\.?|тр|тыс|тысяч(?:а|и|у)?|тыщ|[кkт]"

million = r"млн|миллион(?:а|ов)?"

scale = rf"(?:тыс\.|млн\.|(?:{thousand}|{million})(?!\w))"

currency = r"₽|(?:рублей|рубля|рубль|руб|р)(?!\w)"

PRICE_RE = re.compile(
    rf"(?:{number})(?:{space}{scale})?(?:{space}(?:{currency}))?",
    re.IGNORECASE
)


def remove_placeholders(text: str) -> str:
    """Маскирует служебные плейсхолдеры и unicode-последовательности от эмодзи

    Заменяет каждый символ найденного совпадения на '#',
    сохраняя исходную длину текста и позиции остальных символов
    """
    regex = r"<[A-Z_]+\-#\d+>|\\u[0-9a-fA-F]{4}"
    result = re.sub(regex, lambda match: "#" * len(match.group()), text)
    return result


def extract_candidates(text: str) -> list[str]:
    """Извлекает потенциальные цены из одного сообщения

    Возвращает список кандидатов в порядке их появления
    с сохранением исходного формата записи
    """
    text = remove_placeholders(text)
    return PRICE_RE.findall(text)


def extract_dialog_candidates(messages: list[dict]) -> list[str]:
    """Извлекает кандидатов из всех сообщений покупателя.

    Сохраняет порядок появления кандидатов и повторные вхождения
    """
    candidates_list = []
    for message in messages:
        if not message["side"]:
            candidates = extract_candidates(message["text"])
            candidates_list.extend(candidates)
    return candidates_list


def extract_candidate_details(messages: list[dict]) -> list[dict]:
    """Извлекает кандидатов из диалога вместе с контекстом.

    Для каждого кандидата сохраняет его текст, исходное сообщение,
    индекс сообщения в диалоге, позиции начала и конца совпадения
    и порядковый номер кандидата в диалоге.

    Учитываются только сообщения покупателя
    """
    result_list = []
    for ind, message in enumerate(messages):
        if not message["side"]:
            for match in PRICE_RE.finditer(remove_placeholders(message["text"])):
                candidate_result = {}
                candidate_result["candidate"] = match.group()
                candidate_result["message_idx"] = ind
                candidate_result["message_text"] = message["text"]
                candidate_result["start"] = match.start()
                candidate_result["end"] = match.end()
                candidate_result["candidate_idx"] = len(result_list)
                result_list.append(candidate_result)

    return result_list


def build_candidates_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Формирует датасет кандидатов из таблицы диалогов.
    Args:
        df: Таблица диалогов со столбцами chat_id, vertical,
            payload и опциональным столбцом target.

    Returns:
        DataFrame, в котором каждая строка соответствует одному
        вхождению кандидата. При наличии target добавляется
        бинарная метка label, равная 1 при точном совпадении
        кандидата с целевой ценой.

    Диалоги без кандидатов в результирующую таблицу не включаются
    """
    dict_list = []
    for row in df.itertuples():
        messages = json.loads(row.payload)
        candidate_list = extract_candidate_details(messages)
        for candidate_dict in candidate_list:
            candidate_dict["vertical"] = row.vertical
            candidate_dict["chat_id"] = row.chat_id
            if "target" in df.columns:
                candidate_dict["label"] = int(
                    row.target == candidate_dict["candidate"])

        dict_list.extend(candidate_list)

    df_candidates = pd.DataFrame(dict_list)
    return df_candidates
