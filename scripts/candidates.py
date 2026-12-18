import re


def remove_placeholders(text):
    regex = r"<[A-Z_]+\-#\d+>"
    result = re.sub(regex," ",text)
    return result


def extract_candidates(text):
    """Извлекает числовых кандидатов из одного сообщения"""
    text = remove_placeholders(text)
    candidates = re.findall(r"\d+",text)
    return candidates



def extract_dialog_candidates(messages):
    """Извлекает кандидатов из всех сообщений покупателя"""
    candidates_list = []
    for message in messages:
        if not message["side"]:
            candidates = extract_candidates(message["text"])
            candidates_list.extend(candidates)
    return candidates_list


    