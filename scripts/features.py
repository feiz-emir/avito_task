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