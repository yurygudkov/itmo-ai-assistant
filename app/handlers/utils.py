TELEGRAM_MESSAGE_LIMIT = 4096


def split_message(text: str) -> list[str]:
    return [
        text[start : start + TELEGRAM_MESSAGE_LIMIT]
        for start in range(
            0,
            len(text),
            TELEGRAM_MESSAGE_LIMIT,
        )
    ]
