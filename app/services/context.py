from openai.types.chat import ChatCompletionMessageParam

from app.repositories.messages import HistoryMessage


class ContextLimitError(ValueError):
    pass


def build_context(
    system_prompt: str,
    history: list[HistoryMessage],
    user_message: str,
    max_messages: int,
    max_chars: int,
) -> list[ChatCompletionMessageParam]:
    used_chars = len(system_prompt) + len(user_message)

    if used_chars > max_chars:
        raise ContextLimitError("Сообщение слишком длинное. Сократите его.")

    selected: list[HistoryMessage] = []

    index = len(history) - 1

    while index >= 1:
        assistant = history[index]
        user = history[index - 1]

        if assistant.role != "assistant" or user.role != "user":
            break

        if len(selected) + 2 > max_messages:
            break

        pair_chars = len(user.content) + len(assistant.content)

        if used_chars + pair_chars > max_chars:
            break

        selected.extend((assistant, user))
        used_chars += pair_chars
        index -= 2

    selected.reverse()

    messages: list[ChatCompletionMessageParam] = [
        {
            "role": "system",
            "content": system_prompt,
        }
    ]

    for item in selected:
        if item.role == "user":
            messages.append(
                {
                    "role": "user",
                    "content": item.content,
                }
            )
        else:
            messages.append(
                {
                    "role": "assistant",
                    "content": item.content,
                }
            )

    messages.append(
        {
            "role": "user",
            "content": user_message,
        }
    )

    return messages
