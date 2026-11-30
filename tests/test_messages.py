from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest

from app.handlers.messages import handle_message
from app.handlers.utils import split_message
from app.llm.client import LLMError
from app.services.context import ContextLimitError


@pytest.fixture
def dependencies():
    message = Mock(
        text="Что такое ООП?",
        chat=SimpleNamespace(id=100),
        answer=AsyncMock(),
        bot=Mock(
            send_chat_action=AsyncMock(),
        ),
    )

    assistant = Mock(
        generate=AsyncMock(return_value="Ответ модели."),
    )

    return message, assistant


async def test_handle_normal_message(dependencies):
    message, assistant = dependencies

    await handle_message(message, assistant)

    assistant.generate.assert_awaited_once_with(
        user_id=100,
        text="Что такое ООП?",
    )

    message.answer.assert_awaited_once_with(
        "Ответ модели.",
        parse_mode=None,
    )


async def test_handle_llm_error(dependencies):
    message, assistant = dependencies

    assistant.generate.side_effect = LLMError("Сервис языковой модели недоступен.")

    await handle_message(message, assistant)

    message.answer.assert_awaited_once_with(
        "Сервис языковой модели недоступен.",
        parse_mode=None,
    )


async def test_handle_context_limit_error(dependencies):
    message, assistant = dependencies

    assistant.generate.side_effect = ContextLimitError("Сообщение слишком длинное. Сократите его.")

    await handle_message(message, assistant)

    message.answer.assert_awaited_once_with(
        "Сообщение слишком длинное. Сократите его.",
        parse_mode=None,
    )


async def test_handle_long_response(dependencies):
    message, assistant = dependencies

    response = "A" * 4096 + "B" * 4096 + "C" * 100

    assistant.generate.return_value = response

    await handle_message(message, assistant)

    assert message.answer.await_args_list == [
        call("A" * 4096, parse_mode=None),
        call("B" * 4096, parse_mode=None),
        call("C" * 100, parse_mode=None),
    ]

    restored = "".join(item.args[0] for item in message.answer.await_args_list)

    assert restored == response


async def test_handle_empty_message(dependencies):
    message, assistant = dependencies

    message.text = "   "

    await handle_message(message, assistant)

    assistant.generate.assert_not_awaited()
    message.answer.assert_not_awaited()


@pytest.mark.parametrize(
    "length",
    [1, 4095, 4096, 4097, 8192, 10000],
)
def test_split_message_preserves_text(length):
    text = "А" * length

    parts = split_message(text)

    assert "".join(parts) == text

    assert all(0 < len(part) <= 4096 for part in parts)


def test_split_empty_message():
    assert split_message("") == []
