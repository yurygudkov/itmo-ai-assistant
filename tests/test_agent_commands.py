from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.handlers.commands import (
    change_timezone,
    show_last_decision,
    show_tools,
)


@pytest.fixture
def dependencies():
    message = Mock(
        chat=SimpleNamespace(id=100),
        answer=AsyncMock(),
    )

    assistant = Mock(
        get_tools=AsyncMock(return_value="Доступные инструменты."),
        get_timezone=AsyncMock(return_value="Europe/Moscow"),
        get_timezone_state=AsyncMock(return_value=("Europe/Moscow", True)),
        set_timezone=AsyncMock(),
        get_last_decision=AsyncMock(return_value="Последнее решение агента."),
    )

    return message, assistant


async def test_show_tools(dependencies):
    message, assistant = dependencies

    await show_tools(message, assistant)

    assistant.get_tools.assert_awaited_once()

    message.answer.assert_awaited_once_with(
        "Доступные инструменты.",
        parse_mode=None,
    )


async def test_show_timezone(dependencies):
    message, assistant = dependencies

    command = SimpleNamespace(args=None)

    await change_timezone(
        message,
        command,
        assistant,
    )

    assistant.get_timezone_state.assert_awaited_once_with(
        user_id=100,
    )

    text = message.answer.await_args.args[0]

    assert "Europe/Moscow" in text
    assert "Часовой пояс настроен." in text
    assert "Текущее локальное время:" in text

    assistant.set_timezone.assert_not_awaited()


async def test_show_unconfigured_timezone(dependencies):
    message, assistant = dependencies
    assistant.get_timezone_state.return_value = ("Europe/Moscow", False)

    await change_timezone(
        message,
        SimpleNamespace(args=None),
        assistant,
    )

    text = message.answer.await_args.args[0]
    assert "ещё не настроен" in text
    assert "Europe/Moscow" in text


async def test_change_timezone(dependencies):
    message, assistant = dependencies

    command = SimpleNamespace(
        args="Europe/Amsterdam",
    )

    await change_timezone(
        message,
        command,
        assistant,
    )

    assistant.set_timezone.assert_awaited_once_with(
        user_id=100,
        timezone_name="Europe/Amsterdam",
    )

    message.answer.assert_awaited_once()

    response = message.answer.await_args.args[0]

    assert "Часовой пояс изменён: Europe/Amsterdam" in response
    assert "Текущее локальное время:" in response
    assert message.answer.await_args.kwargs["parse_mode"] is None


async def test_invalid_timezone(dependencies):
    message, assistant = dependencies

    assistant.set_timezone.side_effect = ValueError("Неизвестный часовой пояс.")

    command = SimpleNamespace(
        args="Invalid/Timezone",
    )

    await change_timezone(
        message,
        command,
        assistant,
    )

    message.answer.assert_awaited_once()

    response = message.answer.await_args.args[0]

    assert "Неизвестный часовой пояс." in response
    assert "IANA" in response
    assert "/timezone Europe/Moscow" in response
    assert message.answer.await_args.kwargs["parse_mode"] is None


async def test_timezone_strips_spaces(dependencies):
    message, assistant = dependencies

    command = SimpleNamespace(
        args="  Europe/Moscow  ",
    )

    await change_timezone(
        message,
        command,
        assistant,
    )

    assistant.set_timezone.assert_awaited_once_with(
        user_id=100,
        timezone_name="Europe/Moscow",
    )


async def test_show_last_decision(dependencies):
    message, assistant = dependencies

    await show_last_decision(
        message,
        assistant,
    )

    assistant.get_last_decision.assert_awaited_once_with(
        user_id=100,
    )

    message.answer.assert_awaited_once_with(
        "Последнее решение агента.",
        parse_mode=None,
    )
