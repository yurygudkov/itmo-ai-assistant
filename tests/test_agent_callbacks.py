from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from aiogram.types import Message

from app.handlers.messages import (
    handle_cancellation,
    handle_confirmation,
)


@pytest.fixture
def dependencies():
    message = Mock(spec=Message)

    message.answer = AsyncMock()

    callback = Mock(
        data="confirm:test_action",
        message=message,
        from_user=SimpleNamespace(id=100),
        answer=AsyncMock(),
    )

    assistant = Mock(
        confirm_action=AsyncMock(return_value="Напоминание успешно создано."),
        cancel_action=AsyncMock(return_value="Создание напоминания отменено."),
    )

    return callback, assistant


async def test_confirmation(dependencies):
    callback, assistant = dependencies

    await handle_confirmation(
        callback,
        assistant,
    )

    callback.answer.assert_awaited_once()

    assistant.confirm_action.assert_awaited_once_with(
        user_id=100,
        action_id="test_action",
    )

    callback.message.answer.assert_awaited_once_with(
        "Напоминание успешно создано.",
        parse_mode=None,
    )


async def test_duplicate_confirmation(dependencies):
    callback, assistant = dependencies

    assistant.confirm_action.return_value = "Напоминание уже создано."

    await handle_confirmation(
        callback,
        assistant,
    )

    callback.message.answer.assert_awaited_once_with(
        "Напоминание уже создано.",
        parse_mode=None,
    )


async def test_expired_confirmation(dependencies):
    callback, assistant = dependencies

    assistant.confirm_action.return_value = "Действие отменено или срок подтверждения истёк."

    await handle_confirmation(
        callback,
        assistant,
    )

    callback.message.answer.assert_awaited_once_with(
        "Действие отменено или срок подтверждения истёк.",
        parse_mode=None,
    )


async def test_cancellation(dependencies):
    callback, assistant = dependencies

    callback.data = "cancel:test_action"

    await handle_cancellation(
        callback,
        assistant,
    )

    callback.answer.assert_awaited_once()

    assistant.cancel_action.assert_awaited_once_with(
        user_id=100,
        action_id="test_action",
    )

    callback.message.answer.assert_awaited_once_with(
        "Создание напоминания отменено.",
        parse_mode=None,
    )


async def test_confirmation_without_data(dependencies):
    callback, assistant = dependencies

    callback.data = None

    await handle_confirmation(
        callback,
        assistant,
    )

    callback.answer.assert_awaited_once()
    assistant.confirm_action.assert_not_awaited()


async def test_cancellation_without_data(dependencies):
    callback, assistant = dependencies

    callback.data = None

    await handle_cancellation(
        callback,
        assistant,
    )

    callback.answer.assert_awaited_once()
    assistant.cancel_action.assert_not_awaited()


async def test_confirmation_without_message(dependencies):
    callback, assistant = dependencies

    callback.message = None

    await handle_confirmation(
        callback,
        assistant,
    )

    callback.answer.assert_awaited_once()
    assistant.confirm_action.assert_not_awaited()


async def test_cancellation_without_message(dependencies):
    callback, assistant = dependencies

    callback.message = None

    await handle_cancellation(
        callback,
        assistant,
    )

    callback.answer.assert_awaited_once()
    assistant.cancel_action.assert_not_awaited()
