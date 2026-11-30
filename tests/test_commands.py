from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.handlers.commands import (
    MODE_MESSAGES,
    START_TEXT,
    change_mode,
    reset,
    settings,
    start,
)
from app.prompts import Mode
from app.repositories.users import UserSettings


@pytest.fixture
def dependencies():
    message = Mock(
        chat=SimpleNamespace(id=100),
        answer=AsyncMock(),
    )

    assistant = Mock(
        get_settings=AsyncMock(
            return_value=UserSettings(
                user_id=100,
                mode=Mode.STUDY,
                temperature=0.3,
            )
        ),
        set_mode=AsyncMock(),
        set_temperature=AsyncMock(),
        reset=AsyncMock(),
    )

    return message, assistant


async def test_start_command(dependencies):
    message, assistant = dependencies

    await start(message, assistant)

    assistant.get_settings.assert_awaited_once_with(100)

    message.answer.assert_awaited_once_with(
        START_TEXT,
        parse_mode=None,
    )


@pytest.mark.parametrize("mode", list(Mode))
async def test_change_mode(dependencies, mode):
    message, assistant = dependencies

    command = SimpleNamespace(command=mode.value)

    await change_mode(message, command, assistant)

    assistant.set_mode.assert_awaited_once_with(
        user_id=100,
        mode=mode,
    )

    message.answer.assert_awaited_once_with(
        MODE_MESSAGES[mode] + "\nИстория диалога очищена.",
        parse_mode=None,
    )


async def test_settings_displays_current_values(dependencies):
    message, assistant = dependencies

    command = SimpleNamespace(args=None)

    await settings(
        message,
        command,
        assistant,
        "test-model",
    )

    message.answer.assert_awaited_once_with(
        "Текущие настройки:\n\n"
        "Режим: study\n"
        "Модель: test-model\n"
        "Temperature: 0.3\n\n"
        "Допустимые значения: 0.0, 0.3, 0.7, 1.0.\n"
        "Для изменения отправь /settings 0.7",
        parse_mode=None,
    )


@pytest.mark.parametrize(
    "value",
    ["0.0", "0.3", "0.7", "1.0"],
)
async def test_settings_accepts_valid_temperature(
    dependencies,
    value,
):
    message, assistant = dependencies

    command = SimpleNamespace(args=value)

    await settings(
        message,
        command,
        assistant,
        "test-model",
    )

    assistant.set_temperature.assert_awaited_once_with(
        user_id=100,
        temperature=float(value),
    )

    message.answer.assert_awaited_once_with(
        f"Temperature изменена на {float(value)}.",
        parse_mode=None,
    )


@pytest.mark.parametrize(
    "value",
    ["5", "-1", "0.5", "abc", "nan", "inf"],
)
async def test_settings_rejects_invalid_temperature(
    dependencies,
    value,
):
    message, assistant = dependencies

    command = SimpleNamespace(args=value)

    await settings(
        message,
        command,
        assistant,
        "test-model",
    )

    assistant.set_temperature.assert_not_awaited()

    message.answer.assert_awaited_once_with(
        "Недопустимое значение temperature.\nВыбери одно из значений: 0.0, 0.3, 0.7, 1.0.",
        parse_mode=None,
    )


async def test_reset_command(dependencies):
    message, assistant = dependencies

    await reset(message, assistant)

    assistant.reset.assert_awaited_once_with(100)

    assistant.set_mode.assert_not_awaited()
    assistant.set_temperature.assert_not_awaited()

    message.answer.assert_awaited_once_with(
        "История диалога очищена. Настройки сохранены.",
        parse_mode=None,
    )
