from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from app.mcp_server.reminders import (
    ReminderArguments,
    ReminderResult,
)


def future_time():
    return (datetime.now(UTC) + timedelta(days=1)).isoformat()


def test_valid_reminder():
    reminder = ReminderArguments(
        text="Сделать домашнее задание",
        remind_at=future_time(),
    )

    assert reminder.text == ("Сделать домашнее задание")


def test_reminder_text_strip():
    reminder = ReminderArguments(
        text="  Сделать задание  ",
        remind_at=future_time(),
    )

    assert reminder.text == "Сделать задание"


@pytest.mark.parametrize(
    "text",
    ["", " ", "   ", "A" * 501],
)
def test_invalid_reminder_text(text):
    with pytest.raises(ValidationError):
        ReminderArguments(
            text=text,
            remind_at=future_time(),
        )


def test_reminder_max_text_length():
    reminder = ReminderArguments(
        text="A" * 500,
        remind_at=future_time(),
    )

    assert len(reminder.text) == 500


def test_reminder_past_time():
    past = datetime.now(UTC) - timedelta(days=1)

    with pytest.raises(ValidationError):
        ReminderArguments(
            text="Задание",
            remind_at=past,
        )


def test_reminder_without_timezone():
    naive = datetime.now().replace(tzinfo=None) + timedelta(days=1)

    with pytest.raises(ValidationError):
        ReminderArguments(
            text="Задание",
            remind_at=naive,
        )


def test_reminder_invalid_datetime():
    with pytest.raises(ValidationError):
        ReminderArguments(
            text="Задание",
            remind_at="invalid",
        )


def test_reminder_result_success():
    result = ReminderResult(
        status="ok",
        reminder_id=1,
        created=True,
    )

    assert result.status == "ok"
    assert result.reminder_id == 1
    assert result.created is True


def test_reminder_result_not_confirmed():
    result = ReminderResult(
        status="not_confirmed",
        message="Действие не подтверждено.",
    )

    assert result.created is False
    assert result.reminder_id is None
