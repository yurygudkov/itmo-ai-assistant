import asyncio
import os
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock
from uuid import uuid4

import asyncpg
import pytest
import pytest_asyncio

from app.agent.agent import Agent
from app.config import Settings
from app.repositories.audit import AuditRepository
from app.repositories.pending_actions import PendingActionRepository
from app.repositories.processed_updates import (
    ProcessedUpdateRepository,
)
from app.repositories.reminders import ReminderRepository
from app.repositories.timezones import TimezoneRepository
from app.repositories.users import UserRepository
from app.schema import initialize_schema
from app.services.assistant import AssistantService

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("RUN_INTEGRATION") != "1",
        reason="Integration tests are disabled",
    ),
]


@pytest_asyncio.fixture
async def database():
    settings = Settings.load()

    pool = await asyncpg.create_pool(
        host=settings.postgres_host,
        port=settings.postgres_port,
        database=settings.postgres_db,
        user=settings.postgres_user,
        password=settings.postgres_password,
    )

    user_id = -(uuid4().int % (2**62) + 1)
    other_user_id = user_id - 1

    try:
        await initialize_schema(pool)

        users = UserRepository(pool)

        await users.get_or_create(user_id)
        await users.get_or_create(other_user_id)

        yield pool, user_id, other_user_id

    finally:
        try:
            await pool.execute(
                """
                DELETE FROM users
                WHERE user_id IN ($1, $2)
                """,
                user_id,
                other_user_id,
            )

        finally:
            await pool.close()


def future_time():
    return datetime.now(UTC) + timedelta(days=1)


def reminder_arguments():
    return {
        "text": "Подготовиться к лабораторной",
        "remind_at": future_time().isoformat(),
        "timezone": "Europe/Moscow",
    }


async def create_action(pool, user_id):
    repository = PendingActionRepository(pool)

    return await repository.create(
        user_id=user_id,
        tool_name="add_reminder",
        arguments=reminder_arguments(),
    )


async def test_add_reminder(database):
    pool, user_id, _ = database

    repository = ReminderRepository(pool)

    reminder = await repository.add(
        user_id=user_id,
        text="Задание",
        remind_at=future_time(),
        timezone="Europe/Moscow",
        idempotency_key=uuid4().hex,
    )

    assert reminder.created is True
    assert reminder.user_id == user_id
    assert reminder.text == "Задание"

    records = await repository.get_all(user_id)

    assert len(records) == 1


async def test_reminder_idempotency(database):
    pool, user_id, _ = database

    repository = ReminderRepository(pool)

    arguments = {
        "user_id": user_id,
        "text": "Задание",
        "remind_at": future_time(),
        "timezone": "Europe/Moscow",
        "idempotency_key": uuid4().hex,
    }

    first = await repository.add(**arguments)
    second = await repository.add(**arguments)

    assert first.created is True
    assert second.created is False
    assert first.id == second.id

    assert len(await repository.get_all(user_id)) == 1


async def test_reminder_user_isolation(database):
    pool, user_id, other_user_id = database

    repository = ReminderRepository(pool)

    await repository.add(
        user_id=user_id,
        text="Задание",
        remind_at=future_time(),
        timezone="Europe/Moscow",
        idempotency_key=uuid4().hex,
    )

    assert len(await repository.get_all(user_id)) == 1

    assert await repository.get_all(other_user_id) == []


async def test_reminder_requires_confirmation(database):
    pool, user_id, _ = database

    reminders = ReminderRepository(pool)

    action = await create_action(pool, user_id)

    result = await reminders.add_confirmed(
        user_id=user_id,
        action_id=action.id,
    )

    assert result is None
    assert await reminders.get_all(user_id) == []


async def test_confirmed_reminder(database):
    pool, user_id, _ = database

    actions = PendingActionRepository(pool)
    reminders = ReminderRepository(pool)

    action = await create_action(pool, user_id)

    confirmed = await actions.confirm(
        user_id=user_id,
        action_id=action.id,
    )

    assert confirmed is not None

    reminder = await reminders.add_confirmed(
        user_id=user_id,
        action_id=action.id,
    )

    assert reminder is not None
    assert reminder.created is True

    saved = await actions.get(
        user_id=user_id,
        action_id=action.id,
    )

    assert saved is not None
    assert saved.status == "completed"


async def test_confirmed_reminder_rejects_changed_tool_arguments(database):
    pool, user_id, _ = database

    actions = PendingActionRepository(pool)
    reminders = ReminderRepository(pool)
    action = await create_action(pool, user_id)

    await actions.confirm(
        user_id=user_id,
        action_id=action.id,
    )

    with pytest.raises(ValueError, match="не совпадает"):
        await reminders.add_confirmed(
            user_id=user_id,
            action_id=action.id,
            expected_text="Изменённый текст",
            expected_remind_at=action.arguments["remind_at"],
        )

    assert await reminders.get_all(user_id) == []


async def test_confirmed_reminder_duplicate(database):
    pool, user_id, _ = database

    actions = PendingActionRepository(pool)
    reminders = ReminderRepository(pool)

    action = await create_action(pool, user_id)

    await actions.confirm(
        user_id=user_id,
        action_id=action.id,
    )

    first = await reminders.add_confirmed(
        user_id=user_id,
        action_id=action.id,
    )

    second = await reminders.add_confirmed(
        user_id=user_id,
        action_id=action.id,
    )

    assert first is not None
    assert second is not None

    assert first.id == second.id
    assert first.created is True
    assert second.created is False

    assert len(await reminders.get_all(user_id)) == 1


async def test_create_pending_action(database):
    pool, user_id, _ = database

    action = await create_action(pool, user_id)

    assert action.status == "pending"
    assert action.user_id == user_id
    assert action.tool_name == "add_reminder"
    assert action.expires_at > datetime.now(UTC)


async def test_confirm_action(database):
    pool, user_id, _ = database

    repository = PendingActionRepository(pool)

    action = await create_action(pool, user_id)

    confirmed = await repository.confirm(
        user_id=user_id,
        action_id=action.id,
    )

    assert confirmed is not None
    assert confirmed.status == "confirmed"


async def test_duplicate_confirmation(database):
    pool, user_id, _ = database

    repository = PendingActionRepository(pool)

    action = await create_action(pool, user_id)

    await repository.confirm(
        user_id=user_id,
        action_id=action.id,
    )

    duplicate = await repository.confirm(
        user_id=user_id,
        action_id=action.id,
    )

    assert duplicate is None


async def test_concurrent_confirmation_claims_action_once(database):
    pool, user_id, _ = database
    repository = PendingActionRepository(pool)
    action = await create_action(pool, user_id)

    results = await asyncio.gather(
        repository.confirm(user_id=user_id, action_id=action.id),
        repository.confirm(user_id=user_id, action_id=action.id),
    )

    assert sum(result is not None for result in results) == 1
    saved = await repository.get(user_id=user_id, action_id=action.id)
    assert saved is not None
    assert saved.status == "confirmed"


async def test_foreign_action_confirmation(database):
    pool, user_id, other_user_id = database

    repository = PendingActionRepository(pool)

    action = await create_action(pool, user_id)

    result = await repository.confirm(
        user_id=other_user_id,
        action_id=action.id,
    )

    assert result is None

    saved = await repository.get(
        user_id=user_id,
        action_id=action.id,
    )

    assert saved is not None
    assert saved.status == "pending"


async def test_cancel_action(database):
    pool, user_id, _ = database

    repository = PendingActionRepository(pool)
    reminders = ReminderRepository(pool)

    action = await create_action(pool, user_id)

    cancelled = await repository.cancel(
        user_id=user_id,
        action_id=action.id,
    )

    assert cancelled is True

    result = await repository.confirm(
        user_id=user_id,
        action_id=action.id,
    )

    assert result is None

    reminder = await reminders.add_confirmed(
        user_id=user_id,
        action_id=action.id,
    )

    assert reminder is None
    assert await reminders.get_all(user_id) == []


async def test_expired_action(database):
    pool, user_id, _ = database

    repository = PendingActionRepository(pool)

    action = await create_action(pool, user_id)

    await pool.execute(
        """
        UPDATE pending_actions
        SET expires_at = NOW() - INTERVAL '1 minute'
        WHERE id = $1 AND user_id = $2
        """,
        action.id,
        user_id,
    )

    result = await repository.confirm(
        user_id=user_id,
        action_id=action.id,
    )

    assert result is None

    saved = await repository.get(
        user_id=user_id,
        action_id=action.id,
    )

    assert saved is not None
    assert saved.status == "expired"


async def test_default_timezone(database):
    pool, user_id, _ = database

    repository = TimezoneRepository(pool)

    assert await repository.get(user_id) == "Europe/Moscow"


async def test_change_timezone(database):
    pool, user_id, _ = database

    repository = TimezoneRepository(pool)

    await repository.set(
        user_id,
        "Europe/Amsterdam",
    )

    assert await repository.get(user_id) == "Europe/Amsterdam"


async def test_invalid_timezone(database):
    pool, user_id, _ = database

    repository = TimezoneRepository(pool)

    with pytest.raises(ValueError):
        await repository.set(
            user_id,
            "Invalid/Timezone",
        )

    assert await repository.get(user_id) == "Europe/Moscow"


async def test_timezone_user_isolation(database):
    pool, user_id, other_user_id = database

    repository = TimezoneRepository(pool)

    await repository.set(
        user_id,
        "Europe/Amsterdam",
    )

    assert await repository.get(other_user_id) == "Europe/Moscow"


async def test_empty_audit(database):
    pool, user_id, _ = database

    repository = AuditRepository(pool)

    assert await repository.get_last(user_id) is None


async def test_add_audit(database):
    pool, user_id, _ = database

    repository = AuditRepository(pool)

    record = await repository.add(
        user_id=user_id,
        used_tools=("get_schedule",),
        status="success",
        reason="Получено расписание.",
        duration_ms=150,
    )

    assert record.user_id == user_id
    assert record.used_tools == ("get_schedule",)
    assert record.status == "success"
    assert record.duration_ms == 150


async def test_last_audit_record(database):
    pool, user_id, _ = database

    repository = AuditRepository(pool)

    await repository.add(
        user_id=user_id,
        used_tools=(),
        status="success",
        reason="Обычный ответ.",
        duration_ms=100,
    )

    second = await repository.add(
        user_id=user_id,
        used_tools=("get_weather",),
        status="success",
        reason="Получена погода.",
        duration_ms=200,
    )

    last = await repository.get_last(user_id)

    assert last is not None
    assert last.request_id == second.request_id


async def test_audit_user_isolation(database):
    pool, user_id, other_user_id = database

    repository = AuditRepository(pool)

    await repository.add(
        user_id=user_id,
        used_tools=("get_schedule",),
        status="success",
        reason="Получено расписание.",
        duration_ms=100,
    )

    assert await repository.get_last(other_user_id) is None


async def test_claim_new_update(database):
    pool, bot_id, _ = database

    repository = ProcessedUpdateRepository(pool)

    try:
        result = await repository.claim(
            bot_id=bot_id,
            update_id=1000,
        )

        assert result is True

    finally:
        await pool.execute(
            "DELETE FROM processed_updates WHERE bot_id = $1",
            bot_id,
        )


async def test_claim_duplicate_update(database):
    pool, bot_id, _ = database

    repository = ProcessedUpdateRepository(pool)

    try:
        first = await repository.claim(
            bot_id=bot_id,
            update_id=1000,
        )

        second = await repository.claim(
            bot_id=bot_id,
            update_id=1000,
        )

        assert first is True
        assert second is False

    finally:
        await pool.execute(
            "DELETE FROM processed_updates WHERE bot_id = $1",
            bot_id,
        )


async def test_update_bot_isolation(database):
    pool, bot_id, other_bot_id = database

    repository = ProcessedUpdateRepository(pool)

    try:
        first = await repository.claim(
            bot_id=bot_id,
            update_id=1000,
        )

        second = await repository.claim(
            bot_id=other_bot_id,
            update_id=1000,
        )

        assert first is True
        assert second is True

    finally:
        await pool.execute(
            """
            DELETE FROM processed_updates
            WHERE bot_id IN ($1, $2)
            """,
            bot_id,
            other_bot_id,
        )


async def test_concurrent_update_claim(database):
    pool, bot_id, _ = database

    repository = ProcessedUpdateRepository(pool)

    try:
        results = await asyncio.gather(
            *[
                repository.claim(
                    bot_id=bot_id,
                    update_id=1000,
                )
                for _ in range(10)
            ],
        )

        assert results.count(True) == 1
        assert results.count(False) == 9

    finally:
        await pool.execute(
            "DELETE FROM processed_updates WHERE bot_id = $1",
            bot_id,
        )


async def test_timezone_not_configured(database):
    pool, user_id, _ = database

    repository = TimezoneRepository(pool)

    assert await repository.is_configured(user_id) is False


async def test_timezone_explicitly_configured(database):
    pool, user_id, _ = database

    repository = TimezoneRepository(pool)

    await repository.set(
        user_id,
        "Europe/Moscow",
    )

    assert await repository.is_configured(user_id) is True


async def test_timezone_configuration_isolation(database):
    pool, user_id, other_user_id = database

    repository = TimezoneRepository(pool)

    await repository.set(
        user_id,
        "Europe/Amsterdam",
    )

    assert await repository.is_configured(user_id) is True

    assert (
        await repository.is_configured(
            other_user_id,
        )
        is False
    )


async def test_invalid_timezone_not_configured(database):
    pool, user_id, _ = database

    repository = TimezoneRepository(pool)

    with pytest.raises(ValueError):
        await repository.set(
            user_id,
            "Invalid/Timezone",
        )

    assert await repository.is_configured(user_id) is False


@pytest.fixture
def confirmation_flow(database):
    pool, user_id, _ = database
    actions = PendingActionRepository(pool)
    reminders = ReminderRepository(pool)

    async def execute(user_id, action_id, text, remind_at):
        saved = await reminders.add_confirmed(user_id, action_id, text, remind_at)
        assert saved is not None
        return {
            "status": "ok",
            "created": saved.created,
            "reminder_id": saved.id,
            "text": saved.text,
            "remind_at": saved.remind_at.isoformat(),
            "timezone": saved.timezone,
        }

    mcp = AsyncMock()
    mcp.add_confirmed_reminder.side_effect = execute
    service = AssistantService(
        AsyncMock(),
        AsyncMock(),
        AsyncMock(),
        Settings.load(),
        mcp=mcp,
        pending_actions=actions,
    )
    return pool, user_id, actions, reminders, service, mcp


@pytest.mark.parametrize("state", ["completed", "pending", "cancelled"])
async def test_confirmation_after_deadline(confirmation_flow, state):
    pool, user_id, actions, reminders, service, mcp = confirmation_flow
    action = await create_action(pool, user_id)
    if state == "completed":
        assert "успешно создано" in await service.confirm_action(user_id, action.id)
    elif state == "cancelled":
        assert await actions.cancel(user_id, action.id)

    await pool.execute(
        "UPDATE pending_actions SET expires_at = NOW() - INTERVAL '1 minute' "
        "WHERE id = $1 AND user_id = $2",
        action.id,
        user_id,
    )
    answer = await service.confirm_action(user_id, action.id)
    saved = await actions.get(user_id, action.id)
    if state == "completed":
        assert answer == "Напоминание уже создано."
        assert saved.status == "completed"
        assert mcp.add_confirmed_reminder.await_count == 1
        assert len(await reminders.get_all(user_id)) == 1
    else:
        assert answer == "Действие отменено или срок подтверждения истёк."
        assert saved.status == ("expired" if state == "pending" else "cancelled")
        mcp.add_confirmed_reminder.assert_not_awaited()


async def test_explicit_edit_replaces_only_the_selected_card(confirmation_flow):
    pool, user_id, actions, reminders, service, mcp = confirmation_flow
    old = await create_action(pool, user_id)
    independent = await actions.create(
        user_id, "add_reminder", {**reminder_arguments(), "text": "Другое напоминание"}
    )
    new_card = Agent(AsyncMock(), mcp, actions)
    messages = [{"role": "user", "content": "Измени время этого напоминания на 21:00"}]
    ambiguous = await new_card.generate(user_id, messages, 0.3)
    assert ambiguous.pending_action_id is None
    assert (await actions.get(user_id, old.id)).status == "pending"

    replacement = await new_card.generate(user_id, messages, 0.3, reply_action_id=old.id)
    assert replacement.pending_action_id and replacement.pending_action_id != old.id
    assert "21:00" in replacement.text
    assert (await actions.get(user_id, old.id)).status == "cancelled"
    assert (await actions.get(user_id, independent.id)).status == "pending"
    assert "срок подтверждения истёк" in await service.confirm_action(user_id, old.id)
    mcp.add_confirmed_reminder.assert_not_awaited()

    assert "успешно создано" in await service.confirm_action(user_id, replacement.pending_action_id)
    assert "успешно создано" in await service.confirm_action(user_id, independent.id)
    assert {reminder.text for reminder in await reminders.get_all(user_id)} == {
        old.arguments["text"],
        independent.arguments["text"],
    }
