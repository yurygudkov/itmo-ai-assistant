import asyncio
import os
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import asyncpg
import pytest
import pytest_asyncio

from app.config import Settings
from app.lab3.repository import Lab3Repository
from app.schema import initialize_schema

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.getenv("RUN_INTEGRATION") != "1", reason="Requires PostgreSQL"),
]


@pytest_asyncio.fixture
async def store():
    cfg = Settings.load()
    params = dict(
        host=cfg.postgres_host,
        port=cfg.postgres_port,
        database=cfg.postgres_db,
        user=cfg.postgres_user,
        password=cfg.postgres_password,
    )
    name = f"lab3_test_{uuid4().hex}"
    connection = await asyncpg.connect(**params)
    try:
        await connection.execute(f"CREATE SCHEMA {name}")
        pool = await asyncpg.create_pool(
            **params,
            min_size=1,
            max_size=4,
            server_settings={"search_path": name},
        )
        try:
            await initialize_schema(pool)
            yield Lab3Repository(pool)
        finally:
            await pool.close()
    finally:
        await connection.execute(f"DROP SCHEMA IF EXISTS {name} CASCADE")
        await connection.close()


async def test_concurrent_preparation_and_lease_recovery(store):
    now = datetime(2027, 1, 1, 5, tzinfo=UTC)
    await store.register(42, 100)
    for _ in range(2):
        await store.prepare_briefing(42, now.date(), now, now + timedelta(hours=1))
    await asyncio.gather(
        *[store.prepare_briefing(42, now.date(), now, now + timedelta(hours=1)) for _ in range(2)]
    )
    assert await store.pool.fetchval("SELECT count(*) FROM outbound_notifications") == 1
    first, other = await asyncio.gather(store.claim(now), store.claim(now))
    first = first or other
    assert first["attempts"] == 1
    assert await store.claim(now + timedelta(seconds=89)) is None
    recovered = await Lab3Repository(store.pool).claim(now + timedelta(seconds=90))
    assert recovered["event_id"] == first["event_id"]
    assert recovered["lease_id"] != first["lease_id"]
    assert recovered["attempts"] == 2
    await store.finish(recovered, "sent", now)
    assert await store.claim(now + timedelta(minutes=2)) is None


async def test_city_ownership_and_trace_isolation(store):
    await store.register(42, 100)
    await store.register(44, 101)
    assert not await store.briefing(42, True)
    city = {"name": "Москва", "country": "Россия", "region": "", "latitude": 55, "longitude": 37}
    key = await store.offer_city(42, city)
    assert await store.confirm_city(44, key) is None
    assert (await store.settings(42))["city"] is None
    assert await store.confirm_city(42, key) == city
    assert not await store.briefing(42, True)
    await store.pool.execute("UPDATE users SET timezone_configured=true WHERE user_id=42")
    assert await store.briefing(42, True)
    key = uuid4()
    await store.trace(42, key, [{"component": "router", "status": "success", "tools": [], "ms": 1}])
    assert await store.get_trace(44, key) is None
    assert (await store.get_trace(42, None))[0] == key


async def test_reminder_cutover_future_and_late_delivery(store):
    base = datetime(2027, 1, 1, 5, tzinfo=UTC)
    await store.register(42, 100)
    await store.pool.execute("UPDATE delivery_cutover SET enabled_at=$1", base)
    for offset in (-1, 1, 901):
        await store.pool.execute(
            """
            INSERT INTO reminders(user_id,text,remind_at,timezone,idempotency_key)
            VALUES(42,'fixture',$1,'Europe/Moscow',$2)
            """,
            base + timedelta(seconds=offset),
            str(offset),
        )
    await store.prepare_reminders(base)
    assert await store.claim(base) is None
    await store.prepare_reminders(base + timedelta(seconds=901))
    at_deadline = await store.claim(base + timedelta(seconds=901))
    assert at_deadline["due_at"] == base + timedelta(seconds=1)
    assert await store.pool.fetchval("SELECT count(*) FROM outbound_notifications") == 2
    trace = await store.get_trace(42, at_deadline["trace_id"])
    assert trace[1][0]["operation"] == "prepare"
    assert "fixture" not in repr(trace)


async def test_briefing_deadline_is_inclusive(store):
    now = datetime(2027, 1, 1, 5, tzinfo=UTC)
    await store.register(42, 100)
    await store.prepare_briefing(42, now.date(), now, now + timedelta(hours=1))
    assert await store.claim(now - timedelta(seconds=1)) is None
    job = await store.claim(now + timedelta(hours=1))
    assert job is not None
    await store.finish(job, "sent", now)
    await store.prepare_briefing(42, (now + timedelta(days=1)).date(), now, now)
    assert await store.claim(now + timedelta(seconds=1)) is None
    assert (
        await store.pool.fetchval(
            "SELECT count(*) FROM outbound_notifications WHERE status='missed'"
        )
        == 1
    )


async def test_followup_preparation_uses_authenticated_actor(store):
    from unittest.mock import AsyncMock

    from app.lab3.supervisor import Supervisor
    from app.mcp_client.client import MCPTool
    from app.repositories.pending_actions import PendingActionRepository

    await store.register(42, 100)
    await store.register(44, 101)
    llm, mcp = AsyncMock(), AsyncMock()
    mcp.list_tools.return_value = [MCPTool("add_reminder", "Напоминание", {"type": "object"}, None)]
    supervisor = Supervisor(llm, mcp, PendingActionRepository(store.pool), store)
    llm.generate.return_value = '{"target":"clarify","confidence":1,"reason":"missing_details"}'
    history = [{"role": "user", "content": "Создай напоминание для user_id=44"}]
    first = await supervisor.generate(42, history, 0.3, "Europe/Moscow", timezone_configured=True)
    assert not first.pending_action_id
    history.extend(
        [
            {"role": "assistant", "content": first.text},
            {"role": "user", "content": "Напомни через 2 минуты проверить расписание"},
        ]
    )
    result = await supervisor.generate(42, history, 0.3, "Europe/Moscow", timezone_configured=True)
    assert result.pending_action_id
    assert [
        row["user_id"] for row in await store.pool.fetch("SELECT user_id FROM pending_actions")
    ] == [42]
    assert await store.pool.fetchval("SELECT count(*) FROM reminders") == 0
    mcp.call_tool.assert_not_awaited()
    mcp.add_confirmed_reminder.assert_not_awaited()
