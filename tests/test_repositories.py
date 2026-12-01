import os
from uuid import uuid4

import asyncpg
import pytest
import pytest_asyncio

from app.config import Settings
from app.prompts import Mode
from app.repositories.messages import (
    HistoryMessage,
    MessageRepository,
)
from app.repositories.users import UserRepository
from app.schema import initialize_schema

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("RUN_INTEGRATION") != "1",
        reason="PostgreSQL integration tests are disabled",
    ),
]


@pytest_asyncio.fixture
async def repositories():
    settings = Settings.load()

    connection_params = {
        "host": settings.postgres_host,
        "port": settings.postgres_port,
        "database": settings.postgres_db,
        "user": settings.postgres_user,
        "password": settings.postgres_password,
    }

    schema = f"test_{uuid4().hex}"

    admin = await asyncpg.connect(**connection_params)
    pool = None

    try:
        await admin.execute(f"CREATE SCHEMA {schema}")

        pool = await asyncpg.create_pool(
            **connection_params,
            min_size=1,
            max_size=2,
            server_settings={
                "search_path": schema,
            },
        )

        await initialize_schema(pool)

        yield (
            UserRepository(pool),
            MessageRepository(pool),
        )

    finally:
        try:
            if pool is not None:
                await pool.close()
        finally:
            try:
                await admin.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
            finally:
                await admin.close()


async def test_default_user_settings(repositories):
    users, messages = repositories

    user = await users.get_or_create(100)

    assert user.user_id == 100
    assert user.mode == Mode.STUDY
    assert user.temperature == 0.3


async def test_users_have_separate_histories(repositories):
    users, messages = repositories

    await users.get_or_create(100)
    await users.get_or_create(200)

    await messages.add_exchange(
        100,
        "Question 100",
        "Answer 100",
    )

    await messages.add_exchange(
        200,
        "Question 200",
        "Answer 200",
    )

    first = await messages.get_history(100, 20)
    second = await messages.get_history(200, 20)

    assert first == [
        HistoryMessage("user", "Question 100"),
        HistoryMessage("assistant", "Answer 100"),
    ]

    assert second == [
        HistoryMessage("user", "Question 200"),
        HistoryMessage("assistant", "Answer 200"),
    ]


async def test_mode_change_clears_history(repositories):
    users, messages = repositories

    await users.get_or_create(100)
    await users.get_or_create(200)

    await messages.add_exchange(100, "Q1", "A1")
    await messages.add_exchange(200, "Q2", "A2")

    await users.set_temperature(100, 0.7)
    await users.set_mode(100, Mode.QUIZ)

    user = await users.get_or_create(100)

    assert user.mode == Mode.QUIZ
    assert user.temperature == 0.7

    assert await messages.get_history(100, 20) == []

    assert await messages.get_history(200, 20) == [
        HistoryMessage("user", "Q2"),
        HistoryMessage("assistant", "A2"),
    ]


async def test_temperature_is_independent(repositories):
    users, messages = repositories

    await users.get_or_create(100)
    await users.get_or_create(200)

    await users.set_temperature(100, 1.0)

    first = await users.get_or_create(100)
    second = await users.get_or_create(200)

    assert first.temperature == 1.0
    assert second.temperature == 0.3


async def test_invalid_temperature_is_rejected(repositories):
    users, messages = repositories

    await users.get_or_create(100)

    with pytest.raises(ValueError):
        await users.set_temperature(100, 5.0)

    user = await users.get_or_create(100)

    assert user.temperature == 0.3


async def test_reset_preserves_settings(repositories):
    users, messages = repositories

    await users.set_mode(100, Mode.TRANSLATE)
    await users.set_temperature(100, 0.7)

    await users.get_or_create(200)

    await messages.add_exchange(100, "Q1", "A1")
    await messages.add_exchange(200, "Q2", "A2")

    await messages.clear_history(100)

    user = await users.get_or_create(100)

    assert user.mode == Mode.TRANSLATE
    assert user.temperature == 0.7

    assert await messages.get_history(100, 20) == []

    assert await messages.get_history(200, 20) == [
        HistoryMessage("user", "Q2"),
        HistoryMessage("assistant", "A2"),
    ]


async def test_history_limit_and_order(repositories):
    users, messages = repositories

    await users.get_or_create(100)

    await messages.add_exchange(100, "Q1", "A1")
    await messages.add_exchange(100, "Q2", "A2")
    await messages.add_exchange(100, "Q3", "A3")

    history = await messages.get_history(100, 4)

    assert history == [
        HistoryMessage("user", "Q2"),
        HistoryMessage("assistant", "A2"),
        HistoryMessage("user", "Q3"),
        HistoryMessage("assistant", "A3"),
    ]
