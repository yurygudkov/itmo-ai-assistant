from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from aiogram.types import Update

from app.middlewares.idempotency import (
    UpdateIdempotencyMiddleware,
)


@pytest.fixture
def dependencies():
    repository = Mock(
        claim=AsyncMock(return_value=True),
    )

    middleware = UpdateIdempotencyMiddleware(
        repository=repository,
    )

    handler = AsyncMock(
        return_value="Handler result",
    )

    event = Update(update_id=1000)

    data = {
        "bot": SimpleNamespace(id=100),
    }

    return middleware, repository, handler, event, data


async def test_new_update(dependencies):
    middleware, repository, handler, event, data = dependencies

    result = await middleware(
        handler,
        event,
        data,
    )

    assert result == "Handler result"

    repository.claim.assert_awaited_once_with(
        bot_id=100,
        update_id=1000,
    )

    handler.assert_awaited_once_with(
        event,
        data,
    )


async def test_duplicate_update(dependencies):
    middleware, repository, handler, event, data = dependencies

    repository.claim.return_value = False

    result = await middleware(
        handler,
        event,
        data,
    )

    assert result is None

    repository.claim.assert_awaited_once_with(
        bot_id=100,
        update_id=1000,
    )

    handler.assert_not_awaited()


async def test_repeated_update_processed_once(dependencies):
    middleware, repository, handler, event, data = dependencies

    repository.claim.side_effect = [
        True,
        False,
    ]

    first = await middleware(
        handler,
        event,
        data,
    )

    second = await middleware(
        handler,
        event,
        data,
    )

    assert first == "Handler result"
    assert second is None

    assert repository.claim.await_count == 2

    handler.assert_awaited_once_with(
        event,
        data,
    )


async def test_different_updates(dependencies):
    middleware, repository, handler, event, data = dependencies

    second_event = Update(
        update_id=1001,
    )

    await middleware(
        handler,
        event,
        data,
    )

    await middleware(
        handler,
        second_event,
        data,
    )

    assert handler.await_count == 2

    assert repository.claim.await_count == 2


async def test_non_update_event(dependencies):
    middleware, repository, handler, event, data = dependencies

    other_event = Mock()

    result = await middleware(
        handler,
        other_event,
        data,
    )

    assert result == "Handler result"

    repository.claim.assert_not_awaited()

    handler.assert_awaited_once_with(
        other_event,
        data,
    )


async def test_repository_error(dependencies):
    middleware, repository, handler, event, data = dependencies

    repository.claim.side_effect = RuntimeError("Database unavailable")

    with pytest.raises(RuntimeError):
        await middleware(
            handler,
            event,
            data,
        )

    handler.assert_not_awaited()


async def test_handler_error(dependencies):
    middleware, repository, handler, event, data = dependencies

    handler.side_effect = RuntimeError("Handler error")

    with pytest.raises(RuntimeError):
        await middleware(
            handler,
            event,
            data,
        )

    repository.claim.assert_awaited_once()

    handler.assert_awaited_once()
