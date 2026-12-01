import logging
from collections.abc import Awaitable, Callable
from typing import Any

from aiogram import BaseMiddleware
from aiogram.types import TelegramObject, Update

from app.repositories.processed_updates import (
    ProcessedUpdateRepository,
)

logger = logging.getLogger(__name__)


class UpdateIdempotencyMiddleware(BaseMiddleware):
    def __init__(
        self,
        repository: ProcessedUpdateRepository,
    ) -> None:
        self._repository = repository

    async def __call__(
        self,
        handler: Callable[
            [TelegramObject, dict[str, Any]],
            Awaitable[Any],
        ],
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        if not isinstance(event, Update):
            return await handler(event, data)

        bot = data["bot"]

        claimed = await self._repository.claim(
            bot_id=bot.id,
            update_id=event.update_id,
        )

        if not claimed:
            logger.info(
                "Повторный Telegram update пропущен: %s",
                event.update_id,
            )

            return None

        return await handler(event, data)
