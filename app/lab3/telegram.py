from aiogram import BaseMiddleware
from aiogram.types import Update


class PrivateDestinationMiddleware(BaseMiddleware):
    def __init__(self, repository):
        self.repository = repository

    async def __call__(self, handler, event, data):
        if isinstance(event, Update):
            message = event.message
            if (
                message is not None
                and message.chat.type == "private"
                and message.from_user is not None
                and not message.from_user.is_bot
            ):
                await self.repository.register(message.from_user.id, message.chat.id)
        return await handler(event, data)
