import asyncio
from contextlib import suppress

from aiogram import F, Router
from aiogram.enums import ChatAction
from aiogram.exceptions import TelegramAPIError
from aiogram.types import Message

from app.handlers.utils import split_message
from app.llm.client import LLMError
from app.services.assistant import AssistantService
from app.services.context import ContextLimitError

router = Router(name="messages")


async def show_typing(message: Message) -> None:
    while True:
        with suppress(TelegramAPIError):
            await message.bot.send_chat_action(
                chat_id=message.chat.id,
                action=ChatAction.TYPING,
            )

        await asyncio.sleep(4)


@router.message(
    F.chat.type == "private",
    F.text,
    ~F.text.startswith("/"),
)
async def handle_message(
    message: Message,
    assistant: AssistantService,
) -> None:
    if not message.text or not message.text.strip():
        return

    typing_task = asyncio.create_task(show_typing(message))

    try:
        response = await assistant.generate(
            user_id=message.chat.id,
            text=message.text,
        )

    except (LLMError, ContextLimitError) as error:
        await message.answer(
            str(error),
            parse_mode=None,
        )
        return

    finally:
        typing_task.cancel()

        with suppress(asyncio.CancelledError):
            await typing_task

    for part in split_message(response):
        await message.answer(
            part,
            parse_mode=None,
        )
