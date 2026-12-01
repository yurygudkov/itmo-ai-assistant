import asyncio
from contextlib import suppress
from datetime import datetime, tzinfo

from aiogram import F, Router
from aiogram.enums import ChatAction
from aiogram.exceptions import TelegramAPIError
from aiogram.types import (
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)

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

    reply = getattr(message, "reply_to_message", None)
    reply_action_id = None
    if isinstance(reply, Message) and reply.reply_markup:
        for row in reply.reply_markup.inline_keyboard:
            for button in row:
                if button.callback_data and button.callback_data.startswith("confirm:"):
                    reply_action_id = button.callback_data.removeprefix("confirm:")

    try:
        result = await assistant.generate_agent(
            user_id=message.chat.id,
            text=message.text,
            **(
                {"requested_at": message.date}
                if isinstance(getattr(message, "date", None), datetime)
                and isinstance(message.date.tzinfo, tzinfo)
                else {}
            ),
            **({"reply_action_id": reply_action_id} if reply_action_id else {}),
        )

        response = result.text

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

    keyboard = None

    if result.pending_action_id is not None:
        keyboard = InlineKeyboardMarkup(
            inline_keyboard=[
                [
                    InlineKeyboardButton(
                        text="Подтвердить",
                        callback_data=(f"confirm:{result.pending_action_id}"),
                    ),
                    InlineKeyboardButton(
                        text="Отменить",
                        callback_data=(f"cancel:{result.pending_action_id}"),
                    ),
                ],
            ],
        )

    parts = split_message(response)

    for index, part in enumerate(parts):
        if keyboard is not None and index == len(parts) - 1:
            await message.answer(
                part,
                parse_mode=None,
                reply_markup=keyboard,
            )

        else:
            await message.answer(
                part,
                parse_mode=None,
            )


@router.callback_query(
    F.message.chat.type == "private",
    F.data.startswith("confirm:"),
)
async def handle_confirmation(
    callback: CallbackQuery,
    assistant: AssistantService,
) -> None:
    if not callback.data:
        await callback.answer()
        return

    if not isinstance(callback.message, Message):
        await callback.answer()
        return

    action_id = callback.data.split(":", 1)[1]

    await callback.answer()

    response = await assistant.confirm_action(
        user_id=callback.from_user.id,
        action_id=action_id,
    )

    await callback.message.answer(
        response,
        parse_mode=None,
    )


@router.callback_query(
    F.message.chat.type == "private",
    F.data.startswith("cancel:"),
)
async def handle_cancellation(
    callback: CallbackQuery,
    assistant: AssistantService,
) -> None:
    if not callback.data:
        await callback.answer()
        return

    if not isinstance(callback.message, Message):
        await callback.answer()
        return

    action_id = callback.data.split(":", 1)[1]

    await callback.answer()

    response = await assistant.cancel_action(
        user_id=callback.from_user.id,
        action_id=action_id,
    )

    await callback.message.answer(
        response,
        parse_mode=None,
    )
