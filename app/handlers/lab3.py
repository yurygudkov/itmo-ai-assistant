from uuid import UUID

import aiohttp
from aiogram import F, Router
from aiogram.filters import Command, CommandObject
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message

from app.lab3.city import city_candidates
from app.lab3.repository import Lab3Repository, city_label

router = Router(name="lab3")
router.message.filter(F.chat.type == "private")
router.callback_query.filter(F.message.chat.type == "private")


@router.message(Command("city"))
async def choose_city(message: Message, command: CommandObject, lab3: Lab3Repository):
    if not command.args:
        await message.answer("Укажите город и страну. Например, /city Санкт-Петербург, Россия.")
        return
    try:
        cities = await city_candidates(command.args)
    except (aiohttp.ClientError, TimeoutError, ValueError, KeyError, TypeError):
        await message.answer("Сервис поиска городов временно недоступен.")
        return
    if not cities:
        await message.answer("Город не найден. Проверьте название и регион.")
        return
    assert message.from_user is not None
    buttons = []
    for city in cities:
        value = city.model_dump()
        key = await lab3.offer_city(message.from_user.id, value)
        buttons.append([InlineKeyboardButton(text=city_label(value), callback_data=f"city:{key}")])
    await message.answer(
        "Подтвердите город. Варианты действуют пять минут.",
        reply_markup=InlineKeyboardMarkup(inline_keyboard=buttons),
    )


@router.callback_query(F.data.startswith("city:"))
async def confirm_city(callback: CallbackQuery, lab3: Lab3Repository):
    await callback.answer()
    if not isinstance(callback.message, Message):
        return
    try:
        key = UUID(callback.data.removeprefix("city:"))
    except ValueError:
        return
    city = await lab3.confirm_city(callback.from_user.id, key)
    await callback.message.answer(
        f"Город сохранён: {city_label(city)}" if city else "Выбор города недоступен.",
        parse_mode=None,
    )


@router.message(Command("briefing_on", "briefing_off"))
async def toggle_briefing(message: Message, command: CommandObject, lab3: Lab3Repository):
    assert message.from_user is not None
    enabled = command.command == "briefing_on"
    if await lab3.briefing(message.from_user.id, enabled):
        text = "Сводка включена на 08:00 по местному времени." if enabled else "Сводка выключена."
    else:
        text = "Сначала настройте часовой пояс /timezone и подтвердите город /city."
    await message.answer(text)


@router.message(Command("notifications"))
async def notifications(message: Message, lab3: Lab3Repository):
    assert message.from_user is not None
    settings = await lab3.settings(message.from_user.id)
    city = city_label(settings["city"]) if settings and settings["city"] else "не подтверждён"
    zone = settings["timezone"] if settings and settings["timezone_configured"] else "не задан"
    state = "включена" if settings and settings["briefing"] else "выключена"
    await message.answer(f"Сводка {state}\nГород: {city}\nЧасовой пояс: {zone}", parse_mode=None)


@router.message(Command("trace"))
async def show_trace(message: Message, command: CommandObject, lab3: Lab3Repository):
    assert message.from_user is not None
    arg = (command.args or "last").strip()
    try:
        key = None if arg == "last" else UUID(arg)
    except ValueError:
        await message.answer("Используйте /trace last или /trace <id>.")
        return
    trace = await lab3.get_trace(message.from_user.id, key)
    if trace is None:
        await message.answer("Трасса не найдена.")
        return
    trace_id, stages = trace
    lines = [f"Трасса {trace_id}"]
    for stage in stages:
        tools = ", ".join(stage["tools"])
        lines.append(f"{stage['component']}: {stage['status']}, {stage['ms']} мс {tools}".strip())
    await message.answer("\n".join(lines)[:4000], parse_mode=None)
