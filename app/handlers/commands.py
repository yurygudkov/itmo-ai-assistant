from aiogram import F, Router
from aiogram.filters import Command, CommandObject, CommandStart
from aiogram.types import Message

from app.prompts import Mode
from app.services.assistant import AssistantService

router = Router(name="commands")

router.message.filter(F.chat.type == "private")

ALLOWED_TEMPERATURES = (0.0, 0.3, 0.7, 1.0)

START_TEXT = (
    "Привет! Я AI-ассистент студента.\n\n"
    "Доступные команды:\n"
    "/study — помощь в изучении программирования\n"
    "/translate — перевод текста\n"
    "/quiz — проверка знаний\n"
    "/settings — текущие настройки\n"
    "/settings 0.3 — изменение temperature\n"
    "/reset — очистка истории диалога\n\n"
    "Выбери режим и отправь сообщение."
)

MODE_MESSAGES = {
    Mode.STUDY: ("Режим обучения активирован. Задай вопрос по программированию."),
    Mode.TRANSLATE: ("Режим перевода активирован. Отправь текст и укажи язык перевода."),
    Mode.QUIZ: ("Режим проверки знаний активирован. Укажи тему, по которой хочешь пройти опрос."),
}


@router.message(CommandStart())
async def start(
    message: Message,
    assistant: AssistantService,
) -> None:
    await assistant.get_settings(message.chat.id)
    await message.answer(START_TEXT, parse_mode=None)


@router.message(Command("study", "translate", "quiz"))
async def change_mode(
    message: Message,
    command: CommandObject,
    assistant: AssistantService,
) -> None:
    mode = Mode(command.command)

    await assistant.set_mode(
        user_id=message.chat.id,
        mode=mode,
    )

    await message.answer(
        MODE_MESSAGES[mode] + "\nИстория диалога очищена.",
        parse_mode=None,
    )


@router.message(Command("settings"))
async def settings(
    message: Message,
    command: CommandObject,
    assistant: AssistantService,
    model_name: str,
) -> None:
    if command.args is None:
        user = await assistant.get_settings(message.chat.id)

        await message.answer(
            f"Текущие настройки:\n\n"
            f"Режим: {user.mode.value}\n"
            f"Модель: {model_name}\n"
            f"Temperature: {user.temperature}\n\n"
            "Допустимые значения: 0.0, 0.3, 0.7, 1.0.\n"
            "Для изменения отправь /settings 0.7",
            parse_mode=None,
        )
        return

    try:
        temperature = float(command.args.strip())

        if temperature not in ALLOWED_TEMPERATURES:
            raise ValueError

    except ValueError:
        await message.answer(
            "Недопустимое значение temperature.\nВыбери одно из значений: 0.0, 0.3, 0.7, 1.0.",
            parse_mode=None,
        )
        return

    await assistant.set_temperature(
        user_id=message.chat.id,
        temperature=temperature,
    )

    await message.answer(
        f"Temperature изменена на {temperature}.",
        parse_mode=None,
    )


@router.message(Command("reset"))
async def reset(
    message: Message,
    assistant: AssistantService,
) -> None:
    await assistant.reset(message.chat.id)

    await message.answer(
        "История диалога очищена. Настройки сохранены.",
        parse_mode=None,
    )
