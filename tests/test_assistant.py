from unittest.mock import AsyncMock, Mock

import pytest

from app.agent.agent import AgentResult
from app.config import Settings
from app.llm.client import LLMError
from app.prompts import Mode, get_prompt
from app.repositories.messages import HistoryMessage
from app.repositories.users import UserSettings
from app.services.assistant import AssistantService


@pytest.fixture
def dependencies():
    llm = Mock(generate=AsyncMock(return_value="Model answer"))

    users = Mock(
        get_or_create=AsyncMock(
            return_value=UserSettings(
                user_id=100,
                mode=Mode.STUDY,
                temperature=0.3,
            )
        ),
        set_mode=AsyncMock(),
        set_temperature=AsyncMock(),
    )

    messages = Mock(
        get_history=AsyncMock(return_value=[]),
        add_exchange=AsyncMock(),
        clear_history=AsyncMock(),
    )

    settings = Settings(
        bot_token="unused",
        postgres_password="unused",
    )

    service = AssistantService(
        llm=llm,
        users=users,
        messages=messages,
        settings=settings,
    )

    return service, llm, users, messages


async def test_generate_uses_active_mode(dependencies):
    service, llm, users, messages = dependencies

    users.get_or_create.return_value = UserSettings(
        user_id=100,
        mode=Mode.TRANSLATE,
        temperature=0.7,
    )

    result = await service.generate(
        user_id=100,
        text="Translate Hello",
    )

    assert result == "Model answer"

    llm.generate.assert_awaited_once_with(
        messages=[
            {
                "role": "system",
                "content": get_prompt(Mode.TRANSLATE),
            },
            {
                "role": "user",
                "content": "Translate Hello",
            },
        ],
        temperature=0.7,
    )

    messages.add_exchange.assert_awaited_once_with(
        user_id=100,
        user_message="Translate Hello",
        assistant_message="Model answer",
    )


async def test_generate_passes_history(dependencies):
    service, llm, users, messages = dependencies

    messages.get_history.return_value = [
        HistoryMessage("user", "Previous question"),
        HistoryMessage("assistant", "Previous answer"),
    ]

    await service.generate(
        user_id=100,
        text="New question",
    )

    messages.get_history.assert_awaited_once_with(
        100,
        20,
    )

    llm.generate.assert_awaited_once_with(
        messages=[
            {
                "role": "system",
                "content": get_prompt(Mode.STUDY),
            },
            {
                "role": "user",
                "content": "Previous question",
            },
            {
                "role": "assistant",
                "content": "Previous answer",
            },
            {
                "role": "user",
                "content": "New question",
            },
        ],
        temperature=0.3,
    )


async def test_users_receive_separate_histories(dependencies):
    service, llm, users, messages = dependencies

    async def get_user(user_id):
        return UserSettings(
            user_id=user_id,
            mode=Mode.STUDY,
            temperature=0.3,
        )

    async def get_history(user_id, limit):
        return [
            HistoryMessage("user", f"Question {user_id}"),
            HistoryMessage("assistant", f"Answer {user_id}"),
        ]

    users.get_or_create.side_effect = get_user
    messages.get_history.side_effect = get_history

    await service.generate(100, "First user")
    await service.generate(200, "Second user")

    first = llm.generate.await_args_list[0].kwargs["messages"]
    second = llm.generate.await_args_list[1].kwargs["messages"]

    assert first[1]["content"] == "Question 100"
    assert first[2]["content"] == "Answer 100"

    assert second[1]["content"] == "Question 200"
    assert second[2]["content"] == "Answer 200"

    assert all(item["content"] != "Question 200" for item in first)

    assert all(item["content"] != "Question 100" for item in second)


async def test_failed_generation_is_not_saved(dependencies):
    service, llm, users, messages = dependencies

    llm.generate.side_effect = LLMError("Сервис языковой модели недоступен.")

    with pytest.raises(LLMError):
        await service.generate(100, "Question")

    messages.add_exchange.assert_not_awaited()


async def test_set_mode(dependencies):
    service, llm, users, messages = dependencies

    await service.set_mode(100, Mode.QUIZ)

    users.set_mode.assert_awaited_once_with(
        100,
        Mode.QUIZ,
    )

    llm.generate.assert_not_awaited()


async def test_set_temperature(dependencies):
    service, llm, users, messages = dependencies

    await service.set_temperature(100, 0.7)

    users.set_temperature.assert_awaited_once_with(
        100,
        0.7,
    )

    llm.generate.assert_not_awaited()


async def test_reset_clears_only_requested_user(dependencies):
    service, llm, users, messages = dependencies

    await service.reset(100)

    messages.clear_history.assert_awaited_once_with(100)

    users.set_mode.assert_not_awaited()
    users.set_temperature.assert_not_awaited()

    llm.generate.assert_not_awaited()


@pytest.fixture
def agent_dependencies(dependencies):
    service, llm, users, messages = dependencies

    agent = Mock(
        generate=AsyncMock(
            return_value=AgentResult(
                text="Agent answer",
                used_tools=("get_schedule",),
            ),
        ),
    )

    audit = Mock(
        add=AsyncMock(),
    )

    settings = Settings(
        bot_token="unused",
        postgres_password="unused",
    )

    service = AssistantService(
        llm=llm,
        users=users,
        messages=messages,
        settings=settings,
        agent=agent,
        audit=audit,
    )

    return service, llm, users, messages, agent, audit


async def test_study_mode_uses_agent(agent_dependencies):
    service, llm, users, messages, agent, audit = agent_dependencies

    result = await service.generate_agent(
        user_id=100,
        text="Какое расписание завтра?",
    )

    assert result.text == "Agent answer"
    assert result.used_tools == ("get_schedule",)

    agent.generate.assert_awaited_once_with(
        user_id=100,
        messages=[
            {
                "role": "system",
                "content": get_prompt(Mode.STUDY),
            },
            {
                "role": "user",
                "content": "Какое расписание завтра?",
            },
        ],
        temperature=0.3,
        timezone_name="Europe/Moscow",
        timezone_configured=False,
    )

    llm.generate.assert_not_awaited()

    messages.add_exchange.assert_awaited_once_with(
        user_id=100,
        user_message="Какое расписание завтра?",
        assistant_message="Agent answer",
    )


async def test_translate_mode_without_agent(agent_dependencies):
    service, llm, users, messages, agent, audit = agent_dependencies

    users.get_or_create.return_value = UserSettings(
        user_id=100,
        mode=Mode.TRANSLATE,
        temperature=0.7,
    )

    result = await service.generate_agent(
        user_id=100,
        text="Сегодня хорошая погода.",
    )

    assert result.text == "Model answer"
    assert result.used_tools == ()
    assert result.pending_action_id is None

    agent.generate.assert_not_awaited()

    llm.generate.assert_awaited_once_with(
        messages=[
            {
                "role": "system",
                "content": get_prompt(Mode.TRANSLATE),
            },
            {
                "role": "user",
                "content": "Сегодня хорошая погода.",
            },
        ],
        temperature=0.7,
    )

    messages.add_exchange.assert_awaited_once_with(
        user_id=100,
        user_message="Сегодня хорошая погода.",
        assistant_message="Model answer",
    )


async def test_quiz_mode_without_agent(agent_dependencies):
    service, llm, users, messages, agent, audit = agent_dependencies

    users.get_or_create.return_value = UserSettings(
        user_id=100,
        mode=Mode.QUIZ,
        temperature=0.3,
    )

    result = await service.generate_agent(
        user_id=100,
        text="Проверь мои знания ООП.",
    )

    assert result.text == "Model answer"
    assert result.used_tools == ()
    assert result.pending_action_id is None

    agent.generate.assert_not_awaited()

    llm.generate.assert_awaited_once_with(
        messages=[
            {
                "role": "system",
                "content": get_prompt(Mode.QUIZ),
            },
            {
                "role": "user",
                "content": "Проверь мои знания ООП.",
            },
        ],
        temperature=0.3,
    )

    messages.add_exchange.assert_awaited_once_with(
        user_id=100,
        user_message="Проверь мои знания ООП.",
        assistant_message="Model answer",
    )


async def test_audit_without_tools(agent_dependencies):
    service, llm, users, messages, agent, audit = agent_dependencies

    users.get_or_create.return_value = UserSettings(
        user_id=100,
        mode=Mode.TRANSLATE,
        temperature=0.3,
    )

    await service.generate_agent(
        user_id=100,
        text="Переведи Hello.",
    )

    audit.add.assert_awaited_once()

    arguments = audit.add.await_args.kwargs

    assert arguments["user_id"] == 100
    assert arguments["used_tools"] == ()
    assert arguments["status"] == "success"
    assert arguments["duration_ms"] >= 0

    assert arguments["reason"] == ("Ответ сформирован без вызова инструментов.")

    agent.generate.assert_not_awaited()


async def test_audit_agent_error(agent_dependencies):
    service, llm, users, messages, agent, audit = agent_dependencies

    agent.generate.return_value = AgentResult(
        text="Сервис инструментов недоступен.",
        status="error",
    )

    result = await service.generate_agent(
        user_id=100,
        text="Какое расписание завтра?",
    )

    assert result.status == "error"

    audit.add.assert_awaited_once()

    arguments = audit.add.await_args.kwargs

    assert arguments["status"] == "error"
    assert arguments["user_id"] == 100
    assert arguments["used_tools"] == ()
    assert "Ошибка" in arguments["reason"]


async def test_audit_agent_exception(agent_dependencies):
    service, llm, users, messages, agent, audit = agent_dependencies

    agent.generate.side_effect = LLMError("Сервис модели недоступен.")

    with pytest.raises(LLMError):
        await service.generate_agent(
            user_id=100,
            text="Вопрос",
        )

    messages.add_exchange.assert_not_awaited()

    audit.add.assert_awaited_once()

    arguments = audit.add.await_args.kwargs

    assert arguments["status"] == "error"
    assert arguments["user_id"] == 100
    assert arguments["duration_ms"] >= 0


async def test_audit_pending_confirmation(agent_dependencies):
    service, llm, users, messages, agent, audit = agent_dependencies

    agent.generate.return_value = AgentResult(
        text="Подтвердите создание напоминания.",
        used_tools=("add_reminder",),
        pending_action_id="test_action",
        status="pending_confirmation",
    )

    result = await service.generate_agent(
        user_id=100,
        text="Создай напоминание.",
    )

    assert result.pending_action_id == "test_action"

    audit.add.assert_awaited_once()

    arguments = audit.add.await_args.kwargs

    assert arguments["status"] == "pending_confirmation"
    assert arguments["used_tools"] == ("add_reminder",)
    assert arguments["user_id"] == 100
