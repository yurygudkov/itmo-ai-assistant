from unittest.mock import AsyncMock, Mock

import pytest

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
