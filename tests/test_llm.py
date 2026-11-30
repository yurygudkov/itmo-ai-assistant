from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx2
import pytest
from openai import APIConnectionError, APITimeoutError

from app.config import ConfigError, Settings
from app.llm.client import LLMClient, LLMError


@pytest.fixture
def dependencies(monkeypatch):
    create = AsyncMock()

    api = Mock(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=create),
        ),
        close=AsyncMock(),
    )

    monkeypatch.setattr(
        "app.llm.client.AsyncOpenAI",
        Mock(return_value=api),
    )

    settings = Settings(
        bot_token="unused",
        postgres_password="unused",
        llm_api_key="test-key",
        llm_base_url="https://example.com/v1",
        llm_model="test-model",
    )

    client = LLMClient(settings)

    return client, api, create


def make_response(content, finish_reason="stop"):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason=finish_reason,
                message=SimpleNamespace(content=content),
            )
        ]
    )


async def test_llm_generates_response(dependencies):
    client, api, create = dependencies

    create.return_value = make_response("Model answer")

    messages = [
        {"role": "system", "content": "System"},
        {"role": "user", "content": "Question"},
    ]

    result = await client.generate(messages, 0.7)

    assert result == "Model answer"

    create.assert_awaited_once_with(
        model="test-model",
        messages=messages,
        temperature=0.7,
        max_tokens=1000,
    )


@pytest.mark.parametrize("content", ["", "   ", None])
async def test_llm_rejects_empty_response(
    dependencies,
    content,
):
    client, api, create = dependencies

    create.return_value = make_response(content)

    with pytest.raises(
        LLMError,
        match="Модель вернула пустой ответ.",
    ):
        await client.generate([], 0.3)


async def test_llm_rejects_empty_choices(dependencies):
    client, api, create = dependencies

    create.return_value = SimpleNamespace(choices=[])

    with pytest.raises(
        LLMError,
        match="Модель вернула пустой ответ.",
    ):
        await client.generate([], 0.3)


async def test_llm_rejects_incomplete_response(dependencies):
    client, api, create = dependencies

    create.return_value = make_response(
        "Incomplete answer",
        finish_reason="length",
    )

    with pytest.raises(
        LLMError,
        match="Модель не завершила ответ.",
    ):
        await client.generate([], 0.3)


async def test_llm_handles_timeout(dependencies):
    client, api, create = dependencies

    create.side_effect = APITimeoutError(
        request=httpx2.Request(
            "POST",
            "https://example.com",
        )
    )

    with pytest.raises(
        LLMError,
        match="Превышено время ожидания ответа модели.",
    ):
        await client.generate([], 0.3)


async def test_llm_handles_connection_error(dependencies):
    client, api, create = dependencies

    create.side_effect = APIConnectionError(
        request=httpx2.Request(
            "POST",
            "https://example.com",
        )
    )

    with pytest.raises(
        LLMError,
        match="Сервис языковой модели недоступен.",
    ):
        await client.generate([], 0.3)


@pytest.mark.parametrize(
    "temperature",
    [-1.0, 0.5, 2.0, float("nan")],
)
async def test_llm_rejects_invalid_temperature(
    dependencies,
    temperature,
):
    client, api, create = dependencies

    with pytest.raises(LLMError):
        await client.generate([], temperature)

    create.assert_not_awaited()


async def test_llm_closes_api_client(dependencies):
    client, api, create = dependencies

    await client.close()

    api.close.assert_awaited_once()


def test_llm_requires_api_key():
    settings = Settings(
        bot_token="unused",
        postgres_password="unused",
        llm_base_url="https://example.com/v1",
        llm_model="test-model",
    )

    with pytest.raises(
        ConfigError,
        match="LLM_API_KEY",
    ):
        LLMClient(settings)
