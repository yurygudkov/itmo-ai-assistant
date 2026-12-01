import logging
from datetime import UTC, datetime
from time import perf_counter
from uuid import uuid4

from openai import APIError, APITimeoutError, AsyncOpenAI
from openai.types.chat import ChatCompletion, ChatCompletionMessageParam, ChatCompletionToolParam

from app.config import ConfigError, Settings
from app.lab3.telemetry import record_llm

logger = logging.getLogger(__name__)


class LLMError(Exception):
    pass


class LLMClient:
    def __init__(self, settings: Settings) -> None:
        if not settings.llm_api_key.strip():
            raise ConfigError("LLM_API_KEY: ключ API не задан.")

        if not settings.llm_base_url.strip():
            raise ConfigError("LLM_BASE_URL: адрес API не задан.")

        if not settings.llm_model.strip():
            raise ConfigError("LLM_MODEL: модель не задана.")

        self._model = settings.llm_model
        self._max_tokens = settings.llm_max_tokens

        self._client = AsyncOpenAI(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            timeout=settings.llm_timeout,
            max_retries=0,
        )

    async def generate(
        self,
        messages: list[ChatCompletionMessageParam],
        temperature: float,
    ) -> str:
        if temperature not in (0.0, 0.3, 0.7, 1.0):
            raise LLMError("Недопустимое значение temperature.")

        request_id = uuid4().hex
        started = perf_counter()
        began = datetime.now(UTC)
        response = None
        success = False

        logger.info(
            "LLM request started: id=%s model=%s",
            request_id,
            self._model,
        )

        try:
            response = await self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                temperature=temperature,
                max_tokens=self._max_tokens,
            )

            if not response.choices:
                raise LLMError("Модель вернула пустой ответ.")

            choice = response.choices[0]

            if choice.finish_reason != "stop":
                raise LLMError("Модель не завершила ответ.")

            content = choice.message.content

            if not content or not content.strip():
                raise LLMError("Модель вернула пустой ответ.")

        except APITimeoutError:
            logger.warning("LLM timeout: id=%s", request_id)
            raise LLMError("Превышено время ожидания ответа модели.") from None

        except APIError:
            logger.warning("LLM API error: id=%s", request_id)
            raise LLMError("Сервис языковой модели недоступен.") from None

        except LLMError:
            logger.warning("LLM invalid response: id=%s", request_id)
            raise

        else:
            logger.info("LLM request succeeded: id=%s", request_id)
            success = True
            return content

        finally:
            record_llm(self._model, began, perf_counter() - started, response, success)
            logger.info(
                "LLM request finished: id=%s duration=%.3f s",
                request_id,
                perf_counter() - started,
            )

    async def generate_with_tools(
        self,
        messages: list[ChatCompletionMessageParam],
        tools: list[ChatCompletionToolParam],
        temperature: float,
        required_tool: str | None = None,
    ) -> ChatCompletion:
        if temperature not in (0.0, 0.3, 0.7, 1.0):
            raise ValueError("Некорректная температура.")

        started = perf_counter()
        began = datetime.now(UTC)
        response = None
        success = False
        try:
            response = await self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                tools=tools,
                tool_choice={"type": "function", "function": {"name": required_tool}}
                if required_tool
                else "auto",
                temperature=temperature,
                max_tokens=self._max_tokens,
            )

            if not response.choices:
                raise LLMError("Модель вернула пустой ответ.")

            choice = response.choices[0]

            if choice.finish_reason not in (
                "stop",
                "tool_calls",
            ):
                raise LLMError("Модель не завершила ответ.")

            if not choice.message.content and not choice.message.tool_calls:
                raise LLMError("Модель вернула пустой ответ.")

            success = True
            return response

        except APITimeoutError:
            raise LLMError("Превышено время ожидания ответа модели.") from None

        except APIError:
            raise LLMError("Сервис языковой модели недоступен.") from None

        finally:
            record_llm(self._model, began, perf_counter() - started, response, success)

    async def close(self) -> None:
        await self._client.close()
