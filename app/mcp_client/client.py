import asyncio
import json
import os
import secrets
import sys
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from app.mcp_server.trusted_context import (
    TRUSTED_CONTEXT_SECRET_ENV,
    sign_trusted_context,
)


class MCPError(Exception):
    pass


@dataclass(frozen=True)
class MCPTool:
    name: str
    description: str
    input_schema: dict
    output_schema: dict | None


class MCPClient:
    ALLOWED_TOOLS = frozenset(
        {
            "get_schedule",
            "get_weather",
            "search_materials",
            "add_reminder",
        }
    )

    ALLOWED_RESOURCES = frozenset(
        {
            "schedule://current-week",
            "materials://catalog",
        }
    )

    READ_ONLY_TOOLS = frozenset(
        {
            "get_schedule",
            "get_weather",
            "search_materials",
        }
    )

    def __init__(self, timeout: float = 45.0) -> None:
        self._timeout = timeout

        self._project_root = Path(__file__).resolve().parents[2]
        self._trusted_context_secret = secrets.token_urlsafe(32)

    @asynccontextmanager
    async def _session(self):
        parameters = StdioServerParameters(
            command=sys.executable,
            args=["-m", "app.mcp_server.server"],
            cwd=str(self._project_root),
            env={
                **os.environ,
                TRUSTED_CONTEXT_SECRET_ENV: self._trusted_context_secret,
            },
        )

        try:
            async with asyncio.timeout(self._timeout):
                async with stdio_client(parameters) as (read, write):
                    async with ClientSession(
                        read,
                        write,
                    ) as session:
                        await session.initialize()
                        yield session

        except MCPError:
            raise

        except TimeoutError:
            raise MCPError("Превышено время ожидания MCP-сервера.") from None

        except Exception:
            raise MCPError("Не удалось выполнить запрос к MCP-серверу.") from None

    async def list_tools(self) -> list[MCPTool]:
        async with self._session() as session:
            result = await session.list_tools()

            return [
                MCPTool(
                    name=tool.name,
                    description=tool.description or "",
                    input_schema=tool.input_schema,
                    output_schema=tool.output_schema,
                )
                for tool in result.tools
                if tool.name in self.ALLOWED_TOOLS
            ]

    async def list_resources(self) -> list[str]:
        async with self._session() as session:
            result = await session.list_resources()

            return [
                str(resource.uri)
                for resource in result.resources
                if str(resource.uri) in self.ALLOWED_RESOURCES
            ]

    async def call_tool(
        self,
        name: str,
        arguments: dict,
    ) -> dict:
        if name not in self.READ_ONLY_TOOLS:
            raise MCPError("Инструмент запрещён для прямого вызова.")

        return await self._call_tool(
            name,
            arguments,
        )

    async def add_confirmed_reminder(
        self,
        user_id: int,
        action_id: str,
        text: str,
        remind_at: str,
    ) -> dict:
        return await self._call_tool(
            "add_reminder",
            {
                "text": text,
                "remind_at": remind_at,
            },
            meta=sign_trusted_context(
                self._trusted_context_secret,
                user_id,
                action_id,
            ),
        )

    async def _call_tool(
        self,
        name: str,
        arguments: dict,
        meta: dict[str, object] | None = None,
    ) -> dict:
        if name not in self.ALLOWED_TOOLS:
            raise MCPError("Неизвестный инструмент.")

        async with self._session() as session:
            available = await session.list_tools()

            tool = next(
                (item for item in available.tools if item.name == name),
                None,
            )

            if tool is None:
                raise MCPError("Инструмент недоступен.")

            try:
                Draft202012Validator(tool.input_schema).validate(arguments)

                properties = tool.input_schema.get("properties", {})

                if set(arguments) - set(properties):
                    raise MCPError("Переданы лишние аргументы.")

            except ValidationError:
                raise MCPError("Некорректные аргументы инструмента.") from None

            call_options = {"arguments": arguments}
            if meta is not None:
                call_options["meta"] = meta

            result = await session.call_tool(name, **call_options)

            if result.is_error:
                raise MCPError("Ошибка выполнения инструмента.")

            data = result.structured_content

            if not isinstance(data, dict):
                raise MCPError("Инструмент вернул некорректный результат.")

            if tool.output_schema is None:
                raise MCPError("Отсутствует схема результата.")

            try:
                Draft202012Validator(tool.output_schema).validate(data)

            except ValidationError:
                raise MCPError("Результат не соответствует JSON-схеме.") from None

            return data

    async def read_resource(self, uri: str) -> dict:
        if uri not in self.ALLOWED_RESOURCES:
            raise MCPError("Неизвестный ресурс.")

        async with self._session() as session:
            result = await session.read_resource(uri)

            if len(result.contents) != 1:
                raise MCPError("Некорректное содержимое ресурса.")

            content = result.contents[0]
            text = getattr(content, "text", None)

            if not isinstance(text, str):
                raise MCPError("Ресурс не содержит текстовых данных.")

            try:
                data = json.loads(text)

            except json.JSONDecodeError:
                raise MCPError("Ресурс содержит некорректный JSON.") from None

            if not isinstance(data, dict):
                raise MCPError("Некорректный формат ресурса.")

            return data
