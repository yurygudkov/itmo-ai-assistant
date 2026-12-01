import asyncio
from datetime import datetime
from time import perf_counter
from uuid import uuid4
from zoneinfo import ZoneInfo

from app.agent.agent import Agent, AgentResult
from app.agent.audit import describe_decision
from app.config import Settings
from app.lab3.repository import Lab3Repository
from app.lab3.telemetry import stages
from app.llm.client import LLMClient
from app.mcp_client.client import MCPClient, MCPError
from app.prompts import Mode, get_prompt
from app.repositories.audit import AuditRepository
from app.repositories.messages import MessageRepository
from app.repositories.pending_actions import PendingActionRepository
from app.repositories.timezones import TimezoneRepository
from app.repositories.users import UserRepository, UserSettings
from app.services.context import build_context


class AssistantService:
    def __init__(
        self,
        llm: LLMClient,
        users: UserRepository,
        messages: MessageRepository,
        settings: Settings,
        agent: Agent | None = None,
        mcp: MCPClient | None = None,
        timezones: TimezoneRepository | None = None,
        pending_actions: PendingActionRepository | None = None,
        audit: AuditRepository | None = None,
        trace_store: Lab3Repository | None = None,
    ) -> None:
        self._llm = llm
        self._users = users
        self._messages = messages
        self._settings = settings
        self._agent = agent
        self._mcp = mcp
        self._timezones = timezones
        self._pending_actions = pending_actions
        self._audit = audit
        self._trace_store = trace_store
        self._locks: dict[int, asyncio.Lock] = {}

    def _get_lock(self, user_id: int) -> asyncio.Lock:
        if user_id not in self._locks:
            self._locks[user_id] = asyncio.Lock()

        return self._locks[user_id]

    async def generate(
        self,
        user_id: int,
        text: str,
    ) -> str:
        async with self._get_lock(user_id):
            user = await self._users.get_or_create(user_id)

            history = await self._messages.get_history(
                user_id,
                self._settings.history_max_messages,
            )

            context = build_context(
                system_prompt=get_prompt(user.mode),
                history=history,
                user_message=text,
                max_messages=self._settings.history_max_messages,
                max_chars=self._settings.history_max_chars,
            )

            response = await self._llm.generate(
                messages=context,
                temperature=user.temperature,
            )

            await self._messages.add_exchange(
                user_id=user_id,
                user_message=text,
                assistant_message=response,
            )

            return response

    async def generate_agent(
        self,
        user_id: int,
        text: str,
        reply_action_id: str | None = None,
        requested_at: datetime | None = None,
    ) -> AgentResult:
        if self._agent is None:
            response = await self.generate(
                user_id=user_id,
                text=text,
            )

            return AgentResult(text=response)

        async with self._get_lock(user_id):
            started = perf_counter()

            user = await self._users.get_or_create(user_id)

            history = await self._messages.get_history(
                user_id,
                self._settings.history_max_messages,
            )

            timezone_name = "Europe/Moscow"
            timezone_configured = False

            if self._timezones is not None:
                timezone_name = await self._timezones.get(user_id)

                timezone_configured = await self._timezones.is_configured(
                    user_id,
                )

            context = build_context(
                system_prompt=get_prompt(user.mode),
                history=history,
                user_message=text,
                max_messages=(self._settings.history_max_messages),
                max_chars=(self._settings.history_max_chars),
            )

            try:
                if user.mode == Mode.STUDY:
                    result = await self._agent.generate(
                        user_id=user_id,
                        messages=context,
                        temperature=user.temperature,
                        timezone_name=timezone_name,
                        timezone_configured=timezone_configured,
                        **({"now": requested_at} if requested_at else {}),
                        **({"reply_action_id": reply_action_id} if reply_action_id else {}),
                    )

                else:
                    spans = []
                    token = stages.set(spans)
                    try:
                        response = await self._llm.generate(
                            messages=context,
                            temperature=user.temperature,
                        )
                    finally:
                        stages.reset(token)
                    if self._trace_store is not None:
                        await self._trace_store.trace(user_id, uuid4(), spans)

                    result = AgentResult(text=response)

            except Exception:
                if self._audit is not None:
                    await self._audit.add(
                        user_id=user_id,
                        used_tools=(),
                        status="error",
                        reason="Ошибка выполнения запроса.",
                        duration_ms=int((perf_counter() - started) * 1000),
                    )

                raise

            await self._messages.add_exchange(
                user_id=user_id,
                user_message=text,
                assistant_message=result.text,
            )

            if self._audit is not None:
                await self._audit.add(
                    user_id=user_id,
                    used_tools=result.used_tools,
                    status=result.status,
                    reason=describe_decision(result),
                    duration_ms=int((perf_counter() - started) * 1000),
                )

            return result

    async def get_settings(
        self,
        user_id: int,
    ) -> UserSettings:
        async with self._get_lock(user_id):
            return await self._users.get_or_create(user_id)

    async def set_mode(
        self,
        user_id: int,
        mode: Mode,
    ) -> None:
        async with self._get_lock(user_id):
            await self._users.set_mode(user_id, mode)

    async def set_temperature(
        self,
        user_id: int,
        temperature: float,
    ) -> None:
        async with self._get_lock(user_id):
            await self._users.set_temperature(
                user_id,
                temperature,
            )

    async def reset(self, user_id: int) -> None:
        async with self._get_lock(user_id):
            await self._messages.clear_history(user_id)

    async def get_tools(self) -> str:
        if self._mcp is None:
            return "MCP-инструменты недоступны."

        try:
            tools = await self._mcp.list_tools()
            resources = await self._mcp.list_resources()

        except MCPError as error:
            return str(error)

        lines = ["Доступные MCP-инструменты:"]

        for tool in tools:
            operation = "требует подтверждения" if tool.name == "add_reminder" else "чтение данных"

            lines.append(f"\n{tool.name} — {operation}")

            lines.append(tool.description.strip())

        lines.append("\nДоступные ресурсы:")

        for resource in resources:
            lines.append(resource)

        return "\n".join(lines)

    async def get_timezone(
        self,
        user_id: int,
    ) -> str:
        if self._timezones is None:
            return "Europe/Moscow"

        return await self._timezones.get(user_id)

    async def get_timezone_state(
        self,
        user_id: int,
    ) -> tuple[str, bool]:
        timezone_name = await self.get_timezone(user_id)
        configured = (
            await self._timezones.is_configured(user_id) if self._timezones is not None else False
        )

        return timezone_name, configured

    async def set_timezone(
        self,
        user_id: int,
        timezone_name: str,
    ) -> None:
        if self._timezones is None:
            raise ValueError("Настройки часового пояса недоступны.")

        async with self._get_lock(user_id):
            await self._timezones.set(
                user_id,
                timezone_name,
            )

    async def get_last_decision(
        self,
        user_id: int,
    ) -> str:
        if self._audit is None:
            return "Аудит решений недоступен."

        record = await self._audit.get_last(user_id)

        if record is None:
            return "История решений пока отсутствует."

        tools = ", ".join(record.used_tools) if record.used_tools else "Не использовались"

        statuses = {
            "success": "Обработан",
            "pending_confirmation": ("Ожидается подтверждение"),
            "error": "Ошибка",
        }
        requested_at = record.created_at.astimezone(ZoneInfo("Europe/Moscow"))

        return (
            "Последнее решение агента:\n\n"
            f"Время запроса: {requested_at:%d.%m.%Y %H:%M:%S} (Europe/Moscow)\n"
            f"Инструменты: {tools}\n"
            f"Причина: {record.reason}\n"
            f"Статус: {statuses.get(record.status, record.status)}\n"
            f"Время выполнения: {record.duration_ms} мс"
        )

    async def confirm_action(
        self,
        user_id: int,
        action_id: str,
    ) -> str:
        if self._pending_actions is None or self._mcp is None:
            return "Подтверждение действий недоступно."

        async with self._get_lock(user_id):
            action = await self._pending_actions.get(
                user_id=user_id,
                action_id=action_id,
            )

            if action is None:
                return "Действие не найдено."

            if action.tool_name != "add_reminder":
                return "Неизвестное действие."

            if action.status == "completed":
                return "Напоминание уже создано."

            if action.status == "pending":
                claimed = await self._pending_actions.confirm(
                    user_id=user_id,
                    action_id=action_id,
                )

                # A concurrent confirmation can complete after the initial read.
                action = claimed or await self._pending_actions.get(
                    user_id=user_id, action_id=action_id
                )
                if action is not None and action.status == "completed":
                    return "Напоминание уже создано."

            if action is None or action.status != "confirmed":
                return "Действие отменено или срок подтверждения истёк."

            started = perf_counter()

            try:
                result = await self._mcp.add_confirmed_reminder(
                    user_id=user_id,
                    action_id=action_id,
                    text=action.arguments["text"],
                    remind_at=action.arguments["remind_at"],
                )

            except MCPError as error:
                if self._audit is not None:
                    await self._audit.add(
                        user_id=user_id,
                        used_tools=("add_reminder",),
                        status="error",
                        reason="Ошибка создания напоминания.",
                        duration_ms=int((perf_counter() - started) * 1000),
                    )

                return str(error)

            if result["status"] != "ok":
                if self._audit is not None:
                    await self._audit.add(
                        user_id=user_id,
                        used_tools=("add_reminder",),
                        status="error",
                        reason="Напоминание не создано.",
                        duration_ms=int((perf_counter() - started) * 1000),
                    )

                return result.get("message") or "Не удалось создать напоминание."

            if self._audit is not None:
                await self._audit.add(
                    user_id=user_id,
                    used_tools=("add_reminder",),
                    status="success",
                    reason=("Напоминание создано после подтверждения."),
                    duration_ms=int((perf_counter() - started) * 1000),
                )

            if not result["created"]:
                return "Напоминание уже создано."

            return (
                "Напоминание успешно создано!\n\n"
                f"Идентификатор: {result['reminder_id']}\n"
                f"Текст: {result['text']}\n"
                f"Дата и время: {result['remind_at']}\n"
                f"Часовой пояс: {result['timezone']}\n\n"
                "Напоминание сохранено в базе данных."
            )

    async def cancel_action(
        self,
        user_id: int,
        action_id: str,
    ) -> str:
        if self._pending_actions is None:
            return "Отмена действий недоступна."

        async with self._get_lock(user_id):
            cancelled = await self._pending_actions.cancel(
                user_id=user_id,
                action_id=action_id,
            )

            if not cancelled:
                return "Действие уже обработано или срок подтверждения истёк."

            return "Создание напоминания отменено."
