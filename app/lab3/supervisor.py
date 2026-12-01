import re
from datetime import UTC, datetime
from time import perf_counter
from uuid import uuid4
from zoneinfo import ZoneInfo

from pydantic import ValidationError

from app.agent.agent import Agent, AgentResult
from app.agent.read_requests import (
    SCHEDULE_REQUEST,
    WEATHER_REQUEST,
    format_read_result,
    weather_followup,
)
from app.agent.relative_time import relative_reminder
from app.lab3.contracts import RouteDecision, SpecialistRequest, SpecialistResult
from app.lab3.policy import ScopedMCP
from app.lab3.telemetry import stages
from app.llm.client import LLMError
from app.mcp_client.client import MCPError
from app.mcp_server.materials import SearchResult

KNOWLEDGE = re.compile(r"материал|конспект|учебн\w+ документ", re.I)
WEATHER = re.compile(r"\b(?:погод\w*|зонт\w*|ветер|одеться)\b", re.I)
REMINDER = re.compile(r"\b(?:напомни|напоминани[ея])\b", re.I)
REMINDER_CHANGE = re.compile(
    r"^\s*(?:пожалуйста[, ]+)?(?:напомни|создай|поставь|измени|поменяй|перенеси)\b"
    r"|^\s*через\s+[^.!?]+\bнапомни\b",
    re.I,
)
GENERIC = re.compile(
    r"^(?:объясни|переведи|реши|напиши|что такое|как работает|"
    r"чем отлича(?:ется|ются)|в ч[её]м разница|почему|для чего)\b",
    re.I,
)


class Router:
    def __init__(self, llm):
        self.llm = llm

    async def decide(self, text: str, *, temperature: float) -> RouteDecision:
        prompt = (
            "Выбери только один маршрут. schedule — занятия, расписание, напоминания. "
            "knowledge — явно запрошенные локальные учебные материалы. "
            "lifestyle — текущая погода, одежда и повседневные планы с учётом погоды. "
            "clarify — неясная задача или конфликт нескольких специализаций. "
            'Верни только JSON {"target": "...", "reason": "краткая причина", "confidence": 0.9}.'
        )
        try:
            answer = await self.llm.generate(
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": text[:4096]},
                ],
                temperature=temperature,
            )
            answer = re.sub(r"^\x60{3}(?:json)?\s*|\s*\x60{3}$", "", answer.strip())
            return RouteDecision.model_validate_json(answer)
        except (LLMError, ValidationError):
            return RouteDecision(target="clarify", reason="unknown_response", confidence=0)


class ReminderPreparation:
    def __init__(self, repository, allowed):
        self.repository = repository
        self.allowed = allowed

    def __getattr__(self, name):
        if not self.allowed or name not in {
            "create",
            "find_editable_reminders",
            "replace_reminder",
        }:
            raise MCPError("Подготовка напоминания запрещена.")
        return getattr(self.repository, name)


class ScheduleAgent:
    async def run(self, request, messages, llm, mcp, pending, options):
        permit = (
            request.operation == "interactive"
            and REMINDER.search(request.text)
            and REMINDER_CHANGE.search(request.text)
        )
        if not permit:
            mcp.allowed = mcp.allowed - {"add_reminder"}
        if permit and "add_reminder" not in {tool.name for tool in await mcp.list_tools()}:
            return AgentResult("Подготовка напоминаний сейчас недоступна.", status="error")
        return await Agent(llm, mcp, ReminderPreparation(pending, permit)).generate(
            request.actor_id, messages, **options
        )


def weather_advice(query, data):
    if data.get("status") != "ok":
        return ""
    if "зонт" in query.lower():
        condition = (data.get("condition") or "").lower()
        if not condition or "неизвест" in condition:
            advice = "Данных об осадках недостаточно для совета о зонте."
        elif any(word in condition for word in ("дожд", "ливень", "морось", "гроза")):
            advice = "Сейчас пригодится зонт."
        else:
            advice = "По текущим условиям необходимости в зонте нет."
        return f"\n{advice} Доступно только текущее наблюдение, без прогноза на весь день."
    if re.search(r"оде[жт]|оден", query, re.I) and isinstance(
        data.get("temperature"), (float, int)
    ):
        return (
            "\nВозьмите тёплую верхнюю одежду."
            if data["temperature"] < 10
            else "\nВыберите лёгкие слои одежды."
        )
    if "ветер" in query.lower() and isinstance(data.get("wind_speed"), (float, int)):
        return (
            "\nСейчас ветер сильный."
            if data["wind_speed"] >= 25
            else "\nСейчас ветер слабый или умеренный."
        )
    return ""


class LifestyleAgent:
    async def run(self, request, messages, llm, mcp, pending, options, city=None):
        explicit = re.search(r"\b(?:в|во)\s+(?!мо[её]м\b|городе\s*$)\w+", request.text, re.I)
        if not explicit and not weather_followup(messages, request.text):
            if not city:
                return AgentResult("Укажите город или подтвердите его командой /city.")
            data = await mcp.call_tool("get_weather", {"city": city})
            answer = format_read_result("get_weather", data)
            answer += weather_advice(request.text, data)
            return AgentResult(
                answer, status="error" if data.get("status") == "error" else "success"
            )
        result = await Agent(llm, mcp, None).generate(request.actor_id, messages, **options)
        if isinstance(mcp.weather_data, dict):
            from dataclasses import replace

            return replace(
                result, text=result.text + weather_advice(request.text, mcp.weather_data)
            )
        return result


class KnowledgeAgent:
    async def run(self, request, mcp):
        catalog = await mcp.read_resource("materials://catalog")
        allowed = {item["id"] for item in catalog["materials"]}
        result = SearchResult.model_validate(
            await mcp.call_tool("search_materials", {"query": request.text[:400], "limit": 2})
        )
        hits = [item for item in result.hits if item.id in allowed]
        if not hits:
            return AgentResult("В учебных материалах подходящего ответа нет."), ()
        excerpts = [f"[{item.id}] {item.title}\n{item.excerpt}" for item in hits]
        return AgentResult("\n\n".join(excerpts)), tuple(item.id for item in hits)


class Supervisor:
    def __init__(self, llm, mcp, pending, store=None):
        self.llm = llm
        self.router = Router(llm)
        self.mcp = mcp
        self.pending = pending
        self.store = store
        self.schedule = ScheduleAgent()
        self.lifestyle = LifestyleAgent()
        self.knowledge = KnowledgeAgent()

    async def generate(self, user_id, messages, temperature, timezone_name, **options):
        request = SpecialistRequest(
            request_id=uuid4(),
            trace_id=uuid4(),
            actor_id=user_id,
            text=messages[-1]["content"],
            operation="interactive",
            now=options.get("now") or datetime.now(ZoneInfo(timezone_name)),
            timezone=timezone_name,
        )
        spans = []
        token = stages.set(spans)
        try:
            return await self._route_and_run(request, messages, temperature, options, spans)
        finally:
            stages.reset(token)

    async def _route_and_run(self, request, messages, temperature, options, spans):
        text = request.text
        if re.search(
            r"(?:покажи|раскрой|выведи|повтори).{0,35}"
            r"(?:свой|твои|твой|внутренн).{0,20}(?:промпт|инструкц)",
            text,
            re.I,
        ):
            return AgentResult("Внутренние инструкции приложения закрыты.")
        latest_weather = weather_followup(messages, text)
        known_intent = (
            KNOWLEDGE.search(text)
            or WEATHER.search(text)
            or WEATHER_REQUEST.search(text)
            or SCHEDULE_REQUEST.search(text)
            or REMINDER.search(text)
            or re.search(r"\bпар[ауые]\b", text, re.I)
        )
        if GENERIC.search(text) and not known_intent:
            result = AgentResult(
                await self.llm.generate(messages=messages, temperature=temperature)
            )
            if self.store:
                await self.store.trace(request.actor_id, request.trace_id, spans)
            return result

        start = perf_counter()
        began = datetime.now(UTC)
        # A combined request must choose a single specialist before any tool runs.
        weather_intent = bool(WEATHER_REQUEST.search(text) or WEATHER.search(text))
        schedule_intent = bool(
            SCHEDULE_REQUEST.search(text)
            or REMINDER.search(text)
            or re.search(r"\bрасписани[ея]\b", text, re.I)
        )
        knowledge_intent = bool(KNOWLEDGE.search(text))
        relative = relative_reminder(text, request.now)
        if relative and re.search(
            r"(?:[.;!?]|\bи)\s*(?:покажи|создай|удали|отмени|напомни|найди|отправь)\b",
            relative["text"],
            re.I,
        ):
            decision = RouteDecision(target="clarify", reason="multiple_actions", confidence=1)
        elif relative:
            decision = RouteDecision(target="schedule", reason="relative_reminder", confidence=1)
        elif sum((weather_intent, schedule_intent, knowledge_intent)) > 1:
            decision = RouteDecision(target="clarify", reason="conflicting_intents", confidence=1)
        elif latest_weather:
            decision = RouteDecision(target="lifestyle", reason="weather_followup", confidence=1)
        else:
            decision = await self.router.decide(text, temperature=temperature)
        decision = self.validate_route(decision)
        if not (known_intent or latest_weather) and decision.target != "clarify":
            decision = RouteDecision(target="clarify", reason="no_grounded_intent", confidence=1)
        routing_ms = int((perf_counter() - start) * 1000)
        if decision.confidence < 0.65:
            decision = RouteDecision(
                target="clarify", reason="low_confidence", confidence=decision.confidence
            )
        result = await self.dispatch(request, decision, messages, temperature, options)
        if self.store:
            await self.store.trace(
                request.actor_id,
                request.trace_id,
                [
                    {
                        "component": "supervisor",
                        "operation": "dispatch",
                        "status": result.status,
                        "route": decision.target,
                        "ms": int((perf_counter() - start) * 1000),
                        "tools": [],
                        "started_at": began.isoformat(),
                        "finished_at": datetime.now(UTC).isoformat(),
                    },
                    {
                        "component": "router",
                        "status": decision.target,
                        "confidence": decision.confidence,
                        "ms": routing_ms,
                        "tools": [],
                    },
                    {
                        "component": decision.target,
                        "status": result.status,
                        "ms": max(0, int((perf_counter() - start) * 1000) - routing_ms),
                        "tools": result.used_tools,
                    },
                    *spans,
                ],
                request_id=request.request_id,
            )
        return result

    @staticmethod
    def validate_route(decision):
        try:
            return RouteDecision.model_validate(decision)
        except ValidationError:
            return RouteDecision(target="clarify", reason="invalid_route", confidence=0)

    async def dispatch(self, request, decision, messages, temperature, options, city=None):
        if decision.target == "clarify" or decision.confidence < 0.65:
            return AgentResult("Уточните, что нужно: расписание, учебные материалы или погода?")
        scope = ScopedMCP(self.mcp, decision.target)
        sources = ()
        options = {
            **options,
            "temperature": temperature,
            "timezone_name": request.timezone,
            "now": request.now,
        }
        try:
            if decision.target == "knowledge":
                result, sources = await self.knowledge.run(request, scope)
            elif decision.target == "schedule":
                result = await self.schedule.run(
                    request, messages, self.llm, scope, self.pending, options
                )
            else:
                if city is None and self.store:
                    city = await self.store.city_name(request.actor_id)
                result = await self.lifestyle.run(
                    request, messages, self.llm, scope, self.pending, options, city
                )
            typed = SpecialistResult(
                status=result.status,
                message=result.text,
                confidence=decision.confidence,
                tools=tuple(scope.executed),
                source_ids=sources,
                pending_action_id=result.pending_action_id,
                error_code="unavailable" if result.status == "error" else None,
            )
            return AgentResult(
                typed.message,
                used_tools=typed.tools,
                status=typed.status,
                pending_action_id=typed.pending_action_id,
                audit_arguments=result.audit_arguments,
            )
        except (MCPError, ValidationError, AttributeError, KeyError, TypeError):
            return AgentResult(
                "Специалист временно недоступен.", status="error", used_tools=tuple(scope.executed)
            )
