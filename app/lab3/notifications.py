import asyncio
from datetime import UTC, datetime, time, timedelta
from time import perf_counter
from uuid import uuid4
from zoneinfo import ZoneInfo

from aiogram.exceptions import (
    TelegramBadRequest,
    TelegramForbiddenError,
    TelegramNetworkError,
    TelegramRetryAfter,
    TelegramServerError,
)

from app.agent.read_requests import format_read_result
from app.lab3.policy import ScopedMCP
from app.lab3.repository import city_label
from app.mcp_client.client import MCPError
from app.mcp_server.materials import SearchResult

POLL_SECONDS = 10


def briefing_slot(now, timezone):
    local = now.astimezone(ZoneInfo(timezone))
    due = datetime.combine(local.date(), time(8), local.tzinfo).astimezone(UTC)
    return local.date(), due, due + timedelta(hours=1)


class BriefingService:
    def __init__(self, repository, mcp):
        self.repository = repository
        self.mcp = mcp

    async def build(self, actor_id, settings, now):
        zone = ZoneInfo(settings["timezone"])
        local = now.astimezone(zone)
        start = datetime.combine(local.date(), time.min, zone)
        end = datetime.combine(local.date() + timedelta(days=1), time.min, zone)
        stages = []

        async def section(title, operation):
            begin = perf_counter()
            tools = []
            status = "success"
            try:
                async with asyncio.timeout(12):
                    text = await operation(tools)
            except TimeoutError:
                status, text = "timeout", "Превышено время ожидания."
            except (MCPError, ValueError, KeyError, TypeError):
                status, text = "unavailable", "Источник временно недоступен."
            stages.append(
                {
                    "component": title,
                    "status": status,
                    "tools": tools,
                    "ms": int((perf_counter() - begin) * 1000),
                }
            )
            return f"{title}\n{text}"

        async def read(scope_name, name, args, tools):
            scope = ScopedMCP(self.mcp, scope_name)
            try:
                return await scope.call_tool(name, args)
            finally:
                tools.extend(scope.executed)

        async def schedule(tools):
            return format_read_result(
                "get_schedule",
                await read(
                    "schedule",
                    "get_schedule",
                    {"date": local.date().isoformat()},
                    tools,
                ),
            )

        async def weather(tools):
            return format_read_result(
                "get_weather",
                await read(
                    "lifestyle",
                    "get_weather",
                    {"city": city_label(settings["city"])},
                    tools,
                ),
            )

        async def focus(tools):
            topics = ("MCP", "контекстное окно", "идемпотентность")
            result = SearchResult.model_validate(
                await read(
                    "knowledge",
                    "search_materials",
                    {"query": topics[local.toordinal() % len(topics)], "limit": 1},
                    tools,
                )
            )
            if not result.hits:
                return "Подходящего материала нет."
            hit = result.hits[0]
            return f"Повторите тему «{hit.title}». [{hit.id}]\n{hit.excerpt}"

        async def reminders(_):
            rows = await self.repository.day_reminders(actor_id, start, end)
            return (
                "\n".join(
                    f"{item['remind_at'].astimezone(zone):%H:%M} {item['text']}" for item in rows
                )
                or "На сегодня напоминаний нет."
            )

        chunks = await asyncio.gather(
            section("Занятия", schedule),
            section("Напоминания", reminders),
            section("Погода", weather),
            section("Учебный фокус", focus),
        )
        return f"Сводка на {local:%d.%m.%Y %H:%M} ({zone.key})\n\n" + "\n\n".join(chunks), stages


class NotificationWorker:
    def __init__(self, repository, briefing, sender, clock=None):
        self.repository = repository
        self.briefing = briefing
        self.sender = sender
        self.clock = clock or (lambda: datetime.now(UTC))

    async def tick(self):
        now = self.clock()
        await self.repository.prepare_reminders(now)
        for settings in await self.repository.briefing_accounts():
            day, due, deadline = briefing_slot(now, settings["timezone"])
            if due <= now <= deadline:
                await self.repository.prepare_briefing(settings["actor_id"], day, due, deadline)
        for _ in range(20):
            job = await self.repository.claim(self.clock())
            if job is None:
                return
            await self.deliver(job)

    @staticmethod
    def allowed(job, settings, now):
        if not settings or not settings["destination_chat_id"]:
            return False
        if job["kind"] == "reminder":
            return True
        if not settings["briefing"] or not settings["city"] or not settings["timezone_configured"]:
            return False
        day, due, deadline = briefing_slot(now, settings["timezone"])
        return job["local_date"] == day and due <= now <= deadline

    async def deliver(self, job):
        begin = perf_counter()
        actor_id = job["actor_id"]
        now = self.clock()
        status, code, delay = "sent", None, 0
        stages = []
        try:
            settings = await self.repository.settings(actor_id)
            if not self.allowed(job, settings, now) or now > job["deadline"]:
                status, code = "missed", "consent_or_deadline"
                return
            if job["kind"] == "reminder":
                text = await self.repository.reminder(actor_id, job["reminder_id"])
                if text is None:
                    status, code = "missed", "missing_reminder"
                    return
                prefix = "Напоминание"
                if now - job["due_at"] > timedelta(seconds=POLL_SECONDS):
                    prefix += " (с опозданием)"
                text = f"{prefix}\n{text}"
            else:
                text, stages = await self.briefing.build(actor_id, settings, now)
            current = await self.repository.settings(actor_id)
            now = self.clock()
            if now > job["deadline"] or not self.allowed(job, current, now):
                status, code = "missed", "consent_or_deadline"
                return
            if job["kind"] == "briefing" and any(
                settings[key] != current[key] for key in ("timezone", "city")
            ):
                status, code, delay = "pending", "settings_changed", 5
                return
            async with asyncio.timeout(25):
                await self.sender(
                    chat_id=current["destination_chat_id"], text=text[:4000], parse_mode=None
                )
        except TelegramRetryAfter as error:
            status, code, delay = "pending", "rate_limit", max(5, error.retry_after)
        except (TimeoutError, TelegramNetworkError, TelegramServerError):
            status, code, delay = "pending", "temporary", 15 * job["attempts"]
        except (TelegramForbiddenError, TelegramBadRequest):
            status, code = "failed", "telegram_rejected"
        except asyncio.CancelledError:
            status = "sending"
            raise
        except Exception:
            status, code = "failed", "internal_error"
        finally:
            if status != "sending":
                if status == "pending" and job["attempts"] >= 3:
                    status = "failed"
                next_at = self.clock() + timedelta(seconds=delay)
                await self.repository.finish(job, status, next_at, code)
                stages.insert(
                    0,
                    {
                        "component": "delivery",
                        "operation": job["kind"],
                        "status": status,
                        "tools": [],
                        "ms": int((perf_counter() - begin) * 1000),
                    },
                )
                stages.append(
                    {
                        "component": "telegram",
                        "status": status,
                        "tools": [],
                        "ms": int((perf_counter() - begin) * 1000),
                        "error_code": code,
                    }
                )
                await self.repository.trace(actor_id, job.get("trace_id") or uuid4(), stages)

    async def run(self):
        while True:
            try:
                await self.tick()
            except Exception:
                # The next tick retries database work. Do not log request content.
                import logging

                logging.getLogger(__name__).warning("Notification tick failed")
            await asyncio.sleep(POLL_SECONDS)
