import argparse
import asyncio
import logging

from aiogram import Dispatcher

from app.config import ConfigError, Settings
from app.db import create_pool
from app.handlers.commands import router as commands_router
from app.handlers.lab3 import router as lab3_router
from app.handlers.messages import router as messages_router
from app.health import HealthState, start_health_server
from app.lab3.notifications import BriefingService, NotificationWorker
from app.lab3.repository import Lab3Repository
from app.lab3.supervisor import Supervisor
from app.lab3.telegram import PrivateDestinationMiddleware
from app.llm.client import LLMClient
from app.logging_setup import configure_logging
from app.mcp_client.client import MCPClient, MCPError
from app.middlewares.idempotency import UpdateIdempotencyMiddleware
from app.repositories.audit import AuditRepository
from app.repositories.messages import MessageRepository
from app.repositories.pending_actions import PendingActionRepository
from app.repositories.processed_updates import ProcessedUpdateRepository
from app.repositories.timezones import TimezoneRepository
from app.repositories.users import UserRepository
from app.schema import initialize_schema
from app.services.assistant import AssistantService
from app.telegram import create_bot

logger = logging.getLogger("app")


async def run(settings: Settings) -> None:
    state = HealthState()
    bot = create_bot(settings)
    runner = None
    llm = None
    worker_task = None

    try:
        llm = LLMClient(settings)
        state.pool = await create_pool(settings)
        await initialize_schema(state.pool)
        users = UserRepository(state.pool)
        messages = MessageRepository(state.pool)
        mcp = MCPClient()

        try:
            discovered_tools = await mcp.list_tools()
            discovered_resources = await mcp.list_resources()
            logger.info(
                "MCP подключён: %s инструментов, %s ресурсов обнаружено.",
                len(discovered_tools),
                len(discovered_resources),
            )

        except MCPError as error:
            logger.warning("MCP недоступен при запуске: %s", error)

        pending_actions = PendingActionRepository(state.pool)
        timezones = TimezoneRepository(state.pool)
        audit = AuditRepository(state.pool)

        lab3 = Lab3Repository(state.pool)
        agent = Supervisor(llm, mcp, pending_actions, lab3)
        worker = NotificationWorker(lab3, BriefingService(lab3, mcp), bot.send_message)

        assistant = AssistantService(
            llm=llm,
            users=users,
            messages=messages,
            settings=settings,
            agent=agent,
            mcp=mcp,
            pending_actions=pending_actions,
            timezones=timezones,
            audit=audit,
            trace_store=lab3,
        )
        logger.info("PostgreSQL подключён: SELECT 1 выполнен.")

        # Начальная проверка токена и маршрута через прокси.
        async with asyncio.timeout(30):
            me = await bot.get_me()
            webhook = await bot.get_webhook_info()

        if webhook.url:
            raise ConfigError(
                "У бота установлен webhook. Удалите его перед запуском polling "
                "или используйте отдельного учебного бота."
            )

        logger.info("Telegram доступен. Бот @%s запускает polling.", me.username)

        dispatcher = Dispatcher()

        processed_updates = ProcessedUpdateRepository(
            state.pool,
        )

        dispatcher.update.outer_middleware(
            UpdateIdempotencyMiddleware(
                repository=processed_updates,
            )
        )

        dispatcher.update.outer_middleware(PrivateDestinationMiddleware(lab3))
        dispatcher.include_router(lab3_router)
        dispatcher.include_router(commands_router)
        dispatcher.include_router(messages_router)

        runner = await start_health_server(state, settings.health_port)

        worker_task = asyncio.create_task(worker.run())
        state.polling_task = asyncio.create_task(
            dispatcher.start_polling(
                bot,
                db=state.pool,
                assistant=assistant,
                lab3=lab3,
                model_name=settings.llm_model,
                allowed_updates=dispatcher.resolve_used_update_types(),
                close_bot_session=False,
            )
        )

        state.initialized = True
        await state.polling_task

    finally:
        state.initialized = False
        if worker_task is not None:
            worker_task.cancel()
            await asyncio.gather(worker_task, return_exceptions=True)

        try:
            if state.polling_task and not state.polling_task.done():
                state.polling_task.cancel()
                await asyncio.gather(
                    state.polling_task,
                    return_exceptions=True,
                )

        finally:
            try:
                if runner:
                    await runner.cleanup()

            finally:
                try:
                    if llm is not None:
                        await llm.close()

                finally:
                    try:
                        await bot.session.close()

                    finally:
                        if state.pool:
                            try:
                                async with asyncio.timeout(10):
                                    await state.pool.close()

                            except TimeoutError:
                                state.pool.terminate()


def main() -> int:
    parser = argparse.ArgumentParser(description="AI-ассистент студента")
    parser.add_argument("--env-file", default=".env")
    args = parser.parse_args()

    try:
        settings = Settings.load(args.env_file)
    except ConfigError as exc:
        print(str(exc))
        return 1

    configure_logging(settings)

    try:
        asyncio.run(run(settings))

    except KeyboardInterrupt:
        logger.info("Бот остановлен.")

    except ConfigError as exc:
        logger.error("%s", exc)
        return 1

    except Exception:
        logger.exception("Не удалось запустить бот. Проверьте БД, токен, прокси и настройки LLM.")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
