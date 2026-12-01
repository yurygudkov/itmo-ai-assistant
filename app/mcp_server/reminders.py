from datetime import UTC, datetime

import asyncpg
from pydantic import BaseModel, Field, ValidationInfo, field_validator

from app.config import Settings
from app.repositories.reminders import ReminderRepository


class ReminderArguments(BaseModel):
    text: str = Field(
        min_length=1,
        max_length=500,
    )

    remind_at: datetime

    @field_validator("text", mode="before")
    @classmethod
    def validate_text(cls, value: str) -> str:
        if not isinstance(value, str):
            raise ValueError("Текст напоминания должен быть строкой.")

        value = value.strip()

        if not value:
            raise ValueError("Текст напоминания не может быть пустым.")

        return value

    @field_validator("remind_at")
    @classmethod
    def validate_remind_at(
        cls,
        value: datetime,
        info: ValidationInfo,
    ) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Необходимо указать часовой пояс.")

        now = (info.context or {}).get("now", datetime.now(UTC))
        if not isinstance(now, datetime):
            raise ValueError("Некорректное текущее время.")

        if value <= now.astimezone(UTC):
            raise ValueError("Время напоминания должно быть будущим.")

        return value


class ReminderResult(BaseModel):
    status: str
    reminder_id: int | None = None
    text: str | None = None
    remind_at: str | None = None
    timezone: str | None = None
    created: bool = False
    message: str | None = None


async def add_reminder(
    user_id: int,
    action_id: str,
    text: str,
    remind_at: str,
) -> ReminderResult:
    settings = Settings.load()

    try:
        pool = await asyncpg.create_pool(
            host=settings.postgres_host,
            port=settings.postgres_port,
            database=settings.postgres_db,
            user=settings.postgres_user,
            password=settings.postgres_password,
            min_size=1,
            max_size=2,
            timeout=10,
            command_timeout=10,
        )

        try:
            repository = ReminderRepository(pool)

            reminder = await repository.add_confirmed(
                user_id=user_id,
                action_id=action_id,
                expected_text=text,
                expected_remind_at=remind_at,
            )

            if reminder is None:
                return ReminderResult(
                    status="not_confirmed",
                    message=("Действие не найдено или не подтверждено."),
                )

            return ReminderResult(
                status="ok",
                reminder_id=reminder.id,
                text=reminder.text,
                remind_at=reminder.remind_at.isoformat(),
                timezone=reminder.timezone,
                created=reminder.created,
            )

        finally:
            await pool.close()

    except ValueError as error:
        return ReminderResult(
            status="error",
            message=str(error),
        )

    except (
        asyncpg.PostgresError,
        OSError,
        TimeoutError,
    ):
        return ReminderResult(
            status="error",
            message="Сервис напоминаний недоступен.",
        )
