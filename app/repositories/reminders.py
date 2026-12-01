from dataclasses import dataclass
from datetime import UTC, datetime

import asyncpg


@dataclass(frozen=True)
class Reminder:
    id: int
    user_id: int
    text: str
    remind_at: datetime
    timezone: str
    created: bool


class ReminderRepository:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def add(
        self,
        user_id: int,
        text: str,
        remind_at: datetime,
        timezone: str,
        idempotency_key: str,
    ) -> Reminder:
        text = text.strip()

        if not text or len(text) > 500:
            raise ValueError("Некорректный текст напоминания.")

        if remind_at.tzinfo is None or remind_at.utcoffset() is None:
            raise ValueError("Не указан часовой пояс.")

        if not idempotency_key.strip():
            raise ValueError("Не указан ключ операции.")

        async with self._pool.acquire() as connection:
            async with connection.transaction():
                existing = await connection.fetchrow(
                    """
                    SELECT id, user_id, text,
                           remind_at, timezone
                    FROM reminders
                    WHERE user_id = $1
                      AND idempotency_key = $2
                    """,
                    user_id,
                    idempotency_key,
                )

                if existing is not None:
                    return self._to_reminder(
                        existing,
                        created=False,
                    )

                if remind_at <= datetime.now(UTC):
                    raise ValueError("Время напоминания должно быть будущим.")

                row = await connection.fetchrow(
                    """
                    INSERT INTO reminders (
                        user_id,
                        text,
                        remind_at,
                        timezone,
                        idempotency_key
                    )
                    VALUES ($1, $2, $3, $4, $5)
                    ON CONFLICT (
                        user_id,
                        idempotency_key
                    )
                    DO NOTHING
                    RETURNING id, user_id, text,
                              remind_at, timezone
                    """,
                    user_id,
                    text,
                    remind_at,
                    timezone,
                    idempotency_key,
                )

                if row is not None:
                    return self._to_reminder(
                        row,
                        created=True,
                    )

                row = await connection.fetchrow(
                    """
                    SELECT id, user_id, text,
                           remind_at, timezone
                    FROM reminders
                    WHERE user_id = $1
                      AND idempotency_key = $2
                    """,
                    user_id,
                    idempotency_key,
                )

                if row is None:
                    raise RuntimeError("Не удалось получить напоминание.")

                return self._to_reminder(
                    row,
                    created=False,
                )

    async def get_all(
        self,
        user_id: int,
    ) -> list[Reminder]:
        rows = await self._pool.fetch(
            """
            SELECT id, user_id, text,
                   remind_at, timezone
            FROM reminders
            WHERE user_id = $1
            ORDER BY remind_at, id
            """,
            user_id,
        )

        return [self._to_reminder(row, created=False) for row in rows]

    async def add_confirmed(
        self,
        user_id: int,
        action_id: str,
        expected_text: str | None = None,
        expected_remind_at: str | None = None,
    ) -> Reminder | None:
        import json

        async with self._pool.acquire() as connection:
            async with connection.transaction():
                action = await connection.fetchrow(
                    """
                    SELECT arguments, status
                    FROM pending_actions
                    WHERE id = $1
                      AND user_id = $2
                      AND tool_name = 'add_reminder'
                    FOR UPDATE
                    """,
                    action_id,
                    user_id,
                )

                if action is None:
                    return None

                if action["status"] not in (
                    "confirmed",
                    "completed",
                ):
                    return None

                existing = await connection.fetchrow(
                    """
                    SELECT id, user_id, text,
                           remind_at, timezone
                    FROM reminders
                    WHERE user_id = $1
                      AND idempotency_key = $2
                    """,
                    user_id,
                    action_id,
                )

                if existing is not None:
                    await connection.execute(
                        """
                        UPDATE pending_actions
                        SET status = 'completed'
                        WHERE id = $1 AND user_id = $2
                        """,
                        action_id,
                        user_id,
                    )

                    return self._to_reminder(
                        existing,
                        created=False,
                    )

                if action["status"] == "completed":
                    return None

                arguments = action["arguments"]

                if isinstance(arguments, str):
                    arguments = json.loads(arguments)

                text = arguments["text"].strip()

                remind_at = datetime.fromisoformat(arguments["remind_at"])

                if expected_text is not None and expected_text.strip() != text:
                    raise ValueError("Текст не совпадает с подтверждённым действием.")

                if expected_remind_at is not None:
                    expected_time = datetime.fromisoformat(expected_remind_at)

                    if (
                        expected_time.tzinfo is None
                        or expected_time.utcoffset() is None
                        or expected_time.astimezone(UTC) != remind_at.astimezone(UTC)
                    ):
                        raise ValueError("Время не совпадает с подтверждённым действием.")

                if not text or len(text) > 500:
                    raise ValueError("Некорректный текст напоминания.")

                if remind_at.tzinfo is None or remind_at.utcoffset() is None:
                    raise ValueError("Не указан часовой пояс.")

                if remind_at <= datetime.now(UTC):
                    raise ValueError("Время напоминания уже прошло.")

                timezone = arguments.get(
                    "timezone",
                    str(remind_at.tzinfo),
                )

                row = await connection.fetchrow(
                    """
                    INSERT INTO reminders (
                        user_id,
                        text,
                        remind_at,
                        timezone,
                        idempotency_key
                    )
                    VALUES ($1, $2, $3, $4, $5)
                    RETURNING id, user_id, text,
                              remind_at, timezone
                    """,
                    user_id,
                    text,
                    remind_at,
                    timezone,
                    action_id,
                )

                await connection.execute(
                    """
                    UPDATE pending_actions
                    SET status = 'completed'
                    WHERE id = $1 AND user_id = $2
                    """,
                    action_id,
                    user_id,
                )

                return self._to_reminder(
                    row,
                    created=True,
                )

    @staticmethod
    def _to_reminder(
        row: asyncpg.Record,
        created: bool,
    ) -> Reminder:
        return Reminder(
            id=row["id"],
            user_id=row["user_id"],
            text=row["text"],
            remind_at=row["remind_at"],
            timezone=row["timezone"],
            created=created,
        )
