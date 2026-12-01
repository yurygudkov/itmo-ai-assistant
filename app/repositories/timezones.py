from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import asyncpg

DEFAULT_TIMEZONE = "Europe/Moscow"


class TimezoneRepository:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def get(self, user_id: int) -> str:
        value = await self._pool.fetchval(
            """
            SELECT timezone
            FROM users
            WHERE user_id = $1
            """,
            user_id,
        )

        if value is None:
            return DEFAULT_TIMEZONE

        return value

    async def is_configured(
        self,
        user_id: int,
    ) -> bool:
        value = await self._pool.fetchval(
            """
            SELECT timezone_configured
            FROM users
            WHERE user_id = $1
            """,
            user_id,
        )

        return value is True

    async def set(
        self,
        user_id: int,
        timezone: str,
    ) -> None:
        timezone = timezone.strip()

        try:
            ZoneInfo(timezone)

        except (ZoneInfoNotFoundError, ValueError):
            raise ValueError("Неизвестный часовой пояс.") from None

        await self._pool.execute(
            """
            INSERT INTO users (
                user_id,
                timezone,
                timezone_configured
            )
            VALUES ($1, $2, TRUE)
            ON CONFLICT (user_id)
            DO UPDATE SET
                timezone = EXCLUDED.timezone,
                timezone_configured = TRUE
            """,
            user_id,
            timezone,
        )
