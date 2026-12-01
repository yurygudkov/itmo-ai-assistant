from dataclasses import dataclass

import asyncpg

from app.prompts import Mode


@dataclass(frozen=True)
class UserSettings:
    user_id: int
    mode: Mode
    temperature: float


class UserRepository:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def get_or_create(self, user_id: int) -> UserSettings:
        async with self._pool.acquire() as connection:
            async with connection.transaction():
                await connection.execute(
                    """
                    INSERT INTO users (user_id)
                    VALUES ($1)
                    ON CONFLICT (user_id) DO NOTHING
                    """,
                    user_id,
                )

                row = await connection.fetchrow(
                    """
                    SELECT user_id, mode, temperature
                    FROM users
                    WHERE user_id = $1
                    """,
                    user_id,
                )

        if row is None:
            raise RuntimeError("Не удалось получить настройки пользователя.")

        return UserSettings(
            user_id=row["user_id"],
            mode=Mode(row["mode"]),
            temperature=row["temperature"],
        )

    async def set_mode(self, user_id: int, mode: Mode) -> None:
        async with self._pool.acquire() as connection:
            async with connection.transaction():
                await connection.execute(
                    """
                    INSERT INTO users (user_id, mode)
                    VALUES ($1, $2)
                    ON CONFLICT (user_id)
                    DO UPDATE SET mode = EXCLUDED.mode
                    """,
                    user_id,
                    mode.value,
                )

                await connection.execute(
                    """
                    DELETE FROM messages
                    WHERE user_id = $1
                    """,
                    user_id,
                )

    async def set_temperature(
        self,
        user_id: int,
        temperature: float,
    ) -> None:
        if temperature not in (0.0, 0.3, 0.7, 1.0):
            raise ValueError("Недопустимое значение temperature.")

        await self._pool.execute(
            """
            INSERT INTO users (user_id, temperature)
            VALUES ($1, $2)
            ON CONFLICT (user_id)
            DO UPDATE SET temperature = EXCLUDED.temperature
            """,
            user_id,
            temperature,
        )
