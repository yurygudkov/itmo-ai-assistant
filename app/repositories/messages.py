from dataclasses import dataclass
from typing import Literal

import asyncpg

MessageRole = Literal["user", "assistant"]


@dataclass(frozen=True)
class HistoryMessage:
    role: MessageRole
    content: str


class MessageRepository:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def get_history(
        self,
        user_id: int,
        limit: int,
    ) -> list[HistoryMessage]:
        rows = await self._pool.fetch(
            """
            SELECT role, content
            FROM (
                SELECT id, role, content
                FROM messages
                WHERE user_id = $1
                ORDER BY id DESC
                LIMIT $2
            ) AS recent_messages
            ORDER BY id ASC
            """,
            user_id,
            limit,
        )

        return [
            HistoryMessage(
                role=row["role"],
                content=row["content"],
            )
            for row in rows
        ]

    async def add_exchange(
        self,
        user_id: int,
        user_message: str,
        assistant_message: str,
    ) -> None:
        async with self._pool.acquire() as connection:
            async with connection.transaction():
                await connection.execute(
                    """
                    INSERT INTO messages (user_id, role, content)
                    VALUES ($1, 'user', $2)
                    """,
                    user_id,
                    user_message,
                )

                await connection.execute(
                    """
                    INSERT INTO messages (user_id, role, content)
                    VALUES ($1, 'assistant', $2)
                    """,
                    user_id,
                    assistant_message,
                )

    async def clear_history(self, user_id: int) -> None:
        await self._pool.execute(
            """
            DELETE FROM messages
            WHERE user_id = $1
            """,
            user_id,
        )
