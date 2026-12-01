import asyncpg


class ProcessedUpdateRepository:
    def __init__(
        self,
        pool: asyncpg.Pool,
    ) -> None:
        self._pool = pool

    async def claim(
        self,
        bot_id: int,
        update_id: int,
    ) -> bool:
        result = await self._pool.fetchval(
            """
            INSERT INTO processed_updates (
                bot_id,
                update_id
            )
            VALUES ($1, $2)
            ON CONFLICT (bot_id, update_id)
                DO NOTHING
            RETURNING update_id
            """,
            bot_id,
            update_id,
        )

        return result is not None
