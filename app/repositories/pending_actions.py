import json
from dataclasses import dataclass
from datetime import datetime
from uuid import uuid4

import asyncpg


@dataclass(frozen=True)
class PendingAction:
    id: str
    user_id: int
    tool_name: str
    arguments: dict
    status: str
    expires_at: datetime


class PendingActionRepository:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def create(
        self,
        user_id: int,
        tool_name: str,
        arguments: dict,
    ) -> PendingAction:
        return await self._insert(self._pool, user_id, tool_name, arguments)

    async def _insert(
        self,
        executor: asyncpg.Pool | asyncpg.Connection,
        user_id: int,
        tool_name: str,
        arguments: dict,
    ) -> PendingAction:
        row = await executor.fetchrow(
            """
            INSERT INTO pending_actions (
                id,
                user_id,
                tool_name,
                arguments,
                expires_at
            )
            VALUES (
                $1,
                $2,
                $3,
                $4::jsonb,
                NOW() + INTERVAL '5 minutes'
            )
            RETURNING *
            """,
            uuid4().hex,
            user_id,
            tool_name,
            json.dumps(arguments, ensure_ascii=False),
        )

        return self._to_action(row)

    async def find_editable_reminders(
        self, user_id: int, action_id: str | None
    ) -> list[PendingAction]:
        rows = await self._pool.fetch(
            """
            SELECT *
            FROM pending_actions
            WHERE user_id = $1 AND tool_name = 'add_reminder'
              AND status = 'pending' AND expires_at > NOW()
              AND ($2::text IS NULL OR id = $2)
            LIMIT 2
            """,
            user_id,
            action_id,
        )
        return [self._to_action(row) for row in rows]

    async def replace_reminder(
        self, user_id: int, action_id: str, arguments: dict
    ) -> PendingAction | None:
        async with self._pool.acquire() as connection, connection.transaction():
            updated = await connection.fetchval(
                """
                UPDATE pending_actions
                SET status = 'cancelled'
                WHERE user_id = $1 AND id = $2 AND tool_name = 'add_reminder'
                  AND status = 'pending' AND expires_at > clock_timestamp()
                RETURNING id
                """,
                user_id,
                action_id,
            )
            if updated is None:
                return None
            return await self._insert(connection, user_id, "add_reminder", arguments)

    async def get(
        self,
        user_id: int,
        action_id: str,
    ) -> PendingAction | None:
        row = await self._pool.fetchrow(
            """
            SELECT *
            FROM pending_actions
            WHERE user_id = $1 AND id = $2
            """,
            user_id,
            action_id,
        )

        if row is None:
            return None

        return self._to_action(row)

    async def confirm(
        self,
        user_id: int,
        action_id: str,
    ) -> PendingAction | None:
        await self.expire_actions(user_id)

        row = await self._pool.fetchrow(
            """
            UPDATE pending_actions
            SET status = 'confirmed'
            WHERE user_id = $1
              AND id = $2
              AND status = 'pending'
              AND expires_at > NOW()
            RETURNING *
            """,
            user_id,
            action_id,
        )

        if row is None:
            return None

        return self._to_action(row)

    async def cancel(
        self,
        user_id: int,
        action_id: str,
    ) -> bool:
        result = await self._pool.execute(
            """
            UPDATE pending_actions
            SET status = 'cancelled'
            WHERE user_id = $1
              AND id = $2
              AND status = 'pending'
              AND expires_at > NOW()
            """,
            user_id,
            action_id,
        )

        return result == "UPDATE 1"

    async def complete(
        self,
        user_id: int,
        action_id: str,
    ) -> bool:
        result = await self._pool.execute(
            """
            UPDATE pending_actions
            SET status = 'completed'
            WHERE user_id = $1
              AND id = $2
              AND status = 'confirmed'
            """,
            user_id,
            action_id,
        )

        return result == "UPDATE 1"

    async def expire_actions(
        self,
        user_id: int,
    ) -> None:
        await self._pool.execute(
            """
            UPDATE pending_actions
            SET status = 'expired'
            WHERE user_id = $1
              AND status = 'pending'
              AND expires_at <= NOW()
            """,
            user_id,
        )

    @staticmethod
    def _to_action(
        row: asyncpg.Record,
    ) -> PendingAction:
        arguments = row["arguments"]

        if isinstance(arguments, str):
            arguments = json.loads(arguments)

        return PendingAction(
            id=row["id"],
            user_id=row["user_id"],
            tool_name=row["tool_name"],
            arguments=arguments,
            status=row["status"],
            expires_at=row["expires_at"],
        )
