import json
from dataclasses import dataclass
from datetime import datetime
from uuid import uuid4

import asyncpg


@dataclass(frozen=True)
class AuditRecord:
    request_id: str
    user_id: int
    used_tools: tuple[str, ...]
    status: str
    reason: str
    duration_ms: int
    created_at: datetime


class AuditRepository:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def add(
        self,
        user_id: int,
        used_tools: tuple[str, ...],
        status: str,
        reason: str,
        duration_ms: int,
    ) -> AuditRecord:
        row = await self._pool.fetchrow(
            """
            INSERT INTO agent_audit (
                user_id,
                request_id,
                used_tools,
                status,
                reason,
                duration_ms
            )
            VALUES (
                $1,
                $2,
                $3::jsonb,
                $4,
                $5,
                $6
            )
            RETURNING *
            """,
            user_id,
            uuid4().hex,
            json.dumps(used_tools),
            status,
            reason,
            duration_ms,
        )

        return self._to_record(row)

    async def get_last(
        self,
        user_id: int,
    ) -> AuditRecord | None:
        row = await self._pool.fetchrow(
            """
            SELECT *
            FROM agent_audit
            WHERE user_id = $1
            ORDER BY id DESC
            LIMIT 1
            """,
            user_id,
        )

        if row is None:
            return None

        return self._to_record(row)

    @staticmethod
    def _to_record(
        row: asyncpg.Record,
    ) -> AuditRecord:
        tools = row["used_tools"]

        if isinstance(tools, str):
            tools = json.loads(tools)

        return AuditRecord(
            request_id=row["request_id"],
            user_id=row["user_id"],
            used_tools=tuple(tools),
            status=row["status"],
            reason=row["reason"],
            duration_ms=row["duration_ms"],
            created_at=row["created_at"],
        )
