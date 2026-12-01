import json
from datetime import UTC, datetime
from uuid import uuid4

DDL = """
CREATE TABLE IF NOT EXISTS notification_settings (
    actor_id bigint PRIMARY KEY REFERENCES users(user_id) ON DELETE CASCADE,
    destination_chat_id bigint NOT NULL CHECK (destination_chat_id > 0),
    city jsonb,
    briefing boolean NOT NULL DEFAULT false
);
CREATE TABLE IF NOT EXISTS city_choices (
    id uuid PRIMARY KEY,
    actor_id bigint NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    city jsonb NOT NULL,
    expires_at timestamptz NOT NULL DEFAULT now() + interval '5 minutes'
);
CREATE TABLE IF NOT EXISTS delivery_cutover (
    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    enabled_at timestamptz NOT NULL DEFAULT now()
);
INSERT INTO delivery_cutover DEFAULT VALUES ON CONFLICT DO NOTHING;
CREATE TABLE IF NOT EXISTS outbound_notifications (
    event_id text PRIMARY KEY,
    actor_id bigint NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    kind text NOT NULL CHECK (kind IN ('reminder', 'briefing')),
    due_at timestamptz NOT NULL,
    deadline timestamptz NOT NULL,
    next_at timestamptz NOT NULL,
    reminder_id bigint REFERENCES reminders(id) ON DELETE CASCADE,
    local_date date,
    status text NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'sending', 'sent', 'missed', 'failed')),
    attempts integer NOT NULL DEFAULT 0,
    lease_id uuid,
    trace_id uuid NOT NULL DEFAULT gen_random_uuid(),
    error_code text
);
ALTER TABLE outbound_notifications
    ADD COLUMN IF NOT EXISTS trace_id uuid NOT NULL DEFAULT gen_random_uuid();
CREATE INDEX IF NOT EXISTS outbound_due_idx ON outbound_notifications(next_at)
    WHERE status IN ('pending', 'sending');
CREATE INDEX IF NOT EXISTS reminders_due_idx ON reminders(remind_at);
CREATE TABLE IF NOT EXISTS lab3_traces (
    trace_id uuid PRIMARY KEY,
    actor_id bigint NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    created_at timestamptz NOT NULL DEFAULT now(),
    stages jsonb NOT NULL
);
CREATE INDEX IF NOT EXISTS lab3_trace_actor_idx ON lab3_traces(actor_id, created_at DESC);
"""


class Lab3Repository:
    def __init__(self, pool):
        self.pool = pool

    async def register(self, actor_id: int, destination_chat_id: int) -> None:
        await self.pool.execute(
            """
            WITH actor AS (
                INSERT INTO users(user_id) VALUES ($1) ON CONFLICT DO NOTHING
            )
            INSERT INTO notification_settings(actor_id, destination_chat_id)
            VALUES ($1,$2) ON CONFLICT(actor_id)
            DO UPDATE SET destination_chat_id = EXCLUDED.destination_chat_id
            """,
            actor_id,
            destination_chat_id,
        )

    async def settings(self, actor_id):
        row = await self.pool.fetchrow(
            """
            SELECT n.*, u.timezone, u.timezone_configured FROM notification_settings n
            JOIN users u ON u.user_id = n.actor_id WHERE n.actor_id = $1
            """,
            actor_id,
        )
        return dict(row, city=json.loads(row["city"]) if row["city"] else None) if row else None

    async def city_name(self, actor_id):
        settings = await self.settings(actor_id)
        city = settings["city"] if settings else None
        return city_label(city) if city else None

    async def offer_city(self, actor_id, city):
        key = uuid4()
        await self.pool.execute(
            "INSERT INTO city_choices(id, actor_id, city) VALUES($1,$2,$3)",
            key,
            actor_id,
            json.dumps(city, ensure_ascii=False),
        )
        return key

    async def confirm_city(self, actor_id, key):
        row = await self.pool.fetchval(
            """
            WITH chosen AS (
                DELETE FROM city_choices WHERE actor_id=$1 AND id=$2 AND expires_at > now()
                RETURNING city
            )
            UPDATE notification_settings SET city=(SELECT city FROM chosen)
            WHERE actor_id=$1 AND EXISTS(SELECT 1 FROM chosen) RETURNING city
            """,
            actor_id,
            key,
        )
        return json.loads(row) if row else None

    async def briefing(self, actor_id, enabled):
        return bool(
            await self.pool.fetchval(
                """
            UPDATE notification_settings n SET briefing=$2 FROM users u
            WHERE n.actor_id=$1 AND u.user_id=$1
            AND (NOT $2 OR (u.timezone_configured AND n.city IS NOT NULL)) RETURNING true
            """,
                actor_id,
                enabled,
            )
        )

    async def trace(self, actor_id, trace_id, stages, *, request_id=None):
        parent = None
        for stage in stages:
            stage.update(
                span_id=str(uuid4()), parent_span_id=parent, request_id=str(request_id or trace_id)
            )
            if parent is None:
                parent = stage["span_id"]
        await self.pool.execute(
            """
            INSERT INTO lab3_traces(trace_id, actor_id, stages) VALUES ($1,$2,$3)
            ON CONFLICT(trace_id) DO UPDATE SET stages=lab3_traces.stages || EXCLUDED.stages,
                created_at=now()
            WHERE lab3_traces.actor_id=EXCLUDED.actor_id
            """,
            trace_id,
            actor_id,
            json.dumps(stages),
        )

    async def get_trace(self, actor_id, trace_id):
        row = await self.pool.fetchrow(
            """
            SELECT trace_id, stages FROM lab3_traces WHERE actor_id=$1
            AND ($2::uuid IS NULL OR trace_id=$2) ORDER BY created_at DESC LIMIT 1
            """,
            actor_id,
            trace_id,
        )
        return (row["trace_id"], json.loads(row["stages"])) if row else None

    async def prepare_reminders(self, now):
        start = datetime.now(UTC)
        prepared = await self.pool.fetch(
            """
            INSERT INTO outbound_notifications
            (event_id,actor_id,kind,due_at,deadline,next_at,reminder_id,status)
            SELECT 'reminder:' || r.id, r.user_id, 'reminder', r.remind_at,
                r.remind_at + interval '15 minutes', r.remind_at, r.id,
                CASE WHEN $1::timestamptz > r.remind_at + interval '15 minutes'
                     THEN 'missed' ELSE 'pending' END
            FROM reminders r JOIN notification_settings n ON n.actor_id=r.user_id
            WHERE r.remind_at <= $1 AND r.remind_at >= (SELECT enabled_at FROM delivery_cutover)
            ON CONFLICT DO NOTHING RETURNING actor_id, trace_id
            """,
            now,
        )

        await self._trace_preparation(prepared, start)

    async def briefing_accounts(self):
        return await self.pool.fetch(
            """
            SELECT n.actor_id, u.timezone FROM notification_settings n JOIN users u
            ON u.user_id=n.actor_id WHERE n.briefing AND n.city IS NOT NULL
            AND u.timezone_configured
            """
        )

    async def prepare_briefing(self, actor_id, day, due, deadline):
        start = datetime.now(UTC)
        prepared = await self.pool.fetch(
            """
            INSERT INTO outbound_notifications
                (event_id,actor_id,kind,due_at,deadline,next_at,local_date)
            VALUES($1,$2,'briefing',$3,$4,$3,$5) ON CONFLICT DO NOTHING RETURNING actor_id, trace_id
            """,
            f"briefing:{actor_id}:{day}",
            actor_id,
            due,
            deadline,
            day,
        )

        await self._trace_preparation(prepared, start)

    async def _trace_preparation(self, rows, start):
        finish = datetime.now(UTC)
        for row in rows:
            await self.trace(
                row["actor_id"],
                row["trace_id"],
                [
                    {
                        "component": "notifications",
                        "operation": "prepare",
                        "status": "success",
                        "tools": [],
                        "ms": int((finish - start).total_seconds() * 1000),
                        "started_at": start.isoformat(),
                        "finished_at": finish.isoformat(),
                    }
                ],
            )

    async def claim(self, now):
        async with self.pool.acquire() as connection, connection.transaction():
            await connection.execute(
                """
                UPDATE outbound_notifications SET
                    status=CASE WHEN deadline < $1 THEN 'missed' ELSE 'failed' END,
                    error_code=CASE WHEN deadline < $1 THEN 'deadline' ELSE 'attempt_limit' END
                WHERE status IN ('pending','sending') AND next_at <= $1
                  AND (deadline < $1 OR attempts >= 3)
                """,
                now,
            )
            return await connection.fetchrow(
                """
                WITH next_job AS (
                    SELECT event_id FROM outbound_notifications
                    WHERE status IN ('pending','sending') AND next_at <= $1 AND due_at <= $1
                      AND deadline >= $1 AND attempts < 3
                    ORDER BY next_at, event_id FOR UPDATE SKIP LOCKED LIMIT 1
                )
                UPDATE outbound_notifications o SET status='sending', attempts=attempts+1,
                    lease_id=$2, next_at=$1 + interval '90 seconds'
                FROM next_job WHERE o.event_id=next_job.event_id RETURNING o.*
                """,
                now,
                uuid4(),
            )

    async def finish(self, job, status, next_at, error=None):
        await self.pool.execute(
            """
            UPDATE outbound_notifications SET status=$3,next_at=$4,error_code=$5,lease_id=NULL
            WHERE event_id=$1 AND lease_id=$2 AND status='sending'
            """,
            job["event_id"],
            job["lease_id"],
            status,
            next_at,
            error,
        )

    async def reminder(self, actor_id, reminder_id):
        return await self.pool.fetchval(
            "SELECT text FROM reminders WHERE user_id=$1 AND id=$2",
            actor_id,
            reminder_id,
        )

    async def day_reminders(self, actor_id, start, end):
        return await self.pool.fetch(
            """
            SELECT text, remind_at FROM reminders WHERE user_id=$1 AND remind_at >= $2
            AND remind_at < $3 ORDER BY remind_at LIMIT 12
            """,
            actor_id,
            start,
            end,
        )


def city_label(city):
    return ", ".join(dict.fromkeys(filter(None, (city["name"], city["region"], city["country"]))))
