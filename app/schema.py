import asyncpg

from app.lab3.repository import DDL


async def initialize_schema(pool: asyncpg.Pool) -> None:
    async with pool.acquire() as connection:
        async with connection.transaction():
            await connection.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    user_id BIGINT PRIMARY KEY,
                    mode TEXT NOT NULL DEFAULT 'study',
                    temperature DOUBLE PRECISION NOT NULL DEFAULT 0.3,

                    CHECK (mode IN ('study', 'translate', 'quiz')),
                    CHECK (temperature IN (0.0, 0.3, 0.7, 1.0))
                );
            """)
            await connection.execute(
                """
                ALTER TABLE users
                ADD COLUMN IF NOT EXISTS timezone
                    TEXT NOT NULL DEFAULT 'Europe/Moscow'
                """
            )
            await connection.execute(
                """
                ALTER TABLE users
                ADD COLUMN IF NOT EXISTS timezone_configured
                    BOOLEAN NOT NULL DEFAULT FALSE
                """
            )
            await connection.execute("""
                CREATE TABLE IF NOT EXISTS messages (
                    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                    user_id BIGINT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,

                    FOREIGN KEY (user_id)
                        REFERENCES users(user_id)
                        ON DELETE CASCADE,

                    CHECK (role IN ('user', 'assistant'))
                );
            """)
            await connection.execute(
                """
                CREATE TABLE IF NOT EXISTS reminders (
                    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

                    user_id BIGINT NOT NULL
                        REFERENCES users(user_id) ON DELETE CASCADE,

                    text TEXT NOT NULL
                        CHECK (char_length(text) BETWEEN 1 AND 500),

                    remind_at TIMESTAMPTZ NOT NULL,

                    timezone TEXT NOT NULL,

                    idempotency_key TEXT NOT NULL,

                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

                    UNIQUE (user_id, idempotency_key)
                )
                """
            )
            await connection.execute(
                """
                CREATE TABLE IF NOT EXISTS pending_actions (
                    id TEXT PRIMARY KEY,

                    user_id BIGINT NOT NULL
                        REFERENCES users(user_id) ON DELETE CASCADE,

                    tool_name TEXT NOT NULL,

                    arguments JSONB NOT NULL,

                    status TEXT NOT NULL DEFAULT 'pending'
                        CHECK (
                            status IN (
                                'pending',
                                'confirmed',
                                'completed',
                                'cancelled',
                                'expired'
                            )
                        ),

                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

                    expires_at TIMESTAMPTZ NOT NULL
                )
                """
            )
            await connection.execute(
                """
                CREATE TABLE IF NOT EXISTS agent_audit (
                    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,

                    user_id BIGINT NOT NULL
                        REFERENCES users(user_id) ON DELETE CASCADE,

                    request_id TEXT NOT NULL UNIQUE,

                    used_tools JSONB NOT NULL DEFAULT '[]'::jsonb,

                    status TEXT NOT NULL
                        CHECK (
                            status IN (
                                'success',
                                'pending_confirmation',
                                'error'
                            )
                        ),

                    reason TEXT NOT NULL,

                    duration_ms BIGINT NOT NULL
                        CHECK (duration_ms >= 0),

                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
            await connection.execute(
                """
                CREATE TABLE IF NOT EXISTS processed_updates (
                    bot_id BIGINT NOT NULL,

                    update_id BIGINT NOT NULL,

                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

                    PRIMARY KEY (bot_id, update_id)
                )
                """
            )
            await connection.execute(
                """
                CREATE INDEX IF NOT EXISTS agent_audit_user_idx
                    ON agent_audit(user_id, id DESC)
                """
            )
            await connection.execute(
                """
                CREATE INDEX IF NOT EXISTS pending_actions_user_idx
                    ON pending_actions(user_id, status)
                """
            )
            await connection.execute(
                """
                CREATE INDEX IF NOT EXISTS reminders_user_id_idx
                    ON reminders(user_id)
                """
            )
            await connection.execute("""
                CREATE INDEX IF NOT EXISTS messages_user_id_id_idx
                ON messages (user_id, id);
            """)

            await connection.execute(DDL)
