import asyncpg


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

            await connection.execute("""
                CREATE INDEX IF NOT EXISTS messages_user_id_id_idx
                ON messages (user_id, id);
            """)
