import asyncio

from app.config import Settings
from app.llm.client import LLMClient
from app.prompts import Mode, get_prompt
from app.repositories.messages import MessageRepository
from app.repositories.users import UserRepository, UserSettings
from app.services.context import build_context


class AssistantService:
    def __init__(
        self,
        llm: LLMClient,
        users: UserRepository,
        messages: MessageRepository,
        settings: Settings,
    ) -> None:
        self._llm = llm
        self._users = users
        self._messages = messages
        self._settings = settings
        self._locks: dict[int, asyncio.Lock] = {}

    def _get_lock(self, user_id: int) -> asyncio.Lock:
        if user_id not in self._locks:
            self._locks[user_id] = asyncio.Lock()

        return self._locks[user_id]

    async def generate(
        self,
        user_id: int,
        text: str,
    ) -> str:
        async with self._get_lock(user_id):
            user = await self._users.get_or_create(user_id)

            history = await self._messages.get_history(
                user_id,
                self._settings.history_max_messages,
            )

            context = build_context(
                system_prompt=get_prompt(user.mode),
                history=history,
                user_message=text,
                max_messages=self._settings.history_max_messages,
                max_chars=self._settings.history_max_chars,
            )

            response = await self._llm.generate(
                messages=context,
                temperature=user.temperature,
            )

            await self._messages.add_exchange(
                user_id=user_id,
                user_message=text,
                assistant_message=response,
            )

            return response

    async def get_settings(
        self,
        user_id: int,
    ) -> UserSettings:
        async with self._get_lock(user_id):
            return await self._users.get_or_create(user_id)

    async def set_mode(
        self,
        user_id: int,
        mode: Mode,
    ) -> None:
        async with self._get_lock(user_id):
            await self._users.set_mode(user_id, mode)

    async def set_temperature(
        self,
        user_id: int,
        temperature: float,
    ) -> None:
        async with self._get_lock(user_id):
            await self._users.set_temperature(
                user_id,
                temperature,
            )

    async def reset(self, user_id: int) -> None:
        async with self._get_lock(user_id):
            await self._messages.clear_history(user_id)
