import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime

from app.lab3.telemetry import stages
from app.mcp_client.client import MCPClient, MCPError

POLICY = {
    "schedule": {"get_schedule", "add_reminder", "schedule://current-week"},
    "knowledge": {"search_materials", "materials://catalog"},
    "lifestyle": {"get_weather"},
    "briefing": {"get_schedule", "get_weather", "search_materials", "materials://catalog"},
}


class ScopedMCP:
    def __init__(self, client: MCPClient, role: str):
        self.client = client
        self.allowed = POLICY.get(role, set())
        self.weather_data = None
        self.executed: list[str] = []

    async def list_tools(self):
        return [tool for tool in await self.client.list_tools() if tool.name in self.allowed]

    @asynccontextmanager
    async def _invoke(self, operation, name):
        self.executed.append(name)
        started = datetime.now(UTC)
        tick = time.perf_counter()
        status = "error"
        try:
            yield
            status = "success"
        finally:
            trace = stages.get()
            if trace is not None:
                trace.append(
                    {
                        "component": "mcp",
                        "operation": operation,
                        "status": status,
                        "tools": [name],
                        "ms": int((time.perf_counter() - tick) * 1000),
                        "started_at": started.isoformat(),
                        "finished_at": datetime.now(UTC).isoformat(),
                        "error_code": "tool_unavailable" if status == "error" else None,
                    }
                )

    async def call_tool(self, name, arguments):
        if name == "add_reminder" or name not in {tool.name for tool in await self.list_tools()}:
            raise MCPError("Операция недоступна специалисту.")
        async with self._invoke("call_tool", name):
            data = await self.client.call_tool(name, arguments)
            if name == "get_weather":
                self.weather_data = data
            return data

    async def read_resource(self, uri):
        if uri not in self.allowed or uri not in await self.client.list_resources():
            raise MCPError("Ресурс недоступен специалисту.")
        async with self._invoke("read_resource", uri):
            return await self.client.read_resource(uri)
