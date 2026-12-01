import asyncio
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

PROJECT_ROOT = Path(__file__).resolve().parents[1]


async def test_independent_mcp_client_discovers_server_and_rejects_reminder():
    parameters = StdioServerParameters(
        command=sys.executable,
        args=["-m", "app.mcp_server.server"],
        cwd=str(PROJECT_ROOT),
    )

    async with asyncio.timeout(30):
        async with stdio_client(parameters) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()

                tools = await session.list_tools()
                resources = await session.list_resources()

                assert {tool.name for tool in tools.tools} == {
                    "search_materials",
                    "get_schedule",
                    "get_weather",
                    "add_reminder",
                }
                assert next(
                    tool.description for tool in tools.tools if tool.name == "search_materials"
                )
                assert all(tool.input_schema for tool in tools.tools)
                assert all(tool.output_schema for tool in tools.tools)
                reminder_tool = next(tool for tool in tools.tools if tool.name == "add_reminder")
                assert reminder_tool.input_schema["required"] == ["text", "remind_at"]
                assert set(reminder_tool.input_schema["properties"]) == {
                    "text",
                    "remind_at",
                }
                assert {str(resource.uri) for resource in resources.resources} == {
                    "materials://catalog",
                    "schedule://current-week",
                }

                catalog = await session.read_resource("materials://catalog")
                assert "reliability" in catalog.contents[0].text

                result = await session.call_tool(
                    "add_reminder",
                    arguments={
                        "text": "Проверить лабораторную",
                        "remind_at": "2099-12-01T10:00:00+03:00",
                    },
                )

                assert result.is_error is True
