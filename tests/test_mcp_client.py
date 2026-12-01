from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.mcp_client.client import MCPClient, MCPError


@pytest.fixture
def client_and_session(monkeypatch):
    client = MCPClient()
    session = AsyncMock()

    tool = SimpleNamespace(
        name="get_schedule",
        description="Получить расписание",
        input_schema={
            "type": "object",
            "properties": {
                "date": {
                    "type": "string",
                },
            },
            "required": ["date"],
        },
        output_schema={
            "type": "object",
            "properties": {
                "status": {
                    "type": "string",
                },
            },
            "required": ["status"],
        },
    )

    session.list_tools.return_value = SimpleNamespace(
        tools=[tool],
    )

    session.call_tool.return_value = SimpleNamespace(
        is_error=False,
        structured_content={
            "status": "ok",
        },
    )

    @asynccontextmanager
    async def fake_session():
        yield session

    monkeypatch.setattr(
        client,
        "_session",
        fake_session,
    )

    return client, session


async def test_list_tools(client_and_session):
    client, session = client_and_session

    tools = await client.list_tools()

    assert len(tools) == 1
    assert tools[0].name == "get_schedule"


async def test_call_tool_success(client_and_session):
    client, session = client_and_session

    result = await client.call_tool(
        "get_schedule",
        {"date": "2026-12-01"},
    )

    assert result["status"] == "ok"

    session.call_tool.assert_awaited_once_with(
        "get_schedule",
        arguments={"date": "2026-12-01"},
    )


async def test_unknown_tool(client_and_session):
    client, session = client_and_session

    with pytest.raises(MCPError):
        await client.call_tool(
            "unknown_tool",
            {},
        )

    session.call_tool.assert_not_awaited()


async def test_direct_reminder_forbidden(
    client_and_session,
):
    client, session = client_and_session

    with pytest.raises(MCPError):
        await client.call_tool(
            "add_reminder",
            {
                "user_id": 1,
                "action_id": "test",
            },
        )

    session.call_tool.assert_not_awaited()


async def test_confirmed_reminder_sends_schema_arguments_and_trusted_context(
    client_and_session,
):
    client, session = client_and_session
    session.list_tools.return_value = SimpleNamespace(
        tools=[
            SimpleNamespace(
                name="add_reminder",
                input_schema={
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "remind_at": {"type": "string", "format": "date-time"},
                    },
                    "required": ["text", "remind_at"],
                },
                output_schema={
                    "type": "object",
                    "properties": {"status": {"type": "string"}},
                },
            ),
        ],
    )

    result = await client.add_confirmed_reminder(
        user_id=17,
        action_id="action-123",
        text="Проверить лабораторную",
        remind_at="2099-12-01T10:00:00+03:00",
    )

    assert result["status"] == "ok"
    call = session.call_tool.await_args
    assert call.args == ("add_reminder",)
    assert call.kwargs["arguments"] == {
        "text": "Проверить лабораторную",
        "remind_at": "2099-12-01T10:00:00+03:00",
    }
    assert call.kwargs["meta"]


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"date": 123},
        {
            "date": "2026-12-01",
            "extra": True,
        },
    ],
)
async def test_invalid_arguments(
    client_and_session,
    arguments,
):
    client, session = client_and_session

    with pytest.raises(MCPError):
        await client.call_tool(
            "get_schedule",
            arguments,
        )

    session.call_tool.assert_not_awaited()


async def test_unavailable_tool(client_and_session):
    client, session = client_and_session

    session.list_tools.return_value = SimpleNamespace(
        tools=[],
    )

    with pytest.raises(MCPError):
        await client.call_tool(
            "get_schedule",
            {"date": "2026-12-01"},
        )


async def test_tool_execution_error(
    client_and_session,
):
    client, session = client_and_session

    session.call_tool.return_value.is_error = True

    with pytest.raises(MCPError):
        await client.call_tool(
            "get_schedule",
            {"date": "2026-12-01"},
        )


@pytest.mark.parametrize(
    "data",
    [
        None,
        [],
        {},
        {"status": 123},
    ],
)
async def test_invalid_tool_result(
    client_and_session,
    data,
):
    client, session = client_and_session

    session.call_tool.return_value.structured_content = data

    with pytest.raises(MCPError):
        await client.call_tool(
            "get_schedule",
            {"date": "2026-12-01"},
        )


async def test_list_resources(client_and_session):
    client, session = client_and_session

    session.list_resources.return_value = SimpleNamespace(
        resources=[
            SimpleNamespace(
                uri="schedule://current-week",
            ),
            SimpleNamespace(
                uri="unknown://resource",
            ),
        ],
    )

    result = await client.list_resources()

    assert result == ["schedule://current-week"]


async def test_read_resource(client_and_session):
    client, session = client_and_session

    session.read_resource.return_value = SimpleNamespace(
        contents=[
            SimpleNamespace(
                text='{"days": []}',
            ),
        ],
    )

    result = await client.read_resource("schedule://current-week")

    assert result == {"days": []}


async def test_unknown_resource(client_and_session):
    client, session = client_and_session

    with pytest.raises(MCPError):
        await client.read_resource("unknown://resource")

    session.read_resource.assert_not_awaited()


async def test_invalid_resource_json(
    client_and_session,
):
    client, session = client_and_session

    session.read_resource.return_value = SimpleNamespace(
        contents=[
            SimpleNamespace(text="invalid JSON"),
        ],
    )

    with pytest.raises(MCPError):
        await client.read_resource("schedule://current-week")


async def test_empty_resource(client_and_session):
    client, session = client_and_session

    session.read_resource.return_value = SimpleNamespace(
        contents=[],
    )

    with pytest.raises(MCPError):
        await client.read_resource("schedule://current-week")
