import json
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

import pytest

from app.mcp_client.client import MCPTool
from scripts.evaluate_lab2 import evaluate_case


def make_response(text=None, calls=None):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=text,
                    tool_calls=calls,
                ),
            ),
        ],
    )


def make_call(name, arguments):
    return SimpleNamespace(
        id="call_1",
        type="function",
        function=SimpleNamespace(
            name=name,
            arguments=json.dumps(arguments),
        ),
    )


@pytest.mark.asyncio
async def test_evaluator_uses_agent_with_fixed_evaluation_time():
    llm = AsyncMock()
    llm.generate_with_tools.side_effect = [
        make_response(
            calls=[
                make_call(
                    "add_reminder",
                    {
                        "text": "Отправить отчёт",
                        "remind_at": "2026-10-13T18:30:00+03:00",
                    },
                ),
            ],
        ),
    ]
    tools = [
        MCPTool(
            name="add_reminder",
            description="Подготовить напоминание",
            input_schema={"type": "object", "properties": {}},
            output_schema={"type": "object", "properties": {"status": {"type": "string"}}},
        ),
    ]
    now = datetime.fromisoformat("2026-10-12T09:00:00+03:00").astimezone(
        ZoneInfo("Europe/Moscow"),
    )

    result = await evaluate_case(
        llm,
        tools,
        {
            "id": "reminder_test",
            "query": "Напомни завтра в 18:30 отправить отчёт.",
            "expected_action": "add_reminder",
            "expected_arguments": {
                "text": "Отправить отчёт",
                "remind_at": "2026-10-13T18:30:00+03:00",
            },
        },
        now,
        "Europe/Moscow",
    )

    assert result["actual_action"] == "add_reminder"
    assert result["action_correct"] is True
    assert result["arguments_correct"] is True
    assert result["agent_status"] == "pending_confirmation"
