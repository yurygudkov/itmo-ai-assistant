import argparse
import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from app.agent.agent import Agent
from app.config import Settings
from app.llm.client import LLMClient
from app.mcp_client.client import MCPClient, MCPError, MCPTool
from app.prompts import Mode, get_prompt

ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = ROOT / "docs" / "evaluation" / "lab2-routing.json"

TEMPERATURE = 0.3


def default_result_path():
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return ROOT / "docs" / "evaluation" / f"lab2-results-final-{timestamp}.json"


def classify_text(text):
    text = text.lower()

    clarification_markers = (
        "?",
        "уточни",
        "укажи",
        "во сколько",
        "в какое время",
        "котором часу",
        "точное время",
        "конкретное время",
    )

    if any(marker in text for marker in clarification_markers):
        return "clarify"

    return "respond"


def normalize_text(value):
    return " ".join(value.strip().casefold().split())


def compare_arguments(actual, expected):
    if not isinstance(actual, dict):
        return False

    if set(actual) != set(expected):
        return False

    for key, expected_value in expected.items():
        actual_value = actual[key]

        if not isinstance(actual_value, str):
            return False

        if key == "remind_at":
            try:
                actual_date = datetime.fromisoformat(actual_value)

                expected_date = datetime.fromisoformat(expected_value)

                if actual_date.tzinfo is None:
                    return False

                if actual_date != expected_date:
                    return False

            except ValueError:
                return False

        else:
            if normalize_text(actual_value) != normalize_text(expected_value):
                return False

    return True


async def evaluate_case(
    llm_client,
    tools: list[MCPTool],
    case,
    now: datetime,
    timezone_name: str,
):
    started = perf_counter()

    class RecordingLLM:
        def __init__(self, client):
            self._client = client
            self.first_tool_calls = None

        async def generate_with_tools(self, **kwargs):
            response = await self._client.generate_with_tools(**kwargs)
            if self.first_tool_calls is None:
                self.first_tool_calls = response.choices[0].message.tool_calls or []
            return response

        async def generate(self, **kwargs):
            return await self._client.generate(**kwargs)

    class EvaluationMCP:
        def __init__(self, discovered_tools):
            self._tools = {tool.name: tool for tool in discovered_tools}

        async def list_tools(self):
            return list(self._tools.values())

        async def call_tool(self, name, arguments):
            tool = self._tools.get(name)
            if tool is None:
                raise MCPError("Инструмент недоступен.")
            try:
                Draft202012Validator(tool.input_schema).validate(arguments)
            except ValidationError:
                raise MCPError("Некорректные аргументы инструмента.") from None
            if set(arguments) - set(tool.input_schema.get("properties", {})):
                raise MCPError("Переданы лишние аргументы.")
            data = {"status": "ok"}
            if tool.output_schema is None:
                raise MCPError("Отсутствует схема результата.")
            try:
                Draft202012Validator(tool.output_schema).validate(data)
            except ValidationError:
                raise MCPError("Некорректный тестовый результат инструмента.") from None
            return data

    class EvaluationPendingActions:
        async def create(self, **_):
            return SimpleNamespace(id="evaluation-only")

    recording_llm = RecordingLLM(llm_client)
    agent = Agent(
        llm=recording_llm,
        mcp=EvaluationMCP(tools),
        pending_actions=EvaluationPendingActions(),
    )
    result = await agent.generate(
        user_id=1,
        messages=[
            {"role": "system", "content": get_prompt(Mode.STUDY)},
            {"role": "user", "content": case["query"]},
        ],
        temperature=TEMPERATURE,
        timezone_name=timezone_name,
        timezone_configured=True,
        now=now,
    )

    text = result.text

    actual_arguments = {}
    actual_action = "respond"

    calls = recording_llm.first_tool_calls or []

    if len(calls) == 1:
        call = calls[0]

        actual_action = call.function.name

        try:
            actual_arguments = json.loads(call.function.arguments)

        except (ValueError, TypeError):
            actual_arguments = None

    elif len(calls) > 1:
        actual_action = "multiple_tools"

    else:
        actual_action = classify_text(text)

    expected_action = case["expected_action"]

    expected_arguments = case["expected_arguments"]

    action_correct = actual_action == expected_action

    arguments_correct = action_correct and compare_arguments(
        actual_arguments,
        expected_arguments,
    )

    duration_ms = int((perf_counter() - started) * 1000)

    return {
        "id": case["id"],
        "query": case["query"],
        "expected_action": expected_action,
        "actual_action": actual_action,
        "expected_arguments": expected_arguments,
        "actual_arguments": actual_arguments,
        "action_correct": action_correct,
        "arguments_correct": arguments_correct,
        "response": text,
        "agent_status": result.status,
        "used_tools": list(result.used_tools),
        "duration_ms": duration_ms,
    }


def calculate_metrics(results):
    tool_names = {
        "get_weather",
        "get_schedule",
        "add_reminder",
    }

    tool_cases = [result for result in results if result["expected_action"] in tool_names]

    correct_actions = sum(result["action_correct"] for result in results)

    correct_arguments = sum(result["arguments_correct"] for result in tool_cases)

    action_accuracy = correct_actions / len(results)

    arguments_accuracy = correct_arguments / len(tool_cases)

    return {
        "total_cases": len(results),
        "correct_actions": correct_actions,
        "action_accuracy": action_accuracy,
        "tool_cases": len(tool_cases),
        "correct_arguments": correct_arguments,
        "arguments_accuracy": arguments_accuracy,
        "passed": (correct_actions >= 10 and correct_arguments >= 8),
    }


async def main():
    parser = argparse.ArgumentParser(description="Оценка маршрутизации агента Lab 2")
    parser.add_argument(
        "--output",
        type=Path,
        help="Путь к новому JSON-файлу результата (по умолчанию создаётся отдельный файл).",
    )
    args = parser.parse_args()

    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8-sig"))

    evaluation_context = dataset["evaluation_context"]

    timezone_name = evaluation_context["timezone"]

    now = datetime.fromisoformat(evaluation_context["now"]).astimezone(ZoneInfo(timezone_name))

    settings = Settings.load()

    llm = LLMClient(settings)

    mcp = MCPClient()

    results = []

    try:
        discovered_tools = await mcp.list_tools()
        if not discovered_tools:
            raise RuntimeError("MCP-инструменты не найдены.")

        print("Lab2 routing evaluation")
        print(f"Model: {settings.llm_model}")
        print(f"Temperature: {TEMPERATURE}")
        print(f"Evaluation context time: {now.isoformat()}")
        print()

        for case in dataset["cases"]:
            print(f"Case: {case['id']}")

            result = await evaluate_case(
                llm,
                discovered_tools,
                case,
                now,
                timezone_name,
            )

            results.append(result)

            print(
                "Expected:",
                result["expected_action"],
            )

            print(
                "Actual:",
                result["actual_action"],
            )

            print(
                "Expected arguments:",
                result["expected_arguments"],
            )

            print(
                "Actual arguments:",
                result["actual_arguments"],
            )

            print(
                "Action correct:",
                result["action_correct"],
            )

            print(
                "Arguments correct:",
                result["arguments_correct"],
            )

            print(
                "Duration:",
                result["duration_ms"],
                "ms",
            )

            print("-" * 50)

        metrics = calculate_metrics(results)

        result_path = (args.output or default_result_path()).resolve()
        if result_path.exists():
            raise FileExistsError(f"Файл результата уже существует: {result_path}")
        result_path.parent.mkdir(parents=True, exist_ok=True)

        report = {
            "model": settings.llm_model,
            "temperature": TEMPERATURE,
            "generated_at": datetime.now(UTC).isoformat(),
            "evaluation_context": evaluation_context,
            "metrics": metrics,
            "results": results,
        }

        result_path.write_text(
            json.dumps(
                report,
                ensure_ascii=False,
                indent=4,
            ),
            encoding="utf-8",
        )

        print()
        print("FINAL RESULTS")

        print(f"Actions: {metrics['correct_actions']}/{metrics['total_cases']}")

        print(f"Action accuracy: {metrics['action_accuracy']:.2%}")

        print(f"Arguments: {metrics['correct_arguments']}/{metrics['tool_cases']}")

        print(f"Arguments accuracy: {metrics['arguments_accuracy']:.2%}")

        print(
            "Evaluation passed:",
            metrics["passed"],
        )

        print(
            "Report saved:",
            result_path,
        )

    finally:
        await llm.close()


if __name__ == "__main__":
    asyncio.run(main())
