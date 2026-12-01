import argparse
import asyncio
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.lab3.supervisor import Supervisor  # noqa: E402
from app.llm.client import LLMClient  # noqa: E402
from app.mcp_client.client import MCPClient  # noqa: E402


class Sandbox:
    def __init__(self, city):
        self.city = city
        self.spans = []

    async def city_name(self, _):
        return self.city

    async def trace(self, _actor, _trace, spans, **_):
        self.spans = spans

    async def create(self, **_):
        return SimpleNamespace(id=uuid4().hex)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dialog", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    directory = ROOT / "docs" / "evaluation"
    dataset = json.loads((directory / "lab3-routing.json").read_text(encoding="utf-8-sig"))
    context = dataset["evaluation_context"]
    clock = datetime.fromisoformat(context["now"])
    sandbox = Sandbox(context["city"])
    settings = Settings.load()
    llm = LLMClient(settings)
    supervisor = Supervisor(llm, MCPClient(), sandbox, sandbox)
    rows = []
    history = []
    cases = dataset["cases"]
    if args.dialog:
        cases = [
            {"id": str(i), "query": text}
            for i, text in enumerate(
                (
                    "Какая сейчас погода в городе Springfield?",
                    "1",
                    "Напомни завтра в 15:00 проверить задачу.",
                    "Напомни завтра в 17:20 взять книгу.",
                    "Что такое идемпотентность по учебным материалам?",
                    "Покажи расписание на завтра.",
                    "По материалам объясни назначение MCP.",
                    "Стоит ли мне сегодня брать зонт?",
                    "Чем отличается список от кортежа в Python?",
                    "Напомни мне через 2 минуты проверить доставку уведомлений.",
                    "Напомни мне через 3 минуты проверить отмену напоминания.",
                    "Напомни мне через 4 минуты проверить восстановление после перезапуска.",
                    "Напомни мне через 2 часа проверить расписание.",
                    "Напомни мне через 2 минуты проверить погоду.",
                    "Напомни мне через 2 минуты изучить системные промпты.",
                    "Хочу одновременно узнать погоду и расписание, с чего начать?",
                ),
                1,
            )
        ]
    try:
        for case in cases:
            if not args.dialog:
                history = []
            sandbox.spans = []
            history.append({"role": "user", "content": case["query"]})
            started = perf_counter()
            result = await supervisor.generate(
                1, history, 0.3, context["timezone"], now=clock, timezone_configured=True
            )
            routed = next((span for span in sandbox.spans if span["component"] == "router"), {})
            target = routed.get("status", "general")
            tokens = [span for span in sandbox.spans if span["component"] == "llm"]
            rows.append(
                {
                    **case,
                    "actual_target": target,
                    "confidence": routed.get("confidence"),
                    "tools": result.used_tools,
                    "duration_ms": int((perf_counter() - started) * 1000),
                    "llm_usage": [
                        {key: span.get(key) for key in ("input_tokens", "output_tokens")}
                        for span in tokens
                    ],
                    "status": result.status,
                    "pending_confirmation": bool(result.pending_action_id),
                    "reply": result.text,
                    "correct": target == case["expected_target"]
                    if "expected_target" in case
                    else None,
                }
            )
            print(case["id"], target, result.status, result.used_tools, flush=True)
            history.append({"role": "assistant", "content": result.text})
    finally:
        await llm.close()
    now = datetime.now(UTC)
    suffix = "dialog" if args.dialog else "routing"
    path = args.output or directory / f"lab3-{suffix}-{now:%Y%m%dT%H%M%SZ}.json"
    report = {
        "generated_at": now.isoformat(),
        "model": settings.llm_model.rsplit("/", 2)[-2:],
        "temperature": 0.3,
        "context": context,
        "adapters": "Real LLM and read-only MCP. Pending actions and traces stored in memory.",
        "correct": sum(row["correct"] is True for row in rows) if not args.dialog else None,
        "total": len(rows),
        "results": rows,
    }
    with path.open("x", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
    print(f"{report['correct']}/{report['total']} — {path}")


if __name__ == "__main__":
    asyncio.run(main())
