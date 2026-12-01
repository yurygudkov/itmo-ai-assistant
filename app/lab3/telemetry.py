from contextvars import ContextVar
from datetime import UTC, datetime

stages: ContextVar[list[dict] | None] = ContextVar("lab3_stages", default=None)


def record_llm(model, started, duration, response, success):
    current = stages.get()
    if current is None:
        return
    usage = getattr(response, "usage", None)
    current.append(
        {
            "component": "llm",
            "operation": "completion",
            "status": "success" if success else "error",
            "model": model,
            "input_tokens": getattr(usage, "prompt_tokens", None),
            "output_tokens": getattr(usage, "completion_tokens", None),
            "started_at": started.isoformat(),
            "finished_at": datetime.now(UTC).isoformat(),
            "ms": int(duration * 1000),
            "tools": [],
        }
    )
