import json
from datetime import date

from app.mcp_server.schedule import (
    get_schedule,
    get_week_schedule,
    load_schedule,
)


def test_schedule_existing_date():
    result = get_schedule("2026-12-01")

    assert result["status"] == "ok"
    assert result["count"] == 2
    assert len(result["lessons"]) == 2
    assert {"start", "end", "title", "location"} <= result["lessons"][0].keys()


def test_schedule_weekend():
    result = get_schedule("2026-12-06")

    assert result["status"] == "ok"
    assert result["count"] == 0
    assert result["lessons"] == []


def test_schedule_outside_range():
    result = get_schedule("2027-01-01")

    assert result["status"] == "unavailable"


def test_schedule_before_range():
    result = get_schedule("2026-11-29")

    assert result["status"] == "unavailable"


def test_schedule_invalid_format():
    result = get_schedule("01.12.2026")

    assert result["status"] == "error"


def test_schedule_invalid_date():
    result = get_schedule("2026-02-30")

    assert result["status"] == "error"


def test_schedule_empty_date():
    result = get_schedule("")

    assert result["status"] == "error"


def test_schedule_sorted_by_start():
    result = get_schedule("2026-12-01")

    times = [lesson["start"] for lesson in result["lessons"]]

    assert times == sorted(times)


def test_schedule_first_available_day():
    result = get_schedule("2026-11-30")

    assert result["status"] == "ok"


def test_schedule_last_available_day():
    result = get_schedule("2026-12-13")

    assert result["status"] == "ok"


def test_week_schedule_boundaries():
    result = get_week_schedule(date(2026, 12, 2))

    assert result["week_start"] == "2026-11-30"
    assert result["week_end"] == "2026-12-06"


def test_week_schedule_seven_days():
    result = get_week_schedule(date(2026, 12, 2))

    assert len(result["days"]) == 7


def test_week_schedule_timezone():
    result = get_week_schedule(date(2026, 12, 2))

    assert result["timezone"] == "Europe/Moscow"


def test_week_schedule_total_lessons():
    result = get_week_schedule(date(2026, 12, 2))

    count = sum(day["count"] for day in result["days"])

    assert count == 7


def test_schedule_source_is_configurable(monkeypatch, tmp_path):
    source = tmp_path / "schedule.json"
    expected = {
        "valid_from": "2026-12-01",
        "valid_to": "2026-12-01",
        "timezone": "Europe/Moscow",
        "lessons": [],
    }
    source.write_text(json.dumps(expected), encoding="utf-8")
    monkeypatch.setenv("SCHEDULE_PATH", str(source))

    assert load_schedule() == expected
