from datetime import datetime

from app.agent.calendar import build_calendar


def test_calendar_weekdays():
    now = datetime.fromisoformat("2026-10-12T09:00:00+03:00")

    result = build_calendar(now)

    assert "2026-10-12 — понедельник" in result
    assert "2026-10-16 — пятница" in result
    assert "2026-10-18 — воскресенье" in result


def test_calendar_length():
    now = datetime.fromisoformat("2026-10-12T09:00:00+03:00")

    result = build_calendar(now)

    assert len(result.splitlines()) == 15


def test_calendar_month_boundary():
    now = datetime.fromisoformat("2026-11-30T09:00:00+03:00")

    result = build_calendar(now)

    assert "2026-11-30 — понедельник" in result
    assert "2026-12-01 — вторник" in result


def test_calendar_year_boundary():
    now = datetime.fromisoformat("2026-12-31T09:00:00+03:00")

    result = build_calendar(now)

    assert "2026-12-31 — четверг" in result
    assert "2027-01-01 — пятница" in result
