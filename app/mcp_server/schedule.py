import json
from datetime import date, timedelta
from pathlib import Path

from app.config import Settings

SCHEDULE_PATH = Path(__file__).resolve().parent / "data" / "schedule.json"


def load_schedule() -> dict:
    configured_path = Settings.configured_schedule_path()
    schedule_path = configured_path or SCHEDULE_PATH

    with schedule_path.open(encoding="utf-8") as file:
        return json.load(file)


def get_schedule(target_date: str) -> dict:
    try:
        requested_date = date.fromisoformat(target_date)

        if requested_date.isoformat() != target_date:
            raise ValueError

    except ValueError:
        return {
            "status": "error",
            "message": "Укажите дату в формате YYYY-MM-DD.",
        }

    schedule = load_schedule()

    valid_from = date.fromisoformat(schedule["valid_from"])

    valid_to = date.fromisoformat(schedule["valid_to"])

    if not valid_from <= requested_date <= valid_to:
        return {
            "status": "unavailable",
            "date": target_date,
            "message": "Расписание на эту дату недоступно.",
            "valid_from": schedule["valid_from"],
            "valid_to": schedule["valid_to"],
        }

    source_lessons = [lesson for lesson in schedule["lessons"] if lesson["date"] == target_date]

    source_lessons.sort(key=lambda lesson: lesson["start"])
    lessons = [
        {
            **lesson,
            "title": lesson.get("title") or lesson.get("subject", ""),
            "location": lesson.get("location") or lesson.get("room", ""),
        }
        for lesson in source_lessons
    ]

    return {
        "status": "ok",
        "date": target_date,
        "timezone": schedule["timezone"],
        "lessons": lessons,
        "count": len(lessons),
    }


def get_week_schedule(reference_date: date) -> dict:
    monday = reference_date - timedelta(days=reference_date.weekday())

    sunday = monday + timedelta(days=6)

    days = [get_schedule((monday + timedelta(days=offset)).isoformat()) for offset in range(7)]

    return {
        "week_start": monday.isoformat(),
        "week_end": sunday.isoformat(),
        "timezone": load_schedule()["timezone"],
        "days": days,
    }
