from datetime import datetime, timedelta

WEEKDAYS = (
    "понедельник",
    "вторник",
    "среда",
    "четверг",
    "пятница",
    "суббота",
    "воскресенье",
)


def build_calendar(now: datetime) -> str:
    lines = [
        "Календарь ближайших 14 дней:",
    ]

    for offset in range(14):
        day = now.date() + timedelta(days=offset)

        weekday = WEEKDAYS[day.weekday()]

        lines.append(f"{day.isoformat()} — {weekday}")

    return "\n".join(lines)
