import re
from datetime import UTC, datetime, timedelta

_INTERVAL = (
    r"через\s+(?P<count>\d{1,5}|один|одну|два|две|три|четыре)\s+"
    r"(?P<unit>минут(?:у|ы)?|час(?:а|ов)?)"
)
_PATTERNS = [
    re.compile(r"напомни(?:\s+мне)?\s+" + _INTERVAL + r"\s+(?P<body>.+)", re.I | re.S),
    re.compile(_INTERVAL + r"\s+напомни(?:\s+мне)?\s+(?P<body>.+)", re.I | re.S),
]
_NUMBERS = {"один": 1, "одну": 1, "две": 2, "два": 2, "три": 3, "четыре": 4}


def relative_reminder(text: str, now: datetime):
    for pattern in _PATTERNS:
        match = pattern.fullmatch(text.strip())
        if match:
            count = match["count"].lower()
            minutes = int(count) if count.isdigit() else _NUMBERS[count]
            if match["unit"].lower().startswith("час"):
                minutes *= 60
            due = (now.astimezone(UTC) + timedelta(minutes=minutes)).astimezone(now.tzinfo)
            return {"text": match["body"].strip().rstrip("."), "remind_at": due.isoformat()}
    return None
