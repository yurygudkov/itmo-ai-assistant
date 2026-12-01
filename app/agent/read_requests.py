import re

WEATHER_REQUEST = re.compile(
    r"(?:\b(?:погод[ауеы]|температур[ауы]|зонт)\b.{0,80}\b(?:сейчас|сегодня|в|во)\b"
    r"|\b(?:сейчас|сегодня|какая|покажи|скажи|узнай|провер[ьим]).{0,35}\bпогод[ауеы]\b"
    r"|\bсколько\s+(?:сейчас\s+)?градусов\b)",
    re.I,
)
SCHEDULE_REQUEST = re.compile(
    r"(?:\b(?:покажи|дай|посмотри|найди|мо[её])\b.{0,35}\bрасписани[ея]\b"
    r"|\bрасписани[ея]\s+на\b|\b(?:какие|есть|будут|когда|сколько)\b"
    r".{0,45}\b(?:пары|пар|занятия|занятий)\b)",
    re.I,
)
CHOICE_HEADER = "Найдено несколько городов. Уточните страну или регион."


def weather_followup(messages, query: str) -> str | None:
    if WEATHER_REQUEST.search(query) or SCHEDULE_REQUEST.search(query) or len(messages) < 2:
        return None
    previous = messages[-2]
    content = previous.get("content")
    if previous["role"] != "assistant" or not isinstance(content, str):
        return None
    if not content.startswith(CHOICE_HEADER + "\n"):
        return None
    options = content.splitlines()[1:]
    if not options:
        return None
    choice = query.strip().rstrip(".")
    for option in options:
        number, _, location = option.partition(". ")
        if choice == number or choice.casefold() == location.casefold():
            return location
    if not re.fullmatch(r"[\w -]+(?:,\s*[\w -]+){0,2}", choice) or len(choice) > 65:
        return None
    qualifier = re.match(r"^(?:штат|страна|регион)\s+(.+)$", choice, re.I)
    if qualifier:
        choice = qualifier[1]
    locations = [option.partition(". ")[2] for option in options]
    cities = {location.split(",")[0].casefold() for location in locations}
    if "," in choice and choice.split(",")[0].casefold() in cities:
        return choice
    matching = [
        location
        for location in locations
        if choice.casefold() in location.casefold().split(", ")[1:]
    ]
    if len(matching) == 1:
        return matching[0]
    city = locations[0].split(",")[0]
    return f"{city}, {choice}" if city and (matching or qualifier) else None


def explicit_weather_city(query: str) -> str | None:
    match = re.search(
        r"\bгород(?:е)?\s+([A-Za-zА-ЯЁ][A-Za-zА-ЯЁа-яё0-9 -]*?)(?=\s*[,?.!]|$)",
        query,
        re.I,
    )
    return match[1].strip() if match else None


def preserve_weather_location(arguments: dict, query: str) -> None:
    city = arguments.get("city")
    if not isinstance(city, str):
        return
    if explicit := explicit_weather_city(query):
        city = explicit
    qualifier = re.search(
        r"(?:,\s*(?:(?:страна|штат|регион)\s+)?|столица\s+)"
        r"([А-ЯЁA-Z][а-яёa-z-]+(?:[ -][А-ЯЁA-Z][а-яёa-z-]+)*)",
        query,
    )
    if qualifier:
        place = {"Грузии": "Грузия", "России": "Россия"}.get(qualifier[1], qualifier[1])
        if place.casefold() not in [part.strip().casefold() for part in city.split(",")[1:]]:
            city = f"{city}, {place}"
    arguments["city"] = city


def format_read_result(name: str, result: dict) -> str:
    if result.get("status") == "ambiguous":
        options = dict.fromkeys(
            ", ".join(dict.fromkeys(filter(None, (item["city"], item["region"], item["country"]))))
            for item in result.get("candidates", [])
        )
        return "\n".join([CHOICE_HEADER, *(f"{i}. {item}" for i, item in enumerate(options, 1))])
    if result.get("status") != "ok":
        return result.get("message") or "Данные инструмента недоступны."
    if name == "get_weather":
        if result.get("temperature") is None:
            return "Сервис погоды не вернул температуру."
        location = ", ".join(filter(None, (result.get("city"), result.get("country"))))
        details = [
            f"{result['temperature']} {result.get('temperature_unit') or '°C'}",
            result.get("condition"),
        ]
        if result.get("wind_speed") is not None:
            details.append(
                f"ветер {result['wind_speed']} {result.get('wind_speed_unit') or ''}".strip()
            )
        weather = ", ".join(filter(None, details))
        return f"{location}: {weather}" if location else weather

    lessons = result.get("lessons", [])
    date = result.get("date") or "Выбранная дата"
    lines = [
        f"{item['start']}–{item['end']} {item['title']} ({item['location']})" for item in lessons
    ]
    return "\n".join([date, *(lines or ["Занятий нет."])])
