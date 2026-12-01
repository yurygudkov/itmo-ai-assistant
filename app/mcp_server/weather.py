import aiohttp

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"

WEATHER_URL = "https://api.open-meteo.com/v1/forecast"

WEATHER_TIMEOUT = 15


def describe_weather(code: int) -> str:
    if code == 0:
        return "Ясно"

    if code == 1:
        return "Преимущественно ясно"

    if code == 2:
        return "Переменная облачность"

    if code == 3:
        return "Пасмурно"

    if code in (45, 48):
        return "Туман"

    if code in (51, 53, 55):
        return "Морось"

    if code in (56, 57):
        return "Ледяная морось"

    if code in (61, 63, 65):
        return "Дождь"

    if code in (66, 67):
        return "Ледяной дождь"

    if code in (71, 73, 75, 77):
        return "Снег"

    if code in (80, 81, 82):
        return "Ливень"

    if code in (85, 86):
        return "Снежный ливень"

    if code in (95, 96, 99):
        return "Гроза"

    return "Неизвестные погодные условия"


async def get_weather(city: str) -> dict:
    city = city.strip()

    if not city or len(city) > 100:
        return {
            "status": "error",
            "message": "Укажите корректное название города.",
        }

    name, *qualifiers = [part.strip().casefold() for part in city.split(",")]
    timeout = aiohttp.ClientTimeout(total=WEATHER_TIMEOUT)

    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(
                GEOCODING_URL,
                params={
                    "name": city.split(",")[0].strip(),
                    "count": 10,
                    "language": "ru",
                    "format": "json",
                },
            ) as response:
                response.raise_for_status()
                locations = await response.json()

            results = locations.get("results", [])

            results = [
                row
                for row in results
                if all(
                    q
                    in {
                        str(row.get(k, "")).casefold()
                        for k in ("admin1", "country", "country_code")
                    }
                    for q in qualifiers
                )
            ]
            if not results:
                return {
                    "status": "not_found",
                    "message": "Город не найден.",
                }

            exact_matches = [
                location for location in results if location["name"].casefold() == name
            ]

            candidates = exact_matches or results

            capitals = [row for row in candidates if row.get("feature_code") == "PPLC"]
            if len(capitals) == 1 and exact_matches:
                candidates = capitals
            if len(candidates) > 1:
                return {
                    "status": "ambiguous",
                    "message": ("Найдено несколько городов. Уточните страну или регион."),
                    "candidates": [
                        {
                            "city": location["name"],
                            "country": location.get("country", ""),
                            "region": location.get("admin1", ""),
                        }
                        for location in candidates
                    ],
                }

            location = candidates[0]

            async with session.get(
                WEATHER_URL,
                params={
                    "latitude": location["latitude"],
                    "longitude": location["longitude"],
                    "current": ("temperature_2m,weather_code,wind_speed_10m"),
                    "temperature_unit": "celsius",
                    "wind_speed_unit": "kmh",
                    "timezone": "auto",
                },
            ) as response:
                response.raise_for_status()
                weather = await response.json()

        current = weather["current"]

        return {
            "status": "ok",
            "city": location["name"],
            "country": location.get("country", ""),
            "temperature": current["temperature_2m"],
            "temperature_unit": "°C",
            "condition": describe_weather(current["weather_code"]),
            "wind_speed": current["wind_speed_10m"],
            "wind_speed_unit": "km/h",
            "time": current["time"],
            "timezone": weather["timezone"],
            "source": "Open-Meteo",
        }

    except TimeoutError:
        return {
            "status": "error",
            "message": ("Превышено время ожидания сервиса погоды."),
        }

    except (
        aiohttp.ClientError,
        KeyError,
        TypeError,
        ValueError,
    ):
        return {
            "status": "error",
            "message": "Сервис погоды временно недоступен.",
        }
