from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest

from app.mcp_server.weather import (
    describe_weather,
    get_weather,
)


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        (0, "Ясно"),
        (1, "Преимущественно ясно"),
        (2, "Переменная облачность"),
        (3, "Пасмурно"),
        (45, "Туман"),
        (51, "Морось"),
        (56, "Ледяная морось"),
        (61, "Дождь"),
        (66, "Ледяной дождь"),
        (71, "Снег"),
        (80, "Ливень"),
        (85, "Снежный ливень"),
        (95, "Гроза"),
        (999, "Неизвестные погодные условия"),
    ],
)
def test_describe_weather(code, expected):
    assert describe_weather(code) == expected


def make_response(data):
    response = MagicMock()
    response.json = AsyncMock(return_value=data)

    context = MagicMock()
    context.__aenter__ = AsyncMock(return_value=response)
    context.__aexit__ = AsyncMock(return_value=False)

    return context


def make_session(*responses):
    session = MagicMock()
    session.get.side_effect = responses

    context = MagicMock()
    context.__aenter__ = AsyncMock(return_value=session)
    context.__aexit__ = AsyncMock(return_value=False)

    return context


@pytest.mark.parametrize(
    "city",
    ["", " ", "A" * 101],
)
async def test_invalid_city(city):
    result = await get_weather(city)

    assert result["status"] == "error"


async def test_city_not_found():
    session = make_session(make_response({"results": []}))

    with patch(
        "app.mcp_server.weather.aiohttp.ClientSession",
        return_value=session,
    ):
        result = await get_weather("UnknownCity")

    assert result["status"] == "not_found"


async def test_ambiguous_city():
    session = make_session(
        make_response(
            {
                "results": [
                    {
                        "name": "Москва",
                        "country": "Россия",
                        "admin1": "Москва",
                    },
                    {
                        "name": "Москва",
                        "country": "США",
                        "admin1": "Айдахо",
                    },
                ],
            }
        )
    )

    with patch(
        "app.mcp_server.weather.aiohttp.ClientSession",
        return_value=session,
    ):
        result = await get_weather("Москва")

    assert result["status"] == "ambiguous"
    assert len(result["candidates"]) == 2


async def test_weather_success():
    session = make_session(
        make_response(
            {
                "results": [
                    {
                        "name": "Санкт-Петербург",
                        "country": "Россия",
                        "latitude": 59.93,
                        "longitude": 30.31,
                    },
                ],
            }
        ),
        make_response(
            {
                "timezone": "Europe/Moscow",
                "current": {
                    "temperature_2m": -2.0,
                    "weather_code": 3,
                    "wind_speed_10m": 14.0,
                    "time": "2026-11-30T18:30",
                },
            }
        ),
    )

    with patch(
        "app.mcp_server.weather.aiohttp.ClientSession",
        return_value=session,
    ):
        result = await get_weather("Санкт-Петербург")

    assert result["status"] == "ok"
    assert result["temperature"] == -2.0
    assert result["condition"] == "Пасмурно"
    assert result["wind_speed"] == 14.0
    assert result["source"] == "Open-Meteo"


async def test_weather_network_error():
    with patch(
        "app.mcp_server.weather.aiohttp.ClientSession",
        side_effect=aiohttp.ClientError(),
    ):
        result = await get_weather("Москва")

    assert result["status"] == "error"


async def test_weather_timeout():
    with patch(
        "app.mcp_server.weather.aiohttp.ClientSession",
        side_effect=TimeoutError(),
    ):
        result = await get_weather("Москва")

    assert result["status"] == "error"
    assert "время ожидания" in result["message"]
