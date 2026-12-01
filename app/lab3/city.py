import aiohttp
from pydantic import BaseModel, Field

from app.mcp_server.weather import GEOCODING_URL


class City(BaseModel):
    name: str
    region: str
    country: str
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)


async def city_candidates(query: str) -> list[City]:
    name, *qualifiers = (part.strip() for part in query.split(","))
    if not name or len(query) > 100:
        return []
    timeout = aiohttp.ClientTimeout(total=12)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.get(
            GEOCODING_URL, params={"name": name, "count": 10, "language": "ru"}
        ) as response:
            response.raise_for_status()
            payload = await response.json()
    cities = {}
    for item in payload.get("results", []):
        fields = {
            str(item.get(key, "")).casefold() for key in ("country", "admin1", "country_code")
        }
        if any(value.casefold() not in fields for value in qualifiers):
            continue
        city = City(
            name=item["name"],
            region=item.get("admin1", ""),
            country=item.get("country", ""),
            latitude=item["latitude"],
            longitude=item["longitude"],
        )
        cities.setdefault((city.name, city.region, city.country), city)
    return list(cities.values())[:6]
