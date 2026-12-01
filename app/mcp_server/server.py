from datetime import datetime
from typing import Annotated, Literal
from zoneinfo import ZoneInfo

from mcp.server.mcpserver import Context, MCPServer
from pydantic import BaseModel, Field

from app.mcp_server.materials import catalog, search
from app.mcp_server.reminders import ReminderArguments, ReminderResult, add_reminder
from app.mcp_server.schedule import get_schedule, get_week_schedule, load_schedule
from app.mcp_server.trusted_context import require_trusted_context
from app.mcp_server.weather import get_weather

server = MCPServer("student-assistant")


class Lesson(BaseModel):
    date: str
    start: str
    end: str
    title: str
    location: str
    subject: str | None = None
    type: str | None = None
    room: str | None = None


class ScheduleResult(BaseModel):
    status: Literal["ok", "error", "unavailable"]
    date: str | None = None
    timezone: str | None = None
    lessons: list[Lesson] = []
    count: int = 0
    message: str | None = None
    valid_from: str | None = None
    valid_to: str | None = None


class WeatherCandidate(BaseModel):
    city: str
    country: str
    region: str


class WeatherResult(BaseModel):
    status: Literal[
        "ok",
        "error",
        "not_found",
        "ambiguous",
    ]

    city: str | None = None
    country: str | None = None

    temperature: float | None = None
    temperature_unit: str | None = None

    condition: str | None = None

    wind_speed: float | None = None
    wind_speed_unit: str | None = None

    time: str | None = None
    timezone: str | None = None

    source: str | None = None
    message: str | None = None

    candidates: list[WeatherCandidate] = []


@server.tool(
    name="get_schedule",
    structured_output=True,
)
def schedule_tool(date: str) -> ScheduleResult:
    """
    Получить учебное расписание на конкретную дату.
    Дата передаётся в формате YYYY-MM-DD.
    """
    return ScheduleResult.model_validate(get_schedule(date))


@server.resource(
    "schedule://current-week",
    mime_type="application/json",
)
def current_week() -> dict:
    """
    Получить расписание текущей недели
    с понедельника по воскресенье.
    """
    schedule_timezone = ZoneInfo(load_schedule()["timezone"])
    today = datetime.now(schedule_timezone).date()

    return get_week_schedule(today)


@server.tool(
    name="get_weather",
    structured_output=True,
)
async def weather_tool(city: str) -> WeatherResult:
    """
    Получить текущую погоду в указанном городе.

    При неоднозначном названии города необходимо
    уточнить страну или регион.
    """
    return WeatherResult.model_validate(await get_weather(city))


@server.tool(
    name="add_reminder",
    structured_output=True,
)
async def reminder_tool(
    ctx: Context,
    text: Annotated[str, Field(min_length=1, max_length=500)],
    remind_at: datetime,
) -> ReminderResult:
    """
    Создать напоминание на основании ранее
    подтверждённого пользователем действия.

    Идентификаторы передаются доверенным
    контекстом приложения.
    """
    try:
        user_id, action_id = require_trusted_context(ctx)

    except PermissionError as error:
        raise ValueError(str(error)) from None

    arguments = ReminderArguments.model_validate(
        {
            "text": text,
            "remind_at": remind_at,
        },
    )

    return await add_reminder(
        user_id=user_id,
        action_id=action_id,
        text=arguments.text,
        remind_at=arguments.remind_at.isoformat(),
    )


server.tool(name="search_materials", structured_output=True)(search)
server.resource("materials://catalog", mime_type="application/json")(catalog)


if __name__ == "__main__":
    try:
        server.run(transport="stdio")

    except KeyboardInterrupt:
        pass
