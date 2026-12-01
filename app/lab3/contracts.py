from datetime import datetime
from typing import Literal
from uuid import UUID
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator

Target = Literal["schedule", "knowledge", "lifestyle", "clarify"]


class RouteDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target: Target
    reason: str = Field(min_length=1, max_length=300)
    confidence: float = Field(ge=0, le=1)


class SpecialistRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    request_id: UUID
    trace_id: UUID
    actor_id: int = Field(gt=0)
    text: str = Field(min_length=1, max_length=4096)
    operation: Literal["interactive", "briefing"]
    now: AwareDatetime
    timezone: str

    @field_validator("timezone")
    @classmethod
    def validate_zone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ValueError, ZoneInfoNotFoundError):
            raise ValueError("Invalid IANA timezone") from None
        return value


class SpecialistResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["success", "error", "pending_confirmation"]
    message: str = Field(min_length=1)
    confidence: float = Field(ge=0, le=1)
    tools: tuple[str, ...] = ()
    source_ids: tuple[str, ...] = ()
    pending_action_id: str | None = None
    error_code: Literal["unavailable", "invalid_result"] | None = None


def local_day(now: datetime, timezone: str):
    return now.astimezone(ZoneInfo(timezone)).date()
