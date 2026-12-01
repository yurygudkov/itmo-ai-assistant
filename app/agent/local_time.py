from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo


class NonexistentLocalTimeError(ValueError):
    pass


class AmbiguousLocalTimeError(ValueError):
    pass


class UTCOffsetMismatchError(ValueError):
    pass


def resolve_local_time(
    value: datetime,
    timezone_name: str,
    preferred_offset: timedelta | None = None,
) -> datetime:
    if value.tzinfo is not None:
        raise ValueError("Ожидается локальное время без UTC-смещения.")

    timezone = ZoneInfo(timezone_name)

    valid_times: dict[datetime, datetime] = {}

    for fold in (0, 1):
        candidate = value.replace(
            tzinfo=timezone,
            fold=fold,
        )

        utc_time = candidate.astimezone(UTC)

        restored = utc_time.astimezone(timezone)

        if restored.replace(tzinfo=None) == value:
            valid_times[utc_time] = candidate

    if not valid_times:
        raise NonexistentLocalTimeError(
            "Указанное локальное время не существует из-за перевода часов. Укажите другое время."
        )

    if preferred_offset is not None:
        matching_times = {
            utc_time: candidate
            for utc_time, candidate in valid_times.items()
            if candidate.utcoffset() == preferred_offset
        }

        if not matching_times:
            raise UTCOffsetMismatchError(
                "Указанное UTC-смещение не соответствует часовому поясу "
                "для этого локального времени."
            )

        valid_times = matching_times

    if len(valid_times) > 1:
        raise AmbiguousLocalTimeError(
            "Указанное локальное время неоднозначно из-за перевода часов. Уточните UTC-смещение."
        )

    return next(iter(valid_times.values()))
