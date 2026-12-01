from datetime import datetime, timedelta

import pytest

from app.agent.local_time import (
    AmbiguousLocalTimeError,
    NonexistentLocalTimeError,
    resolve_local_time,
)


def test_normal_moscow_time():
    value = datetime(2026, 12, 1, 12, 0)

    result = resolve_local_time(
        value,
        "Europe/Moscow",
    )

    assert result.hour == 12
    assert result.utcoffset() == timedelta(hours=3)


def test_amsterdam_winter_time():
    value = datetime(2026, 12, 1, 12, 0)

    result = resolve_local_time(
        value,
        "Europe/Amsterdam",
    )

    assert result.utcoffset() == timedelta(hours=1)


def test_amsterdam_summer_time():
    value = datetime(2027, 7, 1, 12, 0)

    result = resolve_local_time(
        value,
        "Europe/Amsterdam",
    )

    assert result.utcoffset() == timedelta(hours=2)


def test_nonexistent_local_time():
    value = datetime(2027, 3, 28, 2, 30)

    with pytest.raises(NonexistentLocalTimeError):
        resolve_local_time(
            value,
            "Europe/Amsterdam",
        )


def test_ambiguous_local_time():
    value = datetime(2027, 10, 31, 2, 30)

    with pytest.raises(AmbiguousLocalTimeError):
        resolve_local_time(
            value,
            "Europe/Amsterdam",
        )


def test_time_before_spring_transition():
    value = datetime(2027, 3, 28, 1, 30)

    result = resolve_local_time(
        value,
        "Europe/Amsterdam",
    )

    assert result.utcoffset() == timedelta(hours=1)


def test_time_after_spring_transition():
    value = datetime(2027, 3, 28, 3, 30)

    result = resolve_local_time(
        value,
        "Europe/Amsterdam",
    )

    assert result.utcoffset() == timedelta(hours=2)


def test_time_with_offset_is_rejected():
    value = datetime.fromisoformat("2027-03-28T12:00:00+03:00")

    with pytest.raises(ValueError):
        resolve_local_time(
            value,
            "Europe/Moscow",
        )
