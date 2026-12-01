import pytest

from app.repositories.messages import HistoryMessage
from app.services.context import ContextLimitError, build_context


def test_context_contains_system_and_current_message():
    result = build_context(
        system_prompt="System prompt",
        history=[],
        user_message="Current question",
        max_messages=20,
        max_chars=1000,
    )

    assert result == [
        {"role": "system", "content": "System prompt"},
        {"role": "user", "content": "Current question"},
    ]


def test_context_preserves_history_order():
    history = [
        HistoryMessage("user", "Question 1"),
        HistoryMessage("assistant", "Answer 1"),
        HistoryMessage("user", "Question 2"),
        HistoryMessage("assistant", "Answer 2"),
    ]

    result = build_context(
        system_prompt="System",
        history=history,
        user_message="Question 3",
        max_messages=20,
        max_chars=1000,
    )

    assert result == [
        {"role": "system", "content": "System"},
        {"role": "user", "content": "Question 1"},
        {"role": "assistant", "content": "Answer 1"},
        {"role": "user", "content": "Question 2"},
        {"role": "assistant", "content": "Answer 2"},
        {"role": "user", "content": "Question 3"},
    ]


def test_context_limits_message_count():
    history = [
        HistoryMessage("user", "Old question"),
        HistoryMessage("assistant", "Old answer"),
        HistoryMessage("user", "Recent question"),
        HistoryMessage("assistant", "Recent answer"),
    ]

    result = build_context(
        system_prompt="System",
        history=history,
        user_message="Current",
        max_messages=2,
        max_chars=1000,
    )

    assert result == [
        {"role": "system", "content": "System"},
        {"role": "user", "content": "Recent question"},
        {"role": "assistant", "content": "Recent answer"},
        {"role": "user", "content": "Current"},
    ]


def test_context_limits_character_count():
    history = [
        HistoryMessage("user", "Old question" * 10),
        HistoryMessage("assistant", "Old answer" * 10),
        HistoryMessage("user", "New"),
        HistoryMessage("assistant", "Answer"),
    ]

    result = build_context(
        system_prompt="System",
        history=history,
        user_message="Current",
        max_messages=20,
        max_chars=25,
    )

    assert result == [
        {"role": "system", "content": "System"},
        {"role": "user", "content": "New"},
        {"role": "assistant", "content": "Answer"},
        {"role": "user", "content": "Current"},
    ]

    assert sum(len(message["content"]) for message in result) <= 25


def test_context_does_not_split_message_pair():
    history = [
        HistoryMessage("user", "Question"),
        HistoryMessage("assistant", "Answer"),
    ]

    result = build_context(
        system_prompt="System",
        history=history,
        user_message="Current",
        max_messages=1,
        max_chars=1000,
    )

    assert result == [
        {"role": "system", "content": "System"},
        {"role": "user", "content": "Current"},
    ]


def test_context_rejects_too_long_current_message():
    with pytest.raises(ContextLimitError):
        build_context(
            system_prompt="System",
            history=[],
            user_message="A" * 100,
            max_messages=20,
            max_chars=50,
        )
