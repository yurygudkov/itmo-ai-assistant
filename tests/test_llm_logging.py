import logging

from app.logging_setup import SecretFilter


def test_llm_api_key_is_hidden():
    secret = "test-secret-api-key"

    secret_filter = SecretFilter([secret])

    record = logging.LogRecord(
        name="test",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg="API key: %s",
        args=(secret,),
        exc_info=None,
    )

    assert secret_filter.filter(record)

    assert secret not in record.getMessage()
    assert record.getMessage() == "API key: [скрыто]"


def test_llm_api_key_is_hidden_in_exception():
    secret = "test-secret-api-key"

    secret_filter = SecretFilter([secret])

    try:
        raise RuntimeError(f"Request failed: {secret}")

    except RuntimeError as error:
        record = logging.LogRecord(
            name="test",
            level=logging.ERROR,
            pathname=__file__,
            lineno=1,
            msg="External API error",
            args=(),
            exc_info=(
                type(error),
                error,
                error.__traceback__,
            ),
        )

    assert secret_filter.filter(record)

    assert secret not in record.getMessage()
    assert "[скрыто]" in record.getMessage()
    assert record.exc_info is None
