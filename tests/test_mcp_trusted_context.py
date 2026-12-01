from types import SimpleNamespace

import pytest

from app.mcp_server.trusted_context import (
    TRUSTED_CONTEXT_META_KEY,
    TRUSTED_CONTEXT_SECRET_ENV,
    require_trusted_context,
    sign_trusted_context,
)


def make_context(meta):
    return SimpleNamespace(
        request_context=SimpleNamespace(meta=meta),
    )


def test_trusted_context_accepts_app_signature(monkeypatch):
    secret = "test-only-secret"
    monkeypatch.setenv(TRUSTED_CONTEXT_SECRET_ENV, secret)
    metadata = sign_trusted_context(secret, 123, "action-456")

    assert require_trusted_context(make_context(metadata)) == (123, "action-456")


@pytest.mark.parametrize("metadata", [None, {}, {TRUSTED_CONTEXT_META_KEY: {}}])
def test_trusted_context_rejects_missing_context(monkeypatch, metadata):
    monkeypatch.setenv(TRUSTED_CONTEXT_SECRET_ENV, "test-only-secret")

    with pytest.raises(PermissionError):
        require_trusted_context(make_context(metadata))


def test_trusted_context_rejects_forged_signature(monkeypatch):
    monkeypatch.setenv(TRUSTED_CONTEXT_SECRET_ENV, "test-only-secret")
    metadata = sign_trusted_context("attacker-secret", 123, "action-456")

    with pytest.raises(PermissionError, match="Недействительный"):
        require_trusted_context(make_context(metadata))


def test_trusted_context_is_unavailable_without_app_secret(monkeypatch):
    monkeypatch.delenv(TRUSTED_CONTEXT_SECRET_ENV, raising=False)
    metadata = sign_trusted_context("attacker-secret", 123, "action-456")

    with pytest.raises(PermissionError, match="Отсутствует"):
        require_trusted_context(make_context(metadata))
