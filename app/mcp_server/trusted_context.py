import hashlib
import hmac
import os
from collections.abc import Mapping

from mcp.server.mcpserver import Context

TRUSTED_CONTEXT_META_KEY = "itmo/trusted_context"
TRUSTED_CONTEXT_SECRET_ENV = "ITMO_MCP_CONTEXT_SECRET"


def sign_trusted_context(
    secret: str,
    user_id: int,
    action_id: str,
) -> dict[str, object]:
    message = f"{user_id}:{action_id}".encode()
    signature = hmac.new(secret.encode("utf-8"), message, hashlib.sha256).hexdigest()

    return {
        TRUSTED_CONTEXT_META_KEY: {
            "user_id": user_id,
            "action_id": action_id,
            "signature": signature,
        }
    }


def require_trusted_context(ctx: Context) -> tuple[int, str]:
    secret = os.environ.get(TRUSTED_CONTEXT_SECRET_ENV)
    metadata = ctx.request_context.meta

    if not secret or not isinstance(metadata, Mapping):
        raise PermissionError("Отсутствует доверенный контекст.")

    trusted = metadata.get(TRUSTED_CONTEXT_META_KEY)
    if not isinstance(trusted, Mapping):
        raise PermissionError("Отсутствует доверенный контекст.")

    user_id = trusted.get("user_id")
    action_id = trusted.get("action_id")
    signature = trusted.get("signature")

    if (
        isinstance(user_id, bool)
        or not isinstance(user_id, int)
        or user_id <= 0
        or not isinstance(action_id, str)
        or not action_id
        or not isinstance(signature, str)
    ):
        raise PermissionError("Некорректный доверенный контекст.")

    expected = sign_trusted_context(secret, user_id, action_id)[TRUSTED_CONTEXT_META_KEY]
    if not hmac.compare_digest(signature, expected["signature"]):
        raise PermissionError("Недействительный доверенный контекст.")

    return user_id, action_id
