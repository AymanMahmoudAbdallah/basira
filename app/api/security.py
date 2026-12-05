"""Bearer-token authentication and CORS helpers for the Basira API."""

from __future__ import annotations

import hmac
import os
import secrets
from typing import List, Optional

from fastapi import Header, HTTPException, Request

MIN_TOKEN_LENGTH = 16


def normalize_origin(origin: str) -> str:
    """CORS origins have no path and no trailing slash."""
    o = origin.strip().rstrip("/")
    if o == "*":
        raise ValueError("Wildcard CORS origin is not allowed for Basira.")
    return o


def parse_allowed_origins(raw: Optional[str]) -> List[str]:
    if not raw:
        return []
    return [normalize_origin(x) for x in raw.split(",") if x.strip()]


def generate_token() -> str:
    return secrets.token_urlsafe(32)


def load_token_from_env() -> Optional[str]:
    tok = os.environ.get("BASIRA_API_TOKEN", "").strip()
    return tok or None


def token_is_acceptable(token: Optional[str]) -> bool:
    return bool(token) and len(token) >= MIN_TOKEN_LENGTH


def make_auth_dependency(token: Optional[str], allow_no_auth: bool):
    """Returns a FastAPI dependency enforcing `Authorization: Bearer <token>`."""

    def _dep(request: Request, authorization: Optional[str] = Header(default=None)) -> None:
        if allow_no_auth:
            return
        if not token:
            raise HTTPException(status_code=503, detail="API token is not configured.")
        supplied = ""
        if authorization and authorization.lower().startswith("bearer "):
            supplied = authorization[7:].strip()
        if not supplied or not hmac.compare_digest(supplied.encode(), token.encode()):
            raise HTTPException(
                status_code=401,
                detail="Missing or invalid API token.",
                headers={"WWW-Authenticate": "Bearer"},
            )

    return _dep
