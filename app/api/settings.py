"""Environment-driven settings for the Basira HTTP API."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from app.api.security import parse_allowed_origins

# Cloudflare documents a 100 MB request-body limit on proxied hostnames (Free/Pro plans).
# Quick Tunnels are not documented separately, so the API default stays safely below it.
DEFAULT_MAX_UPLOAD_MB = 95


def _env_int(key: str, default: int) -> int:
    raw = os.environ.get(key, "").strip()
    return int(raw) if raw else default


def _env_bool(key: str, default: bool) -> bool:
    raw = os.environ.get(key)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class ApiSettings:
    allowed_origins: List[str] = field(default_factory=list)
    api_token: Optional[str] = None
    allow_no_auth: bool = False
    max_upload_mb: int = DEFAULT_MAX_UPLOAD_MB
    max_queue: int = 5
    result_ttl_sec: int = 6 * 3600
    storage_dir: Path = Path("app/storage")
    keep_vlm_loaded: bool = True
    preload_models: bool = True

    @classmethod
    def from_env(cls) -> "ApiSettings":
        return cls(
            allowed_origins=parse_allowed_origins(os.environ.get("BASIRA_ALLOWED_ORIGINS")),
            api_token=(os.environ.get("BASIRA_API_TOKEN", "").strip() or None),
            allow_no_auth=_env_bool("BASIRA_ALLOW_NO_AUTH", False),
            max_upload_mb=_env_int("BASIRA_MAX_UPLOAD_MB", DEFAULT_MAX_UPLOAD_MB),
            max_queue=_env_int("BASIRA_MAX_QUEUE", 5),
            result_ttl_sec=_env_int("BASIRA_RESULT_TTL_SEC", 6 * 3600),
            storage_dir=Path(os.environ.get("STORAGE_DIR", "app/storage")),
            keep_vlm_loaded=_env_bool("BASIRA_KEEP_VLM_LOADED", True),
            preload_models=_env_bool("BASIRA_PRELOAD_MODELS", True),
        )
