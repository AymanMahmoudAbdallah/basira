"""Helpers for exposing the local Basira API over public HTTPS without any third-party tunnel account.

Uses a Cloudflare Quick Tunnel (`cloudflared tunnel --url ...`): no account, no domain,
outbound-only. The hostname changes every run, so nothing here is hardcoded; the
frontend discovers the URL at runtime through a connect link (see README_DEPLOYMENT.md).
Tokens are never printed by these helpers.
"""

from __future__ import annotations

import json
import os
import re
import socket
import stat
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

CLOUDFLARED_URL = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
TUNNEL_URL_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")
EDGE_HOSTS = ("region1.v2.argotunnel.com", "region2.v2.argotunnel.com")


def tcp_precheck(timeout: float = 4.0) -> Dict[str, Any]:
    """Cloudflare Tunnel needs outbound port 7844 (TCP for http2, UDP for quic)."""
    out: Dict[str, Any] = {}
    for host in EDGE_HOSTS:
        try:
            ip = socket.gethostbyname(host)
        except OSError as exc:
            out[host] = {"dns": False, "error": type(exc).__name__}
            continue
        try:
            with socket.create_connection((ip, 7844), timeout=timeout):
                out[host] = {"dns": True, "tcp_7844": True}
        except OSError as exc:
            out[host] = {"dns": True, "tcp_7844": False, "error": type(exc).__name__}
    return out


def ensure_cloudflared(dest: Path) -> Path:
    dest = Path(dest)
    if dest.is_file() and os.access(dest, os.X_OK):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    urllib.request.urlretrieve(CLOUDFLARED_URL, tmp)
    tmp.chmod(tmp.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    tmp.rename(dest)
    return dest


def start_quick_tunnel(
    binary: Path, local_url: str, log_path: Path, protocol: str = "auto", wait_sec: float = 60.0
) -> Tuple[subprocess.Popen, Optional[str]]:
    """Starts cloudflared and returns (process, public_url or None). Log goes to log_path."""
    cmd = [str(binary), "tunnel", "--url", local_url, "--no-autoupdate"]
    if protocol in ("http2", "quic"):
        cmd += ["--protocol", protocol]
    log = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    deadline = time.time() + wait_sec
    url: Optional[str] = None
    while time.time() < deadline and proc.poll() is None:
        m = TUNNEL_URL_RE.search(Path(log_path).read_text(errors="ignore"))
        if m:
            url = m.group(0)
            break
        time.sleep(1)
    return proc, url


def _req(url: str, method: str = "GET", headers: Optional[Dict[str, str]] = None,
         data: Optional[bytes] = None, timeout: float = 20.0) -> Tuple[int, Dict[str, str], bytes]:
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, {k.lower(): v for k, v in r.headers.items()}, r.read()
    except urllib.error.HTTPError as e:
        return e.code, {k.lower(): v for k, v in e.headers.items()}, e.read()


def _safe_json(body: bytes) -> Optional[Dict[str, Any]]:
    try:
        data = json.loads(body)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def wait_for_public_health(base: str, wait_sec: float = 90.0) -> Optional[Dict[str, Any]]:
    """The hostname can take several seconds to resolve after the tunnel reports it."""
    deadline = time.time() + wait_sec
    while time.time() < deadline:
        try:
            code, _, body = _req(base + "/health", timeout=10)
            if code == 200:
                data = _safe_json(body)
                if data is not None:
                    return data
        except Exception:
            pass
        time.sleep(3)
    return None


def verify_public_endpoint(base: str, token: str, origin: str) -> Dict[str, Any]:
    """Public-URL checks: health, CORS preflight for the Pages origin, auth enforced.

    Never raises on a network or Cloudflare error page: each check becomes False and the
    reason is kept in ``errors`` so a caller can print a real diagnosis.
    """
    res: Dict[str, Any] = {"errors": {}}
    errors: Dict[str, str] = res["errors"]

    def safe(name: str, fn) -> Any:
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - diagnostics, not control flow
            errors[name] = f"{type(exc).__name__}: {exc}"
            return None

    code, _, body = safe("health", lambda: _req(base + "/health")) or (None, {}, b"")
    res["public_health"] = code == 200 and (_safe_json(body) or {}).get("backend") == "running"
    pre_ok = safe("cors_allow", lambda: _req(base + "/api/analyze", "OPTIONS", {
        "Origin": origin, "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "authorization"})) or (None, {}, b"")
    res["cors_allows_pages_origin"] = pre_ok[1].get("access-control-allow-origin") == origin
    pre_block = safe("cors_block", lambda: _req(base + "/api/analyze", "OPTIONS", {
        "Origin": "https://not-allowed.example", "Access-Control-Request-Method": "POST"})) or (None, {}, b"")
    res["cors_blocks_other_origin"] = pre_block[0] is not None and "access-control-allow-origin" not in pre_block[1]
    no_auth = safe("classes_no_token", lambda: _req(base + "/api/classes")) or (None, {}, b"")
    res["auth_rejects_missing_token"] = no_auth[0] == 401
    with_auth = safe("classes_with_token", lambda: _req(base + "/api/classes", headers={"Authorization": f"Bearer {token}"})) or (None, {}, b"")
    res["auth_accepts_token"] = with_auth[0] == 200
    data = _safe_json(with_auth[2]) if with_auth[0] == 200 else None
    res["classes_count"] = (data or {}).get("count")
    if with_auth[0] == 200 and data is None:
        errors["classes_count"] = "response was not JSON"
    return res


def multipart_body(fields: Dict[str, str], file_field: str, filename: str, content: bytes,
                   mime: str = "video/mp4") -> Tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts = []
    for k, v in fields.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    parts.append(
        (f'--{boundary}\r\nContent-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'
         f"Content-Type: {mime}\r\n\r\n").encode() + content + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def analyze_via_public_url(base: str, token: str, video_path: Path, target_class: str,
                           origin: str, poll_every: float = 5.0, max_wait: float = 1800.0,
                           on_status=None) -> Dict[str, Any]:
    """Uploads a real video through the PUBLIC url, polls the job, returns the result JSON."""
    body, ctype = multipart_body({"target_class": target_class}, "video", Path(video_path).name,
                                 Path(video_path).read_bytes())
    h = {"Authorization": f"Bearer {token}", "Content-Type": ctype, "Origin": origin}
    code, _, resp = _req(base + "/api/analyze", "POST", h, body, timeout=300)
    if code != 202:
        raise RuntimeError(f"/api/analyze returned HTTP {code}: {resp[:300]!r}")
    job_id = json.loads(resp)["job_id"]
    auth = {"Authorization": f"Bearer {token}"}
    deadline = time.time() + max_wait
    while time.time() < deadline:
        code, _, b = _req(f"{base}/api/jobs/{job_id}", headers=auth)
        st = json.loads(b)
        if on_status:
            on_status(st)
        if st["status"] == "completed":
            code, _, b = _req(f"{base}/api/jobs/{job_id}/result", headers=auth, timeout=60)
            return json.loads(b)
        if st["status"] == "failed":
            raise RuntimeError(f"Job failed: {st.get('error')}")
        time.sleep(poll_every)
    raise TimeoutError("Job did not finish in time.")
