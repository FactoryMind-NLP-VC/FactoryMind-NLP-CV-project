# -*- coding: utf-8 -*-
"""
backend/api/auth.py
===================
Production-ready JWT (HS256) authentication, tenant binding, and RBAC helpers.
Uses Python stdlib (`hmac`, `hashlib`, `base64`, `json`) so zero external auth
packages are required.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from typing import Any, Dict, Optional

from fastapi import Header, HTTPException
from pydantic import BaseModel


class AuthUser(BaseModel):
    username: str
    tenant_id: str
    role: str  # "operator" | "engineer" | "admin"


def require_auth_enabled() -> bool:
    """Return True when Bearer authentication is strictly enforced."""
    return os.getenv("FM_REQUIRE_AUTH", "false").strip().lower() in {"1", "true", "yes", "on"}


def _jwt_secret() -> bytes:
    secret = os.getenv("FM_JWT_SECRET", "factorymind-dev-secret-change-in-prod").strip()
    return secret.encode("utf-8")


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(val: str) -> bytes:
    pad = "=" * (-len(val) % 4)
    return base64.urlsafe_b64decode(val + pad)


def _hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def _load_users() -> Dict[str, Dict[str, str]]:
    """Load user directory from FM_USERS_JSON or built-in starter factory accounts."""
    raw_json = os.getenv("FM_USERS_JSON", "").strip()
    if raw_json:
        try:
            parsed = json.loads(raw_json)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

    return {
        "operator1": {
            "password_sha256": _hash_password(os.getenv("FM_DEMO_OPERATOR_PW", "operator123")),
            "tenant_id": "tenant_demo",
            "role": "operator",
        },
        "engineer1": {
            "password_sha256": _hash_password(os.getenv("FM_DEMO_ENGINEER_PW", "engineer123")),
            "tenant_id": "tenant_demo",
            "role": "engineer",
        },
        "admin": {
            "password_sha256": _hash_password(os.getenv("FM_DEMO_ADMIN_PW", "admin123")),
            "tenant_id": "tenant_demo",
            "role": "admin",
        },
    }


def authenticate_user(username: str, password: str) -> Optional[AuthUser]:
    users = _load_users()
    rec = users.get(username.strip())
    if not rec:
        return None
    expected_hash = rec.get("password_sha256") or ""
    if not hmac.compare_digest(_hash_password(password), expected_hash):
        return None
    return AuthUser(
        username=username.strip(),
        tenant_id=str(rec.get("tenant_id", "tenant_demo")),
        role=str(rec.get("role", "operator")),
    )


def create_access_token(user: AuthUser, expires_in_s: int = 28800) -> str:
    header = _b64url_encode(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8"))
    now = int(time.time())
    payload_obj: Dict[str, Any] = {
        "sub": user.username,
        "tenant_id": user.tenant_id,
        "role": user.role,
        "iat": now,
        "exp": now + int(expires_in_s),
    }
    payload = _b64url_encode(json.dumps(payload_obj, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{header}.{payload}".encode("ascii")
    sig = hmac.new(_jwt_secret(), signing_input, hashlib.sha256).digest()
    return f"{header}.{payload}.{_b64url_encode(sig)}"


def verify_access_token(token: str) -> AuthUser:
    parts = token.strip().split(".")
    if len(parts) != 3:
        raise HTTPException(status_code=401, detail="Invalid bearer token format")
    header_b64, payload_b64, sig_b64 = parts
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    expected_sig = hmac.new(_jwt_secret(), signing_input, hashlib.sha256).digest()
    try:
        actual_sig = _b64url_decode(sig_b64)
    except Exception:
        raise HTTPException(status_code=401, detail="Malformed token signature")
    if not hmac.compare_digest(actual_sig, expected_sig):
        raise HTTPException(status_code=401, detail="Invalid token signature")
    try:
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except Exception:
        raise HTTPException(status_code=401, detail="Malformed token payload")
    if int(payload.get("exp", 0)) < int(time.time()):
        raise HTTPException(status_code=401, detail="Token expired")
    return AuthUser(
        username=str(payload["sub"]),
        tenant_id=str(payload["tenant_id"]),
        role=str(payload["role"]),
    )


def get_optional_user(authorization: Optional[str] = Header(default=None)) -> Optional[AuthUser]:
    if not authorization:
        if require_auth_enabled():
            raise HTTPException(status_code=401, detail="Authorization Bearer token required")
        return None
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise HTTPException(status_code=401, detail="Authorization header must use Bearer scheme")
    return verify_access_token(token)


def require_roles(*allowed_roles: str):
    def _dep(authorization: Optional[str] = Header(default=None)) -> AuthUser:
        user = get_optional_user(authorization)
        if user is None:
            return AuthUser(username="dev_local", tenant_id="tenant_demo", role="admin")
        if allowed_roles and user.role not in allowed_roles:
            raise HTTPException(
                status_code=403,
                detail=f"Role '{user.role}' lacks permission; requires one of {list(allowed_roles)}",
            )
        return user

    return _dep

