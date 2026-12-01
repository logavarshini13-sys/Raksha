"""Authentication, password hashing, JWT tokens, and RBAC dependencies."""

from __future__ import annotations

import hashlib
import hmac
import os
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Annotated

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from pydantic import BaseModel

from app.core.config import Settings, get_settings

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/login")


class UserRole(StrEnum):
    """Role-based access control levels."""

    VIEWER = "VIEWER"
    ANALYST = "ANALYST"
    COMMANDER = "COMMANDER"
    ADMIN = "ADMIN"


ROLE_HIERARCHY: dict[UserRole, int] = {
    UserRole.VIEWER: 1,
    UserRole.ANALYST: 2,
    UserRole.COMMANDER: 3,
    UserRole.ADMIN: 4,
}


class TokenPayload(BaseModel):
    """Validated JWT claims."""

    sub: str
    role: UserRole
    exp: int


class AuthenticatedUser(BaseModel):
    """Authenticated principal injected into protected endpoints."""

    username: str
    role: UserRole


def hash_password(password: str) -> str:
    """Hash a password using salted scrypt (stdlib, zero C-extension build issues)."""
    salt = os.urandom(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1, dklen=32)
    return f"scrypt${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored salted scrypt hash."""
    try:
        scheme, salt_hex, digest_hex = stored_hash.split("$", maxsplit=2)
    except ValueError:
        return False
    if scheme != "scrypt":
        return False
    salt = bytes.fromhex(salt_hex)
    expected = bytes.fromhex(digest_hex)
    candidate = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1, dklen=32)
    return hmac.compare_digest(candidate, expected)


def create_access_token(
    subject: str,
    role: UserRole,
    settings: Settings | None = None,
) -> str:
    """Mint a signed JWT access token."""
    cfg = settings or get_settings()
    expires_at = datetime.now(UTC) + timedelta(minutes=cfg.jwt_expire_minutes)
    payload = {
        "sub": subject,
        "role": role.value,
        "exp": int(expires_at.timestamp()),
    }
    return jwt.encode(payload, cfg.secret_key, algorithm=cfg.jwt_algorithm)


def decode_access_token(token: str, settings: Settings | None = None) -> TokenPayload:
    """Decode and validate a JWT access token."""
    cfg = settings or get_settings()
    try:
        decoded = jwt.decode(token, cfg.secret_key, algorithms=[cfg.jwt_algorithm])
        return TokenPayload(**decoded)
    except (jwt.PyJWTError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def get_current_user(
    token: Annotated[str, Depends(oauth2_scheme)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> AuthenticatedUser:
    """FastAPI dependency returning the authenticated user from Bearer token."""
    payload = decode_access_token(token, settings=settings)
    return AuthenticatedUser(username=payload.sub, role=payload.role)


def require_min_role(min_role: UserRole) -> Callable[[AuthenticatedUser], AuthenticatedUser]:
    """Enforce minimum RBAC role hierarchy on an endpoint."""

    def _checker(
        user: Annotated[AuthenticatedUser, Depends(get_current_user)],
    ) -> AuthenticatedUser:
        if ROLE_HIERARCHY[user.role] < ROLE_HIERARCHY[min_role]:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Insufficient permissions: requires at least {min_role.value}.",
            )
        return user

    return _checker
