"""Authentication and user registration endpoints with RBAC."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.security import (
    AuthenticatedUser,
    UserRole,
    create_access_token,
    get_current_user,
    hash_password,
    verify_password,
)
from app.db.models import AuditLog, User
from app.db.session import get_db
from app.schemas import TokenResponse, UserProfileResponse, UserRegisterRequest

router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post("/register", response_model=UserProfileResponse, status_code=status.HTTP_201_CREATED)
def register_user(
    payload: UserRegisterRequest,
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> UserProfileResponse:
    """Register a user. In non-dev environments, open self-registration is restricted."""
    user_count = db.execute(select(func.count()).select_from(User)).scalar_one()
    if settings.app_env == "production" and user_count > 0:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Self-registration is disabled in production after initial bootstrap.",
        )

    existing = (
        db.execute(select(User).where(User.username == payload.username))
    ).scalar_one_or_none()
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Username already exists.",
        )

    user = User(
        username=payload.username,
        hashed_password=hash_password(payload.password),
        role=payload.role.value,
        is_active=True,
    )
    db.add(user)
    db.add(
        AuditLog(
            actor=payload.username,
            actor_role=payload.role.value,
            action="USER_REGISTERED",
            target_resource=f"user:{payload.username}",
            details={"environment": settings.app_env},
        )
    )
    db.commit()
    return UserProfileResponse(username=user.username, role=UserRole(user.role), is_active=True)


@router.post("/login", response_model=TokenResponse)
def login(
    form_data: Annotated[OAuth2PasswordRequestForm, Depends()],
    db: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> TokenResponse:
    """Authenticate credentials and issue a signed JWT access token."""
    user = (
        db.execute(select(User).where(User.username == form_data.username))
    ).scalar_one_or_none()

    if user is None or not user.is_active or not verify_password(
        form_data.password, user.hashed_password
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    role = UserRole(user.role)
    token = create_access_token(subject=user.username, role=role, settings=settings)
    db.add(
        AuditLog(
            actor=user.username,
            actor_role=role.value,
            action="USER_LOGIN",
            target_resource=f"user:{user.username}",
            details={},
        )
    )
    db.commit()
    return TokenResponse(access_token=token, role=role)


@router.get("/me", response_model=UserProfileResponse)
async def read_current_user(
    current_user: Annotated[AuthenticatedUser, Depends(get_current_user)],
) -> UserProfileResponse:
    """Return the authenticated caller's identity and role."""
    return UserProfileResponse(
        username=current_user.username,
        role=current_user.role,
        is_active=True,
    )
