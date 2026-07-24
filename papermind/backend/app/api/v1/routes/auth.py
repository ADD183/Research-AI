from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from app.core.security import create_access_token, hash_password, verify_password
from app.db.crud import create_user, get_user_by_email
from app.db.session import get_db_session
from app.schemas.auth import AuthResponse, LoginRequest, SignupRequest

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/signup", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
def signup(payload: SignupRequest) -> AuthResponse:
    with get_db_session() as db:
        existing = get_user_by_email(db, payload.email)
        if existing is not None:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Email already registered")

        user = create_user(
            db,
            email=payload.email,
            password_hash=hash_password(payload.password),
            display_name=payload.display_name,
        )
        token = create_access_token(user.email)
        return AuthResponse(
            access_token=token,
            user_id=user.id,
            email=user.email,
            display_name=user.display_name,
        )


@router.post("/login", response_model=AuthResponse)
def login(payload: LoginRequest) -> AuthResponse:
    with get_db_session() as db:
        user = get_user_by_email(db, payload.email)
        if user is None or not verify_password(payload.password, user.password_hash):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials")
        token = create_access_token(user.email)
        return AuthResponse(
            access_token=token,
            user_id=user.id,
            email=user.email,
            display_name=user.display_name,
        )
