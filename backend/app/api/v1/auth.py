from datetime import UTC, datetime, timedelta
import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.database import get_db
from app.core.security import decode_token, digest_token, hash_password, issue_token, verify_password
from app.dependencies import current_user
from app.models import RefreshToken, User, now_utc
from app.schemas import LoginIn, RefreshIn, RegisterIn, TokenPair, UserOut

router = APIRouter(prefix="/auth", tags=["authentication"])


def tokens_for(user: User, db: Session) -> TokenPair:
    jti = str(uuid.uuid4())
    refresh = issue_token(user.id, "refresh", timedelta(days=settings.refresh_token_days), jti)
    expires = now_utc() + timedelta(days=settings.refresh_token_days)
    db.add(RefreshToken(jti=jti, user_id=user.id, token_hash=digest_token(refresh), expires_at=expires))
    db.commit()
    access = issue_token(user.id, "access", timedelta(minutes=settings.access_token_minutes))
    return TokenPair(access_token=access, refresh_token=refresh, user=UserOut.model_validate(user))


@router.post("/register", response_model=TokenPair, status_code=201)
def register(body: RegisterIn, db: Session = Depends(get_db)):
    email = str(body.email).lower()
    if db.scalar(select(User).where(User.email == email)):
        raise HTTPException(409, "Account already exists")
    user = User(email=email, password_hash=hash_password(body.password), role="caregiver")
    db.add(user)
    try:
        db.flush()
        return tokens_for(user, db)
    except Exception:
        db.rollback()
        raise


@router.post("/login", response_model=TokenPair)
def login(body: LoginIn, db: Session = Depends(get_db)):
    user = db.scalar(select(User).where(User.email == str(body.email).lower()))
    if not user or not user.is_active or not verify_password(body.password, user.password_hash):
        raise HTTPException(401, "Email or password is incorrect")
    return tokens_for(user, db)


@router.post("/refresh", response_model=TokenPair)
def refresh(body: RefreshIn, db: Session = Depends(get_db)):
    try:
        claims = decode_token(body.refresh_token)
        if claims.get("typ") != "refresh":
            raise ValueError
    except Exception:
        raise HTTPException(401, "Invalid refresh token") from None
    row = db.get(RefreshToken, claims.get("jti"))
    if not row or row.revoked_at or row.token_hash != digest_token(body.refresh_token):
        raise HTTPException(401, "Refresh token expired or revoked")
    if row.expires_at.replace(tzinfo=UTC) <= datetime.now(UTC):
        raise HTTPException(401, "Refresh token expired")
    row.revoked_at = now_utc()
    user = db.get(User, row.user_id)
    if not user or not user.is_active:
        db.rollback()
        raise HTTPException(401, "Account unavailable")
    return tokens_for(user, db)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(body: RefreshIn, user: User = Depends(current_user), db: Session = Depends(get_db)):
    try:
        claims = decode_token(body.refresh_token)
    except Exception:
        return
    row = db.get(RefreshToken, claims.get("jti"))
    if row and row.user_id == user.id:
        row.revoked_at = now_utc()
        db.commit()
