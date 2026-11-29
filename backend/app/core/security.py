from datetime import UTC, datetime, timedelta
import hashlib
import secrets
import uuid

import jwt
from pwdlib import PasswordHash

from app.core.config import settings

password_hash = PasswordHash.recommended()
ALGORITHM = "HS256"


def hash_password(password: str) -> str:
    return password_hash.hash(password)


def verify_password(password: str, hashed: str) -> bool:
    return password_hash.verify(password, hashed)


def digest_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def issue_token(subject: str, token_type: str, lifetime: timedelta, jti: str | None = None) -> str:
    now = datetime.now(UTC)
    secret = settings.jwt_secret_key or "development-only-change-this-secret-before-deploying"
    return jwt.encode(
        {"sub": subject, "typ": token_type, "iat": now, "exp": now + lifetime,
         "jti": jti or str(uuid.uuid4())}, secret, algorithm=ALGORITHM
    )


def decode_token(token: str) -> dict:
    secret = settings.jwt_secret_key or "development-only-change-this-secret-before-deploying"
    return jwt.decode(token, secret, algorithms=[ALGORITHM])


def new_refresh_secret() -> str:
    return secrets.token_urlsafe(48)
