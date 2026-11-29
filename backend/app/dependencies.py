from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.security import decode_token
from app.models import User

bearer = HTTPBearer(auto_error=False)


def current_user(credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
                 db: Session = Depends(get_db)) -> User:
    if credentials is None:
        raise HTTPException(401, "Authentication required")
    try:
        claims = decode_token(credentials.credentials)
        if claims.get("typ") != "access":
            raise ValueError
        user = db.get(User, claims.get("sub"))
    except Exception:
        raise HTTPException(401, "Invalid authentication") from None
    if not user or not user.is_active:
        raise HTTPException(401, "Invalid authentication")
    return user


def require_roles(*roles: str):
    def dependency(user: User = Depends(current_user)) -> User:
        if user.role not in roles:
            raise HTTPException(403, "Insufficient role")
        return user
    return dependency
