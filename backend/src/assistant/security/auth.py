"""Demo users, JWT issuing and the `current_user` dependency.

The role a request runs with only ever comes from a token this server signed;
nothing in a request body or from the LLM can change it.
"""

from datetime import UTC, datetime, timedelta
from typing import Annotated, Literal, get_args

import bcrypt
import jwt
import structlog
from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict

from assistant.api.deps import AppSettings
from assistant.config import Settings
from assistant.errors import NotConfiguredError

Role = Literal["viewer", "analyst", "admin"]
ROLES: tuple[Role, ...] = get_args(Role)

ALGORITHM = "HS256"

# bcrypt only uses the first 72 bytes and bcrypt>=5 rejects longer input.
_MAX_PASSWORD_BYTES = 72


class User(BaseModel):
    model_config = ConfigDict(frozen=True)

    username: str
    role: Role


class _DemoUser(BaseModel):
    password_hash: bytes
    role: Role
    department: str


# Hardcoded demo users (spec §4). Their passwords are viewer123, analyst123 and
# admin123, the same ones the frontend's mock API accepts (frontend.md §8).
# Hashes come from `uv run python scripts/hash_password.py <password>`.
_USERS: dict[str, _DemoUser] = {
    "viewer": _DemoUser(
        password_hash=b"$2b$12$IiAwWE8Zsz92.ELPbwgZUuY2T.lHq3uh.1qEPfSpxfJzZnsuvW1XG",
        role="viewer",
        department="Retail Banking",
    ),
    "analyst": _DemoUser(
        password_hash=b"$2b$12$qxwn4nuCOlxu2ANPn1VtEOlBqhQZKZtuvxhc6wWYanw6K0LizzXB6",
        role="analyst",
        department="Risk and Compliance",
    ),
    "admin": _DemoUser(
        password_hash=b"$2b$12$jQpv2AGD.yaD2FdO/utgE.VEbEibH6T18GyUjuAxfLuj3DH5umHDq",
        role="admin",
        department="IT Operations",
    ),
}


def department_of(username: str) -> str | None:
    """The demo user's department, for the memory's user context (spec §9)."""
    user = _USERS.get(username)
    return user.department if user else None


# Checked when the username is unknown, so a miss costs as much as a wrong password.
_DUMMY_HASH = b"$2b$12$M5dvPch4uN03SllBhBxfTu5mKPFLLdsszAV4TN6D4SbhuuLBA.IgC"

log = structlog.get_logger(__name__)


def authenticate(username: str, password: str) -> User | None:
    """Return the user if the password matches, else None."""
    candidate = password.encode()
    if len(candidate) > _MAX_PASSWORD_BYTES:
        return None
    demo_user = _USERS.get(username)
    hashed = demo_user.password_hash if demo_user else _DUMMY_HASH
    matches = bcrypt.checkpw(candidate, hashed)
    if demo_user is None or not matches:
        return None
    return User(username=username, role=demo_user.role)


def _secret(settings: Settings) -> str:
    if settings.jwt_secret is None:
        raise NotConfiguredError("JWT_SECRET is not set.")
    return settings.jwt_secret.get_secret_value()


def create_access_token(user: User, settings: Settings, now: datetime | None = None) -> str:
    issued = now or datetime.now(UTC)
    claims = {
        "sub": user.username,
        "role": user.role,
        "iat": issued,
        "exp": issued + timedelta(minutes=settings.jwt_expire_minutes),
    }
    return jwt.encode(claims, _secret(settings), algorithm=ALGORITHM)


def unauthorized(message: str) -> HTTPException:
    return HTTPException(401, detail=message, headers={"WWW-Authenticate": "Bearer"})


def decode_access_token(token: str, settings: Settings) -> User:
    """Verify the signature and expiry; raise 401 for anything else."""
    try:
        claims = jwt.decode(
            token,
            _secret(settings),
            algorithms=[ALGORITHM],
            options={"require": ["sub", "role", "exp"]},
        )
    except jwt.ExpiredSignatureError:
        raise unauthorized("Your session has expired. Please sign in again.") from None
    except jwt.InvalidTokenError:
        raise unauthorized("Invalid token.") from None
    if claims["role"] not in ROLES:
        raise unauthorized("Invalid token.")
    return User(username=claims["sub"], role=claims["role"])


_bearer = HTTPBearer(auto_error=False)


async def current_user(
    settings: AppSettings,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> User:
    """The signed-in user. A missing, malformed, forged or expired token gives 401.

    Async on purpose: it runs in the request's own context, so the user and role
    it binds also reach the middleware's access log line.
    """
    if credentials is None:
        raise unauthorized("Missing bearer token.")
    user = decode_access_token(credentials.credentials, settings)
    structlog.contextvars.bind_contextvars(user=user.username, role=user.role)
    return user


CurrentUser = Annotated[User, Depends(current_user)]
