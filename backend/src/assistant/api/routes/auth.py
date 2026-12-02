import structlog
from fastapi import APIRouter
from pydantic import BaseModel, Field

from assistant.api.deps import AppSettings
from assistant.security.auth import Role, authenticate, create_access_token, unauthorized

router = APIRouter(prefix="/auth", tags=["auth"])

log = structlog.get_logger(__name__)


class LoginRequest(BaseModel):
    # Extra fields such as "role" are ignored; the role comes from the user record.
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class LoginResponse(BaseModel):
    access_token: str
    role: Role


@router.post("/login")
def login(body: LoginRequest, settings: AppSettings) -> LoginResponse:
    """Check the credentials and return a JWT plus the role (frontend.md §5)."""
    user = authenticate(body.username, body.password)
    if user is None:
        log.warning("login_failed", username=body.username)
        raise unauthorized("Invalid username or password.")
    log.info("login_succeeded", user=user.username, role=user.role)
    return LoginResponse(access_token=create_access_token(user, settings), role=user.role)
