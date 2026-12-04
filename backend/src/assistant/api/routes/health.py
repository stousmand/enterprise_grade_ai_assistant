"""`GET /health`: liveness plus each dependency's last known status (spec §3, §11)."""

from typing import Any

from fastapi import APIRouter, Request

router = APIRouter(tags=["health"])


@router.get("/health")
def health(request: Request) -> dict[str, Any]:
    """Always 200 while the app runs. `status` is `ok`, or `degraded` when a dependency
    is down, not configured, disabled or failing on purpose (`FAULT_*`). Nothing is
    called to answer this: each dependency reports how its last call went."""
    return request.app.state.health.report()
