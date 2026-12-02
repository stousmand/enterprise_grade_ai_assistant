from fastapi import APIRouter

router = APIRouter(tags=["health"])


@router.get("/health")
def health() -> dict[str, str]:
    """Liveness only; dependency status (LLM, Pinecone, MCP) comes with BE-21."""
    return {"status": "ok"}
