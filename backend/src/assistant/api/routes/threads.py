"""`GET /threads/{thread_id}`: a conversation's history, for its owner only (spec §3, §9)."""

from typing import Annotated, Any, Literal

from fastapi import APIRouter, Path
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel

from assistant.api.routes.chat import THREAD_ID_PATTERN, Agent
from assistant.errors import ThreadNotFoundError
from assistant.security.auth import CurrentUser

router = APIRouter(prefix="/threads", tags=["threads"])


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ThreadHistory(BaseModel):
    thread_id: str
    summary: str | None  # the turns older than `messages`, summarised (BE-20)
    messages: list[HistoryMessage]
    user_context: dict[str, Any] | None
    pending_action: dict[str, Any] | None  # an admin action waiting for approval


def history_messages(values: dict[str, Any]) -> list[HistoryMessage]:
    messages = []
    for message in values.get("messages", []):
        if isinstance(message, HumanMessage):
            messages.append(HistoryMessage(role="user", content=message.text))
        elif isinstance(message, AIMessage) and message.text:
            messages.append(HistoryMessage(role="assistant", content=message.text))
    return messages


@router.get("/{thread_id}")
async def get_thread(
    thread_id: Annotated[str, Path(pattern=THREAD_ID_PATTERN)],
    user: CurrentUser,
    agent: Agent,
) -> ThreadHistory:
    """403 if the thread is someone else's; 404 if it doesn't exist."""
    values = await agent.history(user, thread_id)
    if not values:
        raise ThreadNotFoundError()
    pending = await agent.pending_action(user, thread_id)
    return ThreadHistory(
        thread_id=thread_id,
        summary=values.get("summary"),
        messages=history_messages(values),
        user_context=values.get("user_context"),
        pending_action=pending,
    )
