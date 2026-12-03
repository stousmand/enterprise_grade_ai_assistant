"""The two models the agents use (spec §2), and asking one for JSON.

`Models` is None-able on purpose: without `ANTHROPIC_API_KEY` the app still
runs, and each node takes its documented non-LLM path (rules, keyword routing,
a canned reply listing the evidence) and marks the answer degraded.
"""

import json
import re
from dataclasses import dataclass
from typing import Any, TypeVar

import structlog
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from assistant.config import Settings

log = structlog.get_logger(__name__)

Schema = TypeVar("Schema", bound=BaseModel)

_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


@dataclass(frozen=True)
class Models:
    fast: BaseChatModel  # Haiku: guard, routing, grounding, batch analysis
    smart: BaseChatModel  # Sonnet: answers and research plans


def build_models(settings: Settings) -> Models | None:
    """The Anthropic models, or None when no API key is configured."""
    if settings.anthropic_api_key is None:
        log.warning("llm_not_configured", reason="ANTHROPIC_API_KEY is not set")
        return None
    key = settings.anthropic_api_key

    def chat(model: str, max_tokens: int) -> ChatAnthropic:
        return ChatAnthropic(
            model=model,
            api_key=key,
            max_tokens=max_tokens,
            timeout=settings.llm_timeout_seconds,
            max_retries=2,
        )

    return Models(fast=chat(settings.llm_fast, 512), smart=chat(settings.llm_smart, 2048))


class LLMOutputError(ValueError):
    """The model's reply wasn't the JSON object the caller asked for."""


def parse_json(text: str, schema: type[Schema]) -> Schema:
    """The first JSON object in `text`, validated against `schema`.

    Models sometimes wrap JSON in prose or a code fence, so this looks for the
    outermost `{...}` rather than parsing the whole reply.
    """
    match = _JSON_OBJECT.search(text)
    if match is None:
        raise LLMOutputError(f"no JSON object in the reply: {text[:80]!r}")
    try:
        return schema.model_validate(json.loads(match.group(0)))
    except (json.JSONDecodeError, ValidationError) as exc:
        raise LLMOutputError(f"reply doesn't match {schema.__name__}: {exc}") from exc


async def ask_json(
    model: BaseChatModel, system: str, user: str, schema: type[Schema], **config: Any
) -> Schema:
    """Ask for a JSON object matching `schema`. Raises `LLMOutputError` or the model's error."""
    reply = await model.ainvoke(
        [SystemMessage(content=system), HumanMessage(content=user)], config=config or None
    )
    return parse_json(reply.text, schema)
