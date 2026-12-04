"""The two models the agents use (spec §2), and asking one for JSON.

`Models` is None-able on purpose: without `ANTHROPIC_API_KEY` the app still
runs, and each node takes its documented non-LLM path (rules, keyword routing,
a canned reply listing the evidence) and marks the answer degraded.
"""

import asyncio
import json
import re
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

import structlog
from langchain_anthropic import ChatAnthropic
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable
from pydantic import BaseModel, ConfigDict, ValidationError

from assistant.config import Settings
from assistant import resilience
from assistant.resilience import Health, InjectedFault, is_transient, retrying

log = structlog.get_logger(__name__)

Schema = TypeVar("Schema", bound=BaseModel)

_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


@dataclass(frozen=True)
class Models:
    fast: BaseChatModel  # Haiku: guard, routing, grounding, batch analysis
    smart: BaseChatModel  # Sonnet: answers and research plans


class ResilientChatModel(BaseChatModel):
    """Wraps a chat model with tenacity retries, `FAULT_LLM`, and health reporting.

    It delegates to the inner model's `_agenerate` / `_astream`, so the base class
    still emits the token callbacks once (LangGraph's `messages` mode). A stream
    is only retried until its first chunk: after that, a failure is raised, and
    the caller's fallback (Sonnet → Haiku → canned reply) takes over.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    inner: BaseChatModel
    name_in_health: str = "llm:smart"
    fault: bool = False
    health: Health | None = None

    @property
    def _llm_type(self) -> str:
        return f"resilient-{self.inner._llm_type}"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Runnable[Any, BaseMessage]:
        """Format the tools the inner model's way, then bind them to this wrapper."""
        bound = self.inner.bind_tools(tools, **kwargs)
        return self.bind(**getattr(bound, "kwargs", {}))

    def _check_fault(self) -> None:
        if self.fault:
            raise InjectedFault("FAULT_LLM")

    def _report(self, exc: BaseException | None) -> None:
        if self.health is None:
            return
        if exc is None:
            self.health.ok(self.name_in_health)
        else:
            self.health.failed(self.name_in_health, exc)

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        try:
            async for attempt in retrying(self.name_in_health):
                with attempt:
                    self._check_fault()
                    result = await self.inner._agenerate(messages, stop=stop, **kwargs)
        except Exception as exc:
            self._report(exc)
            raise
        self._report(None)
        return result

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        attempt = 0
        while True:
            attempt += 1
            started = False
            try:
                self._check_fault()
                async for chunk in self.inner._astream(messages, stop=stop, **kwargs):
                    started = True
                    yield chunk
            except Exception as exc:
                if started or attempt >= resilience.ATTEMPTS or not is_transient(exc):
                    self._report(exc)
                    raise
                log.warning(
                    "retrying", what=self.name_in_health, attempt=attempt,
                    error=type(exc).__name__,
                )
                await asyncio.sleep(resilience.backoff(attempt))
                continue
            self._report(None)
            return

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        raise NotImplementedError("the agents call models asynchronously")


def resilient(models: Models, settings: Settings, health: Health | None = None) -> Models:
    """Wrap both models with retries, `FAULT_LLM` and health reporting."""

    def wrap(model: BaseChatModel, name: str) -> ResilientChatModel:
        return ResilientChatModel(
            inner=model, name_in_health=name, fault=settings.fault_llm, health=health
        )

    return Models(fast=wrap(models.fast, "llm:fast"), smart=wrap(models.smart, "llm:smart"))


def build_models(settings: Settings, health: Health | None = None) -> Models | None:
    """The Anthropic models, wrapped by `resilient()`; None when no API key is configured."""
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
            max_retries=0,  # the wrapper retries, with tenacity
        )

    models = Models(fast=chat(settings.llm_fast, 512), smart=chat(settings.llm_smart, 2048))
    return resilient(models, settings, health)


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
