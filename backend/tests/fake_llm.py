"""A scripted chat model for tests: no network, no keys (backend tasks.md conventions).

`ScriptedChatModel(reply)` answers every call with `reply(messages)`, a string
or an exception to raise. It records each call's messages in `.calls`, and
streams its reply word by word so the graph's `messages` mode sees tokens.
"""

import re
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from typing import Any

from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import ConfigDict, Field

Reply = Callable[[list[BaseMessage]], str | Exception]


def prompt_text(messages: Sequence[BaseMessage]) -> str:
    """Every message's text, joined: handy for matching in a `reply` function."""
    return "\n".join(message.text for message in messages)


def replies(*answers: str | Exception) -> Reply:
    """A `reply` that returns `answers` in order, then repeats the last one."""
    queue = list(answers)

    def reply(messages: list[BaseMessage]) -> str | Exception:
        return queue.pop(0) if len(queue) > 1 else queue[0]

    return reply


class ScriptedChatModel(BaseChatModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    reply: Reply
    calls: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    @property
    def prompts(self) -> list[str]:
        return [prompt_text(call) for call in self.calls]

    def _answer(self, messages: list[BaseMessage]) -> str:
        self.calls.append(list(messages))
        result = self.reply(list(messages))
        if isinstance(result, Exception):
            raise result
        return result

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        text = self._answer(messages)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        for piece in re.findall(r"\S+\s*|\s+", self._answer(messages)):
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=piece))
            if run_manager:
                run_manager.on_llm_new_token(piece, chunk=chunk)
            yield chunk

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        for piece in re.findall(r"\S+\s*|\s+", self._answer(messages)):
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=piece))
            if run_manager:
                await run_manager.on_llm_new_token(piece, chunk=chunk)
            yield chunk
