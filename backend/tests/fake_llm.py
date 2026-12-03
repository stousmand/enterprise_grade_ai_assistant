"""A scripted chat model for tests: no network, no keys (backend tasks.md conventions).

`ScriptedChatModel(reply)` answers every call with `reply(messages)`: a string,
an `AIMessage` (to make tool calls, see `tool_call`), or an exception to raise.
It records each call's messages in `.calls`, and streams a text reply word by
word so the graph's `messages` mode sees tokens. `bind_tools` records the tool
names it was given in `.bound` and returns the same model.
"""

import json
import re
import uuid
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from typing import Any

from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.messages.tool import tool_call_chunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import ConfigDict, Field

Reply = Callable[[list[BaseMessage]], str | AIMessage | Exception]


def prompt_text(messages: Sequence[BaseMessage]) -> str:
    """Every message's text, joined: handy for matching in a `reply` function."""
    return "\n".join(message.text for message in messages)


def tool_call(name: str, **args: Any) -> AIMessage:
    """A reply that calls one tool."""
    return tool_calls((name, args))


def tool_calls(*calls: tuple[str, dict[str, Any]]) -> AIMessage:
    """A reply that calls several tools at once."""
    return AIMessage(
        content="",
        tool_calls=[
            {"name": name, "args": args, "id": f"call_{uuid.uuid4().hex[:8]}"}
            for name, args in calls
        ],
    )


def replies(*answers: str | AIMessage | Exception) -> Reply:
    """A `reply` that returns `answers` in order, then repeats the last one."""
    queue = list(answers)

    def reply(messages: list[BaseMessage]) -> str | AIMessage | Exception:
        return queue.pop(0) if len(queue) > 1 else queue[0]

    return reply


class ScriptedChatModel(BaseChatModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    reply: Reply
    calls: list[list[BaseMessage]] = Field(default_factory=list)
    bound: list[list[str]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    @property
    def prompts(self) -> list[str]:
        return [prompt_text(call) for call in self.calls]

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "ScriptedChatModel":
        self.bound.append([tool["name"] for tool in tools])
        return self

    def _answer(self, messages: list[BaseMessage]) -> str | AIMessage:
        self.calls.append(list(messages))
        result = self.reply(list(messages))
        if isinstance(result, Exception):
            raise result
        return result

    def _chunks(self, messages: list[BaseMessage]) -> Iterator[ChatGenerationChunk]:
        answer = self._answer(messages)
        if isinstance(answer, AIMessage):
            chunks = [
                tool_call_chunk(
                    name=call["name"], args=json.dumps(call["args"]), id=call["id"], index=i
                )
                for i, call in enumerate(answer.tool_calls)
            ]
            message = AIMessageChunk(content=answer.text, tool_call_chunks=chunks)
            yield ChatGenerationChunk(message=message)
            return
        for piece in re.findall(r"\S+\s*|\s+", answer):
            yield ChatGenerationChunk(message=AIMessageChunk(content=piece))

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        answer = self._answer(messages)
        message = answer if isinstance(answer, AIMessage) else AIMessage(content=answer)
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        for chunk in self._chunks(messages):
            if run_manager:
                run_manager.on_llm_new_token(chunk.text, chunk=chunk)
            yield chunk

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        for chunk in self._chunks(messages):
            if run_manager:
                await run_manager.on_llm_new_token(chunk.text, chunk=chunk)
            yield chunk
