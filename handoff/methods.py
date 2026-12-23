"""Turn a paused conversation into Agent 2's input.

Full conversation passes the message list through. The written and structured
summaries are new text produced by the same model, under a token cap.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

import tiktoken
from pydantic import BaseModel, Field, field_validator
from tau2.data_model.message import (
    AssistantMessage,
    Message,
    SystemMessage,
    ToolMessage,
    UserMessage,
)
from tau2.utils.llm_utils import extract_json_from_llm_response, generate

from handoff.config import DEFAULT_LLM_ARGS, DEFAULT_MODEL, LENGTH_LIMITS
from handoff.pause import Snapshot

_ENCODER = tiktoken.get_encoding("cl100k_base")


class HandoffMethod(str, Enum):
    BASELINE = "baseline"
    FULL = "full"
    WRITTEN = "written"
    STRUCTURED = "structured"


class StructuredHandoff(BaseModel):
    """Fields required by the proposal's structured summary."""

    goal: str = Field(description="What the customer wants done.")
    important_instructions: str = Field(
        description="Constraints, exceptions, and things that must stay unchanged."
    )
    confirmed_details: str = Field(
        description="Ids, items, addresses, and payment facts already established."
    )
    completed_steps: str = Field(description="Lookups and other steps already done.")
    remaining_actions: str = Field(
        description="The database change that was proposed but not executed."
    )

    @field_validator(
        "goal",
        "important_instructions",
        "confirmed_details",
        "completed_steps",
        "remaining_actions",
        mode="before",
    )
    @classmethod
    def _as_text(cls, value):
        """Keep each field a string when the model returns a list or object."""
        if isinstance(value, list):
            return "; ".join(str(item) for item in value)
        if isinstance(value, dict):
            return "; ".join(f"{key}: {item}" for key, item in value.items())
        return value


class HandoffPacket(BaseModel):
    """What Agent 2 receives, plus the text recorded for annotation."""

    method: HandoffMethod
    length: Optional[str] = None
    token_limit: Optional[int] = None
    text: str
    tokens: int
    truncated: bool = False
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    cost: Optional[float] = None
    generator_model: Optional[str] = None
    # Full conversation gives Agent 2 the original messages. Summaries do not.
    forward_messages: bool = False

    model_config = {"arbitrary_types_allowed": True}


def count_tokens(text: str) -> int:
    return len(_ENCODER.encode(text))


def trim_to_tokens(text: str, limit: int) -> tuple[str, bool]:
    """Cut text to ``limit`` cl100k tokens."""
    pieces = _ENCODER.encode(text)
    if len(pieces) <= limit:
        return text, False
    return _ENCODER.decode(pieces[:limit]), True


def render_transcript(messages: list[Message]) -> str:
    """Plain transcript of the messages Agent 1 has already produced."""
    lines: list[str] = []
    for message in messages:
        lines.append(_render_message(message))
    return "\n".join(line for line in lines if line)


def _render_message(message: Message) -> str:
    if isinstance(message, UserMessage):
        if message.is_tool_call():
            return "Customer tool call: " + _format_calls(message.tool_calls)
        return f"Customer: {message.content or ''}"
    if isinstance(message, AssistantMessage):
        if message.is_tool_call():
            return "Agent tool call: " + _format_calls(message.tool_calls)
        return f"Agent: {message.content or ''}"
    if isinstance(message, ToolMessage):
        body = message.content or ""
        if len(body) > 800:
            body = body[:800] + " ..."
        return f"Tool result ({message.id}): {body}"
    return ""


def _format_calls(calls) -> str:
    parts = []
    for call in calls or []:
        parts.append(f"{call.name}({call.arguments})")
    return "; ".join(parts)


def _pending_text(snapshot: Snapshot) -> str:
    if not snapshot.pending_tool_calls:
        return "The agent has not proposed a database change."
    return "Proposed but not executed: " + _format_calls(snapshot.pending_tool_calls)


def full_conversation(snapshot: Snapshot) -> HandoffPacket:
    """Agent 2 receives the saved history, without the unexecuted write."""
    text = render_transcript(snapshot.messages)
    return HandoffPacket(
        method=HandoffMethod.FULL,
        text=text,
        tokens=count_tokens(text),
        forward_messages=True,
    )


def written_summary(
    snapshot: Snapshot,
    length: str,
    *,
    model: str = DEFAULT_MODEL,
    llm_args: Optional[dict] = None,
) -> HandoffPacket:
    """One paragraph under the named length cap."""
    limit = LENGTH_LIMITS[length]
    transcript = render_transcript(snapshot.messages)
    # The cap applies to the paragraph Agent 2 reads. The request budget is
    # larger so the paragraph can finish before that trim.
    generation_tokens = max(limit, 800)
    reply = generate(
        model,
        [
            SystemMessage(
                role="system",
                content=(
                    "Summarize this customer-service conversation for another agent "
                    "who will finish the task. Include the customer's goal and every "
                    "constraint, preference, exception, and quantity they stated. "
                    "Include confirmed ids, items, addresses, and payment details. "
                    f"{_pending_text(snapshot)} "
                    f"Write one paragraph of at most {limit} tokens. "
                    "Do not invent facts or give the next agent advice that was not said."
                ),
            ),
            UserMessage(role="user", content=transcript),
        ],
        call_name="written_handoff",
        max_tokens=generation_tokens,
        **(DEFAULT_LLM_ARGS if llm_args is None else llm_args),
    )
    text, truncated = trim_to_tokens(reply.content or "", limit)
    usage = reply.usage or {}
    return HandoffPacket(
        method=HandoffMethod.WRITTEN,
        length=length,
        token_limit=limit,
        text=text,
        tokens=count_tokens(text),
        truncated=truncated,
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        cost=reply.cost,
        generator_model=(reply.raw_data or {}).get("model"),
        forward_messages=False,
    )


def structured_summary(
    snapshot: Snapshot,
    length: str,
    *,
    model: str = DEFAULT_MODEL,
    llm_args: Optional[dict] = None,
) -> HandoffPacket:
    """Labeled fields under the same caps as the written summary."""
    limit = LENGTH_LIMITS[length]
    transcript = render_transcript(snapshot.messages)
    # The cap applies to the text Agent 2 reads. The model still needs enough
    # output tokens to close the JSON object before that text is trimmed.
    generation_tokens = max(limit, 800)
    reply = generate(
        model,
        [
            SystemMessage(
                role="system",
                content=(
                    "Extract a handoff for the next customer-service agent. "
                    "Use only facts from the conversation. "
                    "important_instructions must include every constraint, exception, "
                    "and thing the customer said to leave unchanged. "
                    f"{_pending_text(snapshot)} "
                    "Put that unexecuted change in remaining_actions. "
                    f"Keep the five fields together within {limit} tokens. "
                    "Return only a JSON object with keys goal, important_instructions, "
                    "confirmed_details, completed_steps, and remaining_actions."
                ),
            ),
            UserMessage(role="user", content=transcript),
        ],
        call_name="structured_handoff",
        response_model=StructuredHandoff,
        response_validation_retries=1,
        max_tokens=generation_tokens,
        **(DEFAULT_LLM_ARGS if llm_args is None else llm_args),
    )
    parsed = StructuredHandoff.model_validate_json(
        extract_json_from_llm_response(reply.content or "")
    )
    text = render_structured(parsed)
    text, truncated = trim_to_tokens(text, limit)
    usage = reply.usage or {}
    return HandoffPacket(
        method=HandoffMethod.STRUCTURED,
        length=length,
        token_limit=limit,
        text=text,
        tokens=count_tokens(text),
        truncated=truncated,
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        cost=reply.cost,
        generator_model=(reply.raw_data or {}).get("model"),
        forward_messages=False,
    )


def render_structured(handoff: StructuredHandoff) -> str:
    return "\n".join(
        [
            f"Goal: {handoff.goal}",
            f"Important instructions: {handoff.important_instructions}",
            f"Confirmed details: {handoff.confirmed_details}",
            f"Completed steps: {handoff.completed_steps}",
            f"Remaining actions: {handoff.remaining_actions}",
        ]
    )


def make_handoff(
    method: HandoffMethod | str,
    snapshot: Snapshot,
    length: Optional[str] = None,
    *,
    model: str = DEFAULT_MODEL,
    llm_args: Optional[dict] = None,
) -> Optional[HandoffPacket]:
    """Build the handoff for one condition. Baseline has no handoff text."""
    method = HandoffMethod(method)
    if method is HandoffMethod.BASELINE:
        return None
    if not snapshot.paused:
        raise RuntimeError(
            "Cannot hand off a run that ended before a database write was proposed."
        )
    if method is HandoffMethod.FULL:
        return full_conversation(snapshot)
    if length not in LENGTH_LIMITS:
        raise ValueError(
            f"{method.value} requires length to be one of {sorted(LENGTH_LIMITS)}"
        )
    if method is HandoffMethod.WRITTEN:
        return written_summary(snapshot, length, model=model, llm_args=llm_args)
    if method is HandoffMethod.STRUCTURED:
        return structured_summary(snapshot, length, model=model, llm_args=llm_args)
    raise ValueError(f"Unknown handoff method: {method}")
