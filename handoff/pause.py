"""Stop a retail simulation before the first database write."""

from __future__ import annotations

import time
from copy import deepcopy
from typing import Optional

from pydantic import BaseModel, Field

from tau2.agent.llm_agent import LLMAgent
from tau2.data_model.message import Message, ToolCall
from tau2.data_model.tasks import Task
from tau2.environment.environment import Environment
from tau2.orchestrator.orchestrator import Orchestrator, Role
from tau2.user.user_simulator import UserSimulator
from tau2.utils.llm_utils import get_cost
from tau2.utils.utils import get_now

from handoff.config import DEFAULT_LLM_ARGS, DEFAULT_MAX_STEPS, DEFAULT_MODEL


class Snapshot(BaseModel):
    """Conversation and database identity captured before the first write."""

    task_id: str
    paused: bool
    messages: list[Message] = Field(default_factory=list)
    pending_tool_calls: list[ToolCall] = Field(default_factory=list)
    db_hash: str
    termination_reason: Optional[str] = None
    agent_cost: Optional[float] = None
    user_cost: Optional[float] = None

    model_config = {"arbitrary_types_allowed": True}


def mutating_tool_names(environment: Environment) -> set[str]:
    """Tool names that change the retail database."""
    toolkit = environment.tools
    return {
        name
        for name in toolkit.get_tools()
        if toolkit.tool_mutates_state(name)
    }


class PausingOrchestrator(Orchestrator):
    """Half-duplex runner that can stop when the agent proposes a write.

    The pending tool call stays on ``self.message`` and in the trajectory so
    the same agent can continue. ``history_without_pending_write`` omits it
    for a new agent, which would otherwise execute the call on its first step.
    """

    def __init__(self, *args, allow_writes: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.allow_writes = allow_writes
        self.paused_for_handoff = False
        self.pending_tool_calls: list[ToolCall] = []
        self._write_tools = mutating_tool_names(self.environment)

    def step(self) -> None:
        if self._should_pause():
            self.paused_for_handoff = True
            self.pending_tool_calls = list(self.message.tool_calls or [])
            self.done = True
            return
        super().step()

    def _should_pause(self) -> bool:
        if self.allow_writes or self.paused_for_handoff:
            return False
        if self.from_role != Role.AGENT or self.to_role != Role.ENV:
            return False
        if not getattr(self.message, "is_tool_call", lambda: False)():
            return False
        return any(call.name in self._write_tools for call in self.message.tool_calls)

    def history_without_pending_write(self) -> list[Message]:
        """Messages the customer and tools have already produced.

        Drops the trailing assistant message when it is the unexecuted write.
        """
        history = list(self.trajectory)
        if (
            self.paused_for_handoff
            and history
            and history[-1] is self.message
        ):
            history = history[:-1]
        return deepcopy(history)

    def snapshot(self) -> Snapshot:
        history = self.history_without_pending_write()
        agent_cost, user_cost = get_cost(history)
        reason = self.termination_reason.value if self.termination_reason else None
        return Snapshot(
            task_id=self.task.id,
            paused=self.paused_for_handoff,
            messages=history,
            pending_tool_calls=deepcopy(self.pending_tool_calls),
            db_hash=self.environment.get_db_hash() or "",
            termination_reason=reason,
            agent_cost=agent_cost,
            user_cost=user_cost,
        )

    def _start_clock(self) -> None:
        """Record a start time when this runner did not go through ``run``."""
        if self._run_start_perf is None:
            self._run_start_time = get_now()
            self._run_start_perf = time.perf_counter()

    def continue_after_pause(self):
        """Let the same agent execute the write it already proposed."""
        if not self.paused_for_handoff:
            raise RuntimeError("The simulation is not paused before a write.")
        self._start_clock()
        self.allow_writes = True
        self.paused_for_handoff = False
        self.done = False
        self.termination_reason = None
        while not self.done:
            self.step()
            self._check_termination()
        return self._finalize()


def run_until_pause(
    task: Task,
    environment: Environment,
    *,
    model: str = DEFAULT_MODEL,
    llm_args: Optional[dict] = None,
    max_steps: int = DEFAULT_MAX_STEPS,
    seed: int = 0,
) -> tuple[PausingOrchestrator, Snapshot]:
    """Run Agent 1 until it proposes a write or the conversation ends."""
    from tau2.runner.build import build_agent, build_user

    args = dict(DEFAULT_LLM_ARGS if llm_args is None else llm_args)
    agent = build_agent(
        "llm_agent",
        environment,
        llm=model,
        llm_args=args,
        task=task,
    )
    user = build_user(
        "user_simulator",
        environment,
        task,
        llm=model,
        llm_args=args,
    )
    if not isinstance(agent, LLMAgent):
        raise TypeError(f"Expected LLMAgent, got {type(agent).__name__}")
    if not isinstance(user, UserSimulator):
        raise TypeError(f"Expected UserSimulator, got {type(user).__name__}")

    orchestrator = PausingOrchestrator(
        domain=environment.get_domain_name(),
        agent=agent,
        user=user,
        environment=environment,
        task=task,
        max_steps=max_steps,
        seed=seed,
    )
    orchestrator._start_clock()
    orchestrator.initialize()
    while not orchestrator.done:
        orchestrator.step()
        orchestrator._check_termination()
    return orchestrator, orchestrator.snapshot()
