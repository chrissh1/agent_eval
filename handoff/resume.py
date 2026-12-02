"""Start Agent 2 from a snapshot without showing the handoff to the customer.

The user simulator keeps the original conversation. Agent 2 sees either that
same history or only the handoff text. A shared ``initial_state.message_history``
cannot express that split, so this orchestrator initializes the two sides itself.
"""

from __future__ import annotations

from tau2.agent.base_agent import is_valid_agent_history_message
from tau2.data_model.message import AssistantMessage, Message, ToolMessage, UserMessage
from tau2.data_model.simulation import SimulationRun
from tau2.environment.environment import Environment
from tau2.orchestrator.orchestrator import Orchestrator, Role
from tau2.user.user_simulator_base import is_valid_user_history_message

from handoff.methods import HandoffPacket
from handoff.pause import PausingOrchestrator, Snapshot


class ResumeOrchestrator(Orchestrator):
    """Continue a paused task with a new agent and the original customer."""

    def __init__(
        self,
        *args,
        user_history: list[Message],
        agent_history: list[Message],
        incoming: Message,
        handoff_message: Message | None = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self._user_history = user_history
        self._agent_history = agent_history
        self._incoming = incoming
        self._handoff_message = handoff_message

    def initialize(self) -> None:
        initial_state = self.task.initial_state
        self._initialize_environment(
            initialization_data=(
                initial_state.initialization_data if initial_state is not None else None
            ),
            initialization_actions=(
                initial_state.initialization_actions
                if initial_state is not None
                else None
            ),
            message_history=[],
        )
        if self.seed is not None:
            self.agent.set_seed(self.seed)
            self.user.set_seed(self.seed)

        self.user_state = self.user.get_init_state(
            message_history=[
                message
                for message in self._user_history
                if is_valid_user_history_message(message)
            ]
        )
        self.agent_state = self.agent.get_init_state(
            message_history=[
                message
                for message in self._agent_history
                if is_valid_agent_history_message(message)
            ]
        )
        self.trajectory = list(self._user_history)
        if self._handoff_message is not None:
            self.trajectory.append(self._handoff_message)
        self.message = self._incoming
        self.from_role, self.to_role = _roles_for_incoming(self._incoming)
        self.environment.sync_tools()


def _roles_for_incoming(message: Message) -> tuple[Role, Role]:
    if isinstance(message, UserMessage) and not message.is_tool_call():
        return Role.USER, Role.AGENT
    if isinstance(message, ToolMessage) and message.requestor == "assistant":
        return Role.ENV, Role.AGENT
    if isinstance(message, AssistantMessage) and not message.is_tool_call():
        return Role.AGENT, Role.USER
    raise ValueError(
        "Agent 2 must resume from a customer message, a tool result, or an agent message."
    )


def resume_with_handoff(
    paused: PausingOrchestrator,
    snapshot: Snapshot,
    packet: HandoffPacket,
    environment: Environment,
) -> SimulationRun:
    """Run a new agent from the handoff. The customer keeps the saved history."""
    from tau2.runner.build import build_agent, build_user

    if not snapshot.paused:
        raise RuntimeError("There is no paused write to hand off.")
    history = snapshot.messages
    if not history:
        raise RuntimeError("The paused conversation has no messages.")

    if packet.forward_messages:
        incoming = history[-1]
        agent_history = history[:-1]
        handoff_message = None
        user_history = history
    else:
        incoming = UserMessage(
            role="user",
            content=(
                "Another agent started this request and handed it to you. "
                "Use only the following handoff, then finish the customer's request.\n\n"
                f"{packet.text}"
            ),
        )
        agent_history = []
        handoff_message = incoming
        user_history = history

    task = paused.task
    model = paused.agent.llm
    llm_args = dict(paused.agent.llm_args or {})
    agent = build_agent(
        "llm_agent",
        environment,
        llm=model,
        llm_args=llm_args,
        task=task,
    )
    user = build_user(
        "user_simulator",
        environment,
        task,
        llm=paused.user.llm,
        llm_args=dict(paused.user.llm_args or {}),
    )
    orchestrator = ResumeOrchestrator(
        domain=environment.get_domain_name(),
        agent=agent,
        user=user,
        environment=environment,
        task=task,
        max_steps=paused.max_steps,
        seed=paused.seed,
        user_history=user_history,
        agent_history=agent_history,
        incoming=incoming,
        handoff_message=handoff_message,
    )
    expected_hash = snapshot.db_hash
    orchestrator.initialize()
    actual_hash = orchestrator.environment.get_db_hash()
    if actual_hash != expected_hash:
        raise RuntimeError(
            "Resumed database does not match the snapshot "
            f"({actual_hash} != {expected_hash})."
        )
    return orchestrator.run()
