"""Offline checks for the pause, the task split, and the full-conversation handoff."""

from tau2.agent.base_agent import HalfDuplexAgent
from tau2.agent.llm_agent import LLMAgentState
from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage
from tau2.data_model.simulation import TerminationReason
from tau2.domains.retail.environment import get_environment, get_tasks
from tau2.user.user_simulator_base import HalfDuplexUser, UserState

from handoff.methods import StructuredHandoff, full_conversation, render_structured, trim_to_tokens
from handoff.pause import PausingOrchestrator
from handoff.resume import ResumeOrchestrator
from handoff.run import continuation_metrics
from handoff.tasks import allocate


class ScriptedUser(HalfDuplexUser):
    def __init__(self, replies: list[str]):
        super().__init__(instructions="scripted")
        self.replies = list(replies)

    def get_init_state(self, message_history=None):
        return UserState(system_messages=[], messages=list(message_history or []))

    def generate_next_message(self, message, state):
        reply = UserMessage(role="user", content=self.replies.pop(0))
        state.messages.append(reply)
        return reply, state


class ScriptedAgent(HalfDuplexAgent):
    def __init__(self, replies: list[AssistantMessage]):
        super().__init__(tools=[], domain_policy="scripted")
        self.replies = list(replies)

    def get_init_state(self, message_history=None):
        return LLMAgentState(system_messages=[], messages=list(message_history or []))

    def generate_next_message(self, message, state):
        reply = self.replies.pop(0)
        state.messages.append(reply)
        return reply, state


def _tool(name: str, arguments: dict, call_id: str) -> AssistantMessage:
    return AssistantMessage(
        role="assistant",
        tool_calls=[ToolCall(id=call_id, name=name, arguments=arguments)],
    )


def test_allocate_is_balanced_and_disjoint():
    records = []
    for tool, count in (("exchange", 6), ("cancel", 4), ("return", 2)):
        for index in range(count):
            records.append(
                {
                    "task_id": f"{tool}-{index}",
                    "write_tool": tool,
                    "constraint_score": count - index,
                }
            )
    records.append(
        {
            "task_id": "0",
            "write_tool": "exchange",
            "constraint_score": 9,
        }
    )
    dev, evaluation = allocate(records, dev_n=4, eval_n=6, pin_dev=("0",))
    dev_ids = [record["task_id"] for record in dev]
    eval_ids = [record["task_id"] for record in evaluation]
    assert dev_ids[0] == "0"
    assert len(dev_ids) == 4
    assert len(eval_ids) == 6
    assert set(dev_ids).isdisjoint(eval_ids)
    assert len({record["write_tool"] for record in evaluation}) == 3


def test_summary_fields_and_token_cap():
    text = render_structured(
        StructuredHandoff(
            goal="Exchange two items",
            important_instructions="Keep the address. If no RGB keyboard, accept no backlight.",
            confirmed_details="Order #W2378156",
            completed_steps="Looked up the order",
            remaining_actions="exchange_delivered_order_items was not executed",
        )
    )
    assert "Important instructions:" in text
    parsed = StructuredHandoff.model_validate(
        {
            "goal": "Exchange two items.",
            "important_instructions": "Use no backlight if RGB is unavailable.",
            "confirmed_details": {"order_id": "#W2378156"},
            "completed_steps": ["Looked up the order"],
            "remaining_actions": ["Call exchange_delivered_order_items"],
        }
    )
    assert parsed.completed_steps == "Looked up the order"
    assert "order_id" in parsed.confirmed_details
    text = render_structured(parsed)
    assert "Remaining actions:" in text
    trimmed, cut = trim_to_tokens(text, 8)
    assert cut
    assert trim_to_tokens(trimmed, 8)[1] is False


def test_pause_happens_before_the_write_executes():
    environment = get_environment()
    before = environment.get_db_hash()
    task = next(task for task in get_tasks("base") if task.id == "0")
    agent = ScriptedAgent(
        [
            _tool("get_order_details", {"order_id": "#W2378156"}, "read-1"),
            _tool(
                "exchange_delivered_order_items",
                {
                    "order_id": "#W2378156",
                    "item_ids": ["1151293680"],
                    "new_item_ids": ["7706410293"],
                    "payment_method_id": "credit_card_9513926",
                },
                "write-1",
            ),
        ]
    )
    user = ScriptedUser(["Please exchange the keyboard and the thermostat."])
    orchestrator = PausingOrchestrator(
        domain="retail",
        agent=agent,
        user=user,
        environment=environment,
        task=task,
        max_steps=20,
        seed=0,
    )
    orchestrator.initialize()
    while not orchestrator.done:
        orchestrator.step()
        orchestrator._check_termination()

    snapshot = orchestrator.snapshot()
    assert snapshot.paused
    assert [call.name for call in snapshot.pending_tool_calls] == [
        "exchange_delivered_order_items"
    ]
    assert environment.get_db_hash() == before
    assert all(
        not (
            isinstance(message, AssistantMessage)
            and any(call.id == "write-1" for call in message.tool_calls or [])
        )
        for message in snapshot.messages
    )
    packet = full_conversation(snapshot)
    assert packet.forward_messages
    assert "exchange_delivered_order_items" not in packet.text

    orchestrator.allow_writes = True
    orchestrator.paused_for_handoff = False
    orchestrator.done = False
    orchestrator.step()
    assert any(
        isinstance(message, ToolMessage) and message.id == "write-1"
        for message in orchestrator.trajectory
    )
    orchestrator._start_clock()
    orchestrator.done = True
    orchestrator.termination_reason = TerminationReason.USER_STOP
    result = orchestrator._finalize()
    assert result.duration is not None and result.duration >= 0


def test_resume_uses_the_saved_history_and_the_same_database():
    environment = get_environment()
    task = next(task for task in get_tasks("base") if task.id == "0")
    orchestrator = PausingOrchestrator(
        domain="retail",
        agent=ScriptedAgent(
            [
                _tool("get_order_details", {"order_id": "#W2378156"}, "read-1"),
                _tool(
                    "exchange_delivered_order_items",
                    {
                        "order_id": "#W2378156",
                        "item_ids": ["1151293680"],
                        "new_item_ids": ["7706410293"],
                        "payment_method_id": "credit_card_9513926",
                    },
                    "write-1",
                ),
            ]
        ),
        user=ScriptedUser(["Please exchange both items and keep the address."]),
        environment=environment,
        task=task,
        max_steps=20,
        seed=0,
    )
    orchestrator.initialize()
    while not orchestrator.done:
        orchestrator.step()
        orchestrator._check_termination()
    snapshot = orchestrator.snapshot()
    resumed = ResumeOrchestrator(
        domain="retail",
        agent=ScriptedAgent(
            [AssistantMessage(role="assistant", content="I will finish the exchange.")]
        ),
        user=ScriptedUser(["###STOP###"]),
        environment=get_environment(),
        task=task,
        max_steps=20,
        seed=0,
        user_history=snapshot.messages,
        agent_history=snapshot.messages[:-1],
        incoming=snapshot.messages[-1],
    )
    resumed.initialize()
    assert resumed.environment.get_db_hash() == snapshot.db_hash
    assert all(
        not (
            isinstance(message, AssistantMessage)
            and any(call.id == "write-1" for call in message.tool_calls or [])
        )
        for message in resumed.user_state.messages
    )
    resumed.step()
    assert resumed.environment.get_db_hash() == snapshot.db_hash
    assert resumed.trajectory[-1].content == "I will finish the exchange."


def test_full_conversation_metrics_omit_phase_one_tools():
    from types import SimpleNamespace

    messages = [
        UserMessage(role="user", content="Please exchange both items."),
        _tool("get_order_details", {"order_id": "#W2378156"}, "read-1"),
        UserMessage(role="user", content="Yes, proceed."),
        _tool(
            "exchange_delivered_order_items",
            {"order_id": "#W2378156"},
            "write-2",
        ),
    ]
    result = SimpleNamespace(
        messages=messages,
        info={
            "method": "full",
            "snapshot_message_count": 3,
            "pending_tool_calls": [{"id": "write-1"}],
        },
    )
    metrics = continuation_metrics(result)
    assert metrics["tool_calls_after_handoff"] == ["exchange_delivered_order_items"]
    assert metrics["user_turns_after_handoff"] == 0


def main() -> None:
    test_allocate_is_balanced_and_disjoint()
    test_summary_fields_and_token_cap()
    test_pause_happens_before_the_write_executes()
    test_resume_uses_the_saved_history_and_the_same_database()
    test_full_conversation_metrics_omit_phase_one_tools()
    print("handoff checks passed")


if __name__ == "__main__":
    main()
