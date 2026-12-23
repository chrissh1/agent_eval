"""Run one handoff condition and store the τ-bench result.

Baseline continues the original agent after the pause. The other methods build
a handoff from that same snapshot and start a new agent. The customer simulator
always keeps the original conversation.

Example:
    python -m handoff.run --task-id 0 --method full
    python -m handoff.run --task-id 0 --method written --length short
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

from tau2.data_model.message import AssistantMessage, UserMessage
from tau2.data_model.semantic_communication import CommunicateScorer, CommunicateScoring
from tau2.data_model.simulation import SimulationRun
from tau2.data_model.tasks import RewardType
from tau2.domains.retail.environment import get_environment, get_tasks
from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation

from handoff.config import (
    DEFAULT_MAX_STEPS,
    DEFAULT_MODEL,
    DEFAULT_SEED,
    DOMAIN,
    RUNS_DIR,
    TASK_SPLIT,
)
from handoff.judge import judge_assertions
from handoff.methods import HandoffMethod, HandoffPacket, make_handoff
from handoff.pause import Snapshot, run_until_pause
from handoff.resume import resume_with_handoff


def run_condition(
    task_id: str,
    method: HandoffMethod | str,
    *,
    length: Optional[str] = None,
    model: str = DEFAULT_MODEL,
    max_steps: int = DEFAULT_MAX_STEPS,
    seed: int = DEFAULT_SEED,
) -> SimulationRun:
    """Run one task under one handoff condition."""
    method = HandoffMethod(method)
    task = _load_task(task_id)
    environment = get_environment()
    paused, snapshot = run_until_pause(
        task,
        environment,
        model=model,
        max_steps=max_steps,
        seed=seed,
    )
    if method is HandoffMethod.BASELINE:
        if not snapshot.paused:
            result = paused._finalize()
        else:
            result = paused.continue_after_pause()
        packet = None
    elif not snapshot.paused:
        result = paused._finalize()
        packet = None
    else:
        packet = make_handoff(method, snapshot, length, model=model)
        result = resume_with_handoff(
            paused,
            snapshot,
            packet,
            get_environment(),
        )
    result.info = _result_info(snapshot, packet, method, length)
    result.info["model"] = model
    if method is not HandoffMethod.BASELINE and not snapshot.paused:
        result.info["handoff_note"] = (
            "Agent 1 ended before proposing a database write, so no handoff was sent."
        )
    try:
        result.reward_info = _score(result, task)
    except Exception as exc:
        result.info["score_error"] = str(exc)
        result.reward_info = _score_database_only(result, task)
        result.info["score_note"] = (
            "Stored the database reward after the full scorer failed."
        )
    result.info.update(continuation_metrics(result))
    return result


def save_run(result: SimulationRun, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "simulation.json"
    path.write_text(result.model_dump_json(indent=2) + "\n")
    return path


def _score(result: SimulationRun, task):
    criteria = task.evaluation_criteria
    needs_judge = (
        criteria
        and criteria.nl_assertions
        and RewardType.NL_ASSERTION in criteria.reward_basis
    )
    if needs_judge:
        # Keep τ-bench replay and all other checks, without changing its global judge.
        task = task.model_copy(deep=True)
        task.evaluation_criteria.reward_basis.remove(RewardType.NL_ASSERTION)
    score = evaluate_simulation(
        simulation=result,
        task=task,
        evaluation_type=EvaluationType.ALL,
        solo_mode=False,
        domain=DOMAIN,
        communicate_scoring=CommunicateScoring(scorer=CommunicateScorer.SUBSTRING),
    )
    if needs_judge and score.reward_basis is not None:
        checks = judge_assertions(result.messages, criteria.nl_assertions)
        nl_reward = float(all(check.met for check in checks))
        score.nl_assertions = checks
        score.reward_basis = criteria.reward_basis
        score.reward_breakdown[RewardType.NL_ASSERTION] = nl_reward
        score.reward *= nl_reward
    return score


def _score_database_only(result: SimulationRun, task):
    """Database end-state reward, without the natural-language judge."""
    return evaluate_simulation(
        simulation=result,
        task=task,
        evaluation_type=EvaluationType.ENV,
        solo_mode=False,
        domain=DOMAIN,
        communicate_scoring=CommunicateScoring(scorer=CommunicateScorer.SUBSTRING),
    )


def _result_info(
    snapshot: Snapshot,
    packet: Optional[HandoffPacket],
    method: HandoffMethod,
    length: Optional[str],
) -> dict:
    messages = snapshot.messages
    return {
        "method": method.value,
        "length": length,
        "paused_for_handoff": snapshot.paused,
        "pause_termination": snapshot.termination_reason,
        "db_hash_at_pause": snapshot.db_hash,
        "pending_tool_calls": [
            call.model_dump(mode="json") for call in snapshot.pending_tool_calls
        ],
        "handoff": None if packet is None else packet.model_dump(mode="json"),
        "phase1_agent_cost": snapshot.agent_cost,
        "phase1_user_cost": snapshot.user_cost,
        "phase1_user_turns": sum(
            isinstance(message, UserMessage) and not message.is_tool_call()
            for message in messages
        ),
        # Full conversation forwards these messages, so Agent 2's actions follow them.
        "snapshot_message_count": len(messages),
    }


def continuation_metrics(result: SimulationRun) -> dict:
    """Tool calls and customer turns that belong to the continuation, not phase 1."""
    messages = result.messages or []
    info = result.info or {}
    pending_ids = {
        call["id"] for call in info.get("pending_tool_calls") or [] if call.get("id")
    }
    marker = "Another agent started this request and handed it to you."
    method = info.get("method")
    start = 0
    if method == HandoffMethod.BASELINE.value and pending_ids:
        for index, message in enumerate(messages):
            if isinstance(message, AssistantMessage) and any(
                call.id in pending_ids for call in message.tool_calls or []
            ):
                start = index
                break
    elif method == HandoffMethod.FULL.value:
        start = int(info.get("snapshot_message_count") or 0)
    else:
        for index, message in enumerate(messages):
            if (
                isinstance(message, UserMessage)
                and message.content
                and message.content.startswith(marker)
            ):
                start = index + 1
                break
    after = messages[start:]
    tool_calls = []
    for message in after:
        if isinstance(message, AssistantMessage) and message.tool_calls:
            tool_calls.extend(call.name for call in message.tool_calls)
    user_turns = sum(
        isinstance(message, UserMessage)
        and not message.is_tool_call()
        and not (message.content or "").startswith(marker)
        for message in after
    )
    return {
        "tool_calls_after_handoff": tool_calls,
        "user_turns_after_handoff": user_turns,
    }


def _load_task(task_id: str):
    matches = [task for task in get_tasks(TASK_SPLIT) if task.id == task_id]
    if not matches:
        raise KeyError(f"Retail task {task_id!r} is not in the {TASK_SPLIT} split.")
    return matches[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one retail handoff condition.")
    parser.add_argument("--task-id", required=True)
    parser.add_argument(
        "--method",
        required=True,
        choices=[method.value for method in HandoffMethod],
    )
    parser.add_argument("--length", choices=["short", "long"])
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--save-dir", type=Path)
    args = parser.parse_args()
    method = HandoffMethod(args.method)
    if method in {HandoffMethod.WRITTEN, HandoffMethod.STRUCTURED} and not args.length:
        parser.error(f"{method.value} requires --length short or --length long")

    result = run_condition(
        args.task_id,
        method,
        length=args.length,
        model=args.model,
        max_steps=args.max_steps,
        seed=args.seed,
    )
    metrics = continuation_metrics(result)
    result.info = {**(result.info or {}), **metrics}
    label = method.value if not args.length else f"{method.value}-{args.length}"
    directory = args.save_dir or (
        RUNS_DIR / label / f"task-{args.task_id}-seed-{args.seed}"
    )
    path = save_run(result, directory)
    reward = result.reward_info.reward if result.reward_info else None
    print(json.dumps({"path": str(path), "reward": reward, **metrics}, indent=2))


if __name__ == "__main__":
    main()
