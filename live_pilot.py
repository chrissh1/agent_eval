"""Run one paired Gemini trial on a selected base retail task."""

import argparse
import json
import math
import os
import re
import sys
import time
from datetime import UTC, date, datetime
from pathlib import Path
from unittest.mock import patch

os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

import requests
from dotenv import dotenv_values
from loguru import logger
from tau2.data_model.message import (
    MultiToolMessage,
    SystemMessage,
    UserMessage,
)
from tau2.data_model.semantic_communication import CommunicateScoring
from tau2.domains.retail.environment import get_environment, get_tasks
from tau2.domains.retail.utils import RETAIL_DATA_DIR
from tau2.evaluator import evaluator_nl_assertions
from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation
from tau2.orchestrator.orchestrator import Orchestrator, Role
from tau2.runner.build import build_agent, build_user
from tau2.utils import llm_utils
from tau2.utils.utils import get_now

from handoff_protocol import (
    CONDITIONS,
    CONTROLS,
    PROTOCOL,
    SUMMARY_FIELDS,
    new_branch,
    prepare_summary,
)
from offline_pilot import (
    ROOT,
    SOURCE,
    compact,
    public_message,
    revision,
)

MODEL_ARGS = {"num_retries": 0, "timeout": 60, "max_tokens": 2048}
SUMMARY_ARGS = {key: value for key, value in MODEL_ARGS.items() if key != "max_tokens"}
MAX_STEPS = 100


def save_json(path, value):
    # Each invocation owns a new directory. Readers see only complete JSON files.
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temp.replace(path)


class TrialStop(Exception):
    """A resource limit or a provider error ended this trial."""


class RequestLedger:
    def __init__(self, max_calls, stop_at_usd, text_rates=None):
        self.max_calls = max_calls
        self.stop_at_usd = stop_at_usd
        self.text_rates = text_rates
        self.calls = []
        self.phase = "prefix"

    def totals(self, phase=None, stage=None):
        calls = (
            self.calls
            if phase is None
            else [c for c in self.calls if c["phase"] == phase]
        )
        if stage is not None:
            calls = [c for c in calls if c["stage"] == stage]
        generations = [c for c in calls if c["kind"] != "count_tokens"]

        def total(field):
            values = [c.get(field) for c in generations]
            return sum(values) if all(v is not None for v in values) else None

        return dict(
            generation_calls=len(generations),
            count_requests=len(calls) - len(generations),
            prompt_tokens=total("prompt_tokens"),
            completion_tokens=total("completion_tokens"),
            estimated_cost_usd=total("estimated_cost_usd"),
        )

    def invoke(self, kind, operation):
        if len(self.calls) >= self.max_calls:
            raise TrialStop("request_limit")
        if self.stop_at_usd is not None:
            cost = self.totals()["estimated_cost_usd"]
            if cost is None or cost >= self.stop_at_usd:
                raise TrialStop("cost_unknown" if cost is None else "cost_threshold")
        stage = "handoff" if kind in {"summary", "count_tokens"} else "post_handoff"
        entry = {
            "phase": self.phase,
            "stage": "prefix" if self.phase == "prefix" else stage,
            "kind": kind,
            "status": "started",
        }
        if kind == "grading":
            entry.update(phase="grading", stage="grading", condition=self.phase)
        self.calls.append(entry)
        try:
            reply = operation()
        except Exception as exc:
            # Provider exceptions can include authenticated URLs or request headers.
            entry.update(status="error", error_type=type(exc).__name__)
            raise TrialStop("provider_error") from None
        entry["status"] = "ok"
        if kind != "count_tokens":
            usage = reply.usage or {}
            cost = reply.cost if reply.cost and reply.cost > 0 else None
            if self.text_rates and all(
                usage.get(k) is not None for k in ("prompt_tokens", "completion_tokens")
            ):
                raw_usage = (reply.raw_data or {}).get("usage") or {}
                cached = (raw_usage.get("prompt_tokens_details") or {}).get(
                    "cached_tokens"
                ) or 0
                cost = (
                    (usage["prompt_tokens"] - cached) * self.text_rates["input"]
                    + cached * self.text_rates["cached_input"]
                    + usage["completion_tokens"] * self.text_rates["output"]
                ) / 1_000_000
            entry.update(
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                estimated_cost_usd=cost,
            )
        return reply


def conversation(model, task):
    env = get_environment()
    options = dict(llm=model, llm_args=MODEL_ARGS)
    session = Orchestrator(
        domain="retail",
        environment=env,
        task=task,
        max_steps=MAX_STEPS,
        agent=build_agent("llm_agent", env, task=task, **options),
        user=build_user("user_simulator", env, task, **options),
    )
    session._run_start_time = get_now()
    session._run_start_perf = time.perf_counter()
    session.initialize()
    return session


def advance(session, meter):
    def generate_turn():
        session.step()
        return session.message

    if session.to_role == Role.ENV:
        session.step()
    else:
        meter.invoke(session.to_role.value, generate_turn)
    session._check_termination()


def visible(messages):
    return [public_message(m) for m in messages]


def capture(session, meter, trial):
    initial_hash = session.environment.get_db_hash()
    toolkit = session.environment.tools
    while not session.done:
        incoming = session.message
        agent_turn = session.to_role == Role.AGENT
        if agent_turn:
            # LLMAgent appends both the incoming message and its reply in-place.
            before = visible(session.agent_state.messages)
        advance(session, meter)
        if not agent_turn or not any(
            c.name in toolkit.tools and toolkit.tool_mutates_state(c.name)
            for c in session.message.tool_calls or []
        ):
            continue
        if session.environment.get_db_hash() != initial_hash:
            raise ValueError("Retail database changed before the checkpoint")
        meter.calls[-1]["withheld_write_proposal"] = True
        return dict(
            task_id=session.task.id,
            checkpoint_id=session.simulation_id,
            revision=trial["revision"],
            model=trial["model"],
            db_hash=initial_hash,
            history=visible(session.trajectory[:-1]),
            agent_messages=before,
            customer_messages=visible(session.user_state.messages),
            pending_count=len(incoming.tool_messages)
            if isinstance(incoming, MultiToolMessage)
            else 1,
            step_count=session.step_count - 1,
            num_errors=session.num_errors,
            fallback_voiced_before_cut=None,
            agent_system=session.agent.system_prompt,
            customer_system=session.user.system_prompt,
        )
    return None


def count_payload(model, text):
    name = model.removeprefix("gemini/")
    response = requests.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{name}:countTokens",
        headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]},
        json={"contents": [{"role": "user", "parts": [{"text": text}]}]},
        timeout=MODEL_ARGS["timeout"],
        allow_redirects=False,
    )
    response.raise_for_status()
    count = response.json()["totalTokens"]
    if type(count) is not int or count < 1:
        raise ValueError("Invalid Gemini payload count")
    return count


def make_handoff(checkpoint, branch, meter):
    kind = branch["condition"]
    format_instruction = (
        "Write one plain-text paragraph."
        if kind == "written"
        else "Return exactly one JSON object with these five string fields: "
        + ", ".join(SUMMARY_FIELDS)
    )
    prompt = (
        "Summarize this retail support history for an agent handoff. Preserve the customer's "
        "goal, active instructions, conditions, confirmed details and pending work. "
        "Use only the supplied messages. " + format_instruction
    )
    messages = [
        SystemMessage(role="system", content=prompt),
        UserMessage.text(compact(checkpoint["history"])),
    ]
    branch["summary_prompt"] = prompt

    reply = meter.invoke(
        "summary",
        lambda: llm_utils.generate(
            model=checkpoint["model"],
            messages=messages,
            call_name="handoff_summary",
            **SUMMARY_ARGS,
        ),
    )
    finish = (reply.raw_data or {}).get("choices", [{}])[0].get("finish_reason")
    prepare_summary(
        branch,
        reply.content or "",
        not reply.tool_calls and finish == "stop",
        lambda text: meter.invoke(
            "count_tokens", lambda: count_payload(checkpoint["model"], text)
        ),
    )


def restore(checkpoint, branch, task):
    session = conversation(checkpoint["model"], task)
    if (
        session.environment.get_db_hash() != checkpoint["db_hash"]
        or session.agent.system_prompt != checkpoint["agent_system"]
        or session.user.system_prompt != checkpoint["customer_system"]
    ):
        raise ValueError("Checkpoint environment or prompts differ")
    session.trajectory = llm_utils.to_tau2_messages(checkpoint["history"])
    session.user_state = session.user.get_init_state(
        llm_utils.to_tau2_messages(checkpoint["customer_messages"])
    )
    session.step_count, session.num_errors = (
        checkpoint["step_count"],
        checkpoint["num_errors"],
    )
    count = checkpoint["pending_count"]
    if branch["condition"] in {"no_handoff", "full_history"}:
        memory = (
            checkpoint["agent_messages"]
            if branch["condition"] == "no_handoff"
            else checkpoint["history"][:-count]
        )
        pending = checkpoint["history"][-count:]
        branch["agent_input"] = memory + pending
    else:
        memory, pending = [], branch["agent_input"]
    session.agent_state = session.agent.get_init_state(
        llm_utils.to_tau2_messages(memory)
    )
    inputs = llm_utils.to_tau2_messages(pending)
    session.message = (
        inputs[0]
        if len(inputs) == 1
        else MultiToolMessage(role="tool", tool_messages=inputs)
    )
    session.from_role = Role.USER if session.message.role == "user" else Role.ENV
    session.to_role = Role.AGENT
    return session


def run_branch(checkpoint, task, branch, meter):
    if branch["condition"] not in CONTROLS:
        make_handoff(checkpoint, branch, meter)
        if not branch["handoff_valid"]:
            return
    session = restore(checkpoint, branch, task)
    branch["start_db_hash"] = session.environment.get_db_hash()
    try:
        while not session.done:
            advance(session, meter)
    finally:
        suffix = visible(session.trajectory[len(checkpoint["history"]) :])
        branch.update(
            continuation=suffix,
            end_db_hash=session.environment.get_db_hash(),
            tool_calls=sum(len(m.get("tool_calls", [])) for m in suffix),
            follow_up_questions=sum(
                m["role"] == "assistant" and "?" in (m.get("content") or "")
                for m in suffix
            ),
        )
    result = session._finalize()

    def generate_judgment(*, messages, call_name, **_defaults):
        return meter.invoke(
            "grading",
            lambda: llm_utils.generate(
                model=checkpoint["model"],
                messages=messages,
                call_name=call_name,
                response_format={"type": "json_object"},
                **MODEL_ARGS,
            ),
        )

    # The pinned benchmark binds its judge at import. Scope the adapter to the
    # synchronous evaluation in this single-trial CLI process.
    with patch.object(evaluator_nl_assertions, "generate", generate_judgment):
        reward = evaluate_simulation(
            result,
            task,
            EvaluationType.ALL,
            False,
            "retail",
            communicate_scoring=CommunicateScoring(scorer="substring"),
        )
    checks = reward.nl_assertions or []
    if reward.reward_basis and "NL_ASSERTION" in reward.reward_basis:
        expected = task.evaluation_criteria.nl_assertions or []
        if sorted(c.nl_assertion for c in checks) != sorted(expected):
            raise ValueError("Incomplete natural-language grading results")
    branch.update(
        status="scored",
        reward=reward.reward,
        reward_breakdown=reward.reward_breakdown,
        nl_assertions=[c.model_dump(mode="json") for c in checks],
        db_match=reward.db_check.db_match if reward.db_check else None,
        termination_reason=result.termination_reason.value,
    )


def run_trial(model, output, max_calls, stop_at_usd, task_id="0"):
    task = next((task for task in get_tasks() if task.id == task_id), None)
    if task is None or task.initial_state or task.evaluation_criteria is None:
        raise ValueError(
            f"Expected a base retail task with a clean initial state and evaluation criteria: {task_id}"
        )
    output.mkdir(parents=True, exist_ok=False)
    text_rates = None
    if model == "gemini/gemini-3.8-flash":
        # Google's standard text rates double after the introductory pricing ends.
        introductory = datetime.now(UTC).date() < date(2027, 1, 1)
        text_rates = (
            dict(input=0.75, cached_input=0.075, output=3.75)
            if introductory
            else dict(input=1.50, cached_input=0.15, output=7.50)
        )
    meter = RequestLedger(max_calls, stop_at_usd, text_rates)
    session = conversation(model, task)
    trial = dict(
        status="running",
        model=model,
        standard_text_usd_per_million=text_rates,
        revision=revision(),
        checkpoint_id=session.simulation_id,
        task_id=task.id,
        task_source="data/tau2/domains/retail/tasks.json",
        protocol=PROTOCOL,
        summary_model_args=SUMMARY_ARGS,
        max_steps=MAX_STEPS,
        model_args=MODEL_ARGS,
        nl_judge_model=model,
        max_calls=max_calls,
        stop_at_usd=stop_at_usd,
        calls=meter.calls,
        branches=[],
    )
    path = output / "trial.json"
    save_json(path, trial)
    try:
        checkpoint = capture(session, meter, trial)
        if checkpoint is None:
            trial.update(
                status="no_checkpoint",
                termination_reason=session.termination_reason.value,
                history=visible(session.trajectory),
            )
        else:
            save_json(output / "checkpoint.json", checkpoint)
            checkpoint = json.loads((output / "checkpoint.json").read_text())
            for condition in CONDITIONS:
                meter.phase = condition
                branch = new_branch(condition)
                trial["branches"].append(branch)
                try:
                    run_branch(checkpoint, task, branch, meter)
                finally:
                    branch["usage_by_stage"] = {
                        stage: meter.totals(condition, stage)
                        for stage in ("handoff", "post_handoff")
                    }
                trial["usage"] = meter.totals()
                save_json(path, trial)
            trial["status"] = (
                "complete"
                if all(b["status"] == "scored" for b in trial["branches"])
                else "partial"
            )
    except TrialStop as exc:
        trial["status"] = str(exc)
        if meter.phase == "prefix":
            trial["history"] = visible(session.trajectory)
        else:
            trial["branches"][-1]["status"] = str(exc)
    except Exception as exc:
        trial.update(status="runner_error", error_type=type(exc).__name__)
        if trial["branches"] and trial["branches"][-1]["status"] == "running":
            trial["branches"][-1]["status"] = "runner_error"
        raise
    finally:
        trial["usage"] = meter.totals()
        trial["usage_by_phase"] = {
            phase: meter.totals(phase)
            for phase in ["prefix", *(b["condition"] for b in trial["branches"])]
        }
        if any(c["phase"] == "grading" for c in meter.calls):
            trial["usage_by_phase"]["grading"] = meter.totals("grading")
        save_json(path, trial)
    return trial["status"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live", action="store_true", required=True, help="Enable provider requests"
    )
    parser.add_argument(
        "--model", required=True, help="LiteLLM gemini/<AI Studio model ID>"
    )
    parser.add_argument(
        "--max-calls",
        required=True,
        type=int,
        help="Maximum generation and token-count requests combined",
    )
    parser.add_argument(
        "--stop-at-usd",
        type=float,
        help="Stop before the next request once reported estimated cost reaches this amount",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New directory for this trial"
    )
    parser.add_argument(
        "--task-id", default="0", help="Base retail task ID (default: 0)"
    )
    args = parser.parse_args(argv)
    if not re.fullmatch(r"gemini/[a-zA-Z0-9][a-zA-Z0-9._-]*", args.model):
        parser.error("Expected gemini/<model ID>")
    if args.max_calls < 1 or (
        args.stop_at_usd is not None
        and (not math.isfinite(args.stop_at_usd) or args.stop_at_usd <= 0)
    ):
        parser.error("Resource limits must be positive and finite")
    if args.output.exists():
        parser.error("Choose a new output directory")
    if RETAIL_DATA_DIR.resolve() != SOURCE / "data/tau2/domains/retail":
        parser.error("Use the pinned checkout's retail data")
    if not os.environ.get("GEMINI_API_KEY"):
        local_key = dotenv_values(ROOT / ".env", interpolate=False).get(
            "GEMINI_API_KEY"
        )
        if local_key:
            os.environ["GEMINI_API_KEY"] = local_key
    if not os.environ.get("GEMINI_API_KEY"):
        parser.error("Set GEMINI_API_KEY locally")
    logger.disable("tau2")
    status = run_trial(
        args.model, args.output, args.max_calls, args.stop_at_usd, args.task_id
    )
    print(f"{status}: {args.output / 'trial.json'}")
    return 0 if status in {"complete", "no_checkpoint"} else 1


if __name__ == "__main__":
    sys.exit(main())
