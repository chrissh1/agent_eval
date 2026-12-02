"""Choose retail tasks that state a user constraint, and draft the annotation sheet.

Development and evaluation ids are disjoint. Task 0, the proposal's example,
is pinned to development. The remaining tasks are round-robin sampled across
the database-write tool each reference trajectory uses, highest-constraint
tasks first.
"""

from __future__ import annotations

import json
import re
import subprocess
from collections import Counter, defaultdict
from importlib.metadata import version

from tau2.domains.retail.environment import get_environment, get_tasks

from handoff.config import (
    ANNOTATION_PATH,
    DATA_DIR,
    DEV_TASKS,
    DOMAIN,
    EVAL_TASKS,
    LENGTH_LIMITS,
    PINNED_DEV_TASKS,
    TASK_SPLIT,
    TASKS_PATH,
)
from handoff.pause import mutating_tool_names

# Cues that a request carries a constraint beyond a single unconditional action.
_CUES = re.compile(
    r"\b("
    r"if|unless|otherwise|rather|instead|only|except|keep|same|unchanged|"
    r"do not|don't|without|both|all|prefer|must|make sure|as long as|"
    r"would go for|would rather|at least|no more than"
    r")\b",
    re.IGNORECASE,
)


def prepare() -> dict:
    """Write the task list and the blank annotation sheet."""
    environment = get_environment()
    write_names = mutating_tool_names(environment)
    records = []
    for task in get_tasks(TASK_SPLIT):
        record = _describe_task(task, write_names)
        if record["eligible"]:
            records.append(record)

    dev, evaluation = allocate(
        records,
        dev_n=DEV_TASKS,
        eval_n=EVAL_TASKS,
        pin_dev=PINNED_DEV_TASKS,
    )
    for record in dev:
        record["split"] = "development"
    for record in evaluation:
        record["split"] = "evaluation"
    payload = {
        "provenance": _provenance(write_names),
        "counts": {
            "base_tasks": len(get_tasks(TASK_SPLIT)),
            "eligible": len(records),
            "development": len(dev),
            "evaluation": len(evaluation),
        },
        "development": dev,
        "evaluation": evaluation,
    }
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    TASKS_PATH.write_text(json.dumps(payload, indent=2) + "\n")
    ANNOTATION_PATH.write_text(
        json.dumps(_annotation_sheet(dev + evaluation), indent=2) + "\n"
    )
    return payload


def allocate(
    records: list[dict],
    *,
    dev_n: int,
    eval_n: int,
    pin_dev: tuple[str, ...] = (),
) -> tuple[list[dict], list[dict]]:
    """Split records into disjoint development and evaluation lists."""
    by_id = {record["task_id"]: record for record in records}
    pinned = [by_id[task_id] for task_id in pin_dev if task_id in by_id]
    if len(pinned) > dev_n:
        pinned = pinned[:dev_n]
    pinned_ids = {record["task_id"] for record in pinned}
    pool = [record for record in records if record["task_id"] not in pinned_ids]
    groups: dict[str, list[dict]] = defaultdict(list)
    for record in pool:
        groups[record["write_tool"]].append(record)
    for group in groups.values():
        group.sort(key=lambda record: (-record["constraint_score"], record["task_id"]))

    # Keep a single-task write type for evaluation. Larger types also seed
    # development so the smoke set is not only exchanges.
    dev_from_strata: list[dict] = []
    for key in sorted(groups):
        if len(pinned) + len(dev_from_strata) >= dev_n:
            break
        if len(groups[key]) >= 2:
            dev_from_strata.append(groups[key].pop(0))
    remaining = [record for key in sorted(groups) for record in groups[key]]
    ordered = _round_robin(remaining)
    evaluation = ordered[:eval_n]
    development = (pinned + dev_from_strata + ordered[eval_n:])[:dev_n]
    return development, evaluation


def _round_robin(records: list[dict]) -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        groups[record["write_tool"]].append(record)
    for group in groups.values():
        group.sort(key=lambda record: (-record["constraint_score"], record["task_id"]))
    ordered: list[dict] = []
    keys = sorted(groups)
    while any(groups.values()):
        for key in keys:
            if groups[key]:
                ordered.append(groups[key].pop(0))
    return ordered


def _describe_task(task, write_names: set[str]) -> dict:
    instructions = task.user_scenario.instructions
    reason = _text(getattr(instructions, "reason_for_call", None)) or _text(instructions)
    style = _text(getattr(instructions, "task_instructions", None))
    known = _text(getattr(instructions, "known_info", None))
    actions = []
    if task.evaluation_criteria is not None:
        actions = list(task.evaluation_criteria.actions or [])
    write_counts = Counter(
        action.name for action in actions if action.name in write_names
    )
    write_tool = ""
    if write_counts:
        write_tool = sorted(write_counts.items(), key=lambda item: (-item[1], item[0]))[
            0
        ][0]
    candidates = _constraint_candidates(task.id, reason)
    basis = []
    if task.evaluation_criteria is not None and task.evaluation_criteria.reward_basis:
        basis = [
            item.value if hasattr(item, "value") else str(item)
            for item in task.evaluation_criteria.reward_basis
        ]
    nl_count = 0
    if (
        task.evaluation_criteria is not None
        and task.evaluation_criteria.nl_assertions
    ):
        nl_count = len(task.evaluation_criteria.nl_assertions)
    return {
        "task_id": task.id,
        "eligible": bool(write_counts) and bool(candidates),
        "write_tool": write_tool,
        "write_counts": dict(write_counts),
        "constraint_score": len(candidates),
        "reward_basis": basis,
        "nl_assertion_count": nl_count,
        "reason_for_call": reason,
        "task_instructions": style,
        "known_info": known,
        "reference_writes": [
            {"name": action.name, "arguments": action.arguments}
            for action in actions
            if action.name in write_names
        ],
        "constraints": candidates,
    }


def _constraint_candidates(task_id: str, reason: str) -> list[dict]:
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", reason.strip())
        if sentence.strip()
    ]
    chosen = [sentence for sentence in sentences if _CUES.search(sentence)]
    if not chosen and sentences and _CUES.search(reason):
        chosen = sentences
    return [
        {
            "constraint_id": f"{task_id}-c{index}",
            "source": "reason_for_call",
            "text": sentence,
        }
        for index, sentence in enumerate(chosen, start=1)
    ]


def _annotation_sheet(records: list[dict]) -> dict:
    tasks = []
    for record in records:
        tasks.append(
            {
                "task_id": record["task_id"],
                "split": record.get("split"),
                "reason_for_call": record["reason_for_call"],
                "reference_writes": record["reference_writes"],
                "constraints": [
                    {
                        **candidate,
                        "annotator_1": {"is_constraint": None, "notes": ""},
                        "annotator_2": {"is_constraint": None, "notes": ""},
                        "reviewer": {"agree": None, "notes": ""},
                    }
                    for candidate in record["constraints"]
                ],
            }
        )
    return {
        "instructions": (
            "Two annotators independently mark each candidate. "
            "is_constraint is true when the sentence states something the agent "
            "must preserve: a conditional, an exception, a quantity, or a fact "
            "that must stay unchanged. The reviewer then marks agree on a subset. "
            "After a run, each kept constraint is labeled missing, changed, "
            "preserved_but_not_followed, or followed."
        ),
        "tasks": tasks,
    }


def _provenance(write_names: set[str]) -> dict:
    commit = subprocess.check_output(
        ["git", "-C", _tau2_root(), "rev-parse", "HEAD"], text=True
    ).strip()
    return {
        "tau2_version": version("tau2"),
        "tau2_commit": commit,
        "domain": DOMAIN,
        "task_split": TASK_SPLIT,
        "write_tools": sorted(write_names),
        "length_limits": LENGTH_LIMITS,
        "length_limit_unit": "cl100k_tokens",
        "methods": ["baseline", "full", "written", "structured"],
        "pinned_development_tasks": list(PINNED_DEV_TASKS),
    }


def _tau2_root() -> str:
    import tau2

    # tau2/__init__.py lives at tau2-bench/src/tau2.
    return str(tau2.__file__ and __import__("pathlib").Path(tau2.__file__).parents[2])


def _text(value) -> str:
    if value is None:
        return ""
    return str(value).strip()


def load_task_ids(split: str) -> list[str]:
    """Return prepared ids for 'development' or 'evaluation'."""
    payload = json.loads(TASKS_PATH.read_text())
    if split not in payload:
        raise KeyError(f"Unknown split {split!r}. Run python -m handoff.tasks first.")
    return [record["task_id"] for record in payload[split]]


def main() -> None:
    payload = prepare()
    counts = payload["counts"]
    print(
        f"Eligible {counts['eligible']} of {counts['base_tasks']} base tasks. "
        f"Development {counts['development']}, evaluation {counts['evaluation']}."
    )
    print(f"Wrote {TASKS_PATH}")
    print(f"Wrote {ANNOTATION_PATH}")


if __name__ == "__main__":
    main()
