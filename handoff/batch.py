"""Run one handoff method across a prepared task split.

The full-conversation evaluation grid is:

    python -m handoff.batch --method full --split evaluation --trials 3

Both summary methods, at both length caps:

    python -m handoff.batch --all-summaries --split evaluation --trials 3

Completed simulations are skipped, so the same command can resume after a stop.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from handoff.config import (
    ANNOTATION_PATH,
    DEFAULT_MAX_STEPS,
    DEFAULT_MODEL,
    RUNS_DIR,
)
from handoff.methods import HandoffMethod
from handoff.run import run_condition, save_run
from handoff.tasks import load_task_ids

OUTCOMES = (
    "missing",
    "changed",
    "preserved_but_not_followed",
    "followed",
)
SUMMARY_CONDITIONS = (
    (HandoffMethod.WRITTEN.value, "short"),
    (HandoffMethod.WRITTEN.value, "long"),
    (HandoffMethod.STRUCTURED.value, "short"),
    (HandoffMethod.STRUCTURED.value, "long"),
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a handoff method on a task split."
    )
    parser.add_argument("--method", default=HandoffMethod.FULL.value)
    parser.add_argument("--length", choices=["short", "long"])
    parser.add_argument(
        "--all-summaries",
        action="store_true",
        help="Run written and structured summaries at both length caps.",
    )
    parser.add_argument("--split", default="evaluation")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be at least 1")
    summary_methods = {HandoffMethod.WRITTEN.value, HandoffMethod.STRUCTURED.value}
    if args.all_summaries:
        conditions = SUMMARY_CONDITIONS
    elif args.method in summary_methods and not args.length:
        parser.error(f"{args.method} requires --length short or --length long")
    elif args.method not in summary_methods and args.length:
        parser.error(f"{args.method} does not take a length cap")
    else:
        conditions = ((args.method, args.length),)

    _quiet_logs()
    for method, length in conditions:
        args.method = method
        args.length = length
        _run_grid(args)


def _run_grid(args) -> None:
    task_ids = load_task_ids(args.split)
    jobs = [(task_id, seed) for task_id in task_ids for seed in range(args.trials)]
    directory = _run_root(args.method, args.model, args.length)
    directory.mkdir(parents=True, exist_ok=True)
    _write_manual_labels(args.split, args.trials, directory / "manual_labels.json")
    print(
        f"Running {args.method} {args.length or ''} with {args.model} on "
        f"{len(task_ids)} {args.split} tasks, {args.trials} trials, {len(jobs)} runs. "
        f"Saving to {directory}.",
        flush=True,
    )

    workers = max(1, args.workers)
    if workers == 1:
        for task_id, seed in jobs:
            _report(
                _run_job(
                    task_id,
                    seed,
                    args.method,
                    args.length,
                    args.model,
                    args.max_steps,
                    directory,
                )
            )
            _write_summary(directory, args)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(
                    _run_job,
                    task_id,
                    seed,
                    args.method,
                    args.length,
                    args.model,
                    args.max_steps,
                    directory,
                )
                for task_id, seed in jobs
            ]
            for future in as_completed(futures):
                _report(future.result())
                _write_summary(directory, args)
    _write_summary(directory, args)
    print(f"Wrote {directory / 'summary.json'}", flush=True)


def _run_root(method: str, model: str, length: str | None) -> Path:
    """Keep each model and summary length in its own directory."""
    slug = model.split("/")[-1]
    label = f"{method}-{length}" if length else method
    return RUNS_DIR / f"{label}-{slug}"


def _run_job(
    task_id: str,
    seed: int,
    method: str,
    length: str | None,
    model: str,
    max_steps: int,
    run_root: Path,
) -> dict:
    _quiet_logs()
    run_dir = run_root / f"task-{task_id}-seed-{seed}"
    path = run_dir / "simulation.json"
    if path.exists():
        return {
            "task_id": task_id,
            "seed": seed,
            "status": "skipped",
            "path": str(path),
        }
    try:
        result = run_condition(
            task_id,
            method,
            length=length,
            model=model,
            max_steps=max_steps,
            seed=seed,
        )
        result.trial = seed
        save_run(result, run_dir)
        reward = result.reward_info.reward if result.reward_info else None
        return {
            "task_id": task_id,
            "seed": seed,
            "status": "ok",
            "reward": reward,
            "path": str(path),
        }
    except Exception as exc:
        run_dir.mkdir(parents=True, exist_ok=True)
        error_path = run_dir / "error.json"
        error_path.write_text(
            json.dumps(
                {
                    "task_id": task_id,
                    "seed": seed,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                },
                indent=2,
            )
            + "\n"
        )
        return {
            "task_id": task_id,
            "seed": seed,
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "path": str(error_path),
        }


def _report(row: dict) -> None:
    if row["status"] == "ok":
        print(
            f"task {row['task_id']} seed {row['seed']} reward {row['reward']}",
            flush=True,
        )
    elif row["status"] == "skipped":
        print(f"task {row['task_id']} seed {row['seed']} already saved", flush=True)
    else:
        print(
            f"task {row['task_id']} seed {row['seed']} failed: {row['error']}",
            flush=True,
        )


def _write_summary(directory: Path, args) -> None:
    selected = set(load_task_ids(args.split))
    rows = []
    for path in sorted(directory.glob("task-*-seed-*/simulation.json")):
        row = _row_from_simulation(path)
        if row["task_id"] not in selected or row["seed"] not in range(args.trials):
            continue
        rows.append(row)
    errors = []
    for path in sorted(directory.glob("task-*-seed-*/error.json")):
        if not path.with_name("simulation.json").exists():
            errors.append(json.loads(path.read_text()))
    summary = _summary(rows, errors, args, directory)
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def _summary(rows, errors, args, directory):
    rewards = [
        row["reward"]
        for row in rows
        if row["reward"] is not None and row["score_error"] is None
    ]
    return {
        "method": args.method,
        "length": args.length,
        "split": args.split,
        "trials": args.trials,
        "model": args.model,
        "max_steps": args.max_steps,
        "completed_runs": len(rows),
        "failed_runs": len(errors),
        "task_success_rate": _mean(rewards),
        "runs_with_reward_one": sum(reward == 1.0 for reward in rewards),
        "mean_tool_calls_after_handoff": _mean(
            [row["tool_calls_after_handoff"] for row in rows]
        ),
        "mean_follow_up_questions": _mean([row["follow_up_questions"] for row in rows]),
        "mean_handoff_tokens": _mean(
            [row["handoff_tokens"] for row in rows if row["handoff_tokens"] is not None]
        ),
        "mean_prompt_tokens": _mean([row["prompt_tokens"] for row in rows]),
        "mean_completion_tokens": _mean([row["completion_tokens"] for row in rows]),
        "total_agent_cost": _sum(row["agent_cost"] for row in rows),
        "total_user_cost": _sum(row["user_cost"] for row in rows),
        "runs_with_score_error": sum(row["score_error"] is not None for row in rows),
        "runs_without_pause": sum(not row["paused_for_handoff"] for row in rows),
        "manual_labels": str(directory / "manual_labels.json"),
        "runs": rows,
        "errors": errors,
    }


def _row_from_simulation(path: Path) -> dict:
    data = json.loads(path.read_text())
    info = data.get("info") or {}
    handoff = info.get("handoff") or {}
    prompt_tokens = 0
    completion_tokens = 0
    for message in data.get("messages") or []:
        usage = message.get("usage") or {}
        prompt_tokens += usage.get("prompt_tokens") or 0
        completion_tokens += usage.get("completion_tokens") or 0
    reward_info = data.get("reward_info") or {}
    return {
        "task_id": data.get("task_id"),
        "seed": data.get("seed"),
        "reward": reward_info.get("reward"),
        "db_reward": (reward_info.get("db_check") or {}).get("db_reward"),
        "termination_reason": data.get("termination_reason"),
        "paused_for_handoff": info.get("paused_for_handoff"),
        "tool_calls_after_handoff": len(info.get("tool_calls_after_handoff") or []),
        "follow_up_questions": info.get("user_turns_after_handoff"),
        "handoff_tokens": handoff.get("tokens"),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "agent_cost": data.get("agent_cost"),
        "user_cost": data.get("user_cost"),
        "score_error": info.get("score_error"),
        "path": str(path),
    }


def _write_manual_labels(split: str, trials: int, path: Path) -> None:
    """Blank per-trial outcomes for the constraints a person keeps."""
    sheet = json.loads(ANNOTATION_PATH.read_text())
    tasks = [task for task in sheet["tasks"] if task.get("split") == split]
    rows = []
    for task in tasks:
        for seed in range(trials):
            for constraint in task["constraints"]:
                rows.append(
                    {
                        "task_id": task["task_id"],
                        "seed": seed,
                        "constraint_id": constraint["constraint_id"],
                        "text": constraint["text"],
                        "outcome": None,
                        "notes": "",
                    }
                )
    path.write_text(
        json.dumps(
            {
                "instructions": (
                    "Fill outcome only for constraints both annotators mark as real "
                    "in annotation_sheet.json. Outcome is one of "
                    f"{', '.join(OUTCOMES)}. "
                    "missing: the forwarded conversation never states the instruction. "
                    "changed: the conversation states a different instruction. "
                    "preserved_but_not_followed: the conversation states it and Agent 2 "
                    "does not follow it. "
                    "followed: the conversation states it and Agent 2 follows it. "
                    "A reviewer checks a subset of both the constraint marks and these outcomes."
                ),
                "outcomes": list(OUTCOMES),
                "rows": rows,
            },
            indent=2,
        )
        + "\n"
    )


def _quiet_logs() -> None:
    from loguru import logger

    logger.remove()
    logger.add(sys.stderr, level="ERROR")


def _mean(values: list[float]) -> float | None:
    values = [value for value in values if value is not None]
    if not values:
        return None
    return sum(values) / len(values)


def _sum(values) -> float | None:
    values = [value for value in values if value is not None]
    if not values:
        return None
    return sum(values)


if __name__ == "__main__":
    main()
