"""Run assigned paired handoffs without calling Agent 1."""

import argparse
import fcntl
import json
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from threading import Event

from loguru import logger
from tau2.data_model.simulation import RewardInfo, SimulationRun
from tau2.domains.retail.environment import get_environment

from handoff import paired_inputs as inputs
from handoff import run
from handoff.config import (
    DEFAULT_LLM_ARGS,
    DEFAULT_MAX_STEPS,
    DEFAULT_MODEL,
    LENGTH_LIMITS,
    PACKAGE_ROOT,
    PROJECT_ROOT,
)
from handoff.methods import HandoffPacket, count_tokens, make_handoff
from handoff.paired_inputs import digest
from handoff.recover import save_json
from handoff.resume import handoff_content, resume_snapshot

TAU_REVISION = "768f3d8fe8528b4f32a5096f9ed008ae50f48ead"
REQUEST_ARGS = {**DEFAULT_LLM_ARGS, "timeout": 90, "num_retries": 1}


def revisions():
    def head(path):
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
        ).strip()

    tau = head(PROJECT_ROOT / "tau2-bench")
    if tau != TAU_REVISION:
        raise ValueError("Wrong tau2-bench revision")
    files = [
        "methods",
        "pause",
        "resume",
        "run",
        "config",
        "judge",
        "recover",
        "paired_inputs",
        "paired",
    ]
    hashes = {
        name: digest((PACKAGE_ROOT / f"{name}.py").read_bytes()) for name in files
    }
    return {
        "base_commit": head(PROJECT_ROOT),
        "tau2_commit": tau,
        "runner_sha256": digest(json.dumps(hashes, sort_keys=True).encode()),
        "prompt_sha256": hashes["methods"],
        "dependencies": {
            pkg: version(pkg) for pkg in ("tau2", "litellm", "pydantic", "tiktoken")
        },
    }


def provenance(job, revision):
    return {
        **revision,
        "task_id": job.task_id,
        "seed": job.seed,
        "condition": job.condition,
        "source_simulation": str(job.source.relative_to(PROJECT_ROOT)),
        "source_sha256": job.digest,
        "snapshot_message_count": len(job.snapshot.messages),
        "model": DEFAULT_MODEL,
        "temperature": DEFAULT_LLM_ARGS["temperature"],
        "token_limit": LENGTH_LIMITS[job.length],
        "max_steps": DEFAULT_MAX_STEPS,
    }


def simulate(job, packet, task):
    snapshot = job.snapshot.model_copy(deep=True)
    result = resume_snapshot(
        task,
        snapshot,
        packet,
        get_environment(),
        model=DEFAULT_MODEL,
        llm_args=REQUEST_ARGS,
        user_model=DEFAULT_MODEL,
        user_args=REQUEST_ARGS,
        max_steps=DEFAULT_MAX_STEPS,
        seed=job.seed,
    )
    result.trial = job.seed
    result.info = run._result_info(snapshot, packet, packet.method, job.length)
    result.info.update(model=DEFAULT_MODEL, source_sha256=job.digest)
    result.info.update(run.continuation_metrics(result))
    return result


def verify_packet(job, packet):
    if (
        packet.method.value != job.method
        or packet.length != job.length
        or packet.forward_messages
        or packet.token_limit != LENGTH_LIMITS[job.length]
        or not packet.text.strip()
        or packet.tokens != count_tokens(packet.text)
        or packet.tokens > packet.token_limit
    ):
        raise ValueError("Incorrect handoff packet")


def verify_simulation(job, packet, result):
    n = len(job.snapshot.messages)
    if (
        (result.task_id, result.seed) != job.key
        or result.info["source_sha256"] != job.digest
        or result.info["handoff"] != packet.model_dump(mode="json")
        or result.info["db_hash_at_pause"] != job.snapshot.db_hash
        or result.info["snapshot_message_count"] != n
        or result.messages[:n] != job.snapshot.messages
        or len(result.messages) <= n + 1
        or result.messages[n].role != "user"
        or result.messages[n].content != handoff_content(packet)
    ):
        raise ValueError("Continuation does not match saved source and packet")


def verify_score(result, task, score):
    if result.termination_reason.value not in ("user_stop", "agent_stop"):
        if score.reward != 0:
            raise ValueError("Invalid premature termination reward")
        return
    expected = task.evaluation_criteria.nl_assertions or []
    checks = score.nl_assertions or []
    if (
        [c.nl_assertion for c in checks] != expected
        or not score.db_check
        or score.reward != score.db_check.db_reward * all(c.met for c in checks)
    ):
        raise ValueError("Invalid retail reward or incomplete assertions")


def check_provenance(job, revision):
    path = job.output / "provenance.json"
    expected = provenance(job, revision)
    if path.exists():
        saved = json.loads(path.read_text())
        # A teammate may have committed the identical runner on another branch.
        if {k: v for k, v in saved.items() if k != "base_commit"} != {
            k: v for k, v in expected.items() if k != "base_commit"
        }:
            raise ValueError("Conflicting provenance")
    elif any(job.output.glob("*.json")):
        raise ValueError("Artifacts without provenance")
    packet, sim, score = [
        (job.output / f"{name}.json").exists()
        for name in ("handoff", "simulation", "score")
    ]
    if (score and not sim) or (sim and not packet):
        raise ValueError("Incomplete checkpoint chain")
    journal = job.output / "attempts.jsonl"
    if journal.exists():
        for line in journal.read_text().splitlines():
            entry = json.loads(line)
            if entry["event"] == "saved":
                name = entry["stage"]
                if name not in ("handoff", "simulation", "score"):
                    raise ValueError("Unknown checkpoint")
                saved_path = job.output / f"{name}.json"
                if (
                    not saved_path.exists()
                    or digest(saved_path.read_bytes()) != entry["sha256"]
                ):
                    raise ValueError(f"Checkpoint digest mismatch for {name}")
    return expected


def record(log, stage, event, **details):
    row = dict(
        time=datetime.now(timezone.utc).isoformat(), stage=stage, event=event, **details
    )
    log.write(json.dumps(row) + "\n")
    log.flush()


def execute(job, revision, until="score", *, offline=False, stop=None):
    """Verify existing artifacts before advancing to the next missing stage."""
    directory = job.output
    if offline:
        if not directory.exists():
            raise FileNotFoundError("provenance")
        check_provenance(job, revision)
        return stages(job, None, until)
    if directory.resolve() != directory:
        raise ValueError("Unexpected output path")
    directory.mkdir(parents=True, exist_ok=True)
    if any(p.is_symlink() for p in directory.iterdir()):
        raise ValueError("Unexpected output symlink")
    with (directory / "attempts.jsonl").open("a") as log:
        fcntl.flock(log, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            expected = check_provenance(job, revision)
            if not (directory / "provenance.json").exists():
                save_json(directory / "provenance.json", expected)
            return stages(job, log, until, stop)
        except Exception as exc:
            record(log, "job", "failed", error=type(exc).__name__)
            raise


def stages(job, log, until, stop=None):
    def stage(name, compute, validate):
        path = job.output / f"{name}.json"
        if path.exists():
            return validate(json.loads(path.read_text()))
        if log is None:
            raise FileNotFoundError(name)
        if stop is not None and stop.is_set():
            raise InterruptedError
        record(log, name, "started")
        data = compute()
        result = validate(data)
        save_json(path, data)
        record(log, name, "saved", sha256=digest(path.read_bytes()))
        return result

    def generate_packet():
        return make_handoff(
            job.method, job.snapshot, job.length, llm_args=dict(REQUEST_ARGS)
        ).model_dump(mode="json")

    def validate_packet(data):
        value = HandoffPacket.model_validate(data)
        verify_packet(job, value)
        return value

    packet = stage("handoff", generate_packet, validate_packet)
    if until == "handoff":
        return packet

    task = run._load_task(job.task_id)

    def validate_simulation(data):
        value = SimulationRun.model_validate(data)
        verify_simulation(job, packet, value)
        return value

    result = stage(
        "simulation",
        lambda: simulate(job, packet, task).model_dump(mode="json"),
        validate_simulation,
    )
    if until == "simulation":
        return result
    sim_hash = digest((job.output / "simulation.json").read_bytes())

    def compute_score():
        score = run._score(result, task)
        return {
            "simulation_sha256": sim_hash,
            "judge": DEFAULT_MODEL,
            "reward_info": score.model_dump(mode="json"),
        }

    def validate_score(data):
        if data["simulation_sha256"] != sim_hash or data["judge"] != DEFAULT_MODEL:
            raise ValueError("Score does not match simulation")
        score = RewardInfo.model_validate(data["reward_info"])
        verify_score(result, task, score)
        return score.reward

    return stage("score", compute_score, validate_score)


def key_fields(job):
    return dict(task_id=job.task_id, seed=job.seed, condition=job.condition)


def dispatch(jobs, revision, workers, *, until="score", backoff=2):
    stop = Event()

    def worker(job):
        for attempt in range(3):
            if stop.is_set():
                return "paused"
            try:
                execute(job, revision, until=until, stop=stop)
                return "ok"
            except InterruptedError:
                return "paused"
            except Exception as exc:
                code = getattr(exc, "status_code", None)
                name = type(exc).__name__
                if "prepayment credits are depleted" in str(exc).lower():
                    code = 402
                if code in (401, 402, 403, 429) or name in {
                    "AuthenticationError",
                    "RateLimitError",
                    "PermissionDeniedError",
                }:
                    stop.set()
                retry = (
                    code in (408, 500, 502, 503, 504)
                    or isinstance(exc, (TimeoutError, ConnectionError))
                    or name
                    in {
                        "Timeout",
                        "APIConnectionError",
                        "ServiceUnavailableError",
                        "LLMResponseValidationError",
                    }
                )
                if not retry or attempt == 2 or stop.is_set():
                    return f"{name} HTTP {code}" if isinstance(code, int) else name
                stop.wait(backoff * 2**attempt)

    started = time.monotonic()
    counts = Counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(worker, job): job for job in jobs}
        try:
            for i, future in enumerate(as_completed(futures), 1):
                status = future.result()
                counts[status] += 1
                if status not in ("ok", "paused"):
                    print(
                        f"Unresolved {key_fields(futures[future])}: {status}",
                        flush=True,
                    )
                if i % 10 == 0 or i == len(jobs):
                    print(
                        f"{i}/{len(jobs)} {dict(counts)} elapsed={time.monotonic() - started:.1f}s",
                        flush=True,
                    )
        except KeyboardInterrupt:
            stop.set()
            raise
    return int(counts["ok"] != len(jobs))


def report(jobs, full, revision):
    observed = [
        dict(task_id=t, seed=s, condition="full", reward=r)
        for (t, s), r in full.items()
    ]
    unresolved = []
    for job in jobs:
        try:
            reward = execute(job, revision, offline=True)
        except FileNotFoundError:
            status = (
                "unscored" if (job.output / "simulation.json").exists() else "missing"
            )
        except (ValueError, KeyError, TypeError, IndexError):
            status = "invalid"
        else:
            observed.append({**key_fields(job), "reward": reward})
            continue
        unresolved.append({**key_fields(job), "status": status})
    counts = Counter((r["task_id"], r["seed"]) for r in observed)
    return {
        "observations": observed,
        "complete_groups": sum(n == 5 for n in counts.values()),
        "unresolved": unresolved,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["validate", "pilot", "run", "merge"])
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--method", choices=["written", "structured"])
    selection.add_argument("--csv", type=Path)
    parser.add_argument("--task")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--until", choices=["handoff", "simulation", "score"], default="score"
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Choose a positive worker count")
    if args.action == "run" and not (args.csv or args.method):
        parser.error("run requires --csv or --method")
    if args.task and not args.csv:
        parser.error("--task requires --csv")
    if args.action in ("merge", "pilot") and (args.csv or args.method):
        parser.error("pilot and merge use the complete grid")
    logger.remove()
    revision = revisions()
    jobs, full = inputs.grid()
    if args.action == "pilot":
        jobs = inputs.pilots()
    if args.csv:
        jobs = [j for j in jobs if j.output.parent / "jobs.csv" == args.csv.resolve()]
    if args.task:
        jobs = [j for j in jobs if j.task_id == args.task]
    if args.method:
        jobs = [j for j in jobs if j.method == args.method]
    if not jobs:
        parser.error("No eligible assignments for this selection")
    print(
        f"Verified {len(full)} full references, selected {len(jobs)} jobs. Runner {revision['runner_sha256']}",
        flush=True,
    )
    print(dict(Counter((job.condition, job.seed) for job in jobs)), flush=True)
    if args.action == "validate":
        return 0
    if args.action == "merge":
        data = report(jobs, full, revision)
        save_json(inputs.ROOT / "analysis/coverage.json", data)
        print(
            f"{len(data['observations'])} scored, {data['complete_groups']} complete groups, {len(data['unresolved'])} unresolved"
        )
        return int(bool(data["unresolved"]))
    return dispatch(jobs, revision, args.workers, until=args.until)


if __name__ == "__main__":
    raise SystemExit(main())
