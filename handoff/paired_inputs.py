"""Validate the paired manifests before any live calls or output writes."""

import csv
import hashlib
import json
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path

from tau2.data_model.simulation import RewardInfo, SimulationRun
from tau2.domains.retail.environment import get_environment

from handoff.batch import SUMMARY_CONDITIONS
from handoff.config import (
    DEFAULT_MODEL,
    LENGTH_LIMITS,
    PACKAGE_ROOT,
    PROJECT_ROOT,
    RUNS_DIR,
)
from handoff.methods import full_conversation
from handoff.pause import Snapshot, mutating_tool_names
from handoff.tasks import load_task_ids

RELATIVE = Path("handoff/paired_runs/v1")
ROOT = PROJECT_ROOT / RELATIVE
REFERENCE = RUNS_DIR / ("full-" + DEFAULT_MODEL.split("/")[-1])
PILOT_SOURCE = REFERENCE / "task-0-seed-0/simulation.json"
EXCLUDED = {("37", 0), ("76", 0), ("19", 2)}


@dataclass(frozen=True)
class Job:
    snapshot: Snapshot
    seed: int
    source: Path
    digest: str
    condition: str
    output: Path

    @property
    def task_id(self):
        return self.snapshot.task_id

    @property
    def key(self):
        return self.task_id, self.seed

    @property
    def method(self):
        return self.condition.split("-")[0]

    @property
    def length(self):
        return self.condition.split("-")[1]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def restore(data, boundary):
    source = SimulationRun.model_validate(data)
    info = source.info
    if (
        info["method"] != "full"
        or not info["paused_for_handoff"]
        or info["snapshot_message_count"] != boundary
        or not 0 < boundary < len(source.messages)
    ):
        raise ValueError("Invalid full handoff boundary")
    snapshot = Snapshot(
        task_id=source.task_id,
        paused=True,
        messages=source.messages[:boundary],
        pending_tool_calls=info["pending_tool_calls"],
        db_hash=info["db_hash_at_pause"],
        termination_reason=info["pause_termination"],
        agent_cost=info["phase1_agent_cost"],
        user_cost=info["phase1_user_cost"],
    )
    packet = full_conversation(snapshot)
    saved = info["handoff"]
    if (
        not saved["forward_messages"]
        or saved["text"] != packet.text
        or saved["tokens"] != packet.tokens
    ):
        raise ValueError("Saved full handoff differs from reconstructed history")
    return snapshot


def check_pause(snapshot, db_hash, writes):
    if snapshot.db_hash != db_hash:
        raise ValueError("Source database mismatch")
    if not any(c.name in writes for c in snapshot.pending_tool_calls):
        raise ValueError("Missing pending write")
    if any(
        c.name in writes
        for m in snapshot.messages
        for c in getattr(m, "tool_calls", None) or []
    ):
        raise ValueError("Write already present in history")


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def sources(seed, db_hash, writes):
    path = ROOT / f"seed-{seed}/full/sources.csv"
    rows = read_rows(path)
    ids = set(load_task_ids("evaluation"))
    if len(rows) != 40 or {r["task_id"] for r in rows} != ids:
        raise ValueError(f"Incorrect task set in {path}")
    for row in rows:
        task = row["task_id"]
        key = task, seed
        name = f"task-{task}-seed-{seed}"
        source = REFERENCE / name / "simulation.json"
        raw = source.read_bytes()
        data = json.loads(raw)
        expected = "exclude" if key in EXCLUDED else "reuse"
        if (
            row["seed"] != str(seed)
            or key != (data["task_id"], data["seed"])
            or row["full"] != expected
            or bool(data["info"]["paused_for_handoff"]) != (expected == "reuse")
            or source != PROJECT_ROOT / row["source_simulation"]
            or digest(raw) != row["source_sha256"]
        ):
            raise ValueError(f"Invalid source {key} in {path}")
        score_file = source
        if data["info"].get("score_error"):
            score_file = (
                PACKAGE_ROOT / "recovery/scores" / REFERENCE.name / name / "score.json"
            )
        score_data = score_file.read_bytes()
        if (
            score_file != PROJECT_ROOT / row["full_score_source"]
            or digest(score_data) != row["score_sha256"]
        ):
            raise ValueError(f"Invalid score for {key}")
        if expected == "exclude":
            continue
        score = data if score_file == source else json.loads(score_data)["result"]
        reward = RewardInfo.model_validate(score["reward_info"])
        snap = restore(data, int(row["snapshot_message_count"]))
        check_pause(snap, db_hash, writes)
        yield task, (snap, source, row["source_sha256"], reward.reward)


def grid():
    env = get_environment()
    db_hash, writes = env.get_db_hash(), mutating_tool_names(env)
    full = {}
    queues = []
    for seed in range(3):
        refs = dict(sources(seed, db_hash, writes))
        full.update({(t, seed): ref[3] for t, ref in refs.items()})
        for method, length in SUMMARY_CONDITIONS:
            condition = f"{method}-{length}"
            parent = Path(f"seed-{seed}") / condition
            path = ROOT / parent / "jobs.csv"
            rows = read_rows(path)
            if len(rows) != len(refs) or {r["task_id"] for r in rows} != refs.keys():
                raise ValueError(f"Missing, duplicate or ineligible job in {path}")
            queue = []
            for row in rows:
                task = row["task_id"]
                snap, source, sha, _ = refs[task]
                folder = parent / f"task-{task}-seed-{seed}"
                if (
                    row["condition"] != condition
                    or row["seed"] != str(seed)
                    or row["token_limit"] != str(LENGTH_LIMITS[length])
                    or row["source_sha256"] != sha
                    or row["source_simulation"] != str(source.relative_to(PROJECT_ROOT))
                    or row["snapshot_message_count"] != str(len(snap.messages))
                    or row["output_dir"] != str(RELATIVE / folder)
                    or (ROOT / folder).resolve() != ROOT / folder
                ):
                    raise ValueError(f"Invalid job {task} in {path}")
                queue.append(Job(snap, seed, source, sha, condition, ROOT / folder))
            queues.append(queue)
    return [job for group in zip_longest(*queues) for job in group if job], full


def pilots():
    raw = PILOT_SOURCE.read_bytes()
    data = json.loads(raw)
    if (data["task_id"], data["seed"]) != ("0", 0):
        raise ValueError("Wrong development source")
    snap = restore(data, data["info"]["snapshot_message_count"])
    env = get_environment()
    check_pause(snap, env.get_db_hash(), mutating_tool_names(env))
    return [
        Job(
            snap,
            0,
            PILOT_SOURCE,
            digest(raw),
            condition,
            ROOT / "pilot" / condition / "task-0-seed-0",
        )
        for condition in (f"{m}-{length}" for m, length in SUMMARY_CONDITIONS)
    ]
