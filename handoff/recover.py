"""Recover failed Gemini evaluations without writing to the original run tree."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from types import SimpleNamespace

from tau2.data_model.simulation import SimulationRun

from handoff import batch, run
from handoff.config import DEFAULT_MODEL, PACKAGE_ROOT, RUNS_DIR

OUTPUT = PACKAGE_ROOT / "recovery"


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def checkpoint(path, key, compute):
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["key"] == key:
            return saved["result"]
    result = compute()
    save_json(path, {"key": key, "result": result})
    return result


def groups():
    for method, length in (("full", None), *batch.SUMMARY_CONDITIONS):
        directory = batch._run_root(method, DEFAULT_MODEL, length)
        summary = json.loads((directory / "summary.json").read_text())
        if summary["model"] != DEFAULT_MODEL or summary["split"] != "evaluation":
            raise ValueError(f"Unexpected evaluation grid in {directory}")
        paths = [
            directory / f"task-{row['task_id']}-seed-{row['seed']}" / "simulation.json"
            for row in summary["runs"]
        ]
        yield directory, SimpleNamespace(**{**summary, "length": length}), paths


def score_path(path):
    data = path.read_bytes()
    simulation = SimulationRun.model_validate_json(data)
    task = run._load_task(simulation.task_id)
    key = hashlib.sha256(
        data + task.model_dump_json().encode() + DEFAULT_MODEL.encode()
    ).hexdigest()
    out = OUTPUT / "scores" / path.relative_to(RUNS_DIR).with_name("score.json")

    def compute():
        score = run._score(simulation, task)
        if score.db_check != simulation.reward_info.db_check:
            raise ValueError("Database replay mismatch")
        if len(score.nl_assertions or []) != len(
            task.evaluation_criteria.nl_assertions or []
        ):
            raise ValueError("Incomplete assertion checks")
        return {"judge": DEFAULT_MODEL, "reward_info": score.model_dump(mode="json")}

    return checkpoint(out, key, compute)


def process(items, worker, workers):
    completed = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(worker, item): item for item in items}
        for count, future in enumerate(as_completed(futures), 1):
            item = futures[future]
            try:
                completed[item] = future.result()
            except Exception as exc:
                print(f"Failed {item}: {type(exc).__name__}", flush=True)
                if type(exc).__name__ in {
                    "AuthenticationError",
                    "RateLimitError",
                    "PermissionDeniedError",
                }:
                    for pending in futures:
                        pending.cancel()
                    break
            if count % 10 == 0 or count == len(items):
                print(
                    f"{count}/{len(items)} processed, {len(completed)} successful",
                    flush=True,
                )
    return completed


def recover(workers, test_one):
    grids = list(groups())
    rows = {
        path: batch._row_from_simulation(path)
        for _, _, paths in grids
        for path in paths
    }
    failed = [p for p, row in rows.items() if row["score_error"] is not None]
    if test_one:
        if failed:
            result = score_path(failed[0])["reward_info"]
            print(
                f"{failed[0]}: {len(result['nl_assertions'])} checks, reward {result['reward']}"
            )
        return
    recovered = process(failed, score_path, workers)
    for path, result in recovered.items():
        rows[path].update(
            reward=result["reward_info"]["reward"],
            score_error=None,
            score_path=f"{path.parent.name}/score.json",
        )
    for directory, args, paths in grids:
        summary = batch._summary([rows[p] for p in paths], [], args, directory)
        summary["judge"] = DEFAULT_MODEL
        summary["rescored"] = sum(p in recovered for p in paths)
        save_json(OUTPUT / "scores" / directory.name / "summary.json", summary)
    if len(recovered) != len(failed):
        raise SystemExit("Some scores remain unresolved. Rerun to resume.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-one", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    options = parser.parse_args()
    batch._quiet_logs()
    recover(options.workers, options.test_one)
