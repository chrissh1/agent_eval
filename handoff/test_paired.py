"""Offline checks of the paired handoff protocol."""

import csv
import json
import shutil
from collections import Counter
from dataclasses import replace

import pytest
from tau2.data_model.message import AssistantMessage
from tau2.utils import llm_utils

from handoff import paired_inputs as inputs


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Unexpected network request")

    monkeypatch.setattr(llm_utils, "_generate_once", unexpected)


def test_reconstruction_stops_before_continuation_and_preserves_tool_boundary():
    data = json.loads(inputs.PILOT_SOURCE.read_text())
    n = data["info"]["snapshot_message_count"]
    data["messages"][n]["content"] = "future-only"
    source = inputs.restore(data, n)
    assert len(source.messages) == n
    assert "future-only" not in source.model_dump_json()
    assert source.pending_tool_calls[0].name == "exchange_delivered_order_items"
    with pytest.raises(ValueError):
        inputs.restore(data, n + 1)


def test_four_branches_use_their_own_seed_without_any_excluded_keys():
    jobs, full = inputs.grid()
    assert len(jobs) == 468 and len(full) == 117
    selected = [job for job in jobs if job.method == "structured"]
    assert Counter(job.seed for job in selected) == {0: 76, 1: 80, 2: 78}
    assert len({(j.seed, j.condition) for j in selected[:6]}) == 6
    assert not {("37", 0), ("76", 0), ("19", 2)} & full.keys()
    assert len({job.digest for job in jobs if job.task_id == "1"}) == 3
    assert all(sum(j.key == key for j in jobs) == 4 for key in full)
    assert any(j.snapshot.messages[-1].role == "tool" for j in jobs)


@pytest.mark.parametrize(
    "field,value",
    [
        ("seed", "2"),
        ("token_limit", "400"),
        ("source_sha256", "wrong"),
        ("output_dir", "handoff/runs"),
        ("condition", "written-short"),
        ("snapshot_message_count", "1"),
        ("task_id", "99"),
        ("duplicate", None),
    ],
)
def test_invalid_assignment_rejected_before_any_output(
    tmp_path, monkeypatch, field, value
):
    relative = "handoff/paired_runs/v1"
    root = tmp_path / relative
    csv_path = root / "seed-0/structured-short/jobs.csv"
    for p in inputs.ROOT.glob("seed-*/*/*.csv"):
        dest = root / p.relative_to(inputs.ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dest)
    monkeypatch.setattr(inputs, "ROOT", root)
    with csv_path.open() as stream:
        rows = list(csv.DictReader(stream))
    if field == "duplicate":
        rows.append(rows[0])
    else:
        rows[0][field] = value
    with csv_path.open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(ValueError, match="jobs.csv"):
        inputs.grid()
    assert not list(root.rglob("*.json"))


@pytest.fixture
def scripted(monkeypatch):
    calls = []

    def respond(model, messages, call_name, **kwargs):
        calls.append((call_name, [m.content for m in messages]))
        replies = {
            "agent_response": "Anything else?",
            "user_simulator_response": "###STOP###",
            "written_handoff": "Exchange both. " * 240,
            "structured_handoff": json.dumps(
                dict(
                    goal="Exchange both",
                    important_instructions="Keep size. " * 210,
                    confirmed_details="Confirmed",
                    completed_steps="Found",
                    remaining_actions="Exchange",
                )
            ),
        }
        return AssistantMessage(
            role="assistant",
            content=replies[call_name],
            raw_data={"model": "test-model"},
        )

    monkeypatch.setattr(llm_utils, "_generate_once", respond)
    return calls


def test_real_continuation_separates_history_and_restarts_after_score_failure(
    tmp_path, scripted, monkeypatch
):
    from handoff import paired

    job = replace(inputs.pilots()[2], output=tmp_path / "job")
    score = paired.run._score

    def failed(*args):
        raise TimeoutError("sensitive-text")

    monkeypatch.setattr(paired.run, "_score", failed)
    with pytest.raises(TimeoutError):
        paired.execute(job, {"revision": "test"})
    assert (job.output / "simulation.json").exists()
    assert not (job.output / "score.json").exists()
    monkeypatch.setattr(paired.run, "_score", score)
    paired.execute(job, {"revision": "test"})
    paired.execute(job, {"revision": "test"})
    assert [call for call, _ in scripted] == [
        "structured_handoff",
        "agent_response",
        "user_simulator_response",
    ]
    packet = json.loads((job.output / "handoff.json").read_text())
    assert packet["tokens"] == 120 and packet["truncated"]
    assert len(scripted[1][1]) == 2 and scripted[1][1][1].endswith(packet["text"])
    assert job.snapshot.messages[1].content in scripted[2][1]
    assert "Another agent started" not in str(scripted[2][1])
    assert "sensitive-text" not in (job.output / "attempts.jsonl").read_text()
    assert (
        json.loads((job.output / "score.json").read_text())["reward_info"]["reward"]
        == 0
    )


def test_interrupted_after_packet_does_not_regenerate_and_rejects_tampering(
    tmp_path, scripted
):
    from handoff import paired

    job = replace(inputs.pilots()[1], output=tmp_path / "job")
    paired.execute(job, {}, until="handoff")
    assert len(scripted) == 1
    paired.execute(job, {})
    assert len(scripted) == 3
    file = job.output / "handoff.json"
    old = file.read_text()
    file.write_text(old.replace("Exchange", "Altered"))
    with pytest.raises(ValueError):
        paired.execute(job, {})
    assert len(scripted) == 3 and file.read_text() != old


def test_clipping_and_pending_proposal_only_reach_summarizer(scripted):
    from handoff.methods import make_handoff

    snapshot = inputs.pilots()[0].snapshot
    first_tool = next(m for m in snapshot.messages if m.role == "tool")
    first_tool.content = "x" * 800 + "suffix-do-not-forward"
    for method, length in inputs.SUMMARY_CONDITIONS:
        packet = make_handoff(method, snapshot, length)
        assert packet.tokens == inputs.LENGTH_LIMITS[length]
        assert "suffix-do-not-forward" not in str(scripted[-1][1])
        assert "Proposed but not executed:" in scripted[-1][1][0]


def test_pool_overlaps_jobs_without_exceeding_global_limit(monkeypatch):
    from threading import Barrier, Lock

    from handoff import paired

    jobs = inputs.pilots()
    barrier = Barrier(2, timeout=3)
    lock = Lock()
    active = 0
    peak = 0

    def task(job, *args, **kwargs):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        barrier.wait()
        with lock:
            active -= 1
        barrier.wait()
        return 0

    monkeypatch.setattr(paired, "execute", task)
    assert paired.dispatch(jobs, {}, 2) == 0
    assert peak == 2


def test_quota_stops_queue_and_hides_provider_payload(monkeypatch, capsys):
    from handoff import paired

    calls = []

    def fail(job, *args, **kwargs):
        calls.append(job)
        exc = RuntimeError("private text")
        exc.status_code = 429
        raise exc

    monkeypatch.setattr(paired, "execute", fail)
    assert paired.dispatch(inputs.pilots(), {}, 1) != 0
    assert len(calls) == 1
    assert "private text" not in capsys.readouterr().out


def test_transient_provider_error_retries_with_limit(monkeypatch):
    from handoff import paired

    calls = []

    def fail(*args, **kwargs):
        calls.append(1)
        raise TimeoutError

    monkeypatch.setattr(paired, "execute", fail)
    assert paired.dispatch(inputs.pilots()[:1], {}, 1, backoff=0) != 0
    assert len(calls) == 3


def test_merge_reports_partial_groups_without_using_historical_summaries(
    tmp_path, scripted
):
    from handoff import paired

    jobs = [replace(j, output=tmp_path / j.condition) for j in inputs.pilots()]
    paired.execute(jobs[0], {})
    paired.execute(jobs[1], {}, until="simulation")
    merged = paired.report(jobs, {("0", 0): 1.0}, {})
    assert len(merged["observations"]) == 2
    assert merged["complete_groups"] == 0
    assert Counter(r["status"] for r in merged["unresolved"]) == {
        "missing": 2,
        "unscored": 1,
    }
    for j in jobs[1:]:
        paired.execute(j, {})
    assert paired.report(jobs, {("0", 0): 1.0}, {})["complete_groups"] == 1


def test_modified_packet_cannot_be_used_for_new_continuation(tmp_path, scripted):
    from handoff import paired

    job = replace(inputs.pilots()[0], output=tmp_path / "job")
    paired.execute(job, {}, until="handoff")
    file = job.output / "handoff.json"
    file.write_text(file.read_text().replace("both.", "both!"))
    with pytest.raises(ValueError, match="digest"):
        paired.execute(job, {})
    assert len(scripted) == 1


def test_hash_mismatch_fails_before_agent_or_customer_call(tmp_path, scripted):
    from handoff import paired

    job = replace(inputs.pilots()[0], output=tmp_path / "job")
    job.snapshot.db_hash = "wrong"
    with pytest.raises(RuntimeError, match="database"):
        paired.execute(job, {})
    assert len(scripted) == 1
