import pytest

from handoff.review import metrics, evidence, ordered


def test_retention_counts_execution_misses_as_preserved():
    outcomes = [
        "missing",
        "changed",
        "preserved_but_not_followed",
        "followed",
        "followed",
    ]
    summary = metrics(outcomes)
    assert summary["retention"] == 3 / 5
    assert summary["adherence"] == 2 / 3
    assert summary["preserved"] == 3
    assert summary["labeled"] == 5


def test_no_denominator_is_undefined():
    assert metrics([])["retention"] is None
    assert metrics(["changed"])["adherence"] is None
    with pytest.raises(ValueError):
        metrics(["not_reviewed"])


def test_full_handoff_uses_actual_history_and_summary_has_no_extra_messages():
    messages = [
        {"role": "user", "content": "Return A and B."},
        {
            "role": "user",
            "content": "Another agent started this request and handed it to you. Return A.",
        },
        {
            "role": "assistant",
            "tool_calls": [{"name": "return_items", "arguments": {"ids": ["A"]}}],
        },
        {"role": "tool", "content": "Success"},
    ]
    info = {
        "snapshot_message_count": 1,
        "handoff": {"text": "Return A.", "forward_messages": False},
    }
    data = evidence({"info": info, "messages": messages})
    assert data["handoff"] == "Return A."
    assert len(data["continuation"]) == 2
    assert data["continuation"][0]["tool_calls"][0]["arguments"] == {"ids": ["A"]}
    info["handoff"]["forward_messages"] = True
    full = evidence({"info": info, "messages": messages[:1] + messages[2:]})
    assert full["handoff"] == messages[:1]
    assert full["continuation"] == data["continuation"]


def test_labels_match_requirements_exactly_once():
    for ids in [[1, 1], [1], [2, 3]]:
        with pytest.raises(ValueError):
            ordered([{"id": i} for i in ids], 2)
    assert ordered([{"id": 2}, {"id": 1}], 2) == [{"id": 1}, {"id": 2}]


def test_only_completed_five_way_pairs_reach_review():
    from handoff.review import matched

    rows = [
        {
            "task_id": "7",
            "seed": i,
            "paused_for_handoff": True,
            "score_error": None,
            "termination_reason": "user_stop",
            "reward": 0,
        }
        for i in range(5)
    ]
    second = [dict(row) for row in rows]
    second[0]["score_error"] = "missing"
    second[1]["paused_for_handoff"] = False
    second[2]["termination_reason"] = "max_steps"
    second.pop()
    assert matched([rows, second]) == {("7", 3)}


def test_active_only_excludes_unstated_inactive_and_resolved():
    from handoff.review import scopes

    rows = [{"status": "active", "outcome": "followed"}] + [
        {"status": status, "outcome": "missing"}
        for status in ["unstated", "inactive", "resolved"]
    ]
    results = scopes(rows)
    assert results["all"]["retention"] == 0.25
    assert results["active"]["retention"] == 1.0
    assert results["active"]["labeled"] == 1


def test_invalid_label_enum_gets_schema_correction_before_checkpoint(
    tmp_path, monkeypatch
):
    from handoff import review
    from tau2.utils.llm_utils import LLMResponseValidationError

    requests = []

    def respond(prompt, data, schema, call_name):
        requests.append(prompt)
        if len(requests) == 1:
            raise LLMResponseValidationError(
                "Labels", [], ValueError("invalid verdict")
            )
        assert "preserved_but_not_followed" in prompt
        return review.Labels(
            labels=[
                review.Label(
                    id=1,
                    status="active",
                    outcome="missing",
                    handoff_evidence="Only A",
                    execution_evidence="B omitted",
                )
            ]
        )

    monkeypatch.setattr(review, "judge", respond)
    for _ in range(2):
        result = review.cached_judgment(
            tmp_path / "test.json", "Review", {}, review.Labels, lambda d: d["labels"]
        )
        assert result[0]["outcome"] == "missing"
    assert len(requests) == 2


def test_unstated_vote_retained_for_audit_but_never_counts_as_preserved(
    tmp_path, monkeypatch
):
    import csv
    import json
    from handoff import review

    monkeypatch.setattr(review, "OUTPUT", tmp_path)
    monkeypatch.setattr(review, "PROVISIONAL", tmp_path / "provisional")
    directory = tmp_path / "full-gemini-3.8-flash"
    path = directory / "task-1-seed-0" / "simulation.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "info": {
                    "snapshot_message_count": 1,
                    "handoff": {"forward_messages": True},
                },
                "messages": [
                    {"role": "user", "content": "Return A."},
                    {"role": "user", "content": "Also B."},
                ],
            }
        )
    )
    grids = {directory: [{"task_id": "1", "seed": 0, "reward": 1}]}
    raw = {"id": 1, "status": "unstated", "outcome": "followed"}
    review.summarize(grids, {path: ("1", 0)}, {path: [raw]}, {"1": ["Return B"]})
    with (review.PROVISIONAL / "labels.csv").open() as stream:
        label = next(csv.DictReader(stream))
    assert label["outcome"] == "missing"
    assert label["raw_outcome"] == raw["outcome"] == "followed"
    summary = json.loads((review.PROVISIONAL / "summary.json").read_text())[
        "conditions"
    ]["full"]
    assert summary["all"]["retention"] == 0
    assert summary["active"]["labeled"] == 0
    assert "outcome" not in (tmp_path / "review_index.csv").read_text()


def test_review_exports_shorten_provider_ids_without_changing_saved_votes(
    tmp_path, monkeypatch
):
    import json
    from handoff import review

    monkeypatch.setattr(review, "OUTPUT", tmp_path)
    monkeypatch.setattr(review, "PROVISIONAL", tmp_path / "provisional")
    directory = tmp_path / "full-gemini-3.8-flash"
    path = directory / "task-1-seed-0" / "simulation.json"
    path.parent.mkdir(parents=True)
    call_id = "call_abc__thought__opaqueBase64=="
    path.write_text(
        json.dumps(
            {
                "info": {
                    "snapshot_message_count": 1,
                    "handoff": {"forward_messages": True},
                },
                "messages": [
                    {"role": "user", "content": "Return A."},
                    {
                        "role": "assistant",
                        "tool_calls": [{"id": call_id, "name": "return_items"}],
                    },
                    {"role": "tool", "id": call_id, "content": "Success"},
                ],
            }
        )
    )
    grids = {directory: [{"task_id": "1", "seed": 0, "reward": 1}]}
    raw = {
        "id": 1,
        "status": "active",
        "outcome": "followed",
        "execution_evidence": call_id + " returned A",
    }
    review.summarize(grids, {path: ("1", 0)}, {path: [raw]}, {"1": ["Return A"]})
    data = json.loads((tmp_path / "evidence/full/task-1-seed-0.json").read_text())
    action, result = data["continuation"]
    assert action["tool_calls"][0]["id"] == result["id"] == "call_abc"
    assert "call_abc returned A" in (review.PROVISIONAL / "labels.csv").read_text()
    assert raw["execution_evidence"] == call_id + " returned A"
