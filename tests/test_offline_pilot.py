import json

import pytest

import offline_pilot as pilot


def test_inventory_uses_official_splits_and_covers_all_base_tasks():
    rows = pilot.inventory()
    assert len({r["task_id"] for r in rows}) == len(rows) == 114
    dev = [r for r in rows if r["selection"] == "development"]
    evaluation = [r for r in rows if r["selection"] == "evaluation_candidate"]
    assert len(dev) == 10 and {r["official_split"] for r in dev} == {"train"}
    assert len(evaluation) == 36 and {r["official_split"] for r in evaluation} == {
        "test"
    }
    assert all(r["write_tools"] for r in dev + evaluation)


def test_checkpoint_ends_at_customer_confirmation_and_excludes_write_proposal():
    cp = pilot.capture()
    assert cp.get("task_id") == "0"
    history = cp["history"]
    assert history[-1]["role"] == "user" and "Yes" in history[-1]["content"]
    calls = [c for m in history for c in m.get("tool_calls", [])]
    assert [c["name"] for c in calls] == [
        "find_user_id_by_name_zip",
        "get_order_details",
        "get_product_details",
        "get_product_details",
    ]
    assert {c["id"] for c in calls} == {m["id"] for m in history if m["role"] == "tool"}
    assert any(
        "no backlight" in (m.get("content") or "")
        for m in history
        if m["role"] == "user"
    )


def test_saved_checkpoint_supports_four_isolated_scored_continuations():
    cp = json.loads(json.dumps(pilot.capture()))
    before = json.dumps(cp, sort_keys=True)
    runs = pilot.run_branches(cp)
    assert {r["condition"] for r in runs} == {
        "no_handoff",
        "full_history",
        "written",
        "structured",
    }
    assert len(runs) == 4
    assert json.dumps(cp, sort_keys=True) == before
    for r in runs:
        assert r["start_db_hash"] == cp["db_hash"] != r["end_db_hash"]
        assert r["start_customer_state"] == cp["customer_state"]
        assert r["reward"] == 1 and r["db_match"]
        assert r["tool_calls"] == 1 and r["api_calls"] == 0
    by_name = {r["condition"]: r for r in runs}
    assert (
        by_name["no_handoff"]["agent_input"]
        == by_name["full_history"]["agent_input"]
        == cp["history"]
    )
    for kind in ["written", "structured"]:
        row = by_name[kind]
        assert row["payload_tokens"] > 0 and row["handoff_valid"]
        assert "token_limit" not in row
        assert len(row["attempts"]) == len(row["agent_input"]) == 1
        assert row["usage_by_stage"]["handoff"]["estimated_cost_usd"] == 0
    assert set(json.loads(by_name["structured"]["agent_input"][0]["content"])) == {
        "goal",
        "instructions",
        "confirmed_details",
        "completed_steps",
        "remaining_actions",
    }


def test_restore_rejects_a_different_database():
    cp = pilot.capture()
    cp["db_hash"] = "different"
    with pytest.raises(ValueError, match="database"):
        pilot.run_branches(cp)


def test_write_in_mixed_batch_is_detected_before_dispatch():
    from tau2.data_model.message import AssistantMessage, ToolCall

    env = pilot.get_environment()
    batch = AssistantMessage(
        role="assistant",
        tool_calls=[
            ToolCall(name="get_order_details", arguments={"order_id": "#W2378156"}),
            ToolCall(name="modify_pending_order_address", arguments={}),
        ],
    )
    assert pilot.has_write(batch, env.tools)


def test_recipient_cannot_recover_missing_offer_from_checkpoint(monkeypatch):
    cp = pilot.capture()
    # Exercise an incomplete summary at the delivery boundary. All other branches
    # receive their usual input and the customer can repeat their confirmation.
    original_summary = pilot.summary

    def omit_offer(history, kind):
        if kind == "written":
            return "Customer wants an exchange."
        return original_summary(history, kind)

    monkeypatch.setattr(pilot, "summary", omit_offer)
    results = {r["condition"]: r for r in pilot.run_branches(cp)}
    incomplete = results["written"]
    assert incomplete["tool_calls"] == 0
    assert incomplete["follow_up_questions"] == 1
    assert incomplete["reward"] == 0
    assert incomplete["end_db_hash"] == cp["db_hash"]
    assert results["structured"]["reward"] == 1


def test_scripted_summary_uses_identity_and_fallback_from_visible_messages():
    cp = pilot.capture()
    details = cp["history"][3]
    details["content"] = details["content"].replace("19122", "19123")
    for kind in ["written", "structured"]:
        assert "19123" in pilot.summary(cp["history"], kind)
        assert "use no backlight" in pilot.summary(cp["history"], kind)
