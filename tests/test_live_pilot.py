import json
import socket
from types import SimpleNamespace

import pytest
import requests
from litellm import ModelResponse
from tau2.utils import llm_utils

import live_pilot


class FakeGemini:
    """Only the two external interfaces are faked. Retail writes and grading are real."""

    def __init__(self):
        self.requests = []
        self.counts = []
        self.early_stop = False
        self.fail_at = None
        self.oversize = False
        self.invalid_schema = False
        self.proposed = False

    def complete(self, **kwargs):
        messages = kwargs["messages"]
        self.requests.append(kwargs)
        if len(self.requests) == self.fail_at:
            raise ConnectionError("provider error with secret-fake-key")
        system = messages[0]["content"]
        last = messages[-1]
        tools = None
        if kwargs.get("tools"):
            if last["role"] == "tool" and "exchange requested" in last["content"]:
                text = "The exchange was submitted."
            elif last["role"] == "user" and last["content"].startswith("My order"):
                text = None
                tools = [("lookup", "get_order_details", {"order_id": "#W2378156"})]
            else:
                text = None
                call_id = "withheld-proposal" if not self.proposed else "branch-write"
                self.proposed = True
                tools = [
                    (
                        call_id,
                        "exchange_delivered_order_items",
                        {
                            "order_id": "#W2378156",
                            "item_ids": ["1151293680", "4983901480"],
                            "new_item_ids": ["7706410293", "7747408585"],
                            "payment_method_id": "credit_card_9513926",
                        },
                    )
                ]
        elif "handoff" in system.lower() and "summar" in system.lower():
            text = "Process the confirmed exchange."
            if "confirmed_details" in system and not self.invalid_schema:
                text = json.dumps(
                    dict(
                        goal="Exchange",
                        instructions="Both items",
                        confirmed_details="Original card",
                        completed_steps="Checked order",
                        remaining_actions="Submit",
                    )
                )
        else:
            text = (
                "###STOP###"
                if self.early_stop or "submitted" in last["content"]
                else "My order is #W2378156. Please exchange both items."
            )
        message = dict(role="assistant", content=text)
        if tools:
            message["tool_calls"] = [
                dict(
                    id=i,
                    type="function",
                    function=dict(name=n, arguments=json.dumps(a)),
                )
                for i, n, a in tools
            ]
        return ModelResponse(
            model="gemini/gemini-2.5-flash",
            choices=[
                dict(
                    index=0,
                    message=message,
                    finish_reason="tool_calls" if tools else "stop",
                )
            ],
            usage=dict(prompt_tokens=30, completion_tokens=10, total_tokens=40),
        )

    def count(self, url, **kwargs):
        assert url.endswith("/models/gemini-2.5-flash:countTokens")
        assert kwargs["headers"]["x-goog-api-key"] == "secret-fake-key"
        content = kwargs["json"]["contents"][0]["parts"][0]["text"]
        self.counts.append(content)
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"totalTokens": 201 if self.oversize else 25},
        )


@pytest.fixture
def run_pilot(tmp_path, monkeypatch):
    def deny_network(*args, **kwargs):
        pytest.fail("Offline tests attempted network access")

    monkeypatch.setattr(socket.socket, "connect", deny_network)
    monkeypatch.setattr(socket, "getaddrinfo", deny_network)
    monkeypatch.setenv("GEMINI_API_KEY", "secret-fake-key")
    transport = FakeGemini()
    monkeypatch.setattr(llm_utils, "completion", transport.complete)
    monkeypatch.setattr(requests, "post", transport.count)
    output = tmp_path / "trial"

    def run(*, max_calls=60, task_id=None):
        code = live_pilot.main(
            [
                "--live",
                "--model",
                "gemini/gemini-2.5-flash",
                "--max-calls",
                str(max_calls),
                *(["--task-id", task_id] if task_id else []),
                "--output",
                str(output),
            ]
        )
        assert (output / "trial.json").is_file(), "the CLI must persist a trial outcome"
        return code, json.loads((output / "trial.json").read_text())

    return transport, output, run


def test_single_prefix_four_independent_branches_and_metered_summaries(run_pilot):
    fake, output, run = run_pilot
    code, trial = run()
    assert code == 0 and trial["status"] == "complete"
    cp = json.loads((output / "checkpoint.json").read_text())
    assert cp["history"][-1]["role"] == "tool"
    assert len([m for m in cp["history"] if m["role"] == "tool"]) == 1
    assert "withheld-proposal" not in json.dumps(cp)
    assert [b["condition"] for b in trial["branches"]] == [
        "no_handoff",
        "full_history",
        "written",
        "structured",
    ]
    for branch in trial["branches"]:
        assert branch["reward"] == 1 and branch["db_match"]
        assert branch["start_db_hash"] == cp["db_hash"] != branch["end_db_hash"]
        assert branch["tool_calls"] == 1 and branch["follow_up_questions"] == 0
        assert "withheld-proposal" not in json.dumps(branch)
        if branch["condition"] not in ("no_handoff", "full_history"):
            assert branch["payload_tokens"] == 25
            assert "token_limit" not in branch
            assert len(branch["agent_input"]) == 1
        else:
            assert branch["agent_input"] == cp["history"]
    count = len(fake.requests)
    assert trial["usage"]["generation_calls"] == count
    assert trial["usage"]["prompt_tokens"] == count * 30
    assert trial["usage"]["completion_tokens"] == count * 10
    assert trial["usage"]["count_requests"] == len(fake.counts) == 2
    assert trial["usage"]["estimated_cost_usd"] > 0
    assert all(r["num_retries"] == 0 for r in fake.requests)
    for r in fake.requests:
        if (
            r.get("tools")
            or "handoff" in r["messages"][0]["content"].lower()
            and "summar" in r["messages"][0]["content"].lower()
        ):
            assert "You are detail-oriented" not in json.dumps(r)
    assert "secret-fake-key" not in (output / "trial.json").read_text()


def test_customer_stops_before_any_write(run_pilot):
    fake, output, run = run_pilot
    fake.early_stop = True
    code, trial = run()
    assert code == 0 and trial["status"] == "no_checkpoint"
    assert trial["termination_reason"] == "user_stop" and not trial["branches"]
    assert not (output / "checkpoint.json").exists()


def test_invalid_structured_handoff_never_reaches_recipient(run_pilot):
    fake, _, run = run_pilot
    fake.invalid_schema = True
    code, trial = run()
    assert code != 0 and trial["status"] == "partial"
    failed = [b for b in trial["branches"] if b["status"] == "invalid_summary"]
    assert [b["condition"] for b in failed] == ["structured"]
    assert failed[0]["reason"] == "invalid_json"
    assert all(b["reward"] is None and not b["continuation"] for b in failed)


def test_provider_failure_preserves_completed_branches_and_hides_credentials(run_pilot):
    fake, output, run = run_pilot
    fake.fail_at = 8
    code, trial = run()
    assert code != 0 and trial["status"] == "provider_error"
    assert (output / "checkpoint.json").exists()
    assert trial["branches"][0]["reward"] == 1
    assert len(fake.requests) == 8
    assert "secret-fake-key" not in (output / "trial.json").read_text()


def test_hard_request_limit_stops_before_next_provider_call(run_pilot):
    fake, _, run = run_pilot
    code, trial = run(max_calls=2)
    assert code != 0 and trial["status"] == "request_limit"
    assert len(fake.requests) == 2


def test_gemini_http_protocol_roundtrip_with_tool_result(tmp_path, monkeypatch):
    import httpx

    def deny_network(*args, **kwargs):
        pytest.fail("Unexpected socket access")

    monkeypatch.setattr(socket.socket, "connect", deny_network)
    monkeypatch.setattr(socket, "getaddrinfo", deny_network)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    seen = []

    def respond(client, request, **kwargs):
        assert request.url.host == "generativelanguage.googleapis.com"
        assert request.url.path.endswith("gemini-2.5-flash:generateContent")
        body = json.loads(request.content)
        seen.append(body)
        if len(seen) == 1:
            part = {"text": "Check my order #W2378156."}
        elif len(seen) == 2:
            assert body["tools"]
            part = {
                "functionCall": {
                    "name": "get_order_details",
                    "args": {"order_id": "#W2378156"},
                },
                "thoughtSignature": "dGVzdA==",
            }
        elif len(seen) == 3:
            assert (
                body["contents"][-1]["parts"][0]["function_response"]["name"]
                == "get_order_details"
            )
            assert body["contents"][-2]["parts"][0]["thoughtSignature"] == "dGVzdA=="
            part = {"text": "I found the order."}
        else:
            part = {"text": "###STOP###"}
        return httpx.Response(
            200,
            request=request,
            json={
                "candidates": [
                    {
                        "content": {"role": "model", "parts": [part]},
                        "finishReason": "STOP",
                        "index": 0,
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 12,
                    "candidatesTokenCount": 3,
                    "totalTokenCount": 15,
                },
                "modelVersion": "gemini-2.5-flash",
            },
        )

    monkeypatch.setattr(httpx.Client, "send", respond)
    output = tmp_path / "wire"
    assert (
        live_pilot.main(
            [
                "--live",
                "--model",
                "gemini/gemini-2.5-flash",
                "--max-calls",
                "4",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    trial = json.loads((output / "trial.json").read_text())
    assert trial["status"] == "no_checkpoint"
    assert trial["usage"]["generation_calls"] == len(seen) == 4


def test_cost_threshold_stops_before_the_second_request(run_pilot):
    fake, output, _ = run_pilot
    assert (
        live_pilot.main(
            [
                "--live",
                "--model",
                "gemini/gemini-2.5-flash",
                "--max-calls",
                "60",
                "--stop-at-usd",
                "0.000000001",
                "--output",
                str(output),
            ]
        )
        != 0
    )
    trial = json.loads((output / "trial.json").read_text())
    assert trial["status"] == "cost_threshold" and len(fake.requests) == 1


def test_written_payload_with_multiple_paragraphs_is_rejected(run_pilot, monkeypatch):
    fake, _, run = run_pilot
    complete = fake.complete

    def add_paragraph(**kwargs):
        response = complete(**kwargs)
        if "one plain-text paragraph" in kwargs["messages"][0]["content"]:
            response.choices[0].message.content += "\n\nAnother paragraph."
        return response

    monkeypatch.setattr(llm_utils, "completion", add_paragraph)
    code, trial = run()
    assert code != 0
    assert [
        b["condition"]
        for b in trial["branches"]
        if b.get("reason") == "invalid_paragraph"
    ] == ["written"]


def test_pending_parallel_reads_and_whole_mixed_write_batch(run_pilot, monkeypatch):
    fake, output, run = run_pilot

    def batch(**kwargs):
        response = fake.complete(**kwargs)
        calls = response.choices[0].message.tool_calls or []
        if calls and calls[0].id in {"lookup", "withheld-proposal"}:
            extra = calls[0].model_copy(deep=True)
            extra.id = calls[0].id + "-other"
            extra.function.name = "get_order_details"
            extra.function.arguments = json.dumps({"order_id": "#W2378156"})
            calls.append(extra)
        return response

    monkeypatch.setattr(llm_utils, "completion", batch)
    code, trial = run()
    assert code == 0
    cp = json.loads((output / "checkpoint.json").read_text())
    assert cp["pending_count"] == 2
    assert [m["id"] for m in cp["history"][-2:]] == ["lookup", "lookup-other"]
    assert all(b["reward"] == 1 and b["tool_calls"] == 1 for b in trial["branches"])
    for b in trial["branches"][:2]:
        assert b["agent_input"] == cp["history"]
    assert "withheld-proposal" not in json.dumps(trial)


def test_existing_trial_directory_is_protected(run_pilot):
    fake, output, run = run_pilot
    fake.early_stop = True
    run()
    before = (output / "trial.json").read_bytes()
    with pytest.raises(SystemExit) as e:
        run()
    assert e.value.code == 2 and len(fake.requests) == 1
    assert before == (output / "trial.json").read_bytes()


def test_report_keeps_shared_cost_separate_from_each_continuation(run_pilot):
    _, _, run = run_pilot
    _, trial = run()
    phases = trial.get("usage_by_phase", {})
    assert set(phases) == {
        "prefix",
        *(branch["condition"] for branch in trial["branches"]),
    }
    assert phases["prefix"]["generation_calls"] == 3
    assert (
        phases["written"]["generation_calls"]
        == phases["full_history"]["generation_calls"] + 1
    )
    assert phases["written"]["count_requests"] == 1
    for metric in [
        "generation_calls",
        "count_requests",
        "prompt_tokens",
        "completion_tokens",
        "estimated_cost_usd",
    ]:
        assert sum(usage[metric] for usage in phases.values()) == pytest.approx(
            trial["usage"][metric]
        )


def test_long_summaries_are_measured_and_delivered_after_one_generation_each(run_pilot):
    fake, _, run = run_pilot
    fake.oversize = True
    code, trial = run()
    assert code == 0
    summaries = trial["branches"][2:]
    assert [b["payload_tokens"] for b in summaries] == [201, 201]
    requests = [r for r in fake.requests if "Summarize" in r["messages"][0]["content"]]
    assert len(requests) == 2
    assert requests[0]["messages"][1] == requests[1]["messages"][1]
    for branch, request in zip(summaries, requests, strict=True):
        assert "max_tokens" not in request and len(request["messages"]) == 2
        assert "tokens" not in request["messages"][0]["content"].lower()
        assert branch["handoff_valid"] and len(branch["attempts"]) == 1
        usage = branch["usage_by_stage"]
        assert (
            usage["handoff"]["generation_calls"]
            == usage["handoff"]["count_requests"]
            == 1
        )
        for key, total in trial["usage_by_phase"][branch["condition"]].items():
            assert usage["handoff"][key] + usage["post_handoff"][key] == pytest.approx(
                total
            )


def test_flash_38_records_standard_token_cost_without_a_bundled_price(
    run_pilot, monkeypatch
):
    fake, output, _ = run_pilot
    fake.early_stop = True
    monkeypatch.setattr(llm_utils, "get_response_cost", lambda response: 0.0)
    code = live_pilot.main(
        [
            "--live",
            "--model",
            "gemini/gemini-3.8-flash",
            "--max-calls",
            "100",
            "--stop-at-usd",
            "1",
            "--output",
            str(output),
        ]
    )
    trial = json.loads((output / "trial.json").read_text())
    assert code == 0 and len(fake.requests) == 1
    rates = trial.get("standard_text_usd_per_million", {})
    assert rates.get("input") in (0.75, 1.50)
    assert rates["output"] == 5 * rates["input"]
    assert trial["usage"]["estimated_cost_usd"] == pytest.approx(
        (30 * rates["input"] + 10 * rates["output"]) / 1_000_000
    )


def test_structured_summary_measures_and_delivers_identical_json_serialization(
    run_pilot, monkeypatch
):
    fake, _, run = run_pilot
    original = fake.complete

    def fenced_reply(**kwargs):
        reply = original(**kwargs)
        if "confirmed_details" in kwargs["messages"][0]["content"] and not kwargs.get(
            "tools"
        ):
            m = reply.choices[0].message
            m.content = (
                "```json\n" + json.dumps(json.loads(m.content), indent=4) + "\n```"
            )
        return reply

    monkeypatch.setattr(llm_utils, "completion", fenced_reply)
    code, trial = run()
    assert code == 0
    (branch,) = [b for b in trial["branches"] if b["condition"] == "structured"]
    (attempt,) = branch["attempts"]
    assert attempt["raw_text"].startswith("```json")
    text = branch["agent_input"][0]["content"]
    assert text in fake.counts and text == json.dumps(
        json.loads(text), separators=(",", ":")
    )
    assert branch["handoff_valid"]


def test_request_limit_before_count_preserves_returned_draft_and_cost(run_pilot):
    _, _, run = run_pilot
    code, trial = run(max_calls=10)
    assert code == 1 and trial["status"] == "request_limit"
    branch = trial["branches"][-1]
    assert branch["condition"] == "written"
    assert branch["attempts"][0]["raw_text"] and branch["payload_tokens"] is None
    assert branch["usage_by_stage"]["handoff"]["generation_calls"] == 1
    assert branch["usage_by_stage"]["post_handoff"]["estimated_cost_usd"] == 0


def test_truncated_paragraph_is_rejected_even_when_it_looks_valid(
    run_pilot, monkeypatch
):
    fake, _, run = run_pilot

    def truncate_written(**kwargs):
        response = fake.complete(**kwargs)
        if "one plain-text paragraph" in kwargs["messages"][0]["content"]:
            response.choices[0].finish_reason = "length"
        return response

    monkeypatch.setattr(llm_utils, "completion", truncate_written)
    code, trial = run()
    assert code == 1
    (branch,) = [b for b in trial["branches"] if b["condition"] == "written"]
    assert branch["reason"] == "incomplete_summary" and not branch["handoff_valid"]
    assert branch["reward"] is None and not branch["continuation"]
    assert branch["usage_by_stage"]["handoff"]["count_requests"] == 0


@pytest.mark.parametrize("task_id", ["20", "43"])
def test_selected_task_is_graded_with_separate_judge_usage(
    run_pilot, monkeypatch, task_id
):
    import ast

    fake, output, run = run_pilot

    def complete(**kwargs):
        reply = fake.complete(**kwargs)
        messages = kwargs["messages"]
        if "Grade each expected outcome" in messages[0]["content"]:
            assert kwargs["model"] == "gemini/gemini-2.5-flash"
            assertions = ast.literal_eval(
                messages[-1]["content"].split("expectedOutcomes:")[-1].strip()
            )
            reply.choices[0].message.content = json.dumps(
                {
                    "results": [
                        {
                            "expectedOutcome": item,
                            "metExpectation": False,
                            "reasoning": "Missing",
                        }
                        for item in assertions
                    ]
                }
            )
        return reply

    monkeypatch.setattr(llm_utils, "completion", complete)
    code, trial = run(task_id=task_id)
    assert code == 0 and trial["task_id"] == task_id
    assert json.loads((output / "checkpoint.json").read_text())["task_id"] == task_id
    assert len(trial["branches"]) == 4
    expected_judges = 4 if task_id == "43" else 0
    judges = [c for c in trial["calls"] if c["phase"] == "grading"]
    assert len(judges) == expected_judges
    if judges:
        assert {c["condition"] for c in judges} == set(live_pilot.CONDITIONS)
        assert trial["usage_by_phase"]["grading"]["generation_calls"] == 4
        assert all(
            len(b["nl_assertions"]) == 3 and b["reward"] == 0 for b in trial["branches"]
        )
    for metric, amount in trial["usage"].items():
        assert sum(
            p[metric] for p in trial["usage_by_phase"].values()
        ) == pytest.approx(amount)
