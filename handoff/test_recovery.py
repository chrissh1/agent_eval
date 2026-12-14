import json
from types import SimpleNamespace

import pytest
from tau2.data_model.message import AssistantMessage, UserMessage
from tau2.data_model.simulation import TerminationReason
from tau2.utils import llm_utils

from handoff import run
from handoff.config import DEFAULT_MODEL


@pytest.fixture
def example():
    task = run._load_task("19").model_copy(deep=True)
    task.evaluation_criteria.nl_assertions = ["Exchange A", "Keep B"]
    task.evaluation_criteria.actions = []
    result = SimpleNamespace(
        termination_reason=TerminationReason.USER_STOP,
        messages=[UserMessage(role="user", content="Please exchange A and keep B.")],
    )
    return result, task


def reply(ids):
    data = {
        "results": [
            {"id": i, "met": i == 1, "reasoning": "Evidence in the conversation."}
            for i in ids
        ]
    }
    return AssistantMessage(
        role="assistant", content=f"```json\n{json.dumps(data)}\n```"
    )


def test_fenced_verdicts_apply_to_the_right_assertion(example, monkeypatch):
    def respond(model, *args, **kwargs):
        assert model == DEFAULT_MODEL
        return reply([2, 1])

    monkeypatch.setattr(llm_utils, "_generate_once", respond)
    score = run._score(*example)
    assert [(c.nl_assertion, c.met) for c in score.nl_assertions] == [
        ("Exchange A", True),
        ("Keep B", False),
    ]
    assert score.reward == 0
    assert score.db_check.db_reward == 1


@pytest.mark.parametrize("ids", [[], [1], [2, 2], [1, 3]])
def test_incomplete_or_wrong_verdicts_never_pass(example, monkeypatch, ids):
    monkeypatch.setattr(llm_utils, "_generate_once", lambda *a, **k: reply(ids))
    with pytest.raises(ValueError, match="verdict"):
        run._score(*example)


def test_malformed_json_gets_one_correction(example, monkeypatch):
    replies = iter(
        [AssistantMessage(role="assistant", content="invalid"), reply([1, 2])]
    )
    monkeypatch.setattr(llm_utils, "_generate_once", lambda *a, **k: next(replies))
    assert len(run._score(*example).nl_assertions) == 2


def test_config_finds_project_credentials_without_overriding_environment(
    tmp_path, monkeypatch
):
    import runpy
    import os
    from handoff import config

    path = tmp_path / "handoff" / "config.py"
    path.parent.mkdir()
    path.write_text(config.Path(config.__file__).read_text())
    (tmp_path / ".env").write_text("GEMINI_API_KEY=example\nOPENAI_API_KEY=file\n")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "existing")
    runpy.run_path(str(path))
    assert os.getenv("GEMINI_API_KEY") == "example"
    assert os.getenv("OPENAI_API_KEY") == "existing"


def test_failed_judgment_can_resume_without_repeating_success(tmp_path):
    from handoff.recover import checkpoint

    calls = []

    def score():
        calls.append(1)
        if len(calls) == 1:
            raise TimeoutError("private provider details")
        return {"reward": 0}

    path = tmp_path / "score.json"
    with pytest.raises(TimeoutError):
        checkpoint(path, "a", score)
    assert not path.exists()
    assert checkpoint(path, "a", score) == {"reward": 0}
    assert checkpoint(path, "a", score) == {"reward": 0}
    assert len(calls) == 2
    assert checkpoint(path, "b", score) == {"reward": 0}
    assert len(calls) == 3


def test_summary_excludes_fallback_from_success_rate(tmp_path, monkeypatch):
    from handoff import batch

    monkeypatch.setattr(batch, "load_task_ids", lambda split: ["19"])
    for seed, reward, info in [(0, 1, {"score_error": "invalid"}), (1, 0, {})]:
        path = tmp_path / f"task-19-seed-{seed}" / "simulation.json"
        path.parent.mkdir()
        path.write_text(
            json.dumps(
                {
                    "task_id": "19",
                    "seed": seed,
                    "info": info,
                    "reward_info": {"reward": reward},
                }
            )
        )
    args = SimpleNamespace(
        split="evaluation",
        method="full",
        model=DEFAULT_MODEL,
        trials=2,
        length=None,
        max_steps=200,
    )
    batch._write_summary(tmp_path, args)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["task_success_rate"] == 0
    assert summary["runs_with_reward_one"] == 0
    assert summary["runs_with_score_error"] == 1


def test_recovered_summary_links_separate_verdict_and_keeps_source_intact(
    tmp_path, monkeypatch
):
    from handoff import recover
    from handoff.batch import _row_from_simulation

    condition = tmp_path / "runs" / "full-gemini-3.8-flash"
    source = condition / "task-19-seed-0" / "simulation.json"
    source.parent.mkdir(parents=True)
    data = {
        "task_id": "19",
        "seed": 0,
        "termination_reason": "user_stop",
        "info": {"score_error": "bad response", "paused_for_handoff": True},
        "reward_info": {"reward": 1, "db_check": {"db_reward": 1}},
    }
    source.write_text(json.dumps(data))
    original = source.read_bytes()
    args = SimpleNamespace(
        method="full",
        length=None,
        model=DEFAULT_MODEL,
        split="evaluation",
        trials=1,
        max_steps=200,
    )
    output = tmp_path / "recovery"
    monkeypatch.setattr(recover, "OUTPUT", output)
    monkeypatch.setattr(recover, "groups", lambda: [(condition, args, [source])])
    verdict = {"reward_info": {"reward": 0}}

    def score(path):
        target = output / "scores" / condition.name / path.parent.name / "score.json"
        return recover.checkpoint(target, "input", lambda: verdict)

    monkeypatch.setattr(recover, "score_path", score)
    recover.recover(1, False)
    summary_path = output / "scores" / condition.name / "summary.json"
    summary = json.loads(summary_path.read_text())
    assert source.read_bytes() == original
    assert _row_from_simulation(source)["score_error"]
    assert summary["task_success_rate"] == 0
    assert summary["runs_with_score_error"] == 0
    row = summary["runs"][0]
    assert (
        json.loads((summary_path.parent / row["score_path"]).read_text())["result"]
        == verdict
    )
