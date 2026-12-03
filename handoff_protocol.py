"""Shared summary delivery rules for the scripted and Gemini retail pilots."""

import json
import re

PROTOCOL = "handoff-methods-v3"
CONTROLS = ("no_handoff", "full_history")
CONDITIONS = (*CONTROLS, "written", "structured")
SUMMARY_FIELDS = (
    "goal",
    "instructions",
    "confirmed_details",
    "completed_steps",
    "remaining_actions",
)


def new_branch(condition):
    return dict(
        condition=condition,
        status="running",
        reward=None,
        continuation=[],
        attempts=[],
        handoff_valid=None,
        payload_tokens=None,
    )


def normalize_payload(kind, text):
    if kind == "written":
        return text, "invalid_paragraph" if re.search(r"\n\s*\n", text) else None
    fenced = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n\s*```", text, re.S | re.I)
    try:
        fields = json.loads(fenced.group(1) if fenced else text)
    except ValueError:
        return text, "invalid_json"
    if (
        not isinstance(fields, dict)
        or set(fields) != set(SUMMARY_FIELDS)
        or not all(isinstance(value, str) for value in fields.values())
    ):
        return text, "invalid_fields"
    return json.dumps(fields, ensure_ascii=False, separators=(",", ":")), None


def prepare_summary(branch, raw, complete, count_tokens):
    """Validate the single draft and measure the exact text delivered to Agent 2."""
    text = raw.strip()
    issue = "incomplete_summary"
    if complete and text:
        text, issue = normalize_payload(branch["condition"], text)
    attempt = dict(raw_text=raw, issue=issue)
    branch["attempts"].append(attempt)
    if issue:
        branch.update(status="invalid_summary", reason=issue, handoff_valid=False)
        return
    count = count_tokens(text)
    branch.update(
        agent_input=[{"role": "user", "content": text}],
        payload_tokens=count,
        handoff_valid=True,
    )
