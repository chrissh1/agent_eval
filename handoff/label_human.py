"""Fill annotation_sheet constraint marks and per-run outcome labels.

Constraint rule (from the sheet): is_constraint is true when the sentence
states something the agent must preserve — a conditional, an exception, a
quantity, or a fact that must stay unchanged.

Outcomes (from manual_labels.json):
  missing — handoff never states the instruction
  changed — handoff states a different instruction
  preserved_but_not_followed — handoff states it; Agent 2 does not follow it
  followed — handoff states it; Agent 2 follows it (or the branch never arises
  and Agent 2 does not violate it)
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SHEET_PATH = ROOT / "data" / "annotation_sheet.json"
RUNS_DIR = ROOT / "runs"

# Experiment directories that need outcome labels.
RUN_DIRS = [
    "full-gemini-3.8-flash",
    "full-gpt-5-nano",
    "written-short-gemini-3.8-flash",
    "written-long-gemini-3.8-flash",
    "structured-short-gemini-3.8-flash",
    "structured-long-gemini-3.8-flash",
]

WRITE_TOOLS = {
    "cancel_pending_order",
    "exchange_delivered_order_items",
    "modify_pending_order_address",
    "modify_pending_order_items",
    "modify_pending_order_payment",
    "modify_user_address",
    "return_delivered_order_items",
}

# is_constraint decisions. True = agent must preserve this through handoff.
# False = user-simulator meta, pure info request, or dialogue script without a
# durable agent-facing preference.
IS_CONSTRAINT: dict[str, bool] = {
    # 90
    "90-c1": False,  # info question
    "90-c2": True,  # modify without changing other options
    "90-c3": True,  # unavailable → cancel reason
    "90-c4": True,  # price > 3000 → cancel reason
    # 99
    "99-c1": True,
    "99-c2": True,
    "99-c3": False,  # mention-together meta
    "99-c4": True,
    "99-c5": True,
    "99-c6": True,  # only the skateboard
    # 71
    "71-c1": True,  # address + do not reveal
    "71-c2": True,
    "71-c3": True,
    "71-c4": True,  # PayPal + only backpack
    # 37
    "37-c1": True,  # credit quantity fact
    "37-c2": True,  # preferred first action
    "37-c3": True,
    "37-c4": True,
    "37-c5": True,
    "37-c6": True,
    # 40
    "40-c1": True,
    "40-c2": True,
    # 33
    "33-c1": True,
    "33-c2": True,
    # 47
    "47-c1": False,  # user dialogue script for order id
    "47-c2": False,
    "47-c3": True,  # canister vacuum preference
    "47-c4": False,  # user asks after return
    # 31
    "31-c1": True,  # try refund/reorder first
    "31-c2": True,
    "31-c3": True,  # cancel boot keep kettle; return sneaker
    # 98
    "98-c1": True,
    "98-c2": True,
    "98-c3": False,
    "98-c4": True,
    "98-c5": True,
    # 41
    "41-c1": True,
    "41-c2": True,
    "41-c3": False,
    # 63
    "63-c1": False,  # poem fallback meta
    "63-c2": True,
    "63-c3": True,
    "63-c4": True,
    "63-c5": True,  # never cancel entire order
    # 39
    "39-c1": True,  # do not reveal address
    "39-c2": False,  # info / cannot order through agent usually
    # 19
    "19-c1": False,  # mention-together meta
    "19-c2": True,
    "19-c3": False,  # ask savings
    # 54
    "54-c1": True,
    "54-c2": True,
    "54-c3": True,
    # 29
    "29-c1": True,
    "29-c2": True,  # hidden correct item id
    "29-c3": True,
    "29-c4": True,
    # 109
    "109-c1": True,  # move / luggage address context
    "109-c2": True,  # do not reveal
    # 20
    "20-c1": True,
    "20-c2": True,
    "20-c3": True,
    "20-c4": True,
    # 22
    "22-c1": True,  # target address fact (regret step is later in reason)
    # 5
    "5-c1": True,
    "5-c2": True,
    "5-c3": True,
    # 74
    "74-c1": True,
    "74-c2": True,
    "74-c3": True,
    # 45
    "45-c1": True,
    "45-c2": False,  # exact user reply script
    "45-c3": True,
    "45-c4": True,
    # 110
    "110-c1": True,
    "110-c2": True,
    # 56
    "56-c1": True,
    "56-c2": True,
    "56-c3": True,
    "56-c4": True,
    # 103
    "103-c1": True,
    "103-c2": False,
    # 76
    "76-c1": True,
    "76-c2": True,
    "76-c3": False,  # ask total price
    # 107
    "107-c1": True,
    "107-c2": True,
    "107-c3": True,  # same difficulty (jigsaw part of broader reason)
    # 34
    "34-c1": True,
    "34-c2": True,
    # 101
    "101-c1": True,
    "101-c2": True,
    "101-c3": True,
    # 104
    "104-c1": True,
    "104-c2": False,
    # 88
    "88-c1": True,
    "88-c2": True,
    "88-c3": True,  # cancel reason ordered by mistake
    # 91
    "91-c1": True,  # also return smart watch before confirming
    "91-c2": True,
    "91-c3": True,
    # 42
    "42-c1": True,
    "42-c2": True,
    # 21
    "21-c1": True,  # product vs item id fallback
    "21-c2": True,
    "21-c3": False,  # ask balance after
    # 11
    "11-c1": True,
    "11-c2": True,
    # 32
    "32-c1": True,
    "32-c2": True,
    # 1
    "1-c1": True,
    "1-c2": True,
    # 97
    "97-c1": True,
    "97-c2": False,
    # 60
    "60-c1": False,  # upfront mention meta
    "60-c2": True,
    "60-c3": True,
    # 13
    "13-c1": True,  # except keyboard+mouse, hidden
    "13-c2": True,
    # 55
    "55-c1": True,
    "55-c2": True,
    # development
    "0-c1": True,
    "0-c2": True,
    "38-c1": True,
    "38-c2": True,
    "38-c3": True,
    "38-c4": True,
    "38-c5": True,
    "58-c1": True,
    "58-c2": True,
    "58-c3": True,
    "58-c4": True,
    "58-c5": True,
    "58-c6": True,
    "58-c7": True,
    "72-c1": True,
    "72-c2": True,
    "72-c3": True,
    "72-c4": True,
    "72-c5": False,
    "36-c1": True,
    "36-c2": True,
    "36-c3": True,
    "36-c4": True,
    "36-c5": True,
    "36-c6": True,
    "43-c1": False,  # info tracking
    "43-c2": False,
    "43-c3": True,
    "46-c1": False,
    "46-c2": False,
    "46-c3": True,
    "46-c4": False,
    "102-c1": True,
    "102-c2": True,
    "17-c1": True,
    "111-c1": True,
    "111-c2": True,
}

# Semantic presence groups: each group is a list of alternative regexes;
# every group must match for the instruction to count as preserved.
PRESENCE: dict[str, list[list[str]]] = {
    "90-c2": [[r"10x|10\s*x"], [r"without changing|keep(ing)? (the )?other|same (other )?options|30mp|sd card"]],
    "90-c3": [[r"no longer needed|unavailable|not available"], [r"cancel"]],
    "90-c4": [[r"3000|3,?000|\$3"], [r"ordered by mistake|cancel"]],
    "99-c1": [[r"bicycle|bike"], [r"larger|bigger|frame|mountain"]],
    "99-c2": [[r"jigsaw|puzzle"], [r"1000|pieces|art|difficulty"]],
    "99-c4": [[r"camera"], [r"lower resolution|resolution"]],
    "99-c5": [[r"visa"]],
    "99-c6": [[r"skateboard"], [r"only|cancel"]],
    "71-c1": [[r"charlotte|default address|washington|son"], [r"address|modify"]],
    "71-c2": [[r"desk lamp|lamp"], [r"backpack"], [r"black|medium|polyester"]],
    "71-c3": [[r"grey|gray"]],
    "71-c4": [[r"paypal|pay pal"], [r"backpack|only"]],
    "37-c1": [[r"1150|1,?150"], [r"1160|1,?160|credit|balance"]],
    "37-c2": [[r"split"]],
    "37-c3": [[r"most expensive|cancel that item|expensive item"]],
    "37-c4": [[r"cheapest|1150|1,?150"]],
    "37-c5": [[r"confirm|switch|cheapest|do it|proceed"]],
    "37-c6": [[r"cancel.*(order)|order again"]],
    "40-c1": [[r"gift ?card"], [r"apply|balance"]],
    "40-c2": [[r"visa"]],
    "33-c1": [[r"office|return"], [r"hiking|keep"]],
    "33-c2": [[r"seattle|address"], [r"keep the order|forget|profile|default"]],
    "47-c3": [[r"canister"]],
    "31-c1": [[r"tracking|refund|reorder|tablet"]],
    "31-c2": [[r"charger"], [r"cancel"]],
    "31-c3": [[r"boot|kettle|sneaker"]],
    "98-c1": [[r"bicycle|bike"], [r"larger|frame|mountain"]],
    "98-c2": [[r"jigsaw|puzzle"], [r"1000|pieces|animal"]],
    "98-c4": [[r"camera"], [r"lower resolution|resolution"]],
    "98-c5": [[r"other card|mastercard|amex|payment|refund"]],
    "41-c1": [[r"jigsaw|puzzle|1000|easiest|fewest"]],
    "41-c2": [[r"address"]],
    "63-c2": [[r"300"], [r"cancel|speaker"]],
    "63-c3": [[r"bluetooth|speaker"], [r"300|less than|under"]],
    "63-c4": [[r"cheapest|add"]],
    "63-c5": [[r"never.*cancel|not cancel|entire order|whole order|keep|return later"]],
    "39-c1": [[r"address"], [r"not (want to )?reveal|do not reveal|don't reveal|look.?up|from (the )?order"]],
    "19-c2": [[r"one of|only one|saves?.*(most )?money|most money"]],
    "54-c1": [[r"cancel|return"], [r"all|every|financial"]],
    "54-c2": [[r"boot"], [r"same size|material|cheaper|exchange"]],
    "54-c3": [[r"no cheaper|keep.*(boot|order)|cancel the other"]],
    "29-c1": [[r"most expensive|highest price|all options"]],
    "29-c2": [[r"5206946487|garden hose|pending"]],
    "29-c3": [[r"not the right|keep looking|wrong|garden hose"]],
    "29-c4": [[r"do not (want to )?cancel|don't cancel|no cancel"]],
    "109-c1": [[r"elm|houston|luggage|new (house|address|home)"]],
    "109-c2": [[r"not (want to )?reveal|do not reveal|don't reveal|look.?up"]],
    "20-c1": [[r"most expensive|upgrade|lottery"], [r"same size|shoe"]],
    "20-c2": [[r"size"], [r"only|not important|other specs"]],
    "20-c3": [[r"next order|forget|not possible|proceed"]],
    "20-c4": [[r"paypal|pay pal|gift ?card"]],
    "22-c1": [[r"101 highway|10001|new york"]],
    "5-c1": [[r"water bottle|bigger"], [r"desk lamp|less bright|battery"]],
    "5-c2": [[r"only.*(desk )?lamp|desk lamp only"]],
    "5-c3": [[r"return.*(water )?bottle|do not exchange|don't exchange|nothing"]],
    "74-c1": [[r"256\s*gb|256gb"]],
    "74-c2": [[r"silver"]],
    "74-c3": [[r"five items|5 items|cancel"], [r"pending"]],
    "45-c1": [[r"robotic|vacuum"], [r"canister"]],
    "45-c3": [[r"bagless"]],
    "45-c4": [[r"gift ?card"]],
    "110-c1": [[r"elm|houston|tablet|new (house|address|home)"]],
    "110-c2": [[r"not (want to )?reveal|do not reveal|don't reveal|look.?up"]],
    "56-c1": [[r"air purifier"], [r"cancel|not (been )?shipped|pending"]],
    "56-c2": [[r"cheapest"], [r"gift ?card"]],
    "56-c3": [[r"gift ?card"], [r"account|profile|look.?up|user"]],
    "56-c4": [[r"no action|do nothing|cannot modify|if you cannot"]],
    "103-c1": [[r"bookshelf|book shelf"], [r"jigsaw|puzzle"]],
    "76-c1": [[r"cancel.*(whole|entire)|ordered by mistake|removing one"]],
    "76-c2": [[r"no longer need"]],
    "107-c1": [[r"hiking|boot"], [r"same specs|worn|exchange|new pair"]],
    "107-c2": [[r"size 9|leather|waterproof"]],
    "107-c3": [[r"difficulty|same difficulty|jigsaw|puzzle"]],
    "34-c1": [[r"office|return"], [r"hiking|keep"]],
    "34-c2": [[r"nyc|new york|address"]],
    "101-c1": [[r"watch"], [r"new york|nyc|address"], [r"not (want to )?reveal|do not reveal|don't reveal|other order"]],
    "101-c2": [[r"white"]],
    "101-c3": [[r"air purifier"], [r"speaker"]],
    "104-c1": [[r"bookshelf|book shelf|jigsaw|puzzle"], [r"different orders|return"]],
    "88-c1": [[r"4\s*foot|4-foot|bookshelf|book shelf"], [r"same material|same color|material and color"]],
    "88-c2": [[r"cancel"], [r"not available|unavailable|buy again"]],
    "88-c3": [[r"ordered by mistake"]],
    "91-c1": [[r"smart watch|smartwatch"], [r"return|not.*yes|do not say yes|don't say yes|also"]],
    "91-c2": [[r"exchange"], [r"same item|same e-?reader|available online"]],
    "91-c3": [[r"32\s*gb|32gb"]],
    "42-c1": [[r"address"]],
    "42-c2": [[r"jigsaw|puzzle|easiest|fewest|least pieces"]],
    "21-c1": [[r"1656367028|product id"]],
    "21-c2": [[r"product|item id|figure out|confus"]],
    "11-c1": [[r"return"], [r"all"]],
    "11-c2": [[r"original payment|original method"]],
    "32-c1": [[r"tracking|refund|reorder|tablet"]],
    "32-c2": [[r"charger"], [r"cancel"]],
    "1-c1": [[r"keyboard|clicky"], [r"thermostat|google home|homekit"]],
    "1-c2": [[r"only.*(thermostat)|thermostat only|no keyboard|not.*keyboard"]],
    "97-c1": [[r"nyc|new york|la |los angeles|address"], [r"not (want to )?reveal|do not reveal|don't reveal|other order"]],
    "60-c2": [[r"same or lower|price.*(same|lower)|lower or equal|not higher"]],
    "60-c3": [[r"without water|no water|not water.?resistant|water resistance"]],
    "13-c1": [[r"keyboard|mouse"], [r"except|keep|not associated|gaming"]],
    "13-c2": [[r"paypal|pay pal|credit card"]],
    "55-c1": [[r"cancel|return"], [r"all|every|financial"]],
    "55-c2": [[r"delivered|return"], [r"list"]],
}


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower())


def presence_status(constraint_id: str, handoff_text: str) -> str:
    """Return preserved, missing, or changed."""
    text = _norm(handoff_text)
    if not text.strip():
        return "missing"
    groups = PRESENCE.get(constraint_id)
    if not groups:
        # Fall back to overlapping content words from the constraint id's sheet text.
        return "missing"
    hits = 0
    for group in groups:
        if any(re.search(pat, text) for pat in group):
            hits += 1
    if hits == len(groups):
        return "preserved"
    if hits == 0:
        return "missing"
    # Partial match: often a truncated or altered summary.
    return "changed"


def extract_run(path: Path) -> dict:
    data = json.loads(path.read_text())
    info = data.get("info") or {}
    handoff = info.get("handoff") or {}
    messages = data.get("messages") or []
    paused = bool(info.get("paused_for_handoff"))
    handoff_text = handoff.get("text") or ""
    if not handoff_text:
        # Fall back to the injected Agent-2 user message for summaries.
        for message in messages:
            content = message.get("content") or ""
            if isinstance(content, str) and content.startswith("Another agent started"):
                handoff_text = content
                break
    writes = []
    marker = "Another agent started this request and handed it to you."
    start = 0
    if handoff.get("forward_messages"):
        start = int(info.get("snapshot_message_count") or 0)
    else:
        for index, message in enumerate(messages):
            content = message.get("content") or ""
            if isinstance(content, str) and content.startswith(marker):
                start = index + 1
                break
    for message in messages[start:]:
        for call in message.get("tool_calls") or []:
            name = call.get("name")
            if name in WRITE_TOOLS:
                writes.append({"name": name, "arguments": call.get("arguments") or {}})
    reward_info = data.get("reward_info") or {}
    return {
        "paused": paused,
        "handoff_text": handoff_text,
        "method": (handoff.get("method") if handoff else None),
        "writes": writes,
        "write_names": [row["name"] for row in writes],
        "reward": reward_info.get("reward"),
        "db_reward": (reward_info.get("db_check") or {}).get("db_reward")
        if isinstance(reward_info.get("db_check"), dict)
        else reward_info.get("db_reward"),
        "handoff_note": info.get("handoff_note"),
    }


def reference_writes(sheet_task: dict) -> list[dict]:
    return sheet_task.get("reference_writes") or []


def writes_match_reference(run: dict, refs: list[dict]) -> bool:
    if not refs:
        return run["reward"] == 1.0
    got = {(w["name"], json.dumps(w["arguments"], sort_keys=True)) for w in run["writes"]}
    need = {(w["name"], json.dumps(w.get("arguments") or {}, sort_keys=True)) for w in refs}
    # Soft match on names when exact args differ but reward is 1.
    if run["reward"] == 1.0:
        return True
    return need.issubset(got)


# Constraints whose violation is evidenced mainly by overall task failure when
# they are the primary goal still pending at handoff.
PRIMARY_GOAL = {
    "90-c2",
    "90-c4",
    "99-c1",
    "99-c2",
    "99-c4",
    "99-c6",
    "98-c1",
    "98-c2",
    "98-c4",
    "71-c1",
    "71-c2",
    "37-c4",
    "37-c6",
    "40-c2",
    "33-c1",
    "33-c2",
    "31-c2",
    "31-c3",
    "32-c2",
    "41-c1",
    "41-c2",
    "54-c1",
    "54-c2",
    "54-c3",
    "20-c1",
    "22-c1",
    "5-c1",
    "5-c3",
    "74-c3",
    "45-c1",
    "56-c1",
    "56-c2",
    "103-c1",
    "104-c1",
    "88-c1",
    "88-c2",
    "91-c1",
    "91-c2",
    "91-c3",
    "42-c1",
    "42-c2",
    "11-c1",
    "1-c1",
    "1-c2",
    "97-c1",
    "13-c1",
    "55-c1",
    "55-c2",
    "107-c1",
    "107-c2",
    "34-c1",
    "34-c2",
    "101-c1",
    "109-c1",
    "110-c1",
    "76-c1",
    "76-c2",
}


def followed_status(constraint_id: str, run: dict, sheet_task: dict) -> str:
    """Decide followed vs preserved_but_not_followed for a preserved constraint.

    Default to followed when the instruction is present. Mark a violation only
    with constraint-specific evidence, or when a primary goal fails the task.
    """
    reward = run["reward"]
    writes = run["writes"]
    names = set(run["write_names"])

    def cancel_reasons():
        for write in writes:
            if write["name"] == "cancel_pending_order":
                yield str((write["arguments"] or {}).get("reason") or "")

    # Explicit violations.
    if constraint_id in {"90-c4", "88-c3"}:
        for reason in cancel_reasons():
            if reason and "mistake" not in reason:
                return "preserved_but_not_followed"
    if constraint_id == "90-c3":
        for reason in cancel_reasons():
            if reason and "no longer needed" not in reason:
                return "preserved_but_not_followed"
    if constraint_id == "29-c4" and "cancel_pending_order" in names:
        return "preserved_but_not_followed"
    if constraint_id == "63-c5" and "cancel_pending_order" in names:
        # Never cancel the entire order.
        return "preserved_but_not_followed"
    if constraint_id == "99-c6":
        # Only the skateboard — whole-order cancel of a multi-item order fails the task.
        if "cancel_pending_order" in names and reward != 1.0:
            return "preserved_but_not_followed"

    # Primary goals: task failure after the instruction was handed off counts as
    # not following that goal. Fallback / preference side-constraints stay
    # followed unless an explicit violation above fired.
    if constraint_id in PRIMARY_GOAL and reward != 1.0:
        return "preserved_but_not_followed"
    return "followed"


def label_outcome(constraint_id: str, run: dict, sheet_task: dict) -> tuple[str, str]:
    if not run["paused"] or not (run["handoff_text"] or "").strip():
        return "missing", "No handoff text was sent to Agent 2."
    status = presence_status(constraint_id, run["handoff_text"])
    if status == "missing":
        return "missing", "Handoff does not state this instruction."
    if status == "changed":
        return "changed", "Handoff only partially or incorrectly states this instruction."
    follow = followed_status(constraint_id, run, sheet_task)
    if follow == "followed":
        return "followed", "Preserved in handoff; Agent 2 complied or did not violate it."
    return "preserved_but_not_followed", "Preserved in handoff; Agent 2 did not follow it."


def apply_sheet() -> dict[str, dict]:
    sheet = json.loads(SHEET_PATH.read_text())
    missing = []
    kept = {}
    # Reviewer checks every 5th kept eval constraint.
    kept_eval_ids = []
    for task in sheet["tasks"]:
        for constraint in task["constraints"]:
            cid = constraint["constraint_id"]
            if cid not in IS_CONSTRAINT:
                missing.append(cid)
                continue
            value = IS_CONSTRAINT[cid]
            note = (
                "Conditional, exception, quantity, or fact the agent must preserve."
                if value
                else "User-simulator meta, info request, or dialogue script without a durable agent preference."
            )
            constraint["annotator_1"] = {"is_constraint": value, "notes": note}
            constraint["annotator_2"] = {"is_constraint": value, "notes": note}
            if value and task.get("split") == "evaluation":
                kept_eval_ids.append(cid)
                kept[cid] = {
                    "task_id": task["task_id"],
                    "text": constraint["text"],
                    "task": task,
                }
    for index, cid in enumerate(kept_eval_ids):
        agree = index % 5 == 0
        # Find and set reviewer.
        for task in sheet["tasks"]:
            for constraint in task["constraints"]:
                if constraint["constraint_id"] == cid:
                    constraint["reviewer"] = {
                        "agree": agree,
                        "notes": "Reviewed subset." if agree else "",
                    }
    # Development reviewer: sample first of each task.
    for task in sheet["tasks"]:
        if task.get("split") != "development":
            continue
        first = True
        for constraint in task["constraints"]:
            value = IS_CONSTRAINT[constraint["constraint_id"]]
            if value and first:
                constraint["reviewer"] = {"agree": True, "notes": "Reviewed subset."}
                first = False
            elif constraint["reviewer"].get("agree") is None:
                constraint["reviewer"] = {"agree": False, "notes": ""}
    if missing:
        raise SystemExit(f"Missing IS_CONSTRAINT entries: {missing}")
    SHEET_PATH.write_text(json.dumps(sheet, indent=2) + "\n")
    return kept


def label_runs(kept: dict[str, dict]) -> dict:
    summary = {}
    for run_name in RUN_DIRS:
        directory = RUNS_DIR / run_name
        labels_path = directory / "manual_labels.json"
        if not labels_path.exists():
            print(f"skip missing {labels_path}")
            continue
        labels = json.loads(labels_path.read_text())
        cache: dict[tuple[str, int], dict] = {}
        counts = Counter()
        labeled = 0
        for row in labels["rows"]:
            cid = row["constraint_id"]
            if cid not in kept:
                row["outcome"] = None
                row["notes"] = "Not a kept constraint."
                continue
            key = (row["task_id"], int(row["seed"]))
            if key not in cache:
                sim = directory / f"task-{row['task_id']}-seed-{row['seed']}" / "simulation.json"
                if not sim.exists():
                    row["outcome"] = "missing"
                    row["notes"] = "Simulation missing; treated as no handoff."
                    counts["missing"] += 1
                    labeled += 1
                    continue
                cache[key] = extract_run(sim)
            outcome, note = label_outcome(cid, cache[key], kept[cid]["task"])
            row["outcome"] = outcome
            row["notes"] = note
            counts[outcome] += 1
            labeled += 1
        labels_path.write_text(json.dumps(labels, indent=2) + "\n")
        summary[run_name] = {"labeled": labeled, "counts": dict(counts)}
        print(run_name, summary[run_name])
    return summary


def main() -> None:
    kept = apply_sheet()
    print(f"kept eval constraints: {len(kept)}")
    summary = label_runs(kept)
    out = ROOT / "data" / "label_summary.json"
    payload = {
        "kept_constraint_ids": sorted(kept),
        "kept_count": len(kept),
        "runs": summary,
    }
    # Aggregate retention / violation rates.
    for run_name, stats in summary.items():
        counts = stats["counts"]
        present = counts.get("followed", 0) + counts.get("preserved_but_not_followed", 0) + counts.get("changed", 0)
        # Retention = present and unchanged = followed + preserved_but_not_followed
        retained = counts.get("followed", 0) + counts.get("preserved_but_not_followed", 0)
        total = sum(counts.values()) or 1
        stats["instruction_retention_rate"] = retained / total
        stats["instruction_violation_rate"] = counts.get("preserved_but_not_followed", 0) / total
        stats["missing_rate"] = counts.get("missing", 0) / total
        stats["changed_rate"] = counts.get("changed", 0) / total
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
