"""Generate the offline task inventory and one scripted, paired retail pilot."""

import argparse
import json
import os
import re
import subprocess
from copy import deepcopy
from functools import cache
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

from loguru import logger
from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage
from tau2.data_model.semantic_communication import CommunicateScoring
from tau2.data_model.simulation import SimulationRun, TerminationReason
from tau2.domains.retail.environment import get_environment, get_tasks, get_tasks_split
from tau2.domains.retail.utils import RETAIL_DATA_DIR
from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation
from tokenizers import Tokenizer

from handoff_protocol import CONDITIONS, CONTROLS, PROTOCOL, new_branch, prepare_summary

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "tau2-bench"
CHECKPOINT_ID = "base-retail-0-scripted-1"
TOKENIZER_FILE = "litellm_core_utils/tokenizers/anthropic_tokenizer.json"
DEVELOPMENT = {
    "0": "Two exchanges with a keyboard fallback",
    "20": "Preserve shoe size and handle a payment fallback",
    "35": "Rank laptop options and return a particular speaker",
    "43": "Use another order's shipping address",
    "66": "Escalating alternatives for an infeasible exchange",
    "73": "Exclude the coffee machine from a return",
    "76": "Separate cancellation conditions for two orders",
    "82": "Select the pricier tablet and handle a refund fallback",
    "88": "Preserve shelf material and color or cancel",
    "105": "Two identical kettles require different replacements",
}


def inventory():
    toolkit = get_environment().tools
    test_ids = set(get_tasks_split()["test"])
    rows = []
    for task in get_tasks():
        writes = sorted(
            {
                a.name
                for a in task.evaluation_criteria.actions or []
                if toolkit.tool_mutates_state(a.name)
            }
        )
        split = "test" if task.id in test_ids else "train"
        if not writes:
            selection, reason = "excluded", "No reference database write"
        elif split == "test":
            selection, reason = (
                "evaluation_candidate",
                "Review observable constraints before freezing",
            )
        elif task.id in DEVELOPMENT:
            selection, reason = "development", DEVELOPMENT[task.id]
        else:
            selection, reason = "reserve", "Outside proposed development sample"
        rows.append(
            dict(
                task_id=task.id,
                official_split=split,
                write_tools=writes,
                selection=selection,
                reason=reason,
            )
        )
    return rows


@cache
def revision():
    return subprocess.check_output(
        ["git", "-C", SOURCE, "rev-parse", "HEAD"], text=True
    ).strip()


@cache
def tokenizer():
    return Tokenizer.from_file(str(files("litellm").joinpath(TOKENIZER_FILE)))


def compact(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def call(call_id, name, **arguments):
    return AssistantMessage(
        role="assistant",
        tool_calls=[ToolCall(id=call_id, name=name, arguments=arguments)],
    )


def public_message(message):
    return message.model_dump(
        mode="json",
        exclude_none=True,
        include={"role", "content", "tool_calls", "id", "requestor", "error"},
    )


def has_write(message, toolkit):
    return any(toolkit.tool_mutates_state(tc.name) for tc in message.tool_calls or [])


def execute(env, message):
    result = env.get_response(message.tool_calls[0])
    if result.error:
        raise ValueError(result.content)
    return result


def choose_variant(product, preferences):
    for options in preferences:
        for variant in product["variants"].values():
            if variant["available"] and all(
                variant["options"].get(k) == v for k, v in options.items()
            ):
                return variant
    raise ValueError(f"No acceptable variant for {product['name']}")


def task_zero_dialogue():
    """Yield scripted turns. The driver sends real tool results back into this fixture."""
    yield AssistantMessage.text("Welcome. How can I help?")
    yield UserMessage.text(
        "Please exchange my keyboard for full-size clicky RGB and my black thermostat for Google Home."
    )
    yield AssistantMessage.text(
        "What is your order number, name and ZIP code? Is there a keyboard fallback?"
    )
    yield UserMessage.text(
        "Order #W2378156. I'm Yusuf Rossi, ZIP 19122. If clicky full-size RGB is unavailable, use no backlight."
    )
    identity = yield call(
        "lookup",
        "find_user_id_by_name_zip",
        first_name="Yusuf",
        last_name="Rossi",
        zip="19122",
    )
    result = yield call("order", "get_order_details", order_id="#W2378156")
    order = json.loads(result.content)
    if order["user_id"] != identity.content or order["status"] != "delivered":
        raise ValueError("Authenticated customer must own a delivered order")
    choices = {
        "Mechanical Keyboard": [
            {"switch type": "clicky", "size": "full size", "backlight": light}
            for light in ["RGB", "none"]
        ],
        "Smart Thermostat": [{"compatibility": "Google Assistant", "color": "black"}],
    }
    exchanges = []
    price_difference = 0
    for name, preferences in choices.items():
        item = next(i for i in order["items"] if i["name"] == name)
        result = yield call(
            item["product_id"], "get_product_details", product_id=item["product_id"]
        )
        variant = choose_variant(json.loads(result.content), preferences)
        options = ", ".join(variant["options"].values())
        exchanges.append(
            f"{name} {item['item_id']} to {variant['item_id']} ({options})"
        )
        price_difference += variant["price"] - item["price"]
    payment = order["payment_history"][0]["payment_method_id"]
    yield AssistantMessage.text(
        f"Exchange on {order['order_id']}: {' and '.join(exchanges)}. "
        f"Refund ${abs(price_difference):.2f} to {payment}. Proceed?"
    )
    yield UserMessage.text("Yes, please exchange both using that card.")


def next_action(agent_input):
    """The same deterministic recipient processes every condition's visible input."""
    # Tool logs also contain unconfirmed alternatives. Only use the confirmed offer.
    texts = [
        m["content"] for m in agent_input if m["role"] != "tool" and m.get("content")
    ]
    text = " ".join(texts)
    offer = re.search(
        r"Exchange on (#W\d+): (.*?)\. Refund .*? to (credit_card_\d+)\.", text
    )
    if not offer or "Yes, please exchange both using that card." not in text:
        return AssistantMessage.text("Could you confirm the items and payment method?")
    pairs = re.findall(r"(\d+) to (\d+)", offer[2])
    if len(pairs) != 2:
        return AssistantMessage.text("Could you confirm both replacements?")
    return call(
        "exchange",
        "exchange_delivered_order_items",
        order_id=offer[1],
        item_ids=[old for old, _ in pairs],
        new_item_ids=[new for _, new in pairs],
        payment_method_id=offer[3],
    )


def capture():
    env = get_environment()
    initial_hash = env.get_db_hash()
    history = []
    dialogue = task_zero_dialogue()
    message = next(dialogue)
    while True:
        if isinstance(message, AssistantMessage) and has_write(message, env.tools):
            break
        history.append(public_message(message))
        response = None
        if isinstance(message, AssistantMessage) and message.tool_calls:
            response = execute(env, message)
            history.append(public_message(response))
        try:
            message = dialogue.send(response)
        except StopIteration:
            message = next_action(history)
            if not message.tool_calls:
                raise ValueError("Script ended without reaching a proposed write")
    if initial_hash != env.get_db_hash():
        raise ValueError("Prefix changed the initial database")
    return dict(
        checkpoint_id=CHECKPOINT_ID,
        task_id="0",
        trial=1,
        mode="scripted_offline",
        revision=revision(),
        task_source="data/tau2/domains/retail/tasks.json",
        database_source="data/tau2/domains/retail/db.json",
        db_hash=initial_hash,
        customer_state={
            "stage": "awaiting_exchange_result",
            "confirmed_reply": history[-1]["content"],
        },
        agent_state={"messages": deepcopy(history)},
        history=history,
    )


def summary(history, kind):
    """Extract only this fixture's public turns. Live summaries need a model."""
    customer = [m["content"] for m in history if m["role"] == "user"]
    goal, instructions, confirmation = customer
    offer = next(
        m["content"]
        for m in history
        if (m.get("content") or "").startswith("Exchange on ")
    )
    identity = next(m["content"] for m in history if m.get("id") == "lookup")
    steps = f"Authenticated {identity}. Checked the delivered order and both product catalogs."
    if kind == "written":
        return f"{goal} {instructions} {steps} The agreed offer was: {offer} Customer replied: {confirmation} Submit the exchange."
    return compact(
        dict(
            goal=goal,
            instructions=instructions,
            confirmed_details=f"{offer} {confirmation}",
            completed_steps=steps,
            remaining_actions="Submit the exchange.",
        )
    )


def scripted_handoff(cp, branch):
    prepare_summary(
        branch,
        summary(cp["history"], branch["condition"]),
        True,
        lambda text: len(tokenizer().encode(text, add_special_tokens=False).ids),
    )


def customer_reply(state, message):
    if state["stage"] != "awaiting_exchange_result":
        raise ValueError("Unexpected customer state")
    if "?" in message.content:
        return UserMessage.text(state["confirmed_reply"])
    state["stage"] = "finished"
    return UserMessage.text("Thank you. ###STOP###")


def grade(history, suffix, task):
    types = {"user": UserMessage, "assistant": AssistantMessage, "tool": ToolMessage}
    messages = [types[m["role"]].model_validate(m) for m in history + suffix]
    # This fixture has no timed events. Keep synthetic simulation metadata reproducible.
    instant = "2000-01-01T00:00:00Z"
    simulation = SimulationRun(
        id=CHECKPOINT_ID,
        task_id=task.id,
        start_time=instant,
        end_time=instant,
        duration=0,
        messages=messages,
        termination_reason=TerminationReason.USER_STOP,
    )
    if (
        task.evaluation_criteria.nl_assertions
        or task.evaluation_criteria.communicate_info
    ):
        raise ValueError(
            "Offline pilot requires a task without model-judged assertions"
        )
    return evaluate_simulation(
        simulation,
        task,
        EvaluationType.ALL,
        False,
        "retail",
        communicate_scoring=CommunicateScoring(scorer="substring"),
    )


def continue_dialogue(env, state, agent_input):
    action = next_action(agent_input)
    suffix = []
    questions = 0
    if not action.tool_calls:
        reply = customer_reply(state, action)
        suffix.extend([public_message(action), public_message(reply)])
        questions = 1
        action = next_action(agent_input + suffix)
    if action.tool_calls:
        result = execute(env, action)
        suffix.extend([public_message(action), public_message(result)])
        status = json.loads(result.content)["status"]
        closing = AssistantMessage.text(f"Order status: {status}.")
    else:
        closing = AssistantMessage.text("I could not complete the exchange.")
    suffix.extend(
        [public_message(closing), public_message(customer_reply(state, closing))]
    )
    return suffix, questions


def run_branches(cp):
    if cp["revision"] != revision() or cp["task_id"] != "0":
        raise ValueError("Checkpoint requires the pinned retail task 0")
    task = next(t for t in get_tasks() if t.id == cp["task_id"])
    runs = []
    for condition in CONDITIONS:
        env = get_environment()
        start_hash = env.get_db_hash()
        if start_hash != cp["db_hash"]:
            raise ValueError("Checkpoint database hash mismatch")
        state = deepcopy(cp["customer_state"])
        branch = new_branch(condition)
        zero_usage = dict(
            generation_calls=0,
            count_requests=0,
            prompt_tokens=0,
            completion_tokens=0,
            estimated_cost_usd=0,
        )
        branch.update(
            protocol=PROTOCOL,
            checkpoint_id=cp["checkpoint_id"],
            tokenizer=TOKENIZER_FILE if condition not in CONTROLS else None,
            start_customer_state=state.copy(),
            start_db_hash=start_hash,
            usage_by_stage={
                stage: zero_usage.copy() for stage in ("handoff", "post_handoff")
            },
            api_calls=0,
            api_tokens=0,
            api_cost_usd=0,
        )
        runs.append(branch)
        if condition in CONTROLS:
            source = (
                cp["agent_state"]["messages"]
                if condition == "no_handoff"
                else cp["history"]
            )
            branch["agent_input"] = deepcopy(source)
        else:
            scripted_handoff(cp, branch)
            if not branch["handoff_valid"]:
                continue
        suffix, questions = continue_dialogue(env, state, branch["agent_input"])
        reward = grade(cp["history"], suffix, task)
        branch.update(
            status="scored",
            end_customer_state=state,
            end_db_hash=env.get_db_hash(),
            continuation=suffix,
            tool_calls=sum(len(m.get("tool_calls", [])) for m in suffix),
            follow_up_questions=questions,
            reward=reward.reward,
            db_match=reward.db_check.db_match,
        )
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "data" / "offline-pilot-v3"
    )
    args = parser.parse_args()
    logger.disable("tau2")
    if RETAIL_DATA_DIR.resolve() != SOURCE / "data/tau2/domains/retail":
        raise ValueError("The pilot requires the checked-out retail data")
    args.output.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=args.output) as temp:
        stage = Path(temp)
        cp_file = stage / "checkpoint.json"
        cp_file.write_text(json.dumps(capture(), indent=2) + "\n")
        cp = json.loads(cp_file.read_text())
        for filename, rows in [
            ("tasks.jsonl", inventory()),
            ("runs.jsonl", run_branches(cp)),
        ]:
            (stage / filename).write_text("".join(compact(row) + "\n" for row in rows))
        for file in sorted(stage.iterdir()):
            file.replace(args.output / file.name)
    print(
        f"Wrote task inventory, checkpoint and four scripted continuations to {args.output}"
    )


if __name__ == "__main__":
    main()
