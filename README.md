# Retail handoff experiment

The offline pilot runs one scripted exchange from base retail task `0` at τ-bench commit `768f3d8fe8528b4f32a5096f9ed008ae50f48ead`. The customer requests a keyboard and a thermostat, gives a conditional keyboard fallback, and confirms both replacements. The pilot uses the benchmark's Python retail tools, product availability, database, and task evaluator. The conversation, both agent roles, and the two summaries are deterministic fixtures. Use these outputs to check the experiment design. Estimating model retention, violations, and cost requires live trials.

## Inspect the dataset

| File | Contents |
| --- | --- |
| [Task inventory](data/offline-pilot-v3/tasks.jsonl) | All 114 base retail IDs, official train/test assignments, reference write tools, proposed selection, and reason |
| [Checkpoint](data/offline-pilot-v3/checkpoint.json) | Shared public conversation, original agent memory, scripted customer state, database reconstruction source and hash, and revision |
| [Four continuations](data/offline-pilot-v3/runs.jsonl) | One JSON object per branch, including the exact variable input to the recipient, tool calls and results, measured summary length, state hashes, and task reward |
| [Live pilot labeling packet](data/live-pilot-v3/labeling/README.md) | Public prefixes and branch continuations for independent review of tasks 0, 20 and 43 |
| [Annotation worksheet](data/annotation-worksheet.md) | Evidence-linked pilot example, blank tables for independent reviewers, and label definitions |

### Task selection

The proposed development IDs are `0, 20, 35, 43, 66, 73, 76, 82, 88, 105`. They cover multi-item requests, exclusions, fallbacks, and references to other orders. All ten come from the official train split and have a reference write. The evaluation candidates are the 36 official test tasks with at least one reference write. The other four test tasks and six train tasks have no reference write. The remaining 58 train tasks are reserves.

Before freezing evaluation, review the candidates for identifiable constraints and near-duplicate scenario families across splits. Record the decision for each task. During live collection, record trials with no write proposal or no spoken constraint and report their counts. A reference action alone cannot establish what the simulated customer actually says.

### How the pilot branches

1. The fixture authenticates the customer and reads the order and both product catalogs. It selects available replacements from those tool responses, lists the changes, and obtains confirmation. The driver inspects the next action and saves the prefix before adding or executing the first proposed write.
2. Every branch reloads the pinned base database and verifies its hash against the checkpoint. This reconstruction works for task `0` because its initial state is empty and the prefix contains only reads. Each branch restores a separate copy of the scripted customer state.
3. The baseline restores the original agent memory. The fresh full-history recipient receives the public transcript. In this pilot both serializations contain the same messages. The two summary recipients receive only the paragraph or JSON payload. Templates extract details from public turns. The recipient uses the same decision function in every condition.
4. The evaluator receives the original prefix plus the branch's actual continuation. The input summary is never inserted into the customer transcript. The benchmark's full task evaluator checks the task-specific reward basis. Task `0` has no natural-language assertions to send to a model. The negative-control test removes the agreed offer and checks that a clarification occurs, the database stays untouched, and the task earns zero.

The current protocol (`handoff-methods-v3`) compares `no_handoff`, `full_history`, `written` and `structured`. Each summary comes directly from the same public history in a single generation. Both formats use the model's default output ceiling. The second research question is now **how do observed token usage and estimated cost vary by handoff method, and how do those differences relate to instruction retention and task success?** This design supports paired method comparisons. Summary length is an observed outcome, so a correlation with success cannot establish a causal effect of length.

The final development test reused the task-0 checkpoint and both capped prompts from the v2 trial. It sent one native Gemini `generateContent` request per format with `maxOutputTokens=180`. Both responses ended with `MAX_TOKENS`. Gemini reported 169 thinking tokens for the written draft and 171 for the structured draft. The written response ended mid-sentence and the structured response ended at the opening brace. Token counts in the probe describe the returned fragments after trimming. Neither went to a recipient. [Final probe](data/archive/token-length/final-180-token-probe/result.json)

The token-length archive contains development runs from the two retired protocols. The scripted runs share the task inventory and checkpoint linked above. Only four-condition runs belong in the main evaluation.

| Archived protocol | Scripted continuations | Live trial and source checkpoint |
| --- | --- | --- |
| 180 and 200 tokens | [Scripted runs](data/archive/token-length/scripted-180-200.jsonl) | [Trial](data/archive/token-length/live-180-200/trial.json) · [Checkpoint](data/archive/token-length/live-180-200/checkpoint.json) |
| 180 tokens and uncapped | [Scripted runs](data/archive/token-length/scripted-capped-uncapped.jsonl) | [Trial](data/archive/token-length/live-capped-uncapped/trial.json) · [Checkpoint used by the final probe](data/archive/token-length/live-capped-uncapped/checkpoint.json) |

## Reproduce locally

From the parent repository with Python 3.12 and `uv` installed, synchronize the pinned text benchmark and its upstream development tools. The first installation needs package downloads.

```sh
git submodule update --init tau2-bench
uv sync --project tau2-bench --locked --extra dev
```

Run the pilot and checks from the parent repository. The pilot runs without credentials or external services. It refreshes the three generated files in its output directory. To keep a separate run, supply `--output /path/to/new-directory`.

```sh
tau2-bench/.venv/bin/python offline_pilot.py
tau2-bench/.venv/bin/python -m pytest -q tests
tau2-bench/.venv/bin/ruff check handoff_protocol.py offline_pilot.py live_pilot.py tests
tau2-bench/.venv/bin/ruff format --check handoff_protocol.py offline_pilot.py live_pilot.py tests
```

## Live Gemini pilot

The live runner generates one Agent 1 conversation for the base retail task selected by `--task-id` (default `0`). It runs Gemini in the benchmark's text agent and customer simulator, then uses the same configured model for both summaries and four continuations. Agent 1's proposed write is a billed generation shared across conditions. The runner discards that proposal before branching. The baseline restores Agent 1's memory at the preceding decision point. The full-history branch reconstructs a fresh agent from the visible transcript. Each branch restores its own customer state and store.

### Test offline

```sh
tau2-bench/.venv/bin/python -m pytest -q tests
tau2-bench/.venv/bin/python live_pilot.py --help
```

The tests supply synthetic Gemini credentials, responses and token counts. A transport-level test also exercises the installed LiteLLM Gemini adapter, including a tool result and thought signature. The benchmark executes and grades real retail operations against isolated local databases.

### Run one trial with provider access

Put `GEMINI_API_KEY` in the project-root `.env` or export it in the shell. The runner accepts a Gemini Developer API model ID prefixed with `gemini/`. Choose a model with function calling, a maximum number of requests, and a spending threshold before running. The three development trials use Gemini 3.8 Flash, a 100-request ceiling, and a $1.00 estimated-cost threshold per task.

```sh
tau2-bench/.venv/bin/python live_pilot.py --live \
  --model gemini/gemini-3.8-flash --task-id 20 --max-calls 100 \
  --stop-at-usd 1.00 --output data/my-v3-trial
```

The request limit covers generation and token-count requests across the entire trial. The runner disables automatic provider retries. The optional dollar threshold uses an estimate after each completed generation. For Gemini 3.8 Flash, the report records Google's standard text rates for input, cached input and output, including thinking tokens. Other models use the pinned LiteLLM price estimate. One request can cross it. If a price estimate is unavailable and a threshold is enabled, the runner stops before another request. Dollar estimates cover generation calls. Each trial requires a fresh output directory. [Google Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing/#gemini-3.8-flash)

### Read the results

- **checkpoint.json** contains the visible transcript through the pending customer message or tool results, the original agent memory, private simulator state, database hash, model, and benchmark revision. Review the customer's actual turns and label `fallback_voiced_before_cut` in your annotation copy. Its initial value is `null`, meaning unreviewed. Only the visible prefix goes to the summarizer.
- **trial.json** records the four conditions, exact delivered agent inputs, summary prompts and payload lengths, continuations, task rewards, termination reasons and database hashes. `usage_by_phase.prefix` counts shared work once. Each condition's entry includes its summarization and continuation costs. When a task requires natural-language grading, the benchmark uses the trial’s Gemini model with its own judge prompt. The `grading` phase records those requests and costs separately, and each grading call identifies its condition. Task 43 uses database state and natural-language assertions as its reward basis. `calls` identifies the actor and request type. Missing usage or price data is represented by `null`. The follow-up question count is a proxy counting post-cut assistant text turns containing a question mark.
- **Summary delivery.** Both summary types use the provider's default output ceiling. A truncated or malformed response is an invalid summary. For structured responses, the runner accepts a single JSON object, optionally inside a JSON fence, validates all five string fields and serializes the object compactly. The accepted draft is counted exactly as delivered. For written summaries, the payload is one paragraph. Invalid responses end the branch with a null reward.
- **Early exits** are recorded separately. A conversation ending before a first write yields `no_checkpoint`. A provider failure or a resource limit stops the trial and preserves completed branches plus the available partial transcript. A scored continuation can earn zero. A branch interrupted by infrastructure has a null reward. To repeat a trial, use a fresh output directory.


### Compare methods on a shared checkpoint

| Measure | Fields and interpretation |
| --- | --- |
| Summary delivery and length | `attempts` retains the raw draft and any format or finish issue. `handoff_valid` records delivery eligibility. `payload_tokens` counts the exact delivered text for written and structured summaries. Controls have no generated summary. Scripted runs use a local tokenizer and live runs use Gemini's count. Compare lengths within the same tokenizer. |
| Cost to produce a handoff | `usage_by_stage.handoff` counts the single summary generation and the separate token-count request when applicable. Include the generation even when the summary fails validation. |
| Cost of finishing the task | `usage_by_stage.post_handoff` covers Agent 2 (or the continuing agent) and the simulated customer. Both stages report generation calls, count requests, input and output tokens, and estimated USD. Controls have zero handoff-generation cost. |
| Total cost and efficiency | `usage_by_phase[condition]` adds the two stages. Across paired checkpoints, sum branch tokens or estimated USD, including failed handoff attempts, and divide by the number of successful tasks. Report the denominator and missing estimates. For a relative token measure, divide the branch’s prompt plus completion tokens by the full-history branch’s prompt plus completion tokens on the same checkpoint. A ratio of 1.0 means equal usage. Report shared Agent 1 work separately. |
| Correctness | Use τ-bench reward and the database match alongside retention, violations and recoveries from the annotation worksheet. Review the exact delivered payload in `agent_input`. An invalid handoff has no Agent 2 execution to label. Report successful tasks per attempted branch as well as success among scored branches. |
