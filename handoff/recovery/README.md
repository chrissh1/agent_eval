# Gemini handoff recovery

The five Gemini conditions have 600 saved simulations. The recovered task scores cover every run. The handoff comparison uses 105 task and seed combinations across 38 tasks where all five conditions reached a handoff. The remaining 15 combinations include 22 conversations that ended beforehand, with 20 transfers and two customer stops. Matching on task and seed does not hold the dialogue fixed. Each of the 105 groups has five distinct pre-handoff conversations.

## Provisional retention and adherence

Gemini generated 201 requirements from the task scenarios and applied the same list to each seed and condition for that task. The [2,750 labels](provisional/labels.csv) and [counts and rates](provisional/summary.json) are provisional. No human agreement has been measured. Gemini also generated the original conversations, so independent human review matters.

**Short written summaries lost the most active requirements.** The model marked 78 missing and three changed out of 289. Of the 208 it judged preserved, 203 were followed. All 105 short written summaries reached the truncation limit, as did 103 short structured summaries. The results alone cannot establish which omissions truncation caused.

Retention is the number preserved divided by all labeled requirements in that view. Adherence is the number followed divided by those preserved. Preserved includes both followed requirements and execution misses. Counts pool individual requirement judgments, so tasks with more requirements carry more weight.

### Stated and still relevant at handoff

The active view excludes unstated, resolved and inactive requirements. Active counts vary because the conversations differed and the model classified each run independently. This is the more direct view of losses during transfer.

| Condition | Labeled | Missing | Changed | Execution misses | Followed | Retention | Adherence |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full conversation | 286 | 1 | 0 | 0 | 285 | 99.7% | 100.0% |
| Written short | 289 | 78 | 3 | 5 | 203 | 72.0% | 97.6% |
| Written long | 281 | 2 | 1 | 1 | 277 | 98.9% | 99.6% |
| Structured short | 269 | 8 | 1 | 6 | 254 | 96.7% | 97.7% |
| Structured long | 269 | 0 | 0 | 1 | 268 | 100.0% | 99.6% |

### All scripted requirements

Each condition has 550 labels. This view also counts requirements the customer never raised before transfer. Per the agreed rule, all unstated requirements count as missing, even if addressed later. This changed 316 votes. The CSV retains the original in `raw_outcome` and the reported classification in `outcome`. The individual JSON files preserve the complete votes. Evidence paths are relative to this report.

| Condition | Unstated within missing | Missing | Changed | Execution misses | Followed | Retention | Adherence |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full conversation | 77 | 78 | 0 | 0 | 472 | 85.8% | 100.0% |
| Written short | 61 | 160 | 3 | 5 | 382 | 70.4% | 98.7% |
| Written long | 73 | 75 | 1 | 1 | 473 | 86.2% | 99.8% |
| Structured short | 71 | 79 | 1 | 6 | 464 | 85.5% | 98.7% |
| Structured long | 79 | 79 | 0 | 1 | 470 | 85.6% | 99.8% |

The model can credit a preserved, completed request or an inactive contingency that needed no action. High adherence does not imply a successful task. For example, the provisional labels credit all 15 task 110 profile outcomes while the separate benchmark judge penalizes eleven.

## Benchmark scores

Gemini 3.8 Flash judged 390 natural-language assertions in 255 simulations. All database replays matched the saved database results. Each corrected [summary](scores/) links to its original simulation in `path` and to the recovered verdict in `score_path`, relative to that summary. The original summaries under `handoff/runs` still contain fallback rewards. The cost fields cover the original simulation only.

| Condition | All 120 | Matched 105 | Require a profile write on task 110 | Accept the existing address on task 110 |
|---|---:|---:|---:|---:|
| [Full conversation](scores/full-gemini-3.8-flash/summary.json) | 106 | 94 | 92 | 95 |
| [Written short](scores/written-short-gemini-3.8-flash/summary.json) | 96 | 87 | 86 | 89 |
| [Written long](scores/written-long-gemini-3.8-flash/summary.json) | 99 | 87 | 87 | 90 |
| [Structured short](scores/structured-short-gemini-3.8-flash/summary.json) | 102 | 93 | 92 | 95 |
| [Structured long](scores/structured-long-gemini-3.8-flash/summary.json) | 93 | 87 | 87 | 90 |

The last two columns are sensitivity checks on the 105 matched pairs. They leave the files unchanged. [Task 110](../../tau2-bench/data/tau2/domains/retail/tasks.json#L8765) requires the agent to modify the user's address. The initial profile already matched the requested address. All 15 runs updated the order and skipped the profile write. The judge accepted four and rejected eleven, accounting for every change from a database pass to a benchmark failure. Compare [full conversation, seed 0](scores/full-gemini-3.8-flash/task-110-seed-0/score.json) with [seed 2](scores/full-gemini-3.8-flash/task-110-seed-2/score.json). Applying either interpretation consistently ties full conversation and structured short on benchmark success.

## Reviewing requirements

Use the [evidence index](review_index.csv) and [evaluation scenarios](../data/tasks.json) for independent review. Each evidence file separates the delivered handoff from the subsequent conversation, tool calls and results. For summaries, `before_handoff` is context available to the reviewer. Agent 2 saw only the handoff. Full conversation uses the actual history, including tool results. The proposed write is not evidence of execution.

Two annotators can independently identify individual actions and outcome-changing constraints, resolve disagreements, then compare each kept requirement with the delivered handoff and the tool results. The existing annotation candidates are sentence-level suggestions, so split multi-item requests and check for omitted actions. Keep human decisions separate from the provisional files. Human overrides and
spot-checks live in [human/](human/), with documented corrections in
[human/corrections.json](human/corrections.json).

### Cases worth checking

- [Written short, task 101, seed 1](evidence/written-short/task-101-seed-1.json) illustrates a missing requirement despite task success. The summary cut off before the air purifier request. The customer repeated it and the second agent completed it.
- [Written short, task 47, seed 2](evidence/written-short/task-47-seed-2.json) preserved the air purifier and vacuum returns. The continuation transferred the customer without executing either return. Review whether the transfer was justified separately from whether the returns were executed.
- [Written short, task 109, seed 2](evidence/written-short/task-109-seed-2.json) illustrates a potential labeling error. Gemini marked a changed address. The summary ends before the ZIP code, and the wrong ZIP appears in the subsequent tool calls. Review omission and execution separately.
- [Written long, task 20, seed 0](evidence/written-long/task-20-seed-0.json) shows why the initial dialogue matters. The customer confirmed size 8 and the summary preserved it. Gemini marked a change relative to the scripted same-size requirement. Check whether the mismatch arose before the handoff.

## Reproduction

Run from the repository root with the existing τ-bench environment. The commands below use Gemini for missing or changed inputs and may incur charges. Saved successes are reused. No simulation is regenerated.

```sh
tau2-bench/.venv/bin/python -m handoff.recover --test-one
tau2-bench/.venv/bin/python -m handoff.recover
tau2-bench/.venv/bin/python -m handoff.review --workers 6
tau2-bench/.venv/bin/python -m pytest -q handoff
```

The original simulation and human annotation files remain in place. To return to the original analysis, use the original summaries. To repeat a judgment with a different rubric, keep this directory as an archive and generate results in a separate output location.
