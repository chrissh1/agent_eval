# Paired handoff experiment · v1

**Status — structured runs complete.** All four development pilots passed. The structured owner completed and scored 234 jobs across all seeds and both lengths. The [structured results](handoff/paired_runs/v1/analysis/structured_results.csv) contain one row per job. The latest local merge has 117 full references and 234 structured scores. The 234 written jobs remain with the written owner. The linked CSVs define individual jobs, and this document defines the protocol.

**Question.** Given the same conversation up to Agent 1's first proposed database write, how do handoff format and length affect instruction retention, Agent 2's adherence, task success and cost?

For each **(task ID, seed)**, reuse the saved Gemini full-conversation run as the reference. Branch four new summaries from its pre-handoff history. Keep different seeds separate. For example, all four task 1, seed 0 jobs use [this source](handoff/runs/full-gemini-3.8-flash/task-1-seed-0/simulation.json). Task 1, seed 1 uses [its own source](handoff/runs/full-gemini-3.8-flash/task-1-seed-1/simulation.json). Agent 2 and the customer can diverge after transfer.

The study compares multi-agent workflows. The original-agent continuation and GPT-5-nano runs are outside this experiment.

## 1. Divide the work

The structured owner takes all six structured CSVs (234 jobs). The written owner takes all six written CSVs (234 jobs). Each number links to a complete assignment. Coordinate shared quota before launching. Use one owner per job and record the owner, code revision, status and any outstanding failures. Leave the CSVs unchanged.

| Seed | Full references | Written 120 | Written 400 | Structured 120 | Structured 400 | New jobs |
|---|---:|---:|---:|---:|---:|---:|
| 0 | [38](handoff/paired_runs/v1/seed-0/full/sources.csv) | [38](handoff/paired_runs/v1/seed-0/written-short/jobs.csv) | [38](handoff/paired_runs/v1/seed-0/written-long/jobs.csv) | [38](handoff/paired_runs/v1/seed-0/structured-short/jobs.csv) | [38](handoff/paired_runs/v1/seed-0/structured-long/jobs.csv) | 152 |
| 1 | [40](handoff/paired_runs/v1/seed-1/full/sources.csv) | [40](handoff/paired_runs/v1/seed-1/written-short/jobs.csv) | [40](handoff/paired_runs/v1/seed-1/written-long/jobs.csv) | [40](handoff/paired_runs/v1/seed-1/structured-short/jobs.csv) | [40](handoff/paired_runs/v1/seed-1/structured-long/jobs.csv) | 160 |
| 2 | [39](handoff/paired_runs/v1/seed-2/full/sources.csv) | [39](handoff/paired_runs/v1/seed-2/written-short/jobs.csv) | [39](handoff/paired_runs/v1/seed-2/written-long/jobs.csv) | [39](handoff/paired_runs/v1/seed-2/structured-short/jobs.csv) | [39](handoff/paired_runs/v1/seed-2/structured-long/jobs.csv) | 156 |
| **Total** | **117** | **117** | **117** | **117** | **117** | **468** |

Each full index lists all 40 evaluation tasks. Only rows marked `reuse` generate jobs. Three source conversations transferred to a human before a write was proposed. Exclude tasks 37 and 76 at seed 0 and task 19 at seed 2. Do not retry them or borrow another seed. The 117 eligible histories cover all 40 tasks, including 12 pairs excluded from the earlier 105-pair analysis. Eligibility depends only on the source reaching handoff, regardless of its eventual reward.

## 2. Keep the two experiments separate

- Treat [original runs](handoff/runs/), [recovered results](handoff/recovery/) and [task data](handoff/data/) as read-only. Keep the original summary runs for the earlier experiment. Never use them to fill a missing paired job.
- Write only under [handoff/paired_runs/v1/](handoff/paired_runs/v1/). All CSV paths are repository-relative. Each job owns its exact `output_dir`. The full folders contain references only. Keep pilot outputs under `v1/pilot/` and merged reports under `v1/analysis/`.
- Share this file, all 15 CSVs and the same tested runner revision with every owner. Verify the source files and hashes on each machine. Individual owners return only their job directories and a list of unresolved keys. One designated merger builds the reports after collecting results. Never share credentials.
- Do not launch this study with the existing [batch command](handoff/batch.py#L83). It targets the original folders, writes blank manual labels and calls [run_condition](handoff/run.py#L50), which starts Agent 1 again. The existing recovery and review commands also default to the earlier experiment.

Example output for one job, relative to the repository root

```text
handoff/paired_runs/v1/seed-0/written-short/
  jobs.csv
  task-1-seed-0/
    provenance.json
    handoff.json
    simulation.json
    score.json
    attempts.jsonl
```

## 3. Paired runner protocol

Use the [retail evaluation split](handoff/data/tasks.json), τ-bench revision `768f3d8fe8528b4f32a5096f9ed008ae50f48ead`, model `gemini/gemini-3.8-flash`, temperature 0 and a 200-step continuation limit. Keep the same agent and customer policies, tools and seed handling. Record the actual model identifier returned when available. A seed identifies a trial and does not guarantee identical API output.

1. **Select the job.** Support one CSV, a single task within it, offline validation and resume. Reject mismatched task IDs, seeds, source SHA-256 values, conditions, caps, duplicate keys and output paths outside the assigned folder. Record the job key, source path and digest, code and dependency revisions, model settings and prompt version in provenance.
2. **Reconstruct the pause.** Load the source as a simulation. Require a full handoff, a valid pause and the recorded boundary. Build a [Snapshot](handoff/pause.py#L22) from `messages[:info.snapshot_message_count]`, the saved pending tool calls, pause database hash and phase-one metadata. Verify no earlier write and a pending mutating call. No source continuation, final reward or judge evidence may enter a prompt. The pending action remains unexecuted.
3. **Generate one packet per condition.** Use the existing [written and structured prompts](handoff/methods.py#L150), including the proposed write. Retain [the first 800 characters of each tool result](handoff/methods.py#L110) when rendering input for both summarizers. Preserve field order and trim the delivered text to 120 or 400 `cl100k_base` tokens. Save the exact delivered text, token counts, truncation flag and generation cost. The historical full agent received the complete message history. The comparison measures these handoff methods as implemented, including clipping and prompt differences.
4. **Resume from the same state.** Adapt [resume_with_handoff](handoff/resume.py#L90) to accept the task and run settings without a live Agent 1. Initialize a fresh retail environment per branch and require its database hash to equal the saved pause hash. Give the customer the original history. Agent 2 receives the standard handoff message only. Save the trajectory and verify that its prefix matches the source and the next message contains the delivered packet.
5. **Score separately.** Persist the simulation before evaluation. Use [the recovered scoring procedure](handoff/run.py#L102) for new runs. Require complete natural-language verdicts where applicable. A database-only fallback stays flagged. For the full reference, verify `score_sha256` and read `full_score_source` from the index. Recovered files store `result.reward_info`, original simulations store `reward_info`.

## 4. Test, pilot and launch

Run commands from the repository root with the τ-bench environment and the project Gemini key. These commands use the Unix file lock on each job’s attempt log. Keep the [runner](handoff/paired.py) and [input validator](handoff/paired_inputs.py) together with the matching handoff and resume code. The v1 runner fingerprint is `54861c0cb48e326804b0c617f3dbd1e9cd139cf825bf09bc2a222608243e083f`. Compare it across machines before spending API quota.

Offline checks and selection preview

```sh
LITELLM_LOCAL_MODEL_COST_MAP=True tau2-bench/.venv/bin/python -B -m pytest -q handoff
LITELLM_LOCAL_MODEL_COST_MAP=True tau2-bench/.venv/bin/python -B -m handoff.paired validate
LITELLM_LOCAL_MODEL_COST_MAP=True tau2-bench/.venv/bin/python -B -m handoff.paired validate --method structured
LITELLM_LOCAL_MODEL_COST_MAP=True tau2-bench/.venv/bin/python -B -m handoff.paired validate --csv handoff/paired_runs/v1/seed-0/structured-short/jobs.csv --task 1
```

Development pilot, already completed. The second command resumes from the saved handoffs. Live commands can incur charges for missing stages.

```sh
tau2-bench/.venv/bin/python -B -m handoff.paired pilot --workers 4 --until handoff
tau2-bench/.venv/bin/python -B -m handoff.paired pilot --workers 4
```

Structured owner launch and resume

```sh
tau2-bench/.venv/bin/python -B -m handoff.paired run --method structured --workers 4
```

Use the same command to resume. One pool rotates across the six queues, with four active jobs total per invocation. The written owner substitutes `--method written`. For one CSV, replace the method selector with `--csv PATH` and optionally `--task ID`. Never start another pool over a running assignment. A quota or credential failure pauses new work. Resolve it before resuming. Stop with Ctrl-C to drain in-flight calls. Incomplete stages may repeat, and existing verified stages are reused. Inspect the job's `attempts.jsonl` for its last saved stage. Leave conflicting files isolated in place for review.

The merger can rebuild [coverage](handoff/paired_runs/v1/analysis/coverage.json) without API calls. A nonzero exit is expected until both owners have delivered all valid results. An unfinished packet or absent simulation is missing, a saved simulation without a score is unscored, and a failed integrity check is invalid. The report covers task rewards. Requirement annotation and the statistical analysis in section 5 are separate.

```sh
LITELLM_LOCAL_MODEL_COST_MAP=True tau2-bench/.venv/bin/python -B -m handoff.paired merge
```


- [x] Write offline tests first. Cover different seeds of one task, all four branches of one source, a pause after a tool result, the three exclusions, bad hashes, future-message leakage, clipping, token caps, failed scoring, duplicate jobs and safe resume. Verify that no test calls the provider or changes the old trees.
- [x] Validate all 120 index rows and 468 job rows offline. Reconstruct 117 snapshots, reproduce their full handoff text and check the database hashes. Confirm four distinct conditions per eligible key and zero jobs for excluded keys.
- [x] Pilot all four conditions using the [development example](handoff/runs/full-gemini-3.8-flash/task-0-seed-0/simulation.json) in the pilot folder. Inspect inputs and first actions, test interruption and resume, and confirm the cost and rate limits. Exclude pilot results from analysis.
- [x] Before distributing jobs, add the tested commands for validation, pilot, launch, resume and merge here. Freeze the runner revision and settings. Coordinate concurrency across machines sharing quota. If the protocol changes after launch, use a new version folder and document the change.
- [x] Structured owner completed all six queues. Run only claimed jobs. Save completed stages atomically. Reuse a valid saved packet or simulation after interruption. Retry transient provider failures with bounded backoff, log attempts without secrets and pause on quota or credential failures. Retry scoring or labeling independently. Never reroll a valid low reward, transfer, customer stop or step-limit outcome. Quarantine conflicting artifacts for review.

The structured batch finished in 1,544 seconds with four workers. Both lengths earned 103 of 117 benchmark successes. They differed on four histories, two in each direction. The CSV’s `observed_cost_usd` sums packet generation and post-handoff agent and customer message costs from stored usage (about $6.52 across both lengths). It excludes historical messages, pilots and the assertion judge. Treat this as an estimate. The benchmark scores are separate from human requirement labels.

## 5. Evaluate and merge

1. Join on `(task_id, seed, condition)` and check the shared source digest. Target **585 observations** across 117 groups, including 117 reused full references. Report missing, invalid and unscored jobs by key. Distinguish technical gaps from valid unsuccessful outcomes. Report coverage over all 120 source attempts and keep the 117 eligible groups as the planned denominator.
2. For each source, establish one requirement list and one pre-handoff status per requirement using the task and original customer dialogue. Freeze these before inspecting continuations. Use the same IDs and active subset for every condition. Two people independently annotate and a third reviews a subset and resolves disagreements. Record agreement and coverage. Keep provisional model votes separate and recheck any reused annotations against the shared list.
3. Label each requirement `missing`, `changed`, `preserved_but_not_followed` or `followed`. Judge preservation from what Agent 2 received and execution from tool results, final state and answers. Later customer reminders cannot repair retention. Report active requirements first, then all requirements with unstated ones counted as missing. Preserve raw votes. Retention is preserved divided by labeled. Adherence is followed divided by preserved. Report undefined ratios when the denominator is zero.
4. Compare short versus long within each format, written versus structured at each cap, and each summary versus full. Report paired differences and uncertainty by resampling tasks with their seeds and conditions together. Include task success, error counts, delivered tokens, subsequent calls and customer turns. Separate generation, continuation and judging costs. Count shared Agent 1 work once in the study budget. Flag unavailable costs and the [task 110 scoring ambiguity](handoff/recovery/README.md).
5. Present the paired experiment and earlier results separately. For a direct historical comparison, also restrict both to the 105 previously matched keys. The historical full runs are shared observations. Record model/version differences and avoid attributing every difference to format alone.
