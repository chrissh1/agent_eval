# Human review of recovery labels

Provisional Gemini labels in `../provisional/` are left unchanged.

This directory holds the human-reviewed copy:

- `labels.csv` — full label table with `human_reviewed` / `human_notes`
- `labels/` — per-run JSON with outcome overrides applied
- `corrections.json` — documented outcome changes
- `summary.json` — recomputed retention/adherence after corrections
- `manual_label_sync.json` — edits pushed into `handoff/runs/*/manual_labels.json`

## Outcome overrides

| Case | Provisional | Human | Why |
|---|---|---|---|
| written-short 109 seed 2 address reqs | changed | preserved_but_not_followed | Handoff truncated before ZIP; wrong ZIP was Agent 2 fill-in |
| written-long 20 seed 0 same-size shoe | changed | followed | Customer confirmed size 8 before handoff; summary retained it |
| written-short 90 seed 1 cancel reason | changed | missing | Reason omitted from handoff entirely |

All other changed / preserved_but_not_followed provisional rows were spot-checked and retained, including the README examples for tasks 47, 101, and the structured-long PayPal miss on task 13.
