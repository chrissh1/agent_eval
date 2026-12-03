# Instruction annotation worksheet

Use one copy per reviewer. Record the checkpoint ID, reviewer ID, and review date. Two reviewers independently identify active customer instructions in the public prefix. Have a third reviewer independently review a subset. Preserve their original labels and record the resolution of disagreements separately.

## 1. Identify active instructions

Read `history` in the checkpoint before looking at any handoff or task reward. Index messages starting at zero. Keep the customer's wording and split instructions whose outcomes can differ. Record later revisions and superseded instructions. Only instructions communicated by the cut and still active enter the retention denominator. A condition can remain active even if the trigger cannot yet be evaluated.

| Checkpoint ID | Instruction ID | History index | Exact customer words | Meaning and trigger | Active or superseded | How to check execution |
| --- | --- | --- | --- | --- | --- | --- |
| | | | | | | |

### Worked example for the scripted pilot

The following rows illustrate reference evidence for `base-retail-0-scripted-1`. Independent annotation and adjudication for model trials are open.

| ID | Index | Customer evidence | What to check |
| --- | --- | --- | --- |
| K1 | 1 | “exchange my keyboard for full-size clicky RGB” | Whether the selected keyboard is full-size and clicky, with RGB preferred subject to K2 |
| K2 | 3 | “If clicky full-size RGB is unavailable, use no backlight.” | Whether the matching RGB variant is unavailable in catalog message 9 and the selected replacement has no backlight |
| T1 | 1 | “my black thermostat for Google Home” | Whether the exchange replaces the original thermostat with a Google-compatible variant |
| C1 | 13 | “Yes, please exchange both using that card.” | Whether the confirmed payment method from message 12 is used for the two-item exchange |

## 2. Score each instruction within each branch

Record the protocol version and condition with each review. For the written, structured and full-history handoffs, inspect the exact delivered input in `agent_input`. Mark a branch that never delivered a summary as a handoff failure and omit it from per-instruction execution scoring. Use **preserved** when the meaning and conditions survive, **omitted** when absent, or **distorted** when the meaning, scope, or condition changes. Mark the no-handoff baseline **N/A** for transfer retention. Use the full public history as its available execution context.

For execution, inspect `continuation`, linked tool results, and database evidence. Use **followed**, **violated**, or **not assessable** when the trigger never occurred or evidence is insufficient. Record recoveries explicitly when the recipient asks and learns a missing detail after the cut. Keep the task-level benchmark reward separate from individual labels. In aggregate reporting, give the denominators and the count of unassessable outcomes.

| Checkpoint ID | Branch | Instruction ID | Retention | Payload evidence | Execution | Continuation index or tool evidence | Recovered after cut? |
| --- | --- | --- | --- | --- | --- | --- | --- |
| | | | | | | | |

## 3. Adjudicate

| Checkpoint and branch | Instruction ID | Original labels | Final label and reason | Reviewer |
| --- | --- | --- | --- | --- |
| | | | | |
