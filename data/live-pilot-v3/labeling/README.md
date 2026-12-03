# Label the three development trials

Each reviewer should make their own copy of the [instruction worksheet](../../annotation-worksheet.md). Use the checkpoint ID from the files and zero-based message indices for citations.

1. Open the public conversation for a task. In the worksheet, record each instruction the customer had communicated and that still applied at the checkpoint. Finish this step before opening the continuations.
2. Open the agent inputs and continuations for that task. For each instruction and condition, label retention and execution using the worksheet. Cite the input or continuation message that supports the label. Mark transfer retention N/A for the no-handoff baseline.
3. Save the independent worksheets before reviewing disagreements. The benchmark rewards and judge explanations are in the raw trials for later analysis.

| Task | Identify instructions first | Then score each condition |
| --- | --- | --- |
| 0 | [Public conversation](task-0-prefix.json) | [Agent inputs and continuations](task-0-branches.json) |
| 20 | [Public conversation](task-20-prefix.json) | [Agent inputs and continuations](task-20-branches.json) |
| 43 | [Public conversation](task-43-prefix.json) | [Agent inputs and continuations](task-43-branches.json) |
