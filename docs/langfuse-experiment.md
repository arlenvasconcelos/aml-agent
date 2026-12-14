# Evals in code vs evals in Langfuse

This project's eval runs in code: `aml-eval` runs the agent on each alert several times, grades every run, prints a report, and saves the runs and grades as JSONL files in git. Langfuse offers the same loop as a product: **datasets** (test cases stored in Langfuse), **experiments** (one run of the app over a dataset), and evaluators (the graders). This page runs the same eval both ways and compares them as workflows.

To keep the comparison about the workflow and not the results, both sides use the **same agent** (`gpt-6-luna`), the **same 3 alerts and answer keys**, and the **same graders**: the code checks plus the `gpt-6.1-terra` judge.

## What was built

`uv run aml-eval experiment --name <name>` does three things:

1. **Uploads the alerts as a Langfuse dataset** (`aml-alerts`). Each item's input is the alert text, and its expected output is the answer key. The item IDs are the alert IDs, so running it again updates the items instead of duplicating them.
2. **Runs an experiment.** The agent runs once on each item, through the MCP tool server. Each run is a trace linked to its item.
3. **Grades each run** with the same function `aml-eval grade` uses. Every grade becomes a score on the run, and a run-level score counts the alerts where every check passed.

Code: [`src/aml_agent/evals/experiment.py`](../src/aml_agent/evals/experiment.py). The existing `aml-eval run` is unchanged.

## The two experiments

Two experiments with the same configuration, `run-1` and `run-2`, on Dec 14, 2026:

| | run-1 | run-2 |
|---|---|---|
| Alerts where every check passed | 3/3 | 2/3 |
| The failing check | none | ALERT-0003, fact 1 in the draft: "Customer is a graduate student" |

Nothing changed between the two runs. The difference is noise: the same agent drops the same kind of fact some of the time. That's also the main failure in the [README's eval table](../README.md#evals).

### The comparison view

![Two experiments side by side: every check is 100% true in both, except "fact 1 draft", which drops to 50% in run-2](images/langfuse-experiment-compare.png)

Pick a baseline and a comparison, and each score shows both rates and the change (`-0.50` and `↘ 1` on "fact 1 draft"). This is the view `aml-eval` doesn't have: today, comparing two evals means reading two terminal reports.

### Item by item

![Each alert in a row, with the scores of both experiments side by side; ALERT-0003's "fact 1 draft" is false in run-2](images/langfuse-experiment-items.png)

Each alert is a row, with each experiment's scores in a column. One click on a score opens that run's trace, which is how Lesson 13 found where a fact was lost. The customer IDs in the inputs show as `CUST-…` pseudonyms: the trace mask applies here too.

## The comparison

| | `aml-eval` (code) | Langfuse experiments |
|---|---|---|
| **Test cases live in** | `data/answer_keys.json`, in git | a Langfuse dataset (copied from the file) |
| **Repeats per case** | `--runs 5` | one run per item per experiment; repeating means more experiments |
| **Report** | terminal, grouped by alert, failures with reasons | web UI, grouped by score name |
| **Comparing two versions** | by hand, two reports | built in, with deltas per score |
| **From a failing grade to its trace** | trace ID in the run file, then search | one click |
| **Human labels** | `aml-eval label`, saved in git | annotation queues in the UI |
| **Reproducible from the repo alone** | yes: runs and grades are committed files | no: results live in the Langfuse database |
| **Vendor dependency** | none | Langfuse (open source, self-hosted here) |

## What surprised me

- **Score names are global, and our names aren't.** "fact 1" means "three cash deposits" on ALERT-0001 and "graduate student" on ALERT-0003. The summary averages scores by name across alerts, so "fact 1 draft: 50%" mixes two different facts: ALERT-0003 failed, ALERT-0001 passed, and ALERT-0002 had no draft. The terminal report doesn't have this problem, because it groups by alert first. To use the summary well, the scores would need names that mean the same thing on every item.
- **The dataset bypasses the mask.** Traces get pseudonyms, but the dataset items are stored as uploaded, with the real customer IDs (checked through the API: `C-1042` is there). With real data, the test cases themselves would be customer data inside Langfuse.
- **Graders stay in code.** The SDK's experiment runner takes plain Python functions as evaluators, so the same grading code served both sides after a small refactor. Langfuse can also run an LLM judge configured in its UI. That wasn't used: its prompt would live outside git and wouldn't be validated against the human labels.
- **One run per item hides noise.** With one run per alert, run-1 looks perfect and run-2 looks like a regression. `aml-eval`'s 5 runs per alert make "2 of 5 runs" visible in a single eval.

## When each one fits

- **`aml-eval`** stays the source of truth. Its runs and grades are files in git that anyone can read and rerun, and its report handles repeats and per-alert facts.
- **Langfuse experiments** pay off when comparing versions (a prompt, a model) and moving from a score to a trace. They'd pay off more with score names that are stable across items, and a dataset that holds no customer data.
