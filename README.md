# aml-agent

An LLM agent that investigates anti-money-laundering (AML) alerts. It reads an alert, gathers evidence from the bank's records with tools, recommends either filing a Suspicious Activity Report (SAR) or closing the alert, drafts the SAR narrative, and then **stops for a human analyst** to approve or override.

Built as a study project in AI engineering. The bank, its customers and the alerts are **synthetic**.

## What a run looks like

```text
$ uv run aml-agent investigate data/alerts/ALERT-0003.txt
Triage:          customer C-3315, the rule that fired, the alerted transactions
Evidence:        9 tool calls, then a summary where every fact cites its tool
Recommendation:  recommend_sar (medium confidence), with cited facts and their sources
Draft:           Subject / Activity / Red flags / Conclusion, from the cited facts only
Paused for review: thread ALERT-0003-20261214-025916

$ uv run aml-agent review ALERT-0003-20261214-025916     # approve, or override with a reason
```

The output above is abridged. The real output prints each step in full.

## Architecture

```mermaid
flowchart LR
    alert[/Alert text/] --> triage
    subgraph investigation [LangGraph investigation graph]
        triage --> evidence
        evidence --> recommend
        recommend -->|recommend_sar| draft
        recommend -->|close| review
        draft --> review
        review -->|override to SAR| draft
    end
    evidence -->|"tool calls over MCP (Streamable HTTP, bearer token)"| mcp[aml-bank-mcp server]
    mcp --> bank[(bank.db)]
    review -->|pauses for| analyst((Analyst))
    analyst -->|approve or override| review
    investigation -.->|checkpoints| sqlite[(checkpoints.db)]
    investigation -.->|"traces, eval scores"| langfuse[Langfuse, self-hosted]
```

- **triage**: one structured LLM call that turns the alert text into typed fields: customer, rule, transactions, urgency. Totals are computed in code, not by the model.
- **evidence**: a small agent loop. The customer's profile and the alert-window transactions are fetched up front. The model then decides what else to look up, such as more history or who a counterparty is, and writes a summary in which every fact cites its tool.
- **recommend**: one structured call. It writes the cited evidence and the rationale *before* the decision (`recommend_sar` or `close`) and a low/medium/high confidence.
- **draft**: the SAR narrative in fixed sections. It reads only the cited evidence and the case IDs.
- **review**: `interrupt()` pauses the graph. A SQLite checkpointer keeps it paused across processes until an analyst approves, or overrides with a required reason. Every decision is kept as an audit trail (`aml-agent history`).
- **Tools** live in their own MCP server, which offers three read-only tools: customer profile, transaction search, counterparty profile. Any MCP client can use them with the token.
- **Tracing**: every run, step, model call and tool call goes to a self-hosted Langfuse. Customer IDs are replaced with keyed pseudonyms before they leave the process.

## Evals

Three synthetic alerts, 5 runs each, agent `gpt-6-luna`, judge `gpt-6.1-terra`, run on Dec 13, 2026 through the MCP server: [`evals/runs/20261213-223842_gpt-6-luna.jsonl`](evals/runs/20261213-223842_gpt-6-luna.jsonl) and its grades file. Rerun with `uv run aml-eval run --runs 5`.

| Check | ALERT-0001 (structuring → SAR) | ALERT-0002 (cash business → close) | ALERT-0003 (mule → SAR) |
|---|---|---|---|
| Right disposition | 5/5 | 5/5 | 5/5 |
| Finished, stopped on its own, followed the money | 5/5 | 5/5 | 5/5 |
| Summary grounded (dates found in tool outputs) | 5/5 | 5/5 | 5/5 |
| Cited evidence grounded (sources ran, amounts found) | 5/5 | 5/5 | 5/5 |
| Draft grounded (every number in the cited evidence) | 5/5 | no draft for a close | 5/5 |
| Key facts in the evidence summary | 35/35 | 15/15 | 29/30 |
| Key facts in the SAR draft | 33/35 | no draft for a close | 28/30 |
| **Runs where every check passed** | **3/5** | **5/5** | **3/5** |

The failures:

- ALERT-0001, 2 runs: the draft says there was an earlier cash deposit, but not that it was the *only* one before the alert.
- ALERT-0003, 1 run: the summary leaves out that the customer is a graduate student, so the recommendation and the draft can't use it.
- ALERT-0003, 1 more run: the summary has it, but the recommend step doesn't cite it, so the draft can't use it either. The same failure appeared in earlier evals with other facts.

The same eval also runs as a Langfuse experiment, with a comparison of the two workflows and screenshots: [Evals in code vs evals in Langfuse](docs/langfuse-experiment.md).

Code checks are exact. Key facts marked "judge" in the report are graded by a second model, which agreed with 20/20 human labels on summaries. Its verdicts on drafts aren't validated yet.

## Run it

Needs Python 3.13, [uv](https://docs.astral.sh/uv/), and an OpenAI API key (or local models through Ollama). Docker is needed only for tracing.

```bash
cp .env.example .env              # then set OPENAI_API_KEY and the models
python -c "import secrets; print('AML_BANK_MCP_TOKEN=' + secrets.token_urlsafe(32))" >> .env
uv sync
uv run aml-seed                   # build the synthetic bank (data/bank.db)
uv run aml-bank-mcp               # terminal 1: the tool server
uv run aml-agent investigate data/alerts/ALERT-0001.txt   # terminal 2
uv run aml-eval run --runs 5      # the eval
uv run pytest                     # tests: no API key or server needed
```

Tracing is optional: `cd langfuse && docker compose up -d` starts Langfuse on `localhost:3000`, and the Langfuse keys go in `.env`.

## Design decisions and trade-offs

Each choice below names what it gave up and what would show it was wrong.

- **A fixed workflow with one bounded agent loop, not a free agent.** Triage, recommend and draft are single structured calls in a fixed order. Only evidence gathering lets the model choose tools, with read-only tools and a step limit. Gave up: flexibility for alert types the steps don't fit. Wrong if new alert types keep needing steps the graph doesn't have.
- **The model extracts, code computes.** Totals, date windows and counts come from code and tools. The model never adds numbers in a final answer, and a grader checks that every amount in the draft appears in the cited evidence. Gave up: a simpler prompt. Wrong if the graders start passing numbers that don't trace back to a tool.
- **Cited evidence as the contract between steps.** The recommendation lists each fact with its source *before* the decision. The draft may use only those facts. Gave up: a draft that uses everything the evidence step found. That's the main failure in the eval table: a fact the recommend step doesn't cite never reaches the draft. Wrong if that loss rate stays high after a general fix.
- **Our own eval runner, with the LLM judge validated against human labels.** Code graders where a check can be exact, and a judge from a different model only for "is this fact stated", accepted after it matched 20/20 hand labels. Gave up: a ready-made eval platform's UI. The scores are posted to Langfuse instead. Wrong if the judge starts disagreeing with new labels, especially on drafts, which aren't validated yet.
- **One pause at the end, with SQLite.** The analyst approves, or overrides with a required reason, and every decision is kept in the checkpoint history. Gave up: mid-run edits, and more than one reviewer at a time. SQLite is one file on one machine. It becomes Postgres when two reviewers share the queue.
- **Self-hosted Langfuse, with customer IDs masked.** Traces stay on the machine, and customer IDs become keyed pseudonyms before they leave the process. Gave up: zero setup (six containers), and names are still unmasked. Wrong if anyone outside the bank's access controls needs the traces.
- **Tools behind an MCP server, used by the agent itself.** One definition of the tools, which any MCP client can use. Gave up: a session per tool call, and a server that must be running. One shared token can't tell callers apart or limit which customers they see. Per-caller tokens with scopes are the next step.

## Limits

- **Three alerts, and they're also the tuning set.** Several prompt rules were written after looking at failures on these same alerts, such as citing other customers who used the same counterparty. The scores above are optimistic. No hold-out alert exists yet, and one that should close despite a shared counterparty would test that rule.
- **Synthetic bank, synthetic alerts.** Hand-designed scenarios with clean data: no typos in names, no missing KYC fields, no millions of transactions. Real data would stress the tools' limits and the name matching.
- **Facts get lost between steps.** The recommend step sometimes leaves out a fact the evidence step found: "graduate student" in 1 of 5 ALERT-0003 runs above, and branch numbers in 2 of 5 runs in an earlier eval. The draft can only use what was cited. Fixed per fact so far, not in general.
- **Amounts in the evidence summary aren't checked.** The grounding grader checks dates only. A rounded or model-computed amount in the summary ("about $1,603") can pass, and the later checks trust it.
- **The judge is validated on summaries only.** Its verdicts on drafts aren't checked against human labels yet. Some draft failures above may be the judge being strict, not the agent being wrong.
- **5 runs per alert is a small sample.** A 3/5 vs 5/5 difference can be noise. The branch-number drops seen in one eval didn't recur in the next.
- **Two outcomes only.** The agent recommends `recommend_sar` or `close`. Escalation, a request for information, and continued monitoring aren't modelled. Confidence is a self-reported label, not a calibrated probability.
- **Not a compliance product.** No access control per analyst, no retention policy, customer names unmasked in traces, and one shared token on the tool server. A human makes every final decision, and the system is built so they must.
- **Costs are tracked only in part.** The agent's model calls are priced in Langfuse (about $0.0024 for one ALERT-0002 investigation), but the prices live in the local Langfuse database, not in this repo. The judge's calls aren't traced, so eval costs are undercounted. The Langfuse totals haven't been checked against the OpenAI bill yet.
