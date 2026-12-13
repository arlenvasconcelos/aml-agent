# TODO

- [ ] **Check amounts in the evidence summary.** `grounded` checks dates only, so amounts the agent rounded or made up in the summary pass ("about $1,603", 773.26, 9100 in the Dec 12 run). `cited_evidence_grounded` then trusts them. Extend `grounded` to amounts.
- [ ] **Keep identifiers in the summary.** ALERT-0003 was clean in only 2/5 runs: the summary drops the other customer (Jonas Weber, C-3402). Tell the evidence prompt to always keep case numbers, customer IDs and names. Measure against `evals/runs/20261212-181612_gpt-6-luna.jsonl`.
