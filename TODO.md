# TODO

- [ ] **Check amounts in the evidence summary.** `grounded` checks dates only, so amounts the agent rounded or made up in the summary pass ("about $1,603", 773.26, 9100 in the Dec 12 run). `cited_evidence_grounded` then trusts them. Extend `grounded` to amounts.
