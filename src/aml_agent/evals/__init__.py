"""Evals: run the agent on alerts with known answers, then grade every run.

Running and grading are separate phases. Runs are saved as JSONL, so graders can be fixed,
added, or re-run without paying for the agent runs again.
"""
