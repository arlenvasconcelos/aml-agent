import sys
import time
from pathlib import Path

from aml_agent.config import Settings
from aml_agent.llm import get_chat_model
from aml_agent.triage import triage_alert


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: aml-agent <path-to-alert.txt>")

    settings = Settings()
    llm = get_chat_model(settings)
    alert_text = Path(sys.argv[1]).read_text()

    started = time.perf_counter()
    triage = triage_alert(alert_text, llm)
    elapsed = time.perf_counter() - started

    print(triage.model_dump_json(indent=2))
    print(f"\n[{settings.llm_model} · {elapsed:.1f}s]", file=sys.stderr)
