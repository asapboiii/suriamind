"""Step 9 — run the agentic AI loop.

    python scripts/06_run_agent.py                      # one cycle
    python scripts/06_run_agent.py --loop               # every 5 minutes
    python scripts/06_run_agent.py --image path/to.jpg  # include a panel photo

Needs DEEPSEEK_API_KEY in .env.
"""
import argparse

from suriamind.agent.runner import default_state, run_cycle, run_forever
from suriamind.config import get_settings
from suriamind.logging_config import setup_logging


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--image")
    ap.add_argument("--battery", type=float, default=67.0)
    ap.add_argument("--output", type=float, default=3.5)
    ap.add_argument("--price", type=float, default=0.38)
    a = ap.parse_args()
    if not get_settings().llm_enabled:
        raise SystemExit("DEEPSEEK_API_KEY is not set in .env — the agent needs an LLM.")
    if a.loop:
        run_forever(state_fn=lambda: {**default_state(), "battery_pct": a.battery})
        return
    out = run_cycle(a.output, a.battery, a.price, image_path=a.image)
    print("\nTools called:", " → ".join(out["tool_calls"]) or "none")
    print("\nAgent:", out["summary"])


if __name__ == "__main__":
    main()
