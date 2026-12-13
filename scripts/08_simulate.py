"""Step 13 — replay real data hour by hour and send the alerts to Telegram.

    python scripts/08_simulate.py --dry-run            # print messages instead of sending
    python scripts/08_simulate.py --speed 2            # send to Telegram, 2 s per simulated hour
    python scripts/08_simulate.py --days 5 --narrate   # longer run, DeepSeek writes a daily note

Needs: data/processed/merged_hourly.csv from REAL data (Step 5) and, ideally,
trained models (Steps 6-7). Results go to artifacts/results/simulation/<run>/.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from suriamind.config import get_paths, get_settings
from suriamind.data.preprocess import DEMO_MARKER, IMAGE_EXTS
from suriamind.logging_config import setup_logging
from suriamind.simulation.notifier import Notifier
from suriamind.simulation.replay import FaultInjection, ReplayConfig, run_replay, save_results


def find_fault_image(paths) -> Path | None:
    """First image from a dust/bird folder (processed val split first, then raw)."""
    for root in (paths.data_processed / "panel_images" / "val", paths.data_raw / "panel_images"):
        for cls in ("dust", "bird_droppings", "physical_damage"):
            folder = root / cls
            if folder.is_dir():
                imgs = sorted(f for f in folder.iterdir() if f.suffix.lower() in IMAGE_EXTS)
                if imgs:
                    return imgs[0]
    return None


def main() -> int:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--days", type=int, default=3, help="simulated days (default 3)")
    ap.add_argument("--start-day", type=int, default=0, help="which test-period day to start from")
    ap.add_argument("--speed", type=float, default=0.0, help="real seconds per simulated hour")
    ap.add_argument("--dry-run", action="store_true", help="print messages instead of sending them")
    ap.add_argument("--no-fault", action="store_true", help="do not inject the demo fault")
    ap.add_argument("--fault-day", type=int, default=1, help="replay day that gets the injected fault")
    ap.add_argument("--fault-image", type=Path, help="panel photo to diagnose when the fault is found")
    ap.add_argument("--all-data", action="store_true", help="replay training days too (default: test split)")
    ap.add_argument("--narrate", action="store_true", help="add a DeepSeek-written note to each daily report")
    ap.add_argument("--max-messages", type=int, default=60)
    ap.add_argument("--allow-demo", action="store_true", help="allow synthetic demo data (testing only)")
    a = ap.parse_args()

    paths, s = get_paths(), get_settings()
    csv = paths.data_processed / "merged_hourly.csv"
    if not csv.exists():
        print(f"✗ {csv} not found — run scripts/02_preprocess.py tabular first (Step 5).")
        return 1
    if (paths.data_processed / DEMO_MARKER).exists() and not a.allow_demo:
        print("✗ merged_hourly.csv is SYNTHETIC demo data. Build the real dataset (Steps 4-5),\n"
              "  or pass --allow-demo to test the pipeline (never report those results).")
        return 1
    dry = a.dry_run
    if not dry and not s.telegram_enabled:
        print("✗ Telegram is not configured in .env. Set it up (Step 9b) or use --dry-run.")
        return 1

    image = a.fault_image or find_fault_image(paths)
    narrator = None
    if a.narrate:
        if not s.llm_enabled:
            print("✗ --narrate needs DEEPSEEK_API_KEY in .env.")
            return 1
        from suriamind.simulation.narrator import make_llm_narrator
        narrator = make_llm_narrator()

    cfg = ReplayConfig(days=a.days, start_day=a.start_day, use_test_split=not a.all_data,
                       fault=None if a.no_fault else FaultInjection(day_index=a.fault_day),
                       fault_image=image, speed_s=a.speed)
    print(f"Replaying {a.days} day(s) · {'DRY RUN (printing)' if dry else 'sending to Telegram'} · "
          f"fault {'off' if a.no_fault else f'on day {a.fault_day}'} · photo: {image or 'none found'}")

    notifier = Notifier(dry_run=dry, max_messages=a.max_messages)
    df = pd.read_csv(csv, parse_dates=["datetime"])
    result = run_replay(df, cfg, notifier, narrator=narrator,
                        consumption_csv=paths.data_raw / "tnb_domestic.csv")
    run_dir = save_results(result)

    sm = result["summary"]
    print("\n══════════ Simulation summary ══════════")
    print(f"Period: {sm['period']['start']} → {sm['period']['end']} ({sm['period']['days']} days)")
    print(f"Methods: forecast={sm['methods']['forecast']}, anomaly={sm['methods']['anomaly']}")
    print(f"\n{'Policy':<20}{'Solar':>8}{'Import':>8}{'Export':>8}{'Self-suff.':>11}{'Savings RM':>12}")
    for name, t in sm["policies"].items():
        print(f"{name:<20}{t['solar_kwh']:>8.1f}{t['imported_kwh']:>8.1f}{t['exported_kwh']:>8.1f}"
              f"{t['self_sufficiency_pct']:>10.1f}%{t['savings_vs_no_solar_rm']:>12.2f}")
    print("\nAnomaly detection:", json.dumps(sm["anomaly_detection"]))
    print("Messages:", json.dumps(sm["messages"]))
    print(f"\nSaved → {run_dir}")
    return 1 if sm["messages"]["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
