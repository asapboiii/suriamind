"""Step 8 — evaluate everything and write artifacts/results/metrics.json.

    python scripts/05_evaluate.py
"""
import json

from suriamind.config import get_paths
from suriamind.evaluation.scenarios import run_rule_scenarios
from suriamind.logging_config import setup_logging
from suriamind.vision.evaluate import evaluate_folder


def main() -> None:
    setup_logging()
    paths = get_paths()
    report: dict = {}

    models_file = paths.results / "metrics_models.json"
    if models_file.exists():
        report.update(json.loads(models_file.read_text()))
    else:
        print("(no metrics_models.json — run scripts/03_train_models.py)")

    val = paths.data_processed / "panel_images" / "val"
    if val.exists():
        report["vision"] = evaluate_folder(val)
        if report["vision"]["method"] != "yolov8":
            print("⚠  Vision metrics are from the HEURISTIC fallback, not YOLOv8 — train first.")
        v = report["vision"]
        print(f"Panel check: refused {v['panel_check_refused']} of {v['images']} real panel test photos"
              " as 'not a solar panel' (0 is ideal; see PANEL_CHECK in .env).")
        for name in v["panel_check_refused_files"]:
            print("   refused:", name)
    else:
        print("(no validation images — run scripts/02_preprocess.py images)")

    scenarios = run_rule_scenarios()
    report["scenarios"] = {"passed": sum(r["passed"] for r in scenarios),
                           "total": len(scenarios), "rows": scenarios}

    (paths.results / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "scenarios"}, indent=2))
    print(f"\nScenario tests: {report['scenarios']['passed']}/{report['scenarios']['total']} passed")
    for r in scenarios:
        status = "PASS" if r["passed"] else "FAIL"
        print(f"  {status}  {r['name']:<42} expected={r['expected']:<6} got={r['actual']}")


if __name__ == "__main__":
    main()
