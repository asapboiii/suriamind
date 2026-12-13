"""Step 1 — verify the environment before you build anything.

    python scripts/00_check_env.py
"""
import importlib
import sys

from suriamind.config import get_paths, get_settings

PACKAGES = ["pandas", "numpy", "sklearn", "prophet", "fastapi", "uvicorn", "PIL",
            "langgraph", "langchain_openai", "ultralytics", "dotenv", "requests"]


def mark(ok: bool) -> str:
    return "✓" if ok else "✗"


def main() -> int:
    problems = 0
    print(f"Python {sys.version.split()[0]}  {mark(sys.version_info >= (3, 10))} (need 3.10+)")
    print("\nPackages")
    for name in PACKAGES:
        try:
            importlib.import_module(name)
            print(f"  {mark(True)} {name}")
        except Exception:
            print(f"  {mark(False)} {name}   ← pip install -r requirements.txt")
            problems += 1

    s, p = get_settings(), get_paths()
    print("\nConfiguration (.env)")
    print(f"  {mark(s.llm_enabled)} DEEPSEEK_API_KEY   (needed for the LLM agent)")
    print(f"  {mark(s.telegram_enabled)} Telegram token/chat  (optional: alerts are logged if missing)")
    from suriamind.services.users import any_users
    has_account = any_users()
    hint = "" if has_account else "    (create one: python scripts/10_create_user.py)"
    print(f"  {mark(has_account)} Dashboard account{hint}")

    print("\nData and models")
    checks = {
        "Kaggle generation CSV": p.data_raw / "Plant_1_Generation_Data.csv",
        "NASA POWER CSV": p.data_raw / "nasa_power_raw.csv",
        "Panel images": p.data_raw / "panel_images",
        "Merged dataset": p.data_processed / "merged_hourly.csv",
        "Prophet model": p.models / "prophet_model.json",
        "Isolation Forest": p.models / "anomaly_model.joblib",
        "Vision model": p.models / "panel_fault.pt",
    }
    for label, path in checks.items():
        print(f"  {mark(path.exists())} {label:<24} {path.relative_to(p.root)}")
    print("\n(✗ in the last two sections just means 'not done yet' — follow the guide in order.)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
