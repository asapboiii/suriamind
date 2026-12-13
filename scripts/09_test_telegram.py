"""Check that Telegram alerts reach your phone before running the simulation.

    python scripts/09_test_telegram.py
"""
import sys

from suriamind.alerts.telegram import send_text
from suriamind.alerts.templates import connected
from suriamind.config import get_settings
from suriamind.logging_config import setup_logging


def main() -> int:
    setup_logging()
    s = get_settings()
    if not s.telegram_enabled:
        print("✗ TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID are not set in .env (see the guide, Step 9b).")
        return 1
    ok = send_text(connected())
    print("✓ Sent — check your phone." if ok else
          "✗ Not delivered. Did you press Start in your bot's chat? Is the token/chat id correct?")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
