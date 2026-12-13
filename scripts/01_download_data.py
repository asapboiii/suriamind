"""Step 4 — download the public datasets.

    python scripts/01_download_data.py nasa            # NASA POWER (match the Kaggle dates!)
    python scripts/01_download_data.py weather         # live Open-Meteo snapshot
    python scripts/01_download_data.py consumption     # data.gov.my
    python scripts/01_download_data.py all

The two Kaggle datasets are downloaded manually (see docs/DEVELOPMENT_GUIDE.md).
"""
import argparse

from suriamind.data import download
from suriamind.logging_config import setup_logging


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("what", choices=["nasa", "weather", "consumption", "all"])
    ap.add_argument("--start", default="20200515", help="NASA start YYYYMMDD (Kaggle data: 15 May 2020)")
    ap.add_argument("--end", default="20200617", help="NASA end YYYYMMDD (Kaggle data: 17 Jun 2020)")
    a = ap.parse_args()
    if a.what in ("nasa", "all"):
        download.download_nasa_power(a.start, a.end)
    if a.what in ("weather", "all"):
        download.download_live_weather()
    if a.what in ("consumption", "all"):
        download.download_consumption()


if __name__ == "__main__":
    main()
