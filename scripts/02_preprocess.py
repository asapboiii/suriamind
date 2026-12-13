"""Step 5 — clean, merge and split the data.

    python scripts/02_preprocess.py tabular     # Kaggle + NASA → data/processed/merged_hourly.csv
    python scripts/02_preprocess.py images      # panel images → train/val folders
    python scripts/02_preprocess.py all
"""
import argparse
import json

from suriamind.config import get_paths
from suriamind.data.preprocess import build_merged_dataset, dataset_summary, split_image_dataset
from suriamind.logging_config import setup_logging


def main() -> None:
    setup_logging()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("what", choices=["tabular", "images", "all"])
    a = ap.parse_args()
    paths = get_paths()
    if a.what in ("tabular", "all"):
        df = build_merged_dataset()
        summary = dataset_summary(df)
        print("\nDataset size (quote these numbers in your report):")
        print(json.dumps(summary, indent=2))
        (paths.results / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    if a.what in ("images", "all"):
        counts = split_image_dataset(paths.data_raw / "panel_images", paths.data_processed / "panel_images")
        print("\nImage counts per class:")
        print(json.dumps(counts, indent=2))
        (paths.results / "image_counts.json").write_text(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
