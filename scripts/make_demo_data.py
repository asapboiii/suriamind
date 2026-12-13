"""OPTIONAL — create synthetic data so you can run the whole pipeline today.

    python scripts/make_demo_data.py

Writes data/processed/merged_hourly.csv (synthetic) and toy images in
data/raw/panel_images. Use it to learn the workflow and to test; NEVER report
numbers from demo data in your thesis.
"""
from suriamind.config import get_paths
from suriamind.data.preprocess import DEMO_MARKER
from suriamind.data.synthetic import make_synthetic_hourly, make_toy_panel_images


def main() -> None:
    paths = get_paths()
    paths.ensure()
    out = paths.data_processed / "merged_hourly.csv"
    make_synthetic_hourly(days=60).to_csv(out, index=False)
    (paths.data_processed / DEMO_MARKER).write_text("synthetic demo data — do not report results\n")
    make_toy_panel_images(paths.data_raw / "panel_images")
    print(f"Wrote {out}\nWrote toy images → {paths.data_raw / 'panel_images'}")
    print("⚠  DEMO DATA — for testing only. Do not report results from it.")


if __name__ == "__main__":
    main()
