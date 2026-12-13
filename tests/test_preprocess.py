import numpy as np
import pandas as pd
import pytest

from suriamind.data import preprocess as pp
from suriamind.data.synthetic import make_synthetic_hourly, make_toy_panel_images


def _write_kaggle(path):
    times = pd.date_range("2020-05-15", periods=48 * 4, freq="15min")
    rows = []
    for t in times:
        sun = max(0, np.sin((t.hour + t.minute / 60 - 6) / 12 * np.pi))
        for key in ("inv1", "inv2"):
            rows.append({"DATE_TIME": t.strftime("%d-%m-%Y %H:%M"), "PLANT_ID": 1,
                         "SOURCE_KEY": key, "DC_POWER": 1000 * sun, "AC_POWER": 950 * sun})
    pd.DataFrame(rows).to_csv(path, index=False)


def _write_nasa(path, start="2020-05-15", hours=48):
    lines = ["-BEGIN HEADER-", "NASA/POWER", "-END HEADER-",
             "YEAR,MO,DY,HR,ALLSKY_SFC_SW_DWN,T2M,RH2M,PRECTOTCORR,CLRSKY_SFC_SW_DWN"]
    for t in pd.date_range(start, periods=hours, freq="h"):
        sun = max(0, np.sin((t.hour - 6) / 12 * np.pi))
        irr = -999 if (t.day == 15 and t.hour == 12) else 800 * sun * 0.8
        lines.append(f"{t.year},{t.month},{t.day},{t.hour},{irr},27,85,0,{900 * sun}")
    path.write_text("\n".join(lines))


def test_full_tabular_pipeline(tmp_path):
    k, n, out = tmp_path / "k.csv", tmp_path / "n.csv", tmp_path / "merged.csv"
    _write_kaggle(k)
    _write_nasa(n)
    df = pp.build_merged_dataset(k, n, out)
    assert out.exists() and len(df) == 48
    assert df["irradiance_wm2"].isna().sum() == 0          # the -999 was interpolated
    assert df["ac_power_kw"].max() <= 5.0 + 1e-9             # scaled to a 5 kWp household
    assert df["cloud_factor"].between(0, 1).all()


def test_merge_with_no_overlap_gives_clear_error(tmp_path):
    k, n = tmp_path / "k.csv", tmp_path / "n.csv"
    _write_kaggle(k)
    _write_nasa(n, start="2021-01-01")
    with pytest.raises(ValueError, match="do not overlap"):
        pp.build_merged_dataset(k, n, tmp_path / "m.csv")


def test_split_is_chronological_with_no_leakage():
    df = make_synthetic_hourly(10)
    train, test = pp.chronological_split(df, 0.8)
    assert len(train) + len(test) == len(df)
    assert train["datetime"].max() < test["datetime"].min()


def test_dataset_summary_reports_sample_size():
    s = pp.dataset_summary(make_synthetic_hourly(10))
    assert s["rows"] == 240 and s["train_rows"] == 192 and s["test_rows"] == 48


def test_image_split(tmp_path):
    make_toy_panel_images(tmp_path / "raw", per_class=10)
    counts = pp.split_image_dataset(tmp_path / "raw", tmp_path / "out")
    assert set(counts) == {"clean", "dust", "bird_droppings", "physical_damage", "shading"}
    assert all(c["train"] == 8 and c["val"] == 2 for c in counts.values())
    assert (tmp_path / "out" / "val" / "dust").is_dir()
