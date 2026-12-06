"""Smoke tests for NTL feature calculations and the modeling/heterogeneity pipeline."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.ntl_features import compute_gini, extract_pixel_stats


def test_ntl_features() -> None:
    assert np.isnan(compute_gini(np.array([])))
    assert compute_gini(np.array([0.0, 0.0, 0.0])) == 0.0
    assert compute_gini(np.array([5.0, 5.0, 5.0])) == 0.0
    skewed_gini = compute_gini(np.array([0.0, 0.0, 0.0, 100.0]))
    assert 0.7 < skewed_gini <= 1.0

    stats = extract_pixel_stats(np.array([0.0, 2.0, 6.0, 12.0]), area_km2=100.0)
    assert stats["pixel_count"] == 4
    assert stats["sum_radiance"] == 20.0
    assert stats["lit_frac_gt1"] == 0.75
    assert stats["lit_frac_gt5"] == 0.50
    assert stats["lit_frac_gt10"] == 0.25


def run_end_to_end_smoke() -> None:
    test_ntl_features()

    rng = np.random.default_rng(42)
    n_counties = 120
    states = [f"{(i % 10) + 1:02d}" for i in range(n_counties)]
    fips_list = [f"{states[i]}{i:03d}" for i in range(n_counties)]
    regions = ["Mideast", "Southeast", "Plains", "Far West"]

    gdp_rows = []
    viirs_rows = []
    for year in (2020, 2021):
        for i, fips in enumerate(fips_list):
            area = float(rng.uniform(200.0, 3000.0))
            sum_rad = float(rng.lognormal(mean=6.0, sigma=1.2))
            mean_rad = sum_rad / (area / 0.25)
            gdp = float(np.exp(2.0 + 0.85 * np.log1p(sum_rad) + rng.normal(0, 0.25)))
            gdp_rows.append(
                {
                    "fips": fips,
                    "geo_name": f"County {i}",
                    "year": year,
                    "gdp_thousands": gdp * 1000.0,
                    "ag_gdp_thousands": gdp * 1000.0 * float(rng.uniform(0.01, 0.25)),
                    "mfg_gdp_thousands": gdp * 1000.0 * float(rng.uniform(0.05, 0.30)),
                    "gdp_usd_millions": gdp,
                    "ag_share": float(rng.uniform(0.01, 0.25)),
                    "mfg_share": float(rng.uniform(0.05, 0.30)),
                    "bea_region": regions[i % len(regions)],
                    "STATEFP": states[i],
                    "NAME": f"County {i}",
                    "area_km2": area,
                }
            )
            viirs_rows.append(
                {
                    "fips": fips,
                    "year": year,
                    "sum_radiance": sum_rad,
                    "mean_radiance": mean_rad,
                    "std_radiance": mean_rad * 1.4,
                    "max_radiance": mean_rad * 8.0,
                    "p90_radiance": mean_rad * 2.5,
                    "gini_radiance": float(rng.uniform(0.2, 0.85)),
                    "lit_frac_gt1": float(rng.uniform(0.05, 0.9)),
                    "lit_frac_gt5": float(rng.uniform(0.01, 0.6)),
                    "lit_frac_gt10": float(rng.uniform(0.0, 0.3)),
                    "area_km2": area,
                    "radiance_density": sum_rad / area,
                }
            )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        gdp_csv = tmp_path / "gdp.csv"
        viirs_csv = tmp_path / "viirs.csv"
        pd.DataFrame(gdp_rows).to_csv(gdp_csv, index=False)
        pd.DataFrame(viirs_rows).to_csv(viirs_csv, index=False)

        cmd = [
            sys.executable,
            "scripts/03_train_and_analyze.py",
            "--gdp",
            str(gdp_csv),
            "--viirs",
            str(viirs_csv),
            "--counties",
            str(tmp_path / "nonexistent.geojson"),
            "--output-dir",
            str(tmp_path / "outputs"),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        assert "=== Model Performance ===" in res.stdout
        assert "=== Heterogeneity by BEA Region ===" in res.stdout
        print(res.stdout)


if __name__ == "__main__":
    run_end_to_end_smoke()
    print("ALL SMOKE TESTS PASSED")
