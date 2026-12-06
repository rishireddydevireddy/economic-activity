"""Download and harmonize official US BEA County GDP (CAGDP2) and Census boundaries."""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (
    BEA_CAGDP2_URL,
    BEA_REGIONS,
    CENSUS_COUNTY_20M_URL,
    DEFAULT_YEARS,
    NON_CONUS_STATE_FIPS,
    PROCESSED_DIR,
    RAW_DIR,
)


def download_file(url: str, dest: Path, chunk_size: int = 1 << 16) -> Path:
    """Download a remote file with streaming progress if not already cached."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[cache] Using existing {dest}")
        return dest

    print(f"[download] Fetching {url} -> {dest}")
    resp = requests.get(url, stream=True, timeout=120)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))
    with open(dest, "wb") as fh, tqdm(
        total=total, unit="B", unit_scale=True, desc=dest.name
    ) as pbar:
        for chunk in resp.iter_content(chunk_size=chunk_size):
            if chunk:
                fh.write(chunk)
                pbar.update(len(chunk))
    return dest


def load_conus_counties(zip_path: Path) -> gpd.GeoDataFrame:
    """Load Census county polygons for CONUS and compute Albers Equal-Area km^2."""
    gdf = gpd.read_file(f"zip://{zip_path}")
    gdf["STATEFP"] = gdf["STATEFP"].astype(str).str.zfill(2)
    gdf["GEOID"] = gdf["GEOID"].astype(str).str.zfill(5)

    conus = gdf[~gdf["STATEFP"].isin(NON_CONUS_STATE_FIPS)].copy()
    conus_albers = conus.to_crs("EPSG:5070")
    conus["area_km2"] = conus_albers.geometry.area / 1e6

    keep_cols = ["GEOID", "STATEFP", "NAME", "STUSPS", "STATE_NAME", "area_km2", "geometry"]
    available = [c for c in keep_cols if c in conus.columns]
    return conus[available].to_crs("EPSG:4326").reset_index(drop=True)


def _find_cagdp2_csv(zip_path: Path) -> str:
    """Locate the ALL_AREAS CSV inside CAGDP2.zip regardless of release year."""
    with zipfile.ZipFile(zip_path) as zf:
        candidates = [
            name
            for name in zf.namelist()
            if name.upper().startswith("CAGDP2__ALL_AREAS") and name.lower().endswith(".csv")
        ]
        if not candidates:
            candidates = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not candidates:
            raise FileNotFoundError(f"No CSV file found inside {zip_path}")
        return candidates[0]


def parse_bea_cagdp2(
    zip_path: Path, valid_fips: set[str], years: list[int]
) -> pd.DataFrame:
    """Parse BEA CAGDP2 county GDP and sectoral shares into a long county-year table."""
    csv_name = _find_cagdp2_csv(zip_path)
    print(f"[parse] Reading {csv_name} from {zip_path.name}")
    with zipfile.ZipFile(zip_path) as zf, zf.open(csv_name) as raw_csv:
        df = pd.read_csv(raw_csv, dtype=str, encoding="cp1252", low_memory=False)

    df["fips"] = df["GeoFIPS"].astype(str).str.strip().str.strip('"').str.zfill(5)
    df = df[df["fips"].isin(valid_fips)].copy()
    df["LineCode"] = pd.to_numeric(df["LineCode"], errors="coerce")
    df["Region"] = pd.to_numeric(df["Region"], errors="coerce")

    year_cols = [str(y) for y in years if str(y) in df.columns]
    if not year_cols:
        raise ValueError(f"None of requested years {years} found in BEA columns: {list(df.columns)}")

    for col in year_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # LineCode 1: All industry total (thousands of current dollars)
    # LineCode 3: Agriculture, forestry, fishing and hunting
    # LineCode 12: Manufacturing (verified fallback via Description if code shifts)
    total_df = df[df["LineCode"] == 1][["fips", "GeoName", "Region"] + year_cols].copy()
    ag_df = df[df["LineCode"] == 3][["fips"] + year_cols].copy()
    mfg_mask = df["Description"].astype(str).str.strip().str.lower() == "manufacturing"
    mfg_df = df[mfg_mask][["fips"] + year_cols].copy()

    def _melt(frame: pd.DataFrame, value_name: str, id_vars: list[str]) -> pd.DataFrame:
        melted = frame.melt(id_vars=id_vars, value_vars=year_cols, var_name="year", value_name=value_name)
        melted["year"] = melted["year"].astype(int)
        return melted

    panel = _melt(total_df, "gdp_thousands", ["fips", "GeoName", "Region"])
    panel = panel.merge(_melt(ag_df, "ag_gdp_thousands", ["fips"]), on=["fips", "year"], how="left")
    panel = panel.merge(_melt(mfg_df, "mfg_gdp_thousands", ["fips"]), on=["fips", "year"], how="left")

    panel["gdp_usd_millions"] = panel["gdp_thousands"] / 1000.0
    panel["ag_share"] = np.where(
        panel["gdp_thousands"] > 0, panel["ag_gdp_thousands"] / panel["gdp_thousands"], np.nan
    )
    panel["mfg_share"] = np.where(
        panel["gdp_thousands"] > 0, panel["mfg_gdp_thousands"] / panel["gdp_thousands"], np.nan
    )
    panel["bea_region"] = panel["Region"].map(BEA_REGIONS).fillna("Other")
    panel = panel.rename(columns={"GeoName": "geo_name"}).drop(columns=["Region"])
    return panel.dropna(subset=["gdp_usd_millions"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--years", type=int, nargs="+", default=DEFAULT_YEARS)
    args = parser.parse_args()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    county_zip = download_file(CENSUS_COUNTY_20M_URL, RAW_DIR / "cb_2022_us_county_20m.zip")
    bea_zip = download_file(BEA_CAGDP2_URL, RAW_DIR / "CAGDP2.zip")

    counties = load_conus_counties(county_zip)
    counties_out = PROCESSED_DIR / "us_counties_conus.geojson"
    counties.to_file(counties_out, driver="GeoJSON")
    print(f"[save] {len(counties)} CONUS counties -> {counties_out}")

    gdp_panel = parse_bea_cagdp2(bea_zip, set(counties["GEOID"]), args.years)
    gdp_panel = gdp_panel.merge(
        counties[["GEOID", "STATEFP", "NAME", "area_km2"]].rename(columns={"GEOID": "fips"}),
        on="fips",
        how="left",
    )
    gdp_out = PROCESSED_DIR / "bea_county_gdp.csv"
    gdp_panel.to_csv(gdp_out, index=False)
    print(f"[save] {len(gdp_panel)} county-year GDP rows -> {gdp_out}")


if __name__ == "__main__":
    main()
