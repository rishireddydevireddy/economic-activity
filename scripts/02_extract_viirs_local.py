"""Extract county-level VIIRS luminosity indicators from local EOG Annual VNL GeoTIFFs."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.windows import from_bounds
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import CONUS_BBOX, PROCESSED_DIR, RAW_DIR
from src.ntl_features import extract_pixel_stats


def infer_year_from_filename(path: Path) -> int:
    """Extract a 4-digit year (e.g. 2019) from a VIIRS GeoTIFF filename."""
    match = re.search(r"(20[1-2][0-9])", path.name)
    if not match:
        raise ValueError(f"Could not infer year from filename: {path.name}")
    return int(match.group(1))


def extract_for_raster(
    raster_path: Path, counties: gpd.GeoDataFrame, year: int
) -> pd.DataFrame:
    """Clip raster to CONUS, rasterize county IDs once, and compute zonal luminosity features."""
    with rasterio.open(raster_path) as src:
        window = from_bounds(*CONUS_BBOX, transform=src.transform)
        win_transform = src.window_transform(window)
        band = src.read(1, window=window)
        nodata = src.nodata

    if nodata is not None:
        band = np.where(band == nodata, np.nan, band)

    shapes = ((geom, idx) for idx, geom in enumerate(counties.geometry))
    label_grid = rasterize(
        shapes=shapes,
        out_shape=band.shape,
        transform=win_transform,
        fill=-1,
        dtype=np.int32,
        all_touched=False,
    )

    valid_mask = label_grid >= 0
    valid_labels = label_grid[valid_mask]
    valid_pixels = band[valid_mask]

    order = np.argsort(valid_labels, kind="mergesort")
    sorted_labels = valid_labels[order]
    sorted_pixels = valid_pixels[order]

    unique_ids, split_idx = np.unique(sorted_labels, return_index=True)
    grouped_pixels = np.split(sorted_pixels, split_idx[1:])
    pixel_lookup = dict(zip(unique_ids.tolist(), grouped_pixels))

    rows = []
    for idx, row in tqdm(
        counties.iterrows(), total=len(counties), desc=f"VIIRS {year}", leave=False
    ):
        px = pixel_lookup.get(idx, np.empty(0, dtype=np.float64))
        stats = extract_pixel_stats(px, area_km2=float(row["area_km2"]))
        stats["fips"] = row["GEOID"]
        stats["year"] = year
        rows.append(stats)

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--viirs-dir",
        type=Path,
        default=RAW_DIR / "viirs",
        help="Directory containing unzipped EOG annual VNL .tif files",
    )
    parser.add_argument(
        "--counties",
        type=Path,
        default=PROCESSED_DIR / "us_counties_conus.geojson",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROCESSED_DIR / "viirs_county_features.csv",
    )
    args = parser.parse_args()

    if not args.counties.exists():
        raise FileNotFoundError(
            f"Counties GeoJSON missing at {args.counties}. Run 01_fetch_bea_and_boundaries.py first."
        )

    tif_files = sorted(args.viirs_dir.glob("*.tif"))
    if not tif_files:
        raise FileNotFoundError(
            f"No .tif files found in {args.viirs_dir}. Download/unzip EOG VNL GeoTIFFs or use GEE."
        )

    counties = gpd.read_file(args.counties).to_crs("EPSG:4326").reset_index(drop=True)
    frames = []
    for tif in tif_files:
        year = infer_year_from_filename(tif)
        print(f"[extract] Processing {tif.name} (year={year})")
        frames.append(extract_for_raster(tif, counties, year))

    out_df = pd.concat(frames, ignore_index=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output, index=False)
    print(f"[save] {len(out_df)} county-year VIIRS rows -> {args.output}")


if __name__ == "__main__":
    main()
