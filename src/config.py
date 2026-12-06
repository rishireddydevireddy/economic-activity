"""Shared configuration, paths, and US regional mappings for the NTL-GDP PoC."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUT_DIR = ROOT_DIR / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"

# Official open data endpoints (no auth required)
BEA_CAGDP2_URL = "https://apps.bea.gov/regional/zip/CAGDP2.zip"
CENSUS_COUNTY_20M_URL = "https://www2.census.gov/geo/tiger/GENZ2022/shp/cb_2022_us_county_20m.zip"

# Target years matching NOAA VIIRS V2.1 (2013-2021) and recent BEA GDP
DEFAULT_YEARS = [2019, 2020, 2021]

# Contiguous US (CONUS) state FIPS codes (excludes AK=02, HI=15, territories > 56)
NON_CONUS_STATE_FIPS = {"02", "15", "60", "66", "69", "72", "78"}

# CONUS bounding box in EPSG:4326 (lon_min, lat_min, lon_max, lat_max)
CONUS_BBOX = (-125.0, 24.0, -66.5, 49.6)

# Radiance brightness thresholds (nW / cm^2 / sr) for lit-area share features
RADIANCE_THRESHOLDS = (1.0, 5.0, 10.0)

# BEA Region codes reported in CAGDP2
BEA_REGIONS = {
    1: "New England",
    2: "Mideast",
    3: "Great Lakes",
    4: "Plains",
    5: "Southeast",
    6: "Southwest",
    7: "Rocky Mountain",
    8: "Far West",
}

NTL_FEATURE_COLS = [
    "sum_radiance",
    "mean_radiance",
    "std_radiance",
    "max_radiance",
    "p90_radiance",
    "gini_radiance",
    "lit_frac_gt1",
    "lit_frac_gt5",
    "lit_frac_gt10",
    "area_km2",
    "radiance_density",
]
