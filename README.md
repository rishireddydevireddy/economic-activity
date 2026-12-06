# Estimating Regional Economic Activity from VIIRS Night-Time Lights (USA PoC)

An end-to-end proof-of-concept pipeline demonstrating how **NOAA VIIRS night-time light (NTL)** indicators predict **official US County GDP** (Bureau of Economic Analysis `CAGDP2`) across **3,049 contiguous US (CONUS) counties/cities (2019–2021)**, and evaluating the strength, temporal stability, and spatial/sectoral heterogeneity of the light–GDP relationship.

## Project Structure

```text
├── gee/
│   └── extract_viirs_us_counties.js   # Cloud extraction via Google Earth Engine
├── scripts/
│   ├── 01_fetch_bea_and_boundaries.py # Downloads BEA County GDP + Census boundaries
│   ├── 02_extract_viirs_local.py      # Alternative: extract features from local VIIRS GeoTIFFs
│   └── 03_train_and_analyze.py        # Models, grouped/temporal CV, heterogeneity & figures
├── src/
│   ├── config.py                      # Paths, URLs, CONUS bounds, feature definitions
│   └── ntl_features.py                # Shared luminosity & Gini feature computations
├── tests/
│   └── test_smoke.py                  # Unit & synthetic end-to-end smoke tests
├── data/                              # Raw downloads & processed county-year tables
├── outputs/                           # Evaluation CSVs & generated figures
├── requirements.txt
└── README.md
```

## Data Sources & Extracted Features

* **Satellite Night-Time Lights:** NOAA/EOG VIIRS Day/Night Band Annual Composites V2.1 (`NOAA/VIIRS/DNB/ANNUAL_V21`, `average_masked` band, ~464 m resolution) for **2019–2021**.
* **Regional Economic Activity:** US Bureau of Economic Analysis (`CAGDP2`) County GDP in current dollars, including Agriculture and Manufacturing shares and BEA Region classifications.
* **Administrative Boundaries:** US Census Bureau 2022 Cartographic Boundary Counties (`cb_2022_us_county_20m.zip`), filtered to CONUS and projected to `EPSG:5070` for equal-area density calculations.
* **Luminosity Features:** `sum_radiance`, `mean_radiance`, `std_radiance`, `max_radiance`, `p90_radiance`, `radiance_density`, brightness thresholds (`lit_frac_gt1`, `lit_frac_gt5`, `lit_frac_gt10`), `cv_radiance`, `concentration_ratio` (and `gini_radiance` when extracted from local GeoTIFFs).

---

## Reproducing the Pipeline

### 1. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 2. Fetch Official US County GDP & Boundaries
Downloads BEA `CAGDP2.zip` and US Census County boundaries, producing `data/processed/bea_county_gdp.csv` and `data/processed/us_counties_conus.geojson`:
```powershell
python scripts/01_fetch_bea_and_boundaries.py --years 2019 2020 2021
```

### 3. Extract VIIRS Night-Time Light Features (Option A or B)

* **Option A (Fastest — Google Earth Engine):**
  1. Open [Google Earth Engine Code Editor](https://code.earthengine.google.com/) and paste [gee/extract_viirs_us_counties.js](gee/extract_viirs_us_counties.js).
  2. Click **Run** (verifies county count, prints a 1-county sample row, and previews the 2021 US VIIRS layer).
  3. Open the **Tasks** tab (top-right), click **Run** on `us_county_viirs_features`, download the exported CSV from Google Drive, and save it to `data/processed/viirs_county_features.csv`.

* **Option B (Local GeoTIFFs):**
  1. Download and unzip the 2019–2021 `average_masked` GeoTIFFs from the [EOG VNL Portal](https://eogdata.mines.edu/products/vnl/) into `data/raw/viirs/`.
  2. Run:
     ```powershell
     python scripts/02_extract_viirs_local.py
     ```

### 4. Train Models & Run Heterogeneity Analysis
Merges VIIRS features with BEA County GDP (`9,147` county-year rows across `3,049` counties), evaluates models using **5-Fold State-Grouped CV** and **2021 Temporal Holdout**, and runs heterogeneity analyses:
```powershell
python scripts/03_train_and_analyze.py
```

### 5. Smoke Tests
```powershell
python tests/test_smoke.py
```

---

## Observed Results (US CONUS Counties, 2019–2021)

### Predictive Performance (`outputs/model_metrics.csv`)

| Model | Validation Split | Observations | $R^2$ (log GDP) | RMSE (log) | MAPE (USD %) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `OLS_Log_SOL_Baseline` | 5-Fold State-Grouped CV | 9,147 | 0.872 | 0.580 | 50.7% |
| `Ridge_Full_NTL` | 5-Fold State-Grouped CV | 9,147 | 0.890 | 0.539 | 44.7% |
| `HistGBR_Full_NTL` | 5-Fold State-Grouped CV | 9,147 | 0.900 | 0.514 | 41.8% |
| `OLS_Log_SOL_Baseline` | Temporal Holdout (2021) | 3,049 | 0.877 | 0.565 | 41.6% |
| `Ridge_Full_NTL` | Temporal Holdout (2021) | 3,049 | 0.896 | 0.521 | 37.5% |
| `HistGBR_Full_NTL` | Temporal Holdout (2021) | 3,049 | 0.932 | 0.420 | 29.7% |

### Key Findings on Stability & Heterogeneity
* **Year-to-Year Stability (`outputs/stability_by_year.csv`):** Global SOL-to-GDP elasticity ($\beta$) remains steady across 2019 (`1.095`, $R^2 = 0.873$), 2020 (`1.101`, $R^2 = 0.872$), and 2021 (`1.096`, $R^2 = 0.880$).
* **Regional Heterogeneity (`outputs/heterogeneity_by_region.csv`):** Elasticity varies from **1.180** (Mideast) and **1.169** (Southeast) down to **0.973** (Southwest) and **0.986** (Plains). A single global model systematically under-predicts high-value service/tech regions (**New England** mean residual `+0.954`, **Far West** `+0.661`, **Mideast** `+0.626`) and over-predicts **Southwest** (`-0.277`) and **Southeast** (`-0.172`).
* **Economic Structure & Urban Density (`outputs/heterogeneity_by_sector.csv`, `outputs/heterogeneity_by_density.csv`):** **Manufacturing-Oriented** ($\beta = 1.112$) and **Services/Mixed** ($\beta = 1.108$) counties show higher light-to-GDP elasticities than **Agriculture-Heavy** counties ($\beta = 0.927$). Similarly, **Dense Urban Q4** counties ($\beta = 1.187$) exhibit steeper elasticities than **Rural/Dark Q1** counties ($\beta = 0.931$).

---

## Generated Outputs
* `outputs/model_metrics.csv` — Model accuracy ($R^2$, RMSE, MAPE) across grouped CV and temporal holdout
* `outputs/heterogeneity_by_region.csv` — Elasticity ($\beta$), within-region $R^2$, and residual bias across BEA regions
* `outputs/heterogeneity_by_sector.csv` — Elasticity across Agriculture-Heavy, Manufacturing-Oriented, and Services/Mixed counties
* `outputs/heterogeneity_by_density.csv` — Elasticity across quartiles of radiance density (Rural/Dark to Dense Urban)
* `outputs/stability_by_year.csv` — Annual elasticity and $R^2$ stability (2019–2021)
* `outputs/figures/01_log_sol_vs_gdp.png` — Log-Log scatter of Sum of Radiance vs. County GDP (2021)
* `outputs/figures/02_model_comparison.png` — Out-of-sample $R^2$ comparison across models
* `outputs/figures/03_us_residuals_map.png` — CONUS county choropleth map of spatial prediction residuals (2021)
* `outputs/figures/04_heterogeneity_analysis.png` — Elasticity differences by BEA region and economic structure

## References
1. Henderson, J. V., Storeygard, A., & Weil, D. N. (2012). Measuring Economic Growth from Outer Space. *American Economic Review*, 102(2), 994–1028.
2. Chen, X., & Nordhaus, W. D. (2011). Using Luminosity Data as a Proxy for Economic Statistics. *PNAS*, 108(21), 8589–8594.
3. Bruederle, A., & Hodler, R. (2018). Nighttime Lights as a Proxy for Human Development at the Local Level. *PLOS ONE*, 13(9).
