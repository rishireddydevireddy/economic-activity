"""Train NTL-to-GDP models, run grouped/temporal CV, and evaluate regional heterogeneity."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_percentage_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import FIGURES_DIR, OUTPUT_DIR, PROCESSED_DIR


def prepare_dataset(gdp_path: Path, viirs_path: Path) -> pd.DataFrame:
    """Merge BEA county GDP with VIIRS luminosity indicators and build model features."""
    gdp = pd.read_csv(gdp_path, dtype={"fips": str, "STATEFP": str})
    viirs = pd.read_csv(viirs_path, dtype={"fips": str})

    gdp["fips"] = gdp["fips"].astype(str).str.zfill(5)
    viirs["fips"] = viirs["fips"].astype(str).str.zfill(5)

    # Avoid duplicating area_km2 if both files carry it
    if "area_km2" in viirs.columns and "area_km2" in gdp.columns:
        viirs = viirs.drop(columns=["area_km2"])

    df = gdp.merge(viirs, on=["fips", "year"], how="inner")
    df = df[(df["gdp_usd_millions"] > 0) & (df["sum_radiance"] > 0)].copy()

    df["state_fips"] = df["fips"].str[:2]
    df["log_gdp"] = np.log(df["gdp_usd_millions"])
    df["log_sum_radiance"] = np.log1p(df["sum_radiance"])
    df["log_mean_radiance"] = np.log1p(df["mean_radiance"])
    df["log_radiance_density"] = np.log1p(df["radiance_density"])
    df["log_area_km2"] = np.log1p(df["area_km2"])
    df["cv_radiance"] = df["std_radiance"] / (df["mean_radiance"] + 1e-6)
    df["concentration_ratio"] = df["p90_radiance"] / (df["mean_radiance"] + 1e-6)

    # Classify county economic structure from BEA industry shares
    ag_q75 = df["ag_share"].quantile(0.75)
    mfg_q75 = df["mfg_share"].quantile(0.75)
    df["sector_profile"] = np.select(
        [df["ag_share"] >= ag_q75, df["mfg_share"] >= mfg_q75],
        ["Agriculture-Heavy", "Manufacturing-Oriented"],
        default="Services / Mixed",
    )

    df["density_tier"] = pd.qcut(
        df["radiance_density"],
        q=4,
        labels=["Q1 (Rural/Dark)", "Q2", "Q3", "Q4 (Dense Urban)"],
    )
    return df.reset_index(drop=True)


def get_feature_sets(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return baseline SOL feature list and full luminosity feature list."""
    baseline_cols = ["log_sum_radiance"]
    candidate_full = [
        "log_sum_radiance",
        "log_mean_radiance",
        "log_radiance_density",
        "log_area_km2",
        "std_radiance",
        "max_radiance",
        "p90_radiance",
        "cv_radiance",
        "concentration_ratio",
        "gini_radiance",
        "lit_frac_gt1",
        "lit_frac_gt5",
        "lit_frac_gt10",
    ]
    full_cols = [c for c in candidate_full if c in df.columns]
    return baseline_cols, full_cols


def evaluate_models(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run state-grouped CV and temporal holdout across baseline and full NTL models."""
    baseline_cols, full_cols = get_feature_sets(df)
    model_specs = {
        "OLS_Log_SOL_Baseline": (
            baseline_cols,
            make_pipeline(SimpleImputer(strategy="median"), LinearRegression()),
        ),
        "Ridge_Full_NTL": (
            full_cols,
            make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 25))),
        ),
        "HistGBR_Full_NTL": (
            full_cols,
            HistGradientBoostingRegressor(max_depth=5, learning_rate=0.06, max_iter=250, random_state=42),
        ),
    }

    y = df["log_gdp"].to_numpy()
    groups = df["state_fips"].to_numpy()
    n_splits = min(5, df["state_fips"].nunique())
    gkf = GroupKFold(n_splits=n_splits)

    metrics_rows = []
    oof_preds = pd.DataFrame({"fips": df["fips"], "year": df["year"]})

    for name, (cols, estimator) in model_specs.items():
        X = df[cols]
        oof = np.empty_like(y, dtype=float)
        for train_idx, test_idx in gkf.split(X, y, groups):
            est = clone(estimator)
            est.fit(X.iloc[train_idx], y[train_idx])
            oof[test_idx] = est.predict(X.iloc[test_idx])

        oof_preds[f"pred_{name}"] = oof
        metrics_rows.append(
            _score_predictions(name, f"{n_splits}-Fold State-Grouped CV", y, oof)
        )

        # Temporal holdout if multiple years are present
        years = sorted(df["year"].unique())
        if len(years) >= 2:
            last_year = years[-1]
            tr_mask = df["year"] < last_year
            te_mask = df["year"] == last_year
            est = clone(estimator)
            est.fit(X.loc[tr_mask], y[tr_mask])
            pred_t = est.predict(X.loc[te_mask])
            metrics_rows.append(
                _score_predictions(name, f"Temporal Holdout ({last_year})", y[te_mask], pred_t)
            )

    return pd.DataFrame(metrics_rows), oof_preds


def _score_predictions(
    model_name: str, split_name: str, y_true_log: np.ndarray, y_pred_log: np.ndarray
) -> dict[str, object]:
    """Compute log-space R2/RMSE and USD-space MAPE."""
    y_true_usd = np.exp(y_true_log)
    y_pred_usd = np.exp(y_pred_log)
    return {
        "model": model_name,
        "split": split_name,
        "n_obs": int(len(y_true_log)),
        "r2_log": float(r2_score(y_true_log, y_pred_log)),
        "rmse_log": float(root_mean_squared_error(y_true_log, y_pred_log)),
        "mape_usd_pct": float(mean_absolute_percentage_error(y_true_usd, y_pred_usd) * 100.0),
    }


def compute_subgroup_heterogeneity(
    df: pd.DataFrame, group_col: str, pred_col: str = "pred_OLS_Log_SOL_Baseline"
) -> pd.DataFrame:
    """Estimate subgroup SOL elasticity (beta), R2, and mean residual bias."""
    rows = []
    for group_val, sub in df.groupby(group_col, observed=True):
        if len(sub) < 10:
            continue
        x = sub["log_sum_radiance"].to_numpy()
        y = sub["log_gdp"].to_numpy()
        slope, intercept = np.polyfit(x, y, 1)
        r2_within = r2_score(y, slope * x + intercept)
        resid = y - sub[pred_col].to_numpy()
        rows.append(
            {
                group_col: str(group_val),
                "n_obs": int(len(sub)),
                "sol_elasticity_beta": float(slope),
                "within_r2": float(r2_within),
                "mean_residual_log": float(np.mean(resid)),
                "rmse_log": float(np.sqrt(np.mean(resid**2))),
            }
        )
    return pd.DataFrame(rows).sort_values("sol_elasticity_beta", ascending=False)


def generate_figures(
    df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    region_het: pd.DataFrame,
    sector_het: pd.DataFrame,
    counties_geojson: Path | None,
    figures_dir: Path = FIGURES_DIR,
) -> None:
    """Create 4 summary charts (scatter, model metrics, US map, heterogeneity)."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    latest_year = int(df["year"].max())
    sub = df[df["year"] == latest_year].copy()

    # 1. Log-Log Scatter (Sum of Lights vs County GDP)
    fig, ax = plt.subplots(figsize=(8.5, 6))
    ax.scatter(
        sub["log_sum_radiance"],
        sub["log_gdp"],
        alpha=0.35,
        s=18,
        color="#2563eb",
        edgecolors="none",
    )
    slope, intercept = np.polyfit(sub["log_sum_radiance"], sub["log_gdp"], 1)
    xs = np.linspace(sub["log_sum_radiance"].min(), sub["log_sum_radiance"].max(), 100)
    ax.plot(xs, slope * xs + intercept, color="#dc2626", lw=2, label=f"OLS slope β = {slope:.2f}")

    top_cities = sub.nlargest(6, "gdp_usd_millions")
    for _, row in top_cities.iterrows():
        ax.annotate(
            row.get("NAME", row["fips"]),
            (row["log_sum_radiance"], row["log_gdp"]),
            fontsize=8,
            xytext=(4, 4),
            textcoords="offset points",
        )
    ax.set_xlabel("log(1 + Sum of Radiance)")
    ax.set_ylabel("log(County GDP in USD Millions)")
    ax.set_title(f"VIIRS Night-Time Lights vs. Official US County GDP ({latest_year})")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures_dir / "01_log_sol_vs_gdp.png", dpi=180)
    plt.close(fig)

    # 2. Model Comparison (State-Grouped CV R2)
    cv_df = metrics_df[metrics_df["split"].str.contains("Grouped CV")].copy()
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bars = ax.bar(cv_df["model"], cv_df["r2_log"], color=["#64748b", "#0284c7", "#059669"])
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_ylim(0, min(1.05, cv_df["r2_log"].max() + 0.12))
    ax.set_ylabel("Out-of-Sample R² (log GDP)")
    ax.set_title("Model Comparison (5-Fold State-Grouped CV)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures_dir / "02_model_comparison.png", dpi=180)
    plt.close(fig)

    # 3. Heterogeneity by BEA Region & Economic Sector
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].barh(region_het["bea_region"], region_het["sol_elasticity_beta"], color="#0284c7")
    axes[0].set_title("Elasticity (β) by BEA Region")
    axes[0].set_xlabel("OLS Slope β: d log(GDP) / d log(SOL)")
    axes[0].grid(axis="x", alpha=0.25)

    axes[1].barh(sector_het["sector_profile"], sector_het["sol_elasticity_beta"], color="#d97706")
    axes[1].set_title("Elasticity (β) by County Economic Structure")
    axes[1].set_xlabel("OLS Slope β: d log(GDP) / d log(SOL)")
    axes[1].grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures_dir / "04_heterogeneity_analysis.png", dpi=180)
    plt.close(fig)

    # 4. US County Residual Map (requires geopandas + counties geojson)
    if counties_geojson and counties_geojson.exists():
        import geopandas as gpd

        geo = gpd.read_file(counties_geojson)
        geo["fips"] = geo["GEOID"].astype(str).str.zfill(5)
        sub["residual_best"] = sub["log_gdp"] - sub["pred_HistGBR_Full_NTL"]
        merged_geo = geo.merge(sub[["fips", "residual_best"]], on="fips", how="left").to_crs("EPSG:5070")

        fig, ax = plt.subplots(figsize=(11, 6.5))
        merged_geo.plot(
            column="residual_best",
            cmap="RdBu_r",
            vmin=-1.2,
            vmax=1.2,
            linewidth=0.05,
            edgecolor="#94a3b8",
            missing_kwds={"color": "#e2e8f0"},
            legend=True,
            legend_kwds={"label": "log(Actual GDP) - log(Predicted GDP)", "shrink": 0.6},
            ax=ax,
        )
        ax.set_axis_off()
        ax.set_title(f"Spatial Residuals Across CONUS Counties ({latest_year})")
        fig.tight_layout()
        fig.savefig(figures_dir / "03_us_residuals_map.png", dpi=200)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gdp", type=Path, default=PROCESSED_DIR / "bea_county_gdp.csv")
    parser.add_argument("--viirs", type=Path, default=PROCESSED_DIR / "viirs_county_features.csv")
    parser.add_argument(
        "--counties", type=Path, default=PROCESSED_DIR / "us_counties_conus.geojson"
    )
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    out_dir = args.output_dir
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = prepare_dataset(args.gdp, args.viirs)
    print(f"[data] Merged {len(df)} county-year rows across {df['fips'].nunique()} US counties")

    metrics_df, oof_preds = evaluate_models(df)
    df = df.merge(oof_preds, on=["fips", "year"], how="left")

    region_het = compute_subgroup_heterogeneity(df, "bea_region")
    sector_het = compute_subgroup_heterogeneity(df, "sector_profile")
    density_het = compute_subgroup_heterogeneity(df, "density_tier")
    yearly_het = compute_subgroup_heterogeneity(df, "year")

    metrics_df.to_csv(out_dir / "model_metrics.csv", index=False)
    region_het.to_csv(out_dir / "heterogeneity_by_region.csv", index=False)
    sector_het.to_csv(out_dir / "heterogeneity_by_sector.csv", index=False)
    density_het.to_csv(out_dir / "heterogeneity_by_density.csv", index=False)
    yearly_het.to_csv(out_dir / "stability_by_year.csv", index=False)

    generate_figures(df, metrics_df, region_het, sector_het, args.counties, fig_dir)

    print("\n=== Model Performance ===")
    print(metrics_df.to_string(index=False))
    print("\n=== Heterogeneity by BEA Region ===")
    print(region_het.to_string(index=False))
    print("\n=== Heterogeneity by Economic Sector ===")
    print(sector_het.to_string(index=False))
    print(f"\n[done] Saved tables & figures to {out_dir}")


if __name__ == "__main__":
    main()
