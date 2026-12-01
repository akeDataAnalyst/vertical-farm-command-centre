from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def load_processed_tables(data_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    """Load reconciled parquet tables from data/processed/."""
    processed_dir = data_dir or (get_project_root() / "data" / "processed")
    if not processed_dir.exists():
        raise FileNotFoundError(f"Processed directory not found: {processed_dir}")

    tables: dict[str, pd.DataFrame] = {}
    for pq_path in sorted(processed_dir.glob("*.parquet")):
        if pq_path.stem.endswith("_reference"):
            continue
        tables[pq_path.stem] = pd.read_parquet(pq_path)

    if not tables:
        raise FileNotFoundError(f"No cleaned *.parquet tables found in {processed_dir}. Run src/reconciler.py first.")
    return tables


def build_enriched_production_df(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Join fact_production with dimensions, waste, quality, environment, and cost tables."""
    prod = tables["fact_production"].copy()
    crops = tables["dim_crop"].copy()
    rooms = tables["dim_grow_room"].copy()
    shifts = tables["dim_shift"].copy()
    dates = tables["dim_date"].copy()

    df = prod.merge(crops, on="crop_id", how="left", suffixes=("", "_crop"))
    df = df.merge(rooms, on="room_id", how="left", suffixes=("", "_room"))
    df = df.merge(shifts, on="shift_id", how="left", suffixes=("", "_shift"))

    date_lookup = dates[["date", "month", "month_name", "quarter", "week_of_year", "uae_season"]].rename(
        columns={"date": "harvest_date"}
    )
    df = df.merge(date_lookup, on="harvest_date", how="left")

    if "fact_waste" in tables:
        waste_agg = (
            tables["fact_waste"]
            .groupby("batch_id", as_index=False)
            .agg(
                waste_qty_kg=("waste_qty_kg", "sum"),
                waste_cost_aed=("waste_cost_aed", "sum"),
                primary_waste_reason=("reason", "first"),
                waste_type=("waste_type", "first"),
            )
        )
        df = df.merge(waste_agg, on="batch_id", how="left")

    if "fact_quality" in tables:
        qual_agg = (
            tables["fact_quality"]
            .groupby("batch_id", as_index=False)
            .agg(
                rejected_qty_kg=("rejected_qty_kg", "sum"),
                reject_rate_pct=("reject_rate_pct", "mean"),
                primary_defect_type=("defect_type", "first"),
            )
        )
        df = df.merge(qual_agg, on="batch_id", how="left")

    if "fact_environment" in tables:
        env_agg = (
            tables["fact_environment"]
            .groupby("batch_id", as_index=False)
            .agg(
                temperature_c=("temperature_c", "mean"),
                humidity_pct=("humidity_pct", "mean"),
                co2_ppm=("co2_ppm", "mean"),
                light_ppfd=("light_ppfd", "mean"),
                ph=("ph", "mean"),
                ec_ms_cm=("ec_ms_cm", "mean"),
                kwh_consumed=("kwh_consumed", "sum"),
            )
        )
        df = df.merge(env_agg, on="batch_id", how="left")

    if "fact_downtime" in tables:
        dt_agg = (
            tables["fact_downtime"]
            .groupby("batch_id", as_index=False)
            .agg(
                downtime_hours=("downtime_hours", "sum"),
                downtime_events=("downtime_id", "count"),
                primary_downtime_reason=("reason", "first"),
            )
        )
        df = df.merge(dt_agg, on="batch_id", how="left")

    if "fact_cost" in tables:
        cost_cols = [
            "batch_id",
            "material_cost_aed",
            "labour_cost_aed",
            "energy_cost_aed",
            "overhead_cost_aed",
            "total_cost_aed",
            "cost_per_kg_aed",
        ]
        avail_cols = [c for c in cost_cols if c in tables["fact_cost"].columns]
        df = df.merge(tables["fact_cost"][avail_cols], on="batch_id", how="left")

    for col in ["waste_qty_kg", "waste_cost_aed", "rejected_qty_kg", "downtime_hours", "downtime_events", "kwh_consumed"]:
        if col in df.columns:
            df[col] = df[col].fillna(0.0)

    df["output_variance_kg"] = (df["actual_output_kg"] - df["planned_output_kg"]).round(2)
    df["output_vs_plan_pct"] = (
        (df["actual_output_kg"] / df["planned_output_kg"].clip(lower=0.01)) * 100.0
    ).round(2)
    df["yield_gap_kg_vs_target"] = (df["actual_output_kg"] - df["target_potential_kg"]).round(2)
    df["cycle_time_variance_days"] = (df["actual_cycle_days"] - df["standard_cycle_days"]).round(1)
    df["total_loss_kg"] = (df["waste_qty_kg"] + df["rejected_qty_kg"]).round(2)
    df["total_waste_rate_pct"] = (
        (df["total_loss_kg"] / df["gross_harvest_kg"].clip(lower=0.01)) * 100.0
    ).round(2)
    df["energy_intensity_kwh_per_kg"] = (
        df["kwh_consumed"] / df["actual_output_kg"].clip(lower=0.01)
    ).round(2)
    df["standard_total_cost_aed"] = (df["actual_output_kg"] * df["standard_cost_per_kg_aed"]).round(2)
    df["cost_variance_aed"] = (df["total_cost_aed"] - df["standard_total_cost_aed"]).round(2)
    df["unit_cost_variance_aed_per_kg"] = (df["cost_per_kg_aed"] - df["standard_cost_per_kg_aed"]).round(2)
    df["lost_revenue_from_yield_gap_aed"] = (
        df["yield_gap_kg_vs_target"].clip(upper=0.0).abs() * df["selling_price_per_kg_aed"]
    ).round(2)

    return df


def compute_yield_variance(enriched_df: pd.DataFrame, group_cols: list[str] | None = None) -> pd.DataFrame:
    """Compute volume, planned output, actual output, yield %, and cycle variances."""
    if not group_cols:
        group_cols = ["room", "crop"]

    grouped = (
        enriched_df.groupby(group_cols, dropna=False, as_index=False)
        .agg(
            batches=("batch_id", "count"),
            planned_output_kg=("planned_output_kg", "sum"),
            target_potential_kg=("target_potential_kg", "sum"),
            gross_harvest_kg=("gross_harvest_kg", "sum"),
            actual_output_kg=("actual_output_kg", "sum"),
            total_loss_kg=("total_loss_kg", "sum"),
            avg_yield_pct=("yield_pct", "mean"),
            avg_cycle_variance_days=("cycle_time_variance_days", "mean"),
            downtime_hours=("downtime_hours", "sum"),
            lost_revenue_aed=("lost_revenue_from_yield_gap_aed", "sum"),
        )
    )

    grouped["output_variance_kg"] = (grouped["actual_output_kg"] - grouped["planned_output_kg"]).round(2)
    grouped["yield_variance_kg_vs_target"] = (grouped["actual_output_kg"] - grouped["target_potential_kg"]).round(2)
    grouped["actual_yield_pct_weighted"] = (
        (grouped["actual_output_kg"] / grouped["target_potential_kg"].clip(lower=0.01)) * 100.0
    ).round(2)
    grouped["plan_attainment_pct"] = (
        (grouped["actual_output_kg"] / grouped["planned_output_kg"].clip(lower=0.01)) * 100.0
    ).round(2)

    for col in ["planned_output_kg", "target_potential_kg", "gross_harvest_kg", "actual_output_kg", "total_loss_kg", "avg_yield_pct", "avg_cycle_variance_days", "downtime_hours", "lost_revenue_aed"]:
        grouped[col] = grouped[col].round(2)

    return grouped.sort_values("yield_variance_kg_vs_target", ascending=True).reset_index(drop=True)


def compute_pareto_losses(
    df: pd.DataFrame,
    category_col: str,
    metric_col: str,
) -> pd.DataFrame:
    """Compute ranked Pareto loss table with share % and cumulative share %."""
    if category_col not in df.columns or metric_col not in df.columns:
        raise ValueError(f"Columns '{category_col}' or '{metric_col}' missing from DataFrame.")

    pareto = (
        df.groupby(category_col, dropna=False, as_index=False)[metric_col]
        .sum()
        .sort_values(metric_col, ascending=False)
        .reset_index(drop=True)
    )
    total_val = float(pareto[metric_col].sum())
    if total_val <= 0:
        pareto["share_pct"] = 0.0
        pareto["cumulative_share_pct"] = 0.0
        return pareto

    pareto["share_pct"] = ((pareto[metric_col] / total_val) * 100.0).round(2)
    pareto["cumulative_share_pct"] = pareto["share_pct"].cumsum().round(2)
    pareto["pareto_rank"] = np.arange(1, len(pareto) + 1)
    pareto["is_vital_few_80"] = pareto["cumulative_share_pct"] <= 80.5
    return pareto


def decompose_cost_per_kg(enriched_df: pd.DataFrame, group_cols: list[str] | None = None) -> pd.DataFrame:
    """Decompose production cost (AED and AED/kg) into material, labour, energy, and overhead."""
    if group_cols:
        agg_df = (
            enriched_df.groupby(group_cols, dropna=False, as_index=False)
            .agg(
                actual_output_kg=("actual_output_kg", "sum"),
                standard_cost_per_kg_aed=("standard_cost_per_kg_aed", "mean"),
                material_cost_aed=("material_cost_aed", "sum"),
                labour_cost_aed=("labour_cost_aed", "sum"),
                energy_cost_aed=("energy_cost_aed", "sum"),
                overhead_cost_aed=("overhead_cost_aed", "sum"),
                total_cost_aed=("total_cost_aed", "sum"),
                cost_variance_aed=("cost_variance_aed", "sum"),
            )
        )
    else:
        agg_df = pd.DataFrame(
            [
                {
                    "actual_output_kg": enriched_df["actual_output_kg"].sum(),
                    "standard_cost_per_kg_aed": enriched_df["standard_cost_per_kg_aed"].mean(),
                    "material_cost_aed": enriched_df["material_cost_aed"].sum(),
                    "labour_cost_aed": enriched_df["labour_cost_aed"].sum(),
                    "energy_cost_aed": enriched_df["energy_cost_aed"].sum(),
                    "overhead_cost_aed": enriched_df["overhead_cost_aed"].sum(),
                    "total_cost_aed": enriched_df["total_cost_aed"].sum(),
                    "cost_variance_aed": enriched_df["cost_variance_aed"].sum(),
                }
            ]
        )

    denom = agg_df["actual_output_kg"].clip(lower=0.01)
    agg_df["material_aed_per_kg"] = (agg_df["material_cost_aed"] / denom).round(2)
    agg_df["labour_aed_per_kg"] = (agg_df["labour_cost_aed"] / denom).round(2)
    agg_df["energy_aed_per_kg"] = (agg_df["energy_cost_aed"] / denom).round(2)
    agg_df["overhead_aed_per_kg"] = (agg_df["overhead_cost_aed"] / denom).round(2)
    agg_df["actual_cost_per_kg_aed"] = (agg_df["total_cost_aed"] / denom).round(2)
    agg_df["unit_cost_variance_aed_per_kg"] = (
        agg_df["actual_cost_per_kg_aed"] - agg_df["standard_cost_per_kg_aed"]
    ).round(2)

    return agg_df


def compute_root_cause_correlations(
    enriched_df: pd.DataFrame,
    target_col: str = "yield_pct",
    driver_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Compute Pearson and Spearman correlations between operational drivers and target KPI."""
    if driver_cols is None:
        driver_cols = [
            "temperature_c",
            "humidity_pct",
            "co2_ppm",
            "ph",
            "ec_ms_cm",
            "downtime_hours",
            "total_waste_rate_pct",
            "cycle_time_variance_days",
            "energy_intensity_kwh_per_kg",
        ]

    rows = []
    target_series = pd.to_numeric(enriched_df[target_col], errors="coerce")

    for col in driver_cols:
        if col not in enriched_df.columns:
            continue
        driver_series = pd.to_numeric(enriched_df[col], errors="coerce")
        valid = pd.DataFrame({"x": driver_series, "y": target_series}).dropna()
        if len(valid) < 5 or valid["x"].nunique() < 2 or valid["y"].nunique() < 2:
            continue

        pearson_r, pearson_p = stats.pearsonr(valid["x"], valid["y"])
        spearman_r, spearman_p = stats.spearmanr(valid["x"], valid["y"])

        rows.append(
            {
                "driver": col,
                "target": target_col,
                "n_batches": int(len(valid)),
                "pearson_r": round(float(pearson_r), 3),
                "pearson_p_value": round(float(pearson_p), 4),
                "spearman_rho": round(float(spearman_r), 3),
                "spearman_p_value": round(float(spearman_p), 4),
                "abs_pearson_r": round(abs(float(pearson_r)), 3),
            }
        )

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("abs_pearson_r", ascending=False).reset_index(drop=True)


def simulate_what_if_scenarios(
    enriched_df: pd.DataFrame,
    labour_df: pd.DataFrame | None = None,
    yield_lift_pct: float = 2.0,
    waste_reduction_pct_pts: float = 1.0,
    overtime_reduction_pct: float = 10.0,
) -> dict[str, float]:
    """Calculate annual and monthly AED savings and recovered kg under operational scenarios."""
    total_actual_kg = float(enriched_df["actual_output_kg"].sum())
    total_gross_kg = float(enriched_df["gross_harvest_kg"].sum())
    total_cost_aed = float(enriched_df["total_cost_aed"].sum())
    weighted_price_aed_per_kg = (
        float((enriched_df["actual_output_kg"] * enriched_df["selling_price_per_kg_aed"]).sum())
        / max(total_actual_kg, 0.01)
    )
    baseline_cost_per_kg = total_cost_aed / max(total_actual_kg, 0.01)

    # 1. Yield improvement impact
    recovered_from_yield_kg = total_actual_kg * (max(yield_lift_pct, 0.0) / 100.0)

    # 2. Waste & reject rate reduction (percentage points off gross harvest)
    recovered_from_waste_kg = total_gross_kg * (max(waste_reduction_pct_pts, 0.0) / 100.0)

    total_recovered_annual_kg = recovered_from_yield_kg + recovered_from_waste_kg
    projected_annual_kg = total_actual_kg + total_recovered_annual_kg
    projected_cost_per_kg = total_cost_aed / max(projected_annual_kg, 0.01)
    unit_cost_reduction_pct = (
        ((baseline_cost_per_kg - projected_cost_per_kg) / max(baseline_cost_per_kg, 0.01)) * 100.0
    )

    # Gross margin uplift on recovered saleable kg (approx 42% baseline margin proxy)
    margin_per_kg_aed = max(weighted_price_aed_per_kg - baseline_cost_per_kg, 4.0)
    annual_margin_uplift_aed = total_recovered_annual_kg * margin_per_kg_aed

    # 3. Overtime reduction savings (estimated at 1.5x standard 28 AED/hr operator overtime rate)
    if labour_df is not None and "overtime_hours" in labour_df.columns:
        annual_ot_hours = float(labour_df["overtime_hours"].sum())
    else:
        annual_ot_hours = 12000.0
    saved_ot_hours = annual_ot_hours * (max(overtime_reduction_pct, 0.0) / 100.0)
    annual_ot_savings_aed = saved_ot_hours * 42.0

    total_annual_value_aed = annual_margin_uplift_aed + annual_ot_savings_aed

    return {
        "baseline_annual_output_kg": round(total_actual_kg, 1),
        "recovered_from_yield_annual_kg": round(recovered_from_yield_kg, 1),
        "recovered_from_waste_annual_kg": round(recovered_from_waste_kg, 1),
        "total_recovered_annual_kg": round(total_recovered_annual_kg, 1),
        "total_recovered_monthly_kg": round(total_recovered_annual_kg / 12.0, 1),
        "baseline_cost_per_kg_aed": round(baseline_cost_per_kg, 2),
        "projected_cost_per_kg_aed": round(projected_cost_per_kg, 2),
        "unit_cost_reduction_pct": round(unit_cost_reduction_pct, 2),
        "annual_margin_uplift_aed": round(annual_margin_uplift_aed, 2),
        "annual_ot_savings_aed": round(annual_ot_savings_aed, 2),
        "total_annual_value_aed": round(total_annual_value_aed, 2),
        "total_monthly_value_aed": round(total_annual_value_aed / 12.0, 2),
    }


if __name__ == "__main__":
    tbls = load_processed_tables()
    enriched = build_enriched_production_df(tbls)
    print("Enriched production rows:", len(enriched))
    print("\nTop Yield Variances:")
    print(compute_yield_variance(enriched, ["room"]).head())
    print("\nWaste Pareto by Reason:")
    print(compute_pareto_losses(tbls["fact_waste"], "reason", "waste_cost_aed"))
    print("\nCost Decomposition (AED/kg):")
    print(decompose_cost_per_kg(enriched))
    print("\nTop Yield Correlations:")
    print(compute_root_cause_correlations(enriched, "yield_pct"))
    print("\nBase Scenario (2% yield, 1 pt waste cut, 10% OT cut):")
    print(simulate_what_if_scenarios(enriched, tbls.get("fact_labour")))