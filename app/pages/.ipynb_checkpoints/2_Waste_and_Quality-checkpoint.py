from __future__ import annotations

import sys
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics import (
    build_enriched_production_df,
    compute_pareto_losses,
    load_processed_tables,
)

st.set_page_config(page_title="Waste & Quality | Vertical Farm Command Centre", page_icon="♻️", layout="wide")


@st.cache_data
def load_data():
    tables = load_processed_tables(PROJECT_ROOT / "data" / "processed")
    enriched = build_enriched_production_df(tables)
    return tables, enriched


def apply_global_filters(df: pd.DataFrame) -> pd.DataFrame:
    filters = st.session_state.get("filters", {})
    seasons = filters.get("seasons") or sorted(df["uae_season"].dropna().unique().tolist())
    quarters = filters.get("quarters") or sorted(df["quarter"].dropna().unique().tolist())
    rooms = filters.get("rooms") or sorted(df["room"].dropna().unique().tolist())
    crops = filters.get("crops") or sorted(df["crop"].dropna().unique().tolist())

    return df[
        df["uae_season"].isin(seasons)
        & df["quarter"].isin(quarters)
        & df["room"].isin(rooms)
        & df["crop"].isin(crops)
    ].copy()


def main() -> None:
    tables, enriched = load_data()
    df = apply_global_filters(enriched)

    st.title("Waste & Quality Diagnostics")
    st.caption("Pareto loss concentration, harvest trim vs. spoilage breakdown, and quality defect drivers (2025)")

    if df.empty:
        st.warning("No batch records match the active global filters.")
        st.stop()

    valid_batches = set(df["batch_id"].unique())
    waste_df = tables["fact_waste"][tables["fact_waste"]["batch_id"].isin(valid_batches)].merge(
        tables["dim_grow_room"][["room_id", "room"]], on="room_id", how="left"
    ).merge(
        tables["dim_crop"][["crop_id", "crop"]], on="crop_id", how="left"
    )
    quality_df = tables["fact_quality"][tables["fact_quality"]["batch_id"].isin(valid_batches)].merge(
        tables["dim_grow_room"][["room_id", "room"]], on="room_id", how="left"
    ).merge(
        tables["dim_crop"][["crop_id", "crop"]], on="crop_id", how="left"
    )

    gross_kg = float(df["gross_harvest_kg"].sum())
    waste_kg = float(df["waste_qty_kg"].sum())
    reject_kg = float(df["rejected_qty_kg"].sum())
    total_loss_kg = waste_kg + reject_kg
    total_waste_cost = float(df["waste_cost_aed"].sum())

    total_waste_rate = (total_loss_kg / max(gross_kg, 0.01)) * 100.0
    reject_rate = (reject_kg / max(gross_kg, 0.01)) * 100.0

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Waste & Rejects", f"{total_loss_kg:,.1f} kg")
    k2.metric("Total Waste Rate", f"{total_waste_rate:.2f}%", f"{total_waste_rate - 5.0:+.2f} pts vs 5%", delta_color="inverse")
    k3.metric("Quality Reject Rate", f"{reject_rate:.2f}%", f"{reject_rate - 2.5:+.2f} pts vs 2.5%", delta_color="inverse")
    k4.metric("Trim & Spoilage Qty", f"{waste_kg:,.1f} kg")
    k5.metric("Direct Waste Cost", f"AED {total_waste_cost:,.2f}", delta_color="inverse")

    st.divider()

    pareto_reason = compute_pareto_losses(waste_df, "reason", "waste_cost_aed")
    pareto_defects = compute_pareto_losses(quality_df, "defect_type", "rejected_qty_kg")

    col1, col2 = st.columns(2)

    with col1:
        fig_p1 = go.Figure()
        fig_p1.add_trace(
            go.Bar(x=pareto_reason["reason"], y=pareto_reason["waste_cost_aed"], name="Waste Cost (AED)")
        )
        fig_p1.add_trace(
            go.Scatter(
                x=pareto_reason["reason"],
                y=pareto_reason["cumulative_share_pct"],
                name="Cumulative %",
                yaxis="y2",
                mode="lines+markers",
            )
        )
        fig_p1.update_layout(
            title="Pareto: Waste Cost (AED) by Root Reason",
            yaxis=dict(title="Waste Cost (AED)"),
            yaxis2=dict(title="Cumulative Share (%)", overlaying="y", side="right", range=[0, 105]),
        )
        st.plotly_chart(fig_p1, use_container_width=True)

    with col2:
        fig_p2 = go.Figure()
        fig_p2.add_trace(
            go.Bar(x=pareto_defects["defect_type"], y=pareto_defects["rejected_qty_kg"], name="Rejected Qty (kg)")
        )
        fig_p2.add_trace(
            go.Scatter(
                x=pareto_defects["defect_type"],
                y=pareto_defects["cumulative_share_pct"],
                name="Cumulative %",
                yaxis="y2",
                mode="lines+markers",
            )
        )
        fig_p2.update_layout(
            title="Pareto: Quality Rejects (kg) by Defect Type",
            yaxis=dict(title="Rejected Quantity (kg)"),
            yaxis2=dict(title="Cumulative Share (%)", overlaying="y", side="right", range=[0, 105]),
        )
        st.plotly_chart(fig_p2, use_container_width=True)

    st.subheader("Room x Crop Total Waste Rate (%) Heatmap")
    heat_df = (
        df.groupby(["room", "crop"], as_index=False)
        .agg(gross_harvest_kg=("gross_harvest_kg", "sum"), total_loss_kg=("total_loss_kg", "sum"))
    )
    heat_df["waste_rate_pct"] = ((heat_df["total_loss_kg"] / heat_df["gross_harvest_kg"].clip(lower=0.01)) * 100.0).round(2)
    pivot_heat = heat_df.pivot(index="room", columns="crop", values="waste_rate_pct").fillna(0.0)

    fig_heat = px.imshow(
        pivot_heat,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="YlOrRd",
        title="Total Waste & Reject Rate (%) by Grow Room and Crop",
        labels=dict(x="Crop", y="Grow Room", color="Waste Rate (%)"),
    )
    st.plotly_chart(fig_heat, use_container_width=True)

    st.subheader("Pareto Loss Summary Table")
    st.dataframe(pareto_reason, use_container_width=True, hide_index=True)

    st.divider()
    st.caption("Developed by Aklilu Abera | Operations & Supply Chain Data Analyst")


if __name__ == "__main__":
    main()