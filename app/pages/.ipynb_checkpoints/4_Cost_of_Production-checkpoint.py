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
    decompose_cost_per_kg,
    load_processed_tables,
)

st.set_page_config(page_title="Cost of Production | Vertical Farm Command Centre", page_icon="💰", layout="wide")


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
    _, enriched = load_data()
    df = apply_global_filters(enriched)

    st.title("Cost of Production & Unit Economics (AED)")
    st.caption("Unit cost decomposition (AED/kg), cost variance vs. standard, and energy intensity diagnostics (2025)")

    if df.empty:
        st.warning("No batch records match the active global filters.")
        st.stop()

    total_cost_aed = float(df["total_cost_aed"].sum())
    std_cost_aed = float(df["standard_total_cost_aed"].sum())
    cost_var_aed = float(df["cost_variance_aed"].sum())
    actual_kg = float(df["actual_output_kg"].sum())
    total_kwh = float(df["kwh_consumed"].sum())

    unit_cost_aed = total_cost_aed / max(actual_kg, 0.01)
    std_unit_cost_aed = std_cost_aed / max(actual_kg, 0.01)
    energy_intensity = total_kwh / max(actual_kg, 0.01)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Actual Unit Cost", f"AED {unit_cost_aed:.2f}/kg", f"AED {unit_cost_aed - std_unit_cost_aed:+.2f}/kg vs std", delta_color="inverse")
    c2.metric("Standard Unit Cost", f"AED {std_unit_cost_aed:.2f}/kg")
    c3.metric("Total Production Cost", f"AED {total_cost_aed:,.0f}")
    c4.metric("Cost Variance vs. Std", f"AED {cost_var_aed:+,.0f}", delta_color="inverse")
    c5.metric("Energy Intensity", f"{energy_intensity:.2f} kWh/kg", f"{energy_intensity - 11.0:+.2f} vs 11.0 target", delta_color="inverse")

    st.divider()

    room_decomp = decompose_cost_per_kg(df, group_cols=["room"]).sort_values("actual_cost_per_kg_aed", ascending=False)
    crop_decomp = decompose_cost_per_kg(df, group_cols=["crop"]).sort_values("actual_cost_per_kg_aed", ascending=False)

    col1, col2 = st.columns(2)
    with col1:
        comp_melted = room_decomp.melt(
            id_vars=["room"],
            value_vars=["material_aed_per_kg", "labour_aed_per_kg", "energy_aed_per_kg", "overhead_aed_per_kg"],
            var_name="cost_element",
            value_name="aed_per_kg",
        )
        fig_stack = px.bar(
            comp_melted,
            x="room",
            y="aed_per_kg",
            color="cost_element",
            barmode="stack",
            title="Unit Cost Structure (AED/kg) by Grow Room",
            labels={"room": "Grow Room", "aed_per_kg": "AED / kg", "cost_element": "Cost Element"},
        )
        st.plotly_chart(fig_stack, use_container_width=True)

    with col2:
        fig_crop_cost = px.bar(
            crop_decomp,
            x="crop",
            y=["actual_cost_per_kg_aed", "standard_cost_per_kg_aed"],
            barmode="group",
            title="Actual vs. Standard Unit Cost (AED/kg) by Crop",
            labels={"value": "AED / kg", "crop": "Crop", "variable": "Cost Basis"},
        )
        st.plotly_chart(fig_crop_cost, use_container_width=True)

    monthly_cost = (
        df.groupby(["month", "month_name"], as_index=False)
        .agg(
            actual_output_kg=("actual_output_kg", "sum"),
            total_cost_aed=("total_cost_aed", "sum"),
            standard_total_cost_aed=("standard_total_cost_aed", "sum"),
            kwh_consumed=("kwh_consumed", "sum"),
        )
        .sort_values("month")
    )
    monthly_cost["actual_cost_per_kg_aed"] = (
        monthly_cost["total_cost_aed"] / monthly_cost["actual_output_kg"].clip(lower=0.01)
    ).round(2)
    monthly_cost["energy_intensity_kwh_per_kg"] = (
        monthly_cost["kwh_consumed"] / monthly_cost["actual_output_kg"].clip(lower=0.01)
    ).round(2)

    fig_combo = go.Figure()
    fig_combo.add_trace(
        go.Bar(x=monthly_cost["month_name"], y=monthly_cost["actual_cost_per_kg_aed"], name="Actual Cost (AED/kg)")
    )
    fig_combo.add_trace(
        go.Scatter(
            x=monthly_cost["month_name"],
            y=monthly_cost["energy_intensity_kwh_per_kg"],
            name="Energy Intensity (kWh/kg)",
            yaxis="y2",
            mode="lines+markers",
        )
    )
    fig_combo.update_layout(
        title="Monthly Unit Cost (AED/kg) vs. Energy Intensity (kWh/kg)",
        yaxis=dict(title="Cost per kg (AED)"),
        yaxis2=dict(title="Energy Intensity (kWh/kg)", overlaying="y", side="right"),
    )
    st.plotly_chart(fig_combo, use_container_width=True)

    st.subheader("Room Cost Decomposition Table (AED)")
    st.dataframe(room_decomp, use_container_width=True, hide_index=True)

    st.divider()
    st.caption("Developed by Aklilu Abera | Operations & Supply Chain Data Analyst")


if __name__ == "__main__":
    main()