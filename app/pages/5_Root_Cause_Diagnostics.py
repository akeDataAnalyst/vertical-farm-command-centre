from __future__ import annotations

import sys
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics import (
    build_enriched_production_df,
    compute_pareto_losses,
    compute_root_cause_correlations,
    load_processed_tables,
)

st.set_page_config(page_title="Root-Cause Diagnostics | Vertical Farm Command Centre", page_icon="🔬", layout="wide")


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

    st.title("Root-Cause & Driver Diagnostics")
    st.caption("Statistical relationship between climate drift, equipment downtime, waste, and yield/cycle variances (2025)")

    if df.empty:
        st.warning("No batch records match the active global filters.")
        st.stop()

    target_choice = st.selectbox(
        "Select Target Performance Metric for Correlation Analysis",
        options=["yield_pct", "cycle_time_variance_days", "total_waste_rate_pct", "cost_per_kg_aed"],
        index=0,
    )

    corr_df = compute_root_cause_correlations(df, target_col=target_choice)

    col1, col2 = st.columns([1.1, 1.3])
    with col1:
        st.subheader(f"Driver Correlations with `{target_choice}`")
        if not corr_df.empty:
            fig_corr = px.bar(
                corr_df.sort_values("pearson_r"),
                x="pearson_r",
                y="driver",
                orientation="h",
                color="pearson_r",
                color_continuous_scale="RdBu",
                color_continuous_midpoint=0.0,
                title=f"Pearson Correlation (r) vs. {target_choice}",
                labels={"pearson_r": "Pearson r", "driver": "Driver"},
            )
            st.plotly_chart(fig_corr, use_container_width=True)
            st.dataframe(corr_df, use_container_width=True, hide_index=True)
        else:
            st.info("Insufficient non-null variation for correlation calculation.")

    with col2:
        st.subheader("Environment vs. Yield Scatter")
        x_driver = st.selectbox(
            "Scatter X-Axis Driver",
            options=["temperature_c", "humidity_pct", "downtime_hours", "energy_intensity_kwh_per_kg", "ec_ms_cm"],
            index=0,
        )
        fig_scat = px.scatter(
            df,
            x=x_driver,
            y="yield_pct",
            color="room",
            size="downtime_hours",
            hover_data=["batch_id", "crop", "uae_season", "cost_per_kg_aed"],
            title=f"Batch Yield (%) vs. {x_driver}",
            labels={x_driver: x_driver, "yield_pct": "Yield (%)"},
        )
        st.plotly_chart(fig_scat, use_container_width=True)

    st.divider()

    st.subheader("Equipment & Utility Downtime Breakdown")
    valid_batches = set(df["batch_id"].unique())
    dt_df = tables["fact_downtime"][tables["fact_downtime"]["batch_id"].isin(valid_batches)].merge(
        tables["dim_grow_room"][["room_id", "room"]], on="room_id", how="left"
    )

    if not dt_df.empty:
        pareto_dt = compute_pareto_losses(dt_df, "reason", "downtime_hours")
        d_col1, d_col2 = st.columns(2)
        with d_col1:
            fig_dt = px.bar(
                pareto_dt,
                x="reason",
                y="downtime_hours",
                text="downtime_hours",
                title="Total Downtime Hours by Root Cause",
                labels={"reason": "Downtime Cause", "downtime_hours": "Hours"},
            )
            fig_dt.update_traces(texttemplate="%{text:.1f}h", textposition="outside")
            st.plotly_chart(fig_dt, use_container_width=True)
        with d_col2:
            st.dataframe(pareto_dt, use_container_width=True, hide_index=True)
    else:
        st.info("No downtime events recorded for the selected filters.")

    st.divider()
    st.caption("Developed by Aklilu Abera | Operations & Supply Chain Data Analyst")


if __name__ == "__main__":
    main()