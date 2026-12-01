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
    compute_yield_variance,
    load_processed_tables,
)

st.set_page_config(page_title="Yield & Production | Vertical Farm Command Centre", page_icon="🌿", layout="wide")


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

    st.title("Yield & Production Performance")
    st.caption("Batch-level yield realization, cycle time adherence, and room/crop output variances (2025)")

    if df.empty:
        st.warning("No production batches match the active global filters.")
        st.stop()

    # Local drill-down filter
    col_f1, col_f2 = st.columns([1, 3])
    with col_f1:
        yield_threshold = st.slider("Flag Batches Below Yield (%)", min_value=75.0, max_value=98.0, value=90.0, step=0.5)

    total_planned = float(df["planned_output_kg"].sum())
    total_actual = float(df["actual_output_kg"].sum())
    avg_yield = float(df["yield_pct"].mean())
    avg_cycle_var = float(df["cycle_time_variance_days"].mean())
    flagged_batches = int((df["yield_pct"] < yield_threshold).sum())

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Planned Output", f"{total_planned:,.0f} kg")
    m2.metric("Actual Saleable Output", f"{total_actual:,.0f} kg", f"{total_actual - total_planned:+,.0f} kg")
    m3.metric("Mean Batch Yield", f"{avg_yield:.2f}%", f"{avg_yield - 95.0:+.2f} pts vs 95%")
    m4.metric("Cycle Time Variance", f"{avg_cycle_var:+.2f} days", delta_color="inverse")
    m5.metric("Underperforming Batches", f"{flagged_batches} / {len(df)}", f"Below {yield_threshold:.1f}%")

    st.divider()

    c1, c2 = st.columns(2)
    with c1:
        room_var = compute_yield_variance(df, group_cols=["room", "technology_type"])
        fig_room = px.bar(
            room_var,
            x="room",
            y="actual_yield_pct_weighted",
            color="technology_type",
            text="actual_yield_pct_weighted",
            title="Weighted Yield (%) by Grow Room",
            labels={"room": "Grow Room", "actual_yield_pct_weighted": "Weighted Yield (%)"},
        )
        fig_room.add_hline(y=95.0, line_dash="dash", annotation_text="Target 95%")
        fig_room.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        st.plotly_chart(fig_room, use_container_width=True)

    with c2:
        crop_var = compute_yield_variance(df, group_cols=["crop"])
        fig_crop = go.Figure()
        fig_crop.add_trace(go.Bar(x=crop_var["crop"], y=crop_var["planned_output_kg"], name="Planned (kg)"))
        fig_crop.add_trace(go.Bar(x=crop_var["crop"], y=crop_var["actual_output_kg"], name="Actual Saleable (kg)"))
        fig_crop.update_layout(
            barmode="group",
            title="Planned vs. Actual Saleable Output by Crop (kg)",
            xaxis_title="Crop",
            yaxis_title="Kilograms (kg)",
        )
        st.plotly_chart(fig_crop, use_container_width=True)

    st.subheader("Cycle Time Distribution by Crop & Grow Room")
    fig_box = px.box(
        df,
        x="crop",
        y="cycle_time_variance_days",
        color="room",
        title="Cycle Time Variance (Actual minus Standard Days)",
        labels={"crop": "Crop", "cycle_time_variance_days": "Cycle Variance (Days)"},
    )
    fig_box.add_hline(y=0.0, line_dash="dot")
    st.plotly_chart(fig_box, use_container_width=True)

    st.subheader(f"Batch Exception Register (Yield Below {yield_threshold:.1f}%)")
    exceptions = (
        df[df["yield_pct"] < yield_threshold][
            [
                "batch_id",
                "harvest_date",
                "room",
                "crop",
                "shift",
                "planned_output_kg",
                "actual_output_kg",
                "yield_pct",
                "cycle_time_variance_days",
                "downtime_hours",
                "lost_revenue_from_yield_gap_aed",
            ]
        ]
        .sort_values("yield_pct", ascending=True)
    )
    st.dataframe(exceptions, use_container_width=True, hide_index=True)

    st.divider()
    st.caption("Developed by Aklilu Abera | Operations & Supply Chain Data Analyst")


if __name__ == "__main__":
    main()