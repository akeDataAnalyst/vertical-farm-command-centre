from __future__ import annotations

import sys
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics import load_processed_tables

st.set_page_config(page_title="Labour Productivity | Vertical Farm Command Centre", page_icon="👷", layout="wide")


@st.cache_data
def load_labour_view():
    tables = load_processed_tables(PROJECT_ROOT / "data" / "processed")
    labour = (
        tables["fact_labour"]
        .merge(tables["dim_shift"], on="shift_id", how="left")
        .merge(tables["dim_grow_room"][["room_id", "room", "zone"]], on="room_id", how="left")
        .merge(
            tables["dim_date"][["date", "month", "month_name", "quarter", "uae_season"]].rename(
                columns={"date": "work_date"}
            ),
            on="work_date",
            how="left",
        )
    )
    return labour


def apply_filters(labour: pd.DataFrame) -> pd.DataFrame:
    filters = st.session_state.get("filters", {})
    seasons = filters.get("seasons") or sorted(labour["uae_season"].dropna().unique().tolist())
    quarters = filters.get("quarters") or sorted(labour["quarter"].dropna().unique().tolist())
    rooms = filters.get("rooms") or sorted(labour["room"].dropna().unique().tolist())

    return labour[
        labour["uae_season"].isin(seasons)
        & labour["quarter"].isin(quarters)
        & labour["room"].isin(rooms)
    ].copy()


def main() -> None:
    labour_all = load_labour_view()
    df = apply_filters(labour_all)

    st.title("Labour Productivity & Shift Efficiency")
    st.caption("Output per labour hour (kg/hr), overtime share, and absenteeism across shifts and grow rooms (2025)")

    if df.empty:
        st.warning("No shift labour records match the active global filters.")
        st.stop()

    shifts = sorted(df["shift"].dropna().unique().tolist())
    selected_shifts = st.multiselect("Filter Shifts", options=shifts, default=shifts)
    df = df[df["shift"].isin(selected_shifts)].copy()

    if df.empty:
        st.warning("Select at least one shift.")
        st.stop()

    planned_hrs = float(df["planned_hours"].sum())
    actual_hrs = float(df["actual_hours"].sum())
    overtime_hrs = float(df["overtime_hours"].sum())
    processed_kg = float(df["processed_output_kg"].sum())
    avg_absent = float(df["absenteeism_rate_pct"].mean())

    prod_kg_hr = processed_kg / max(actual_hrs, 0.01)
    ot_share_pct = (overtime_hrs / max(actual_hrs, 0.01)) * 100.0
    est_ot_premium_aed = overtime_hrs * 42.0  # 1.5x 28 AED/hr standard rate

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Labour Productivity", f"{prod_kg_hr:.2f} kg/hr", f"{prod_kg_hr - 18.5:+.2f} vs 18.5 target")
    c2.metric("Actual Hours Logged", f"{actual_hrs:,.0f} hrs", f"{actual_hrs - planned_hrs:+,.0f} vs planned")
    c3.metric("Overtime Share", f"{ot_share_pct:.1f}%", f"{ot_share_pct - 8.0:+.1f} pts vs 8% target", delta_color="inverse")
    c4.metric("Est. Overtime Cost", f"AED {est_ot_premium_aed:,.0f}", f"{overtime_hrs:,.0f} OT hrs", delta_color="inverse")
    c5.metric("Mean Absenteeism", f"{avg_absent:.2f}%", delta_color="inverse")

    st.divider()

    shift_agg = (
        df.groupby(["shift", "start_time", "end_time"], as_index=False)
        .agg(
            planned_hours=("planned_hours", "sum"),
            actual_hours=("actual_hours", "sum"),
            overtime_hours=("overtime_hours", "sum"),
            processed_output_kg=("processed_output_kg", "sum"),
            absenteeism_rate_pct=("absenteeism_rate_pct", "mean"),
        )
        .sort_values("start_time")
    )
    shift_agg["productivity_kg_hr"] = (
        shift_agg["processed_output_kg"] / shift_agg["actual_hours"].clip(lower=0.1)
    ).round(2)
    shift_agg["overtime_share_pct"] = (
        (shift_agg["overtime_hours"] / shift_agg["actual_hours"].clip(lower=0.1)) * 100.0
    ).round(2)
    shift_agg["absenteeism_rate_pct"] = shift_agg["absenteeism_rate_pct"].round(2)

    col_left, col_right = st.columns(2)
    with col_left:
        fig_prod = px.bar(
            shift_agg,
            x="shift",
            y="productivity_kg_hr",
            color="shift",
            text="productivity_kg_hr",
            title="Labour Productivity (kg / Actual Hour) by Shift",
            labels={"shift": "Shift", "productivity_kg_hr": "Output per Hour (kg/hr)"},
        )
        fig_prod.add_hline(y=18.5, line_dash="dash", annotation_text="Target 18.5 kg/hr")
        fig_prod.update_traces(texttemplate="%{text:.2f}", textposition="outside")
        st.plotly_chart(fig_prod, use_container_width=True)

    with col_right:
        fig_ot = px.bar(
            shift_agg,
            x="shift",
            y="overtime_share_pct",
            color="shift",
            text="overtime_share_pct",
            title="Overtime Share (% of Actual Hours) by Shift",
            labels={"shift": "Shift", "overtime_share_pct": "Overtime Share (%)"},
        )
        fig_ot.add_hline(y=8.0, line_dash="dash", annotation_text="Target 8.0%")
        fig_ot.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        st.plotly_chart(fig_ot, use_container_width=True)

    st.subheader("Monthly Shift Productivity Trend (kg / Hour)")
    monthly_shift = (
        df.groupby(["month", "month_name", "shift"], as_index=False)
        .agg(processed_output_kg=("processed_output_kg", "sum"), actual_hours=("actual_hours", "sum"))
        .sort_values("month")
    )
    monthly_shift["productivity_kg_hr"] = (
        monthly_shift["processed_output_kg"] / monthly_shift["actual_hours"].clip(lower=0.1)
    ).round(2)

    fig_trend = px.line(
        monthly_shift,
        x="month_name",
        y="productivity_kg_hr",
        color="shift",
        markers=True,
        title="2025 Monthly Labour Productivity by Shift",
        labels={"month_name": "Month", "productivity_kg_hr": "kg / Hour", "shift": "Shift"},
    )
    st.plotly_chart(fig_trend, use_container_width=True)

    st.subheader("Shift & Room Operational Breakdown")
    room_shift = (
        df.groupby(["room", "shift"], as_index=False)
        .agg(
            planned_hours=("planned_hours", "sum"),
            actual_hours=("actual_hours", "sum"),
            overtime_hours=("overtime_hours", "sum"),
            processed_output_kg=("processed_output_kg", "sum"),
        )
    )
    room_shift["productivity_kg_hr"] = (
        room_shift["processed_output_kg"] / room_shift["actual_hours"].clip(lower=0.1)
    ).round(2)
    room_shift["overtime_share_pct"] = (
        (room_shift["overtime_hours"] / room_shift["actual_hours"].clip(lower=0.1)) * 100.0
    ).round(2)
    st.dataframe(room_shift, use_container_width=True, hide_index=True)

    st.divider()
    st.caption("Developed by Aklilu Abera | Operations & Supply Chain Data Analyst")


if __name__ == "__main__":
    main()