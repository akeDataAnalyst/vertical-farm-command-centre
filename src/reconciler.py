from __future__ import annotations

from datetime import datetime
from pathlib import Path
import json
import sqlite3
import numpy as np
import pandas as pd


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _parse_mixed_dates(series: pd.Series) -> pd.Series:
    """Parse mixed YYYY-MM-DD, DD/MM/YYYY, and MM-DD-YYYY strings into YYYY-MM-DD."""
    s = series.astype(str).str.strip()
    result = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")

    iso_mask = s.str.match(r"^\d{4}-\d{2}-\d{2}$", na=False)
    if iso_mask.any():
        result.loc[iso_mask] = pd.to_datetime(s.loc[iso_mask], format="%Y-%m-%d", errors="coerce")

    slash_mask = s.str.match(r"^\d{2}/\d{2}/\d{4}$", na=False)
    if slash_mask.any():
        result.loc[slash_mask] = pd.to_datetime(s.loc[slash_mask], format="%d/%m/%Y", errors="coerce")

    dash_us_mask = s.str.match(r"^\d{2}-\d{2}-\d{4}$", na=False)
    if dash_us_mask.any():
        result.loc[dash_us_mask] = pd.to_datetime(s.loc[dash_us_mask], format="%m-%d-%Y", errors="coerce")

    remaining = result.isna() & s.notna() & (~s.isin(["", "nan", "None", "NaT"]))
    if remaining.any():
        result.loc[remaining] = pd.to_datetime(s.loc[remaining], errors="coerce")

    return result.dt.strftime("%Y-%m-%d")


def _convert_grams_to_kg(df: pd.DataFrame, qty_col: str, unit_col: str, audit_entries: list[dict], table_name: str) -> pd.DataFrame:
    if qty_col not in df.columns or unit_col not in df.columns:
        return df

    df = df.copy()
    unit_clean = df[unit_col].astype(str).str.strip().str.lower()
    gram_mask = unit_clean.isin(["g", "gram", "grams"])
    gram_count = int(gram_mask.sum())

    if gram_count > 0:
        df.loc[gram_mask, qty_col] = pd.to_numeric(df.loc[gram_mask, qty_col], errors="coerce") / 1000.0
        df.loc[gram_mask, qty_col] = df.loc[gram_mask, qty_col].round(3)
        df.loc[gram_mask, unit_col] = "kg"

        audit_entries.append(
            {
                "table_name": table_name,
                "check_type": "unit_standardization",
                "column_name": qty_col,
                "records_affected": gram_count,
                "detail": f"Converted {gram_count} rows from grams ('g') to kilograms ('kg') and normalized '{unit_col}' to 'kg'.",
            }
        )

    df[unit_col] = "kg"
    return df


def reconcile_all_datasets(write_sqlite: bool = True) -> dict[str, pd.DataFrame]:
    root = get_project_root()
    raw_dir = root / "data" / "raw"
    processed_dir = root / "data" / "processed"
    audit_dir = root / "data" / "audit_logs"

    processed_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    raw_files = sorted(raw_dir.glob("*_raw.csv"))
    if not raw_files:
        raise FileNotFoundError(f"No *_raw.csv files found in {raw_dir}. Run src/generator.py first.")

    audit_entries: list[dict] = []
    cleaned_tables: dict[str, pd.DataFrame] = {}

    pk_map = {
        "dim_date": "date_id",
        "dim_crop": "crop_id",
        "dim_grow_room": "room_id",
        "dim_shift": "shift_id",
        "action_tracker": "action_id",
        "fact_production": "batch_id",
        "fact_waste": "waste_id",
        "fact_quality": "quality_id",
        "fact_labour": "labour_id",
        "fact_environment": "env_id",
        "fact_cost": "cost_id",
        "fact_downtime": "downtime_id",
    }

    date_cols_map = {
        "fact_production": ["seeding_date", "harvest_date"],
        "fact_waste": ["harvest_date"],
        "fact_quality": ["inspection_date"],
        "fact_labour": ["work_date"],
        "fact_environment": ["record_date"],
        "fact_cost": ["cost_date"],
        "fact_downtime": ["event_date"],
        "action_tracker": ["due_date"],
    }

    for csv_path in raw_files:
        table_name = csv_path.stem.replace("_raw", "")
        df = pd.read_csv(csv_path)
        initial_rows = len(df)

        # 1. Deduplication
        pk = pk_map.get(table_name)
        exact_dups = int(df.duplicated().sum())
        if exact_dups > 0:
            df = df.drop_duplicates().reset_index(drop=True)
            audit_entries.append(
                {
                    "table_name": table_name,
                    "check_type": "exact_deduplication",
                    "column_name": "ALL",
                    "records_affected": exact_dups,
                    "detail": f"Removed {exact_dups} exact duplicate rows out of {initial_rows}.",
                }
            )

        if pk and pk in df.columns:
            pk_dups = int(df.duplicated(subset=[pk]).sum())
            if pk_dups > 0:
                df = df.drop_duplicates(subset=[pk], keep="first").reset_index(drop=True)
                audit_entries.append(
                    {
                        "table_name": table_name,
                        "check_type": "primary_key_deduplication",
                        "column_name": pk,
                        "records_affected": pk_dups,
                        "detail": f"Removed {pk_dups} duplicate primary key rows on '{pk}'.",
                    }
                )

        # 2. Date format standardization
        for d_col in date_cols_map.get(table_name, []):
            if d_col in df.columns:
                before_vals = df[d_col].astype(str)
                non_iso = int((~before_vals.str.match(r"^\d{4}-\d{2}-\d{2}$", na=False)).sum())
                df[d_col] = _parse_mixed_dates(df[d_col])
                if non_iso > 0:
                    audit_entries.append(
                        {
                            "table_name": table_name,
                            "check_type": "date_standardization",
                            "column_name": d_col,
                            "records_affected": non_iso,
                            "detail": f"Standardized {non_iso} non-ISO date strings in '{d_col}' to YYYY-MM-DD.",
                        }
                    )

        # 3. Unit conversion (grams -> kg)
        if table_name == "fact_waste":
            df = _convert_grams_to_kg(df, "waste_qty_kg", "unit", audit_entries, table_name)
        elif table_name == "fact_production":
            df = _convert_grams_to_kg(df, "actual_output_kg", "output_unit", audit_entries, table_name)

        # 4. Missing value handling
        for col in df.columns:
            null_cnt = int(df[col].isna().sum())
            if null_cnt > 0:
                if pd.api.types.is_numeric_dtype(df[col]):
                    if "room_id" in df.columns:
                        group_medians = df.groupby("room_id")[col].transform("median")
                        fallback_median = df[col].median()
                        df[col] = df[col].fillna(group_medians).fillna(fallback_median).round(2)
                    else:
                        df[col] = df[col].fillna(df[col].median()).round(2)
                    audit_entries.append(
                        {
                            "table_name": table_name,
                            "check_type": "missing_value_imputation",
                            "column_name": col,
                            "records_affected": null_cnt,
                            "detail": f"Imputed {null_cnt} missing numeric values in '{col}' using room/overall median.",
                        }
                    )
                else:
                    df[col] = df[col].fillna("Unknown")
                    audit_entries.append(
                        {
                            "table_name": table_name,
                            "check_type": "missing_value_imputation",
                            "column_name": col,
                            "records_affected": null_cnt,
                            "detail": f"Filled {null_cnt} missing text values in '{col}' with 'Unknown'.",
                        }
                    )

        # Recalculate derived fields where applicable after cleaning
        if table_name == "fact_production" and {"actual_output_kg", "target_potential_kg"}.issubset(df.columns):
            df["yield_pct"] = (
                (pd.to_numeric(df["actual_output_kg"], errors="coerce") / pd.to_numeric(df["target_potential_kg"], errors="coerce").clip(lower=0.01))
                * 100.0
            ).clip(lower=0.0, upper=120.0).round(2)

        if table_name == "fact_labour" and {"processed_output_kg", "actual_hours"}.issubset(df.columns):
            df["output_per_labour_hour_kg"] = (
                pd.to_numeric(df["processed_output_kg"], errors="coerce") / pd.to_numeric(df["actual_hours"], errors="coerce").clip(lower=0.1)
            ).round(2)

        cleaned_tables[table_name] = df
        df.to_parquet(processed_dir / f"{table_name}.parquet", index=False)

    # Mass-balance check between production, waste, and quality
    mass_balance_audit = {}
    if {"fact_production", "fact_waste", "fact_quality"}.issubset(cleaned_tables.keys()):
        p_df = cleaned_tables["fact_production"]
        w_df = cleaned_tables["fact_waste"].groupby("batch_id")["waste_qty_kg"].sum()
        q_df = cleaned_tables["fact_quality"].groupby("batch_id")["rejected_qty_kg"].sum()

        recon = p_df[["batch_id", "gross_harvest_kg", "actual_output_kg"]].copy()
        recon["waste_qty_kg"] = recon["batch_id"].map(w_df).fillna(0.0)
        recon["rejected_qty_kg"] = recon["batch_id"].map(q_df).fillna(0.0)
        recon["accounted_kg"] = (recon["actual_output_kg"] + recon["waste_qty_kg"] + recon["rejected_qty_kg"]).round(2)
        recon["abs_diff_kg"] = (recon["gross_harvest_kg"] - recon["accounted_kg"]).abs().round(3)

        max_diff = float(recon["abs_diff_kg"].max()) if len(recon) > 0 else 0.0
        within_tol = int((recon["abs_diff_kg"] <= 0.05).sum()) if len(recon) > 0 else 0
        mass_balance_audit = {
            "total_batches_checked": int(len(recon)),
            "batches_within_0_05kg_tolerance": within_tol,
            "max_abs_diff_kg": max_diff,
            "reconciled_status": "PASSED" if max_diff <= 0.05 else "REVIEW_NEEDED",
        }

    if write_sqlite and cleaned_tables:
        db_path = processed_dir / "bustanica_ops.db"
        with sqlite3.connect(db_path) as conn:
            for t_name, t_df in cleaned_tables.items():
                t_df.to_sql(t_name, conn, if_exists="replace", index=False)

    audit_df = pd.DataFrame(audit_entries)
    audit_csv_path = audit_dir / "reconciliation_audit.csv"
    audit_df.to_csv(audit_csv_path, index=False)

    summary_payload = {
        "reconciled_at_utc": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tables_reconciled": len(cleaned_tables),
        "total_audit_interventions": len(audit_entries),
        "total_records_adjusted": int(audit_df["records_affected"].sum()) if not audit_df.empty else 0,
        "mass_balance": mass_balance_audit,
    }
    summary_json_path = audit_dir / "reconciliation_summary.json"
    summary_json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    return cleaned_tables


if __name__ == "__main__":
    tables = reconcile_all_datasets(write_sqlite=True)
    print(f"Reconciled {len(tables)} tables into data/processed/ and wrote audit logs to data/audit_logs/.")
    for name, df in tables.items():
        print(f"  - {name}: {len(df):,} rows")