from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
import json
import numpy as np
import pandas as pd


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def build_dim_date(start_date: str = "2025-01-01", end_date: str = "2025-12-31") -> pd.DataFrame:
    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    df = pd.DataFrame({"date": dates})
    df["date_id"] = df["date"].dt.strftime("%Y%m%d").astype(int)
    df["year"] = df["date"].dt.year
    df["quarter"] = df["date"].dt.quarter
    df["month"] = df["date"].dt.month
    df["month_name"] = df["date"].dt.strftime("%B")
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["day_of_week"] = df["date"].dt.day_name()
    df["is_weekend"] = df["date"].dt.dayofweek >= 5
    df["uae_season"] = np.where(
        df["month"].isin([6, 7, 8, 9]),
        "Peak Summer",
        np.where(df["month"].isin([4, 5, 10, 11]), "Shoulder", "Mild Winter"),
    )
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    return df


def build_dim_crop() -> pd.DataFrame:
    rows = [
        {
            "crop_id": "CRP-01",
            "crop": "Baby Spinach",
            "variety": "Space Hybrid",
            "category": "Leafy Greens",
            "standard_cycle_days": 24,
            "target_yield_kg_per_m2": 6.8,
            "standard_cost_per_kg_aed": 13.8,
            "selling_price_per_kg_aed": 26.0,
        },
        {
            "crop_id": "CRP-02",
            "crop": "Romaine Lettuce",
            "variety": "Breen",
            "category": "Leafy Greens",
            "standard_cycle_days": 28,
            "target_yield_kg_per_m2": 8.2,
            "standard_cost_per_kg_aed": 12.4,
            "selling_price_per_kg_aed": 22.5,
        },
        {
            "crop_id": "CRP-03",
            "crop": "Arugula (Rocket)",
            "variety": "Astro",
            "category": "Specialty Greens",
            "standard_cycle_days": 21,
            "target_yield_kg_per_m2": 5.4,
            "standard_cost_per_kg_aed": 15.2,
            "selling_price_per_kg_aed": 29.0,
        },
        {
            "crop_id": "CRP-04",
            "crop": "Curly Kale",
            "variety": "Redbor",
            "category": "Hardy Greens",
            "standard_cycle_days": 32,
            "target_yield_kg_per_m2": 7.5,
            "standard_cost_per_kg_aed": 13.0,
            "selling_price_per_kg_aed": 24.0,
        },
        {
            "crop_id": "CRP-05",
            "crop": "Genovese Basil",
            "variety": "Eleonora",
            "category": "Culinary Herbs",
            "standard_cycle_days": 26,
            "target_yield_kg_per_m2": 4.9,
            "standard_cost_per_kg_aed": 16.5,
            "selling_price_per_kg_aed": 34.0,
        },
    ]
    return pd.DataFrame(rows)


def build_dim_grow_room() -> pd.DataFrame:
    rows = [
        {"room_id": "RM-A1", "room": "Grow Room A1", "zone": "Zone A", "area_m2": 420.0, "technology_type": "Aeroponic Vertical"},
        {"room_id": "RM-A2", "room": "Grow Room A2", "zone": "Zone A", "area_m2": 420.0, "technology_type": "Aeroponic Vertical"},
        {"room_id": "RM-B1", "room": "Grow Room B1", "zone": "Zone B", "area_m2": 380.0, "technology_type": "NFT Hydroponic"},
        {"room_id": "RM-B2", "room": "Grow Room B2", "zone": "Zone B", "area_m2": 380.0, "technology_type": "NFT Hydroponic"},
        {"room_id": "RM-C1", "room": "Grow Room C1", "zone": "Zone C", "area_m2": 260.0, "technology_type": "High-Density LED"},
    ]
    return pd.DataFrame(rows)


def build_dim_shift() -> pd.DataFrame:
    rows = [
        {"shift_id": "SHF-M", "shift": "Morning", "start_time": "06:00", "end_time": "14:00", "base_productivity_factor": 1.04},
        {"shift_id": "SHF-A", "shift": "Afternoon", "start_time": "14:00", "end_time": "22:00", "base_productivity_factor": 1.00},
        {"shift_id": "SHF-N", "shift": "Night", "start_time": "22:00", "end_time": "06:00", "base_productivity_factor": 0.85},
    ]
    return pd.DataFrame(rows)


def build_initial_action_tracker() -> pd.DataFrame:
    rows = [
        {
            "action_id": "ACT-01",
            "title": "Audit Room B2 Chiller & HVAC Insulation Ahead of Summer Peak",
            "area": "Grow Room B2 / Environment",
            "owner": "Facilities & MEP Engineering",
            "due_date": "2025-05-15",
            "status": "In Progress",
            "expected_kg_recovered_monthly": 420.0,
            "expected_cost_saving_aed_monthly": 11500.0,
            "priority_score": 94,
        },
        {
            "action_id": "ACT-02",
            "title": "Rebalance Night Shift Packing Crew & Reduce Unplanned Overtime",
            "area": "Night Shift / Labour",
            "owner": "Shift & Operations Lead",
            "due_date": "2025-06-01",
            "status": "Open",
            "expected_kg_recovered_monthly": 260.0,
            "expected_cost_saving_aed_monthly": 8400.0,
            "priority_score": 88,
        },
        {
            "action_id": "ACT-03",
            "title": "Standardize Harvest Trim Cut-Height & Cold-Chain Tote Handling",
            "area": "Harvest & Quality",
            "owner": "Quality & Harvest Lead",
            "due_date": "2025-06-20",
            "status": "Open",
            "expected_kg_recovered_monthly": 310.0,
            "expected_cost_saving_aed_monthly": 7900.0,
            "priority_score": 85,
        },
    ]
    return pd.DataFrame(rows)


def generate_all_datasets(seed: int = 42, inject_dirty_raw: bool = True) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    root = get_project_root()

    dim_date = build_dim_date("2025-01-01", "2025-12-31")
    dim_crop = build_dim_crop()
    dim_grow_room = build_dim_grow_room()
    dim_shift = build_dim_shift()
    action_tracker = build_initial_action_tracker()

    crop_map = dim_crop.set_index("crop_id").to_dict("index")
    room_map = dim_grow_room.set_index("room_id").to_dict("index")
    shift_map = dim_shift.set_index("shift_id").to_dict("index")

    year_start = datetime(2025, 1, 1)
    year_end = datetime(2025, 12, 31)

    production_rows = []
    waste_rows = []
    quality_rows = []
    cost_rows = []
    downtime_rows = []
    environment_rows = []

    batch_counter = 1
    downtime_counter = 1
    env_counter = 1

    waste_reasons = [
        ("Harvest Trim", "Over-mature / Stem Length"),
        ("Handling Damage", "Crate Crush / Bruising"),
        ("Hydration Stress", "Wilting / Tip Burn"),
        ("Post-Harvest Holding", "Cold-Room Shelf-Life Loss"),
    ]
    defect_types = ["Tip Burn", "Leaf Yellowing", "Mechanical Bruising", "EC/Nutrient Burn"]
    downtime_reasons = [
        ("HVAC Chiller Fluctuation", "Unplanned", "Facilities & MEP Engineering"),
        ("Nutrient Pump Calibration", "Unplanned", "Agronomy Lead"),
        ("LED Rack Driver Fault", "Unplanned", "Maintenance & Reliability Lead"),
        ("Scheduled Sanitation & Line Reset", "Planned", "Grow Operations Lead"),
    ]

    for room_id, r_info in room_map.items():
        current_seed_dt = datetime(2025, 1, 2)
        while True:
            crop_id = str(rng.choice(dim_crop["crop_id"].tolist()))
            c_info = crop_map[crop_id]
            std_cycle = int(c_info["standard_cycle_days"])

            # Allocate a portion of room area per batch (e.g. 85-115 m2 active bay)
            active_area_m2 = round(float(rng.uniform(85.0, min(140.0, r_info["area_m2"] * 0.45))), 1)
            planned_output_kg = round(active_area_m2 * c_info["target_yield_kg_per_m2"] * 0.96, 2)
            target_potential_kg = round(active_area_m2 * c_info["target_yield_kg_per_m2"], 2)

            # Check if batch spans peak summer (Jun-Sep) in Room B2
            in_summer = current_seed_dt.month in [6, 7, 8, 9]
            is_rm_b2_summer = (room_id == "RM-B2") and in_summer

            cycle_delta = int(rng.choice([-1, 0, 0, 1, 2]))
            if is_rm_b2_summer:
                cycle_delta += int(rng.choice([1, 2]))
            actual_cycle_days = max(16, std_cycle + cycle_delta)
            harvest_dt = current_seed_dt + timedelta(days=actual_cycle_days)

            if harvest_dt > year_end:
                break

            shift_id = str(rng.choice(dim_shift["shift_id"].tolist(), p=[0.40, 0.35, 0.25]))
            s_factor = shift_map[shift_id]["base_productivity_factor"]

            # Yield & loss factors
            yield_noise = float(rng.normal(0.985, 0.035))
            if is_rm_b2_summer:
                yield_noise -= float(rng.uniform(0.055, 0.095))
            elif room_id == "RM-C1":
                yield_noise += float(rng.uniform(0.005, 0.025))

            yield_pct = float(np.clip(yield_noise * 100.0, 72.0, 106.0))
            gross_harvest_kg = round(max(5.0, target_potential_kg * (yield_pct / 100.0)), 2)

            reject_rate = float(np.clip(rng.normal(0.022, 0.010), 0.005, 0.08))
            waste_rate = float(np.clip(rng.normal(0.038, 0.014), 0.012, 0.11))
            if is_rm_b2_summer:
                reject_rate += float(rng.uniform(0.015, 0.030))
                waste_rate += float(rng.uniform(0.020, 0.035))

            rejected_kg = round(gross_harvest_kg * reject_rate, 2)
            waste_kg = round(gross_harvest_kg * waste_rate, 2)
            actual_output_kg = round(max(1.0, gross_harvest_kg - rejected_kg - waste_kg), 2)

            batch_id = f"BCH-2025-{batch_counter:04d}"
            batch_counter += 1

            production_rows.append(
                {
                    "batch_id": batch_id,
                    "crop_id": crop_id,
                    "room_id": room_id,
                    "shift_id": shift_id,
                    "seeding_date": current_seed_dt.strftime("%Y-%m-%d"),
                    "harvest_date": harvest_dt.strftime("%Y-%m-%d"),
                    "standard_cycle_days": std_cycle,
                    "actual_cycle_days": actual_cycle_days,
                    "active_area_m2": active_area_m2,
                    "planned_output_kg": planned_output_kg,
                    "target_potential_kg": target_potential_kg,
                    "gross_harvest_kg": gross_harvest_kg,
                    "actual_output_kg": actual_output_kg,
                    "yield_pct": round(yield_pct, 2),
                }
            )

            # Waste record
            w_type, w_reason = waste_reasons[int(rng.integers(0, len(waste_reasons)))]
            if is_rm_b2_summer:
                w_type, w_reason = "Hydration Stress", "Wilting / Tip Burn"
            waste_cost_aed = round(waste_kg * c_info["standard_cost_per_kg_aed"], 2)
            waste_rows.append(
                {
                    "waste_id": f"WST-{batch_id[-4:]}",
                    "batch_id": batch_id,
                    "harvest_date": harvest_dt.strftime("%Y-%m-%d"),
                    "room_id": room_id,
                    "crop_id": crop_id,
                    "waste_type": w_type,
                    "reason": w_reason,
                    "waste_qty_kg": waste_kg,
                    "waste_cost_aed": waste_cost_aed,
                }
            )

            # Quality record
            d_type = defect_types[int(rng.integers(0, len(defect_types)))]
            if is_rm_b2_summer:
                d_type = "Tip Burn"
            quality_rows.append(
                {
                    "quality_id": f"QLT-{batch_id[-4:]}",
                    "batch_id": batch_id,
                    "inspection_date": harvest_dt.strftime("%Y-%m-%d"),
                    "room_id": room_id,
                    "crop_id": crop_id,
                    "defect_type": d_type,
                    "rejected_qty_kg": rejected_kg,
                    "reject_rate_pct": round((rejected_kg / max(gross_harvest_kg, 0.01)) * 100.0, 2),
                }
            )

            # Environment & energy record for batch window
            temp_c = round(float(rng.normal(21.5 if not in_summer else 23.2, 0.7)), 2)
            humidity_pct = round(float(rng.normal(62.0 if not in_summer else 67.5, 3.5)), 2)
            co2_ppm = round(float(rng.normal(850.0, 45.0)), 1)
            light_ppfd = round(float(rng.normal(235.0, 12.0)), 1)
            ph_val = round(float(rng.normal(5.85, 0.15)), 2)
            ec_ms_cm = round(float(rng.normal(1.75, 0.18)), 2)
            kwh_consumed = round(
                actual_cycle_days * active_area_m2 * (0.42 if in_summer else 0.34) * float(rng.uniform(0.92, 1.08)),
                2,
            )

            if is_rm_b2_summer:
                temp_c = round(temp_c + float(rng.uniform(1.8, 3.0)), 2)
                humidity_pct = round(min(92.0, humidity_pct + float(rng.uniform(6.0, 11.0))), 2)
                kwh_consumed = round(kwh_consumed * float(rng.uniform(1.15, 1.28)), 2)

            environment_rows.append(
                {
                    "env_id": f"ENV-{env_counter:05d}",
                    "batch_id": batch_id,
                    "room_id": room_id,
                    "record_date": harvest_dt.strftime("%Y-%m-%d"),
                    "temperature_c": temp_c,
                    "humidity_pct": humidity_pct,
                    "co2_ppm": co2_ppm,
                    "light_ppfd": light_ppfd,
                    "ph": ph_val,
                    "ec_ms_cm": ec_ms_cm,
                    "kwh_consumed": kwh_consumed,
                }
            )
            env_counter += 1

            # Optional downtime event during batch window
            dt_prob = 0.42 if is_rm_b2_summer else 0.14
            if rng.random() < dt_prob:
                if is_rm_b2_summer:
                    r_name, dt_type, owner = "HVAC Chiller Fluctuation", "Unplanned", "Facilities & MEP Engineering"
                    dt_hours = round(float(rng.uniform(3.5, 8.5)), 1)
                else:
                    idx = int(rng.integers(0, len(downtime_reasons)))
                    r_name, dt_type, owner = downtime_reasons[idx]
                    dt_hours = round(float(rng.uniform(1.0, 5.0)), 1)

                event_dt = current_seed_dt + timedelta(days=max(1, actual_cycle_days // 2))
                downtime_rows.append(
                    {
                        "downtime_id": f"DT-{downtime_counter:04d}",
                        "batch_id": batch_id,
                        "room_id": room_id,
                        "event_date": event_dt.strftime("%Y-%m-%d"),
                        "downtime_type": dt_type,
                        "equipment": r_name.split()[0],
                        "reason": r_name,
                        "owner": owner,
                        "downtime_hours": dt_hours,
                    }
                )
                downtime_counter += 1

            # Cost breakdown in AED
            std_unit_cost = c_info["standard_cost_per_kg_aed"]
            base_total_cost = actual_output_kg * std_unit_cost
            cost_multiplier = 1.0 + max(0.0, (95.0 - yield_pct) * 0.008) + (0.12 if is_rm_b2_summer else 0.0)
            if shift_id == "SHF-N":
                cost_multiplier += 0.06

            material_cost = round(base_total_cost * 0.24 * float(rng.uniform(0.95, 1.06)), 2)
            labour_cost = round(base_total_cost * 0.30 * (1.14 if shift_id == "SHF-N" else 1.0), 2)
            energy_cost = round(kwh_consumed * 0.32, 2)  # ~0.32 AED/kWh commercial UAE tariff
            overhead_cost = round(base_total_cost * 0.18 * cost_multiplier, 2)
            total_batch_cost = round(material_cost + labour_cost + energy_cost + overhead_cost, 2)

            cost_rows.append(
                {
                    "cost_id": f"CST-{batch_id[-4:]}",
                    "batch_id": batch_id,
                    "cost_date": harvest_dt.strftime("%Y-%m-%d"),
                    "room_id": room_id,
                    "crop_id": crop_id,
                    "currency": "AED",
                    "material_cost_aed": material_cost,
                    "labour_cost_aed": labour_cost,
                    "energy_cost_aed": energy_cost,
                    "overhead_cost_aed": overhead_cost,
                    "total_cost_aed": total_batch_cost,
                    "cost_per_kg_aed": round(total_batch_cost / max(actual_output_kg, 0.1), 2),
                }
            )

            # Advance seeding pointer with short turnaround gap
            current_seed_dt = harvest_dt + timedelta(days=int(rng.choice([1, 2, 3])))
            if current_seed_dt > year_end:
                break

    # Generate daily shift labour logs across 2025
    labour_rows = []
    labour_counter = 1
    prod_df_temp = pd.DataFrame(production_rows)
    daily_harvest_by_room = (
        prod_df_temp.groupby(["harvest_date", "room_id"])["actual_output_kg"].sum().to_dict()
        if not prod_df_temp.empty
        else {}
    )

    for d_str in dim_date["date"].tolist():
        dt_obj = datetime.strptime(d_str, "%Y-%m-%d")
        for room_id, r_info in room_map.items():
            for shift_id, s_info in shift_map.items():
                planned_hours = round(float(rng.uniform(24.0, 36.0)), 1)
                absenteeism_rate = float(np.clip(rng.normal(0.035 if shift_id != "SHF-N" else 0.068, 0.015), 0.0, 0.18))
                overtime_hours = round(
                    max(0.0, planned_hours * float(rng.normal(0.07 if shift_id != "SHF-N" else 0.16, 0.04))),
                    1,
                )
                actual_hours = round(max(4.0, planned_hours * (1.0 - absenteeism_rate) + overtime_hours), 1)
                processed_kg = round(
                    daily_harvest_by_room.get((d_str, room_id), float(rng.uniform(45.0, 95.0)))
                    * (0.33 * s_info["base_productivity_factor"])
                    * float(rng.uniform(0.9, 1.1)),
                    2,
                )
                labour_rows.append(
                    {
                        "labour_id": f"LBR-{labour_counter:06d}",
                        "work_date": d_str,
                        "shift_id": shift_id,
                        "room_id": room_id,
                        "task": "Harvest & Packing" if dt_obj.weekday() < 5 else "Harvest, Packing & Sanitation",
                        "planned_hours": planned_hours,
                        "actual_hours": actual_hours,
                        "overtime_hours": overtime_hours,
                        "absenteeism_rate_pct": round(absenteeism_rate * 100.0, 2),
                        "processed_output_kg": processed_kg,
                        "output_per_labour_hour_kg": round(processed_kg / max(actual_hours, 0.1), 2),
                    }
                )
                labour_counter += 1

    clean_tables = {
        "dim_date": dim_date,
        "dim_crop": dim_crop,
        "dim_grow_room": dim_grow_room,
        "dim_shift": dim_shift,
        "action_tracker": action_tracker,
        "fact_production": pd.DataFrame(production_rows),
        "fact_waste": pd.DataFrame(waste_rows),
        "fact_quality": pd.DataFrame(quality_rows),
        "fact_labour": pd.DataFrame(labour_rows),
        "fact_environment": pd.DataFrame(environment_rows),
        "fact_cost": pd.DataFrame(cost_rows),
        "fact_downtime": pd.DataFrame(downtime_rows),
    }

    # Save clean reference copies & optionally create deliberately messy raw files
    raw_dir = root / "data" / "raw"
    processed_dir = root / "data" / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    for name, df in clean_tables.items():
        df.to_parquet(processed_dir / f"{name}_reference.parquet", index=False)

    if inject_dirty_raw:
        dirty_tables = _inject_raw_errors(clean_tables, rng)
        for name, df in dirty_tables.items():
            df.to_csv(raw_dir / f"{name}_raw.csv", index=False)
        return dirty_tables

    return clean_tables


def _inject_raw_errors(tables: dict[str, pd.DataFrame], rng: np.random.Generator) -> dict[str, pd.DataFrame]:
    dirty = {k: v.copy() for k, v in tables.items()}

    # 1. Duplicate rows in fact_cost and fact_production
    if len(dirty["fact_cost"]) > 15:
        dup_cost = dirty["fact_cost"].sample(n=12, random_state=42)
        dirty["fact_cost"] = pd.concat([dirty["fact_cost"], dup_cost], ignore_index=True)

    if len(dirty["fact_production"]) > 15:
        dup_prod = dirty["fact_production"].sample(n=8, random_state=42)
        dirty["fact_production"] = pd.concat([dirty["fact_production"], dup_prod], ignore_index=True)

    # 2. Unit mismatch (grams instead of kg) in fact_waste and fact_production
    if len(dirty["fact_waste"]) > 20:
        w_idx = rng.choice(dirty["fact_waste"].index, size=14, replace=False)
        dirty["fact_waste"]["unit"] = "kg"
        dirty["fact_waste"].loc[w_idx, "waste_qty_kg"] = (dirty["fact_waste"].loc[w_idx, "waste_qty_kg"] * 1000.0).round(1)
        dirty["fact_waste"].loc[w_idx, "unit"] = "g"

    if len(dirty["fact_production"]) > 20:
        p_idx = rng.choice(dirty["fact_production"].index, size=10, replace=False)
        dirty["fact_production"]["output_unit"] = "kg"
        dirty["fact_production"].loc[p_idx, "actual_output_kg"] = (
            dirty["fact_production"].loc[p_idx, "actual_output_kg"] * 1000.0
        ).round(1)
        dirty["fact_production"].loc[p_idx, "output_unit"] = "g"

    # 3. Mixed date formats in fact_production & fact_labour
    if len(dirty["fact_production"]) > 15:
        d_idx = rng.choice(dirty["fact_production"].index, size=15, replace=False)
        for i in d_idx:
            dt = datetime.strptime(str(dirty["fact_production"].loc[i, "harvest_date"]), "%Y-%m-%d")
            dirty["fact_production"].loc[i, "harvest_date"] = dt.strftime("%d/%m/%Y")

    if len(dirty["fact_labour"]) > 30:
        l_idx = rng.choice(dirty["fact_labour"].index, size=25, replace=False)
        for i in l_idx:
            dt = datetime.strptime(str(dirty["fact_labour"].loc[i, "work_date"]), "%Y-%m-%d")
            dirty["fact_labour"].loc[i, "work_date"] = dt.strftime("%m-%d-%Y")

    # 4. Missing values in fact_environment and fact_labour
    if len(dirty["fact_environment"]) > 15:
        e_idx = rng.choice(dirty["fact_environment"].index, size=12, replace=False)
        dirty["fact_environment"].loc[e_idx[:6], "temperature_c"] = np.nan
        dirty["fact_environment"].loc[e_idx[6:], "kwh_consumed"] = np.nan

    if len(dirty["fact_labour"]) > 20:
        ab_idx = rng.choice(dirty["fact_labour"].index, size=10, replace=False)
        dirty["fact_labour"].loc[ab_idx, "absenteeism_rate_pct"] = np.nan

    return dirty


def save_kpi_dictionary_summary(path: str | None = None) -> dict:
    kpi_path = Path(path) if path else get_project_root() / "config" / "kpi_dictionary.json"
    with kpi_path.open("r", encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    generated = generate_all_datasets(seed=42, inject_dirty_raw=True)
    print("Generated 2025 vertical farm datasets in data/raw/:")
    for table_name, df in generated.items():
        print(f"  - {table_name}: {len(df):,} rows, {len(df.columns)} cols")