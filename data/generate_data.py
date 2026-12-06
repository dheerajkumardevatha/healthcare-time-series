"""
Synthetic hospital operations data generator.
No real patient data — purely synthetic with realistic statistical patterns.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random


def set_seed(seed: int = 42):
    np.random.seed(seed)
    random.seed(seed)


def generate_surgeries(start_date: str = "2022-01-01", n_records: int = 15000) -> pd.DataFrame:
    """
    Generate 15,000 synthetic surgery records with realistic patterns:
    - Weekday/weekend effect (fewer elective cases on weekends)
    - Seasonal variation (more ortho in winter, flu season ED spikes)
    - Monday morning backlog effect
    - Surgeon-specific overrun tendencies
    """
    set_seed(42)

    start = pd.Timestamp(start_date)
    end = start + pd.Timedelta(days=729)
    date_range = pd.date_range(start, end, freq="D")

    # Daily surgery volume: weekdays ~25, weekends ~8
    def daily_volume(date):
        dow = date.dayofweek  # 0=Mon, 6=Sun
        month = date.month
        base = 25 if dow < 5 else 8
        # Monday backlog bump
        if dow == 0:
            base += 4
        # Summer slowdown (Jul-Aug)
        if month in [7, 8]:
            base = int(base * 0.85)
        # Holiday effect (Dec)
        if month == 12:
            base = int(base * 0.78)
        return max(1, int(np.random.normal(base, 3)))

    specialties = ["cardiac", "ortho", "neuro", "general", "uro"]
    # Seasonal specialty weights: more ortho in winter, more general year-round
    def specialty_weights(month):
        if month in [12, 1, 2]:      # winter — more ortho
            return [0.18, 0.28, 0.14, 0.26, 0.14]
        elif month in [6, 7, 8]:     # summer — more uro/general
            return [0.16, 0.20, 0.14, 0.32, 0.18]
        else:
            return [0.17, 0.23, 0.14, 0.30, 0.16]

    anesthesia_types = ["general", "regional", "local", "sedation"]
    age_groups = ["18-40", "41-60", "61-75", "75+"]
    complexities = ["low", "medium", "high", "critical"]

    # Base scheduled duration (minutes) by specialty
    base_duration = {
        "cardiac": 240,
        "ortho":   120,
        "neuro":   180,
        "general":  90,
        "uro":      75,
    }

    # Complexity multiplier for scheduled duration
    complexity_mult = {"low": 0.75, "medium": 1.0, "high": 1.35, "critical": 1.70}

    # Surgeon overrun tendency: some surgeons run long, others are efficient
    surgeons = [f"S{str(i).zfill(3)}" for i in range(1, 21)]
    surgeon_overrun_bias = {
        s: np.random.normal(0, 0.12) for s in surgeons
    }
    # Make a few surgeons noticeably fast or slow
    surgeon_overrun_bias["S003"] = 0.22   # consistently slow
    surgeon_overrun_bias["S007"] = -0.14  # efficient
    surgeon_overrun_bias["S015"] = 0.18   # slow

    rooms = [f"R{str(i).zfill(2)}" for i in range(1, 11)]

    records = []
    surgery_id = 1

    for date in date_range:
        vol = daily_volume(date)
        sp_weights = specialty_weights(date.month)
        dow = date.dayofweek

        for _ in range(vol):
            if surgery_id > n_records:
                break

            specialty = np.random.choice(specialties, p=sp_weights)
            complexity = np.random.choice(
                complexities,
                p=[0.30, 0.42, 0.20, 0.08]
            )
            age_group = np.random.choice(age_groups, p=[0.15, 0.35, 0.33, 0.17])
            anesthesia = np.random.choice(
                anesthesia_types,
                p=[0.60, 0.22, 0.10, 0.08]
            )
            surgeon = np.random.choice(surgeons)
            room = np.random.choice(rooms)

            # Start hour: mostly 7-14, some afternoon
            if dow < 5:
                start_hour = int(np.clip(np.random.normal(10, 2.5), 7, 18))
            else:
                start_hour = int(np.clip(np.random.normal(9, 1.5), 7, 15))

            # Scheduled duration
            sched = base_duration[specialty] * complexity_mult[complexity]
            sched = max(30, int(np.random.normal(sched, sched * 0.1)))

            # Actual duration: add surgeon bias + complexity noise
            overrun_factor = 1.0 + surgeon_overrun_bias[surgeon]
            # Critical cases run more variable
            noise_sd = 0.15 if complexity == "critical" else 0.10
            actual = max(20, int(sched * overrun_factor * np.random.normal(1.0, noise_sd)))

            overrun_flag = 1 if actual > sched * 1.1 else 0

            records.append({
                "surgery_id": f"SRG{str(surgery_id).zfill(6)}",
                "surgery_date": date.date(),
                "day_of_week": date.day_name(),
                "surgeon_id": surgeon,
                "specialty": specialty,
                "scheduled_duration_min": sched,
                "actual_duration_min": actual,
                "start_hour": start_hour,
                "case_complexity": complexity,
                "anesthesia_type": anesthesia,
                "patient_age_group": age_group,
                "room_id": room,
                "overrun_flag": overrun_flag,
            })
            surgery_id += 1

        if surgery_id > n_records:
            break

    df = pd.DataFrame(records)
    return df


def generate_daily_operations(start_date: str = "2022-01-01", days: int = 730) -> pd.DataFrame:
    """
    Generate 730 days of aggregate hospital operations metrics.
    Derived from surgery patterns plus bed/ED/admission simulation.
    """
    set_seed(42)

    dates = pd.date_range(start_date, periods=days, freq="D")
    records = []

    for date in dates:
        dow = date.dayofweek
        month = date.month

        # Surgery counts
        is_weekend = dow >= 5
        base_surg = 8 if is_weekend else 25
        if dow == 0:
            base_surg += 4
        if month in [7, 8]:
            base_surg = int(base_surg * 0.85)
        if month == 12:
            base_surg = int(base_surg * 0.78)

        total_surg = max(1, int(np.random.normal(base_surg, 3)))
        emergency_cases = max(0, int(np.random.normal(total_surg * 0.12, 1)))
        elective_cases = total_surg - emergency_cases

        avg_dur = max(60, np.random.normal(118, 18))

        # Overrun rate: higher on Mondays, higher in winter
        base_overrun = 0.22
        if dow == 0:
            base_overrun += 0.06
        if month in [12, 1, 2]:
            base_overrun += 0.03
        overrun_rate = round(np.clip(np.random.normal(base_overrun, 0.05), 0.05, 0.60), 3)

        avg_wait = max(10, np.random.normal(45, 12))

        # Bed occupancy: seasonal (flu season higher)
        base_occ = 0.78
        if month in [12, 1, 2, 3]:   # flu season
            base_occ = 0.87
        elif month in [6, 7, 8]:
            base_occ = 0.72
        bed_occupancy = round(np.clip(np.random.normal(base_occ, 0.05), 0.55, 0.98), 3)

        discharge_count = max(5, int(np.random.normal(total_surg * 0.85, 4)))
        readmission_count = max(0, int(np.random.normal(discharge_count * 0.08, 1)))

        # Staff: weekends lower
        base_staff = 95 if not is_weekend else 62
        staff_on_duty = max(40, int(np.random.normal(base_staff, 8)))

        records.append({
            "date": date.date(),
            "total_surgeries": total_surg,
            "avg_duration_min": round(avg_dur, 1),
            "overrun_rate": overrun_rate,
            "emergency_cases": emergency_cases,
            "elective_cases": elective_cases,
            "avg_wait_time_min": round(avg_wait, 1),
            "bed_occupancy_rate": bed_occupancy,
            "discharge_count": discharge_count,
            "readmission_count": readmission_count,
            "staff_on_duty": staff_on_duty,
        })

    return pd.DataFrame(records)


def generate_patient_flow(start_date: str = "2022-01-01", days: int = 730) -> pd.DataFrame:
    """
    Generate hourly patient flow data: admissions, discharges, census, ICU, ED.
    """
    set_seed(42)

    dates = pd.date_range(start_date, periods=days, freq="D")
    records = []

    for date in dates:
        dow = date.dayofweek
        month = date.month
        is_weekend = dow >= 5

        # Daily totals (to be distributed across hours)
        base_admissions = 18 if not is_weekend else 10
        if month in [12, 1, 2]:
            base_admissions = int(base_admissions * 1.18)
        daily_admissions = max(5, int(np.random.normal(base_admissions, 3)))
        daily_discharges = max(5, int(np.random.normal(base_admissions * 0.95, 3)))

        # Hourly admission profile: peak 8-11 AM and 2-4 PM
        admission_profile = np.array([
            0.5, 0.3, 0.2, 0.2, 0.3, 0.5,   # 0-5
            1.2, 2.5, 4.5, 4.8, 4.2, 3.5,   # 6-11
            3.8, 3.5, 4.0, 3.8, 3.2, 2.8,   # 12-17
            2.5, 2.0, 1.5, 1.0, 0.8, 0.6,   # 18-23
        ])
        admission_profile /= admission_profile.sum()

        # Discharge profile: peak 10-14 (physician rounding)
        discharge_profile = np.array([
            0.1, 0.1, 0.1, 0.1, 0.1, 0.2,
            0.4, 0.8, 1.5, 2.8, 4.5, 5.5,
            5.0, 4.5, 3.5, 2.5, 2.0, 1.5,
            1.2, 1.0, 0.8, 0.5, 0.3, 0.2,
        ])
        discharge_profile /= discharge_profile.sum()

        hourly_admissions = np.random.multinomial(daily_admissions, admission_profile)
        hourly_discharges = np.random.multinomial(daily_discharges, discharge_profile)

        # Starting census (simulated)
        base_census = 180 if not is_weekend else 155
        if month in [12, 1, 2]:
            base_census = int(base_census * 1.12)
        census = max(80, int(np.random.normal(base_census, 10)))

        # ED arrivals: evening peak
        ed_profile = np.array([
            1.5, 1.0, 0.8, 0.7, 0.6, 0.8,
            1.2, 1.5, 2.0, 2.3, 2.5, 2.8,
            3.0, 3.2, 3.5, 3.8, 4.0, 4.5,
            4.8, 4.5, 4.0, 3.5, 2.8, 2.0,
        ])
        ed_profile /= ed_profile.sum()
        daily_ed = max(20, int(np.random.normal(55, 10)))
        if month in [12, 1, 2]:
            daily_ed = int(daily_ed * 1.25)
        hourly_ed = np.random.multinomial(daily_ed, ed_profile)

        for hour in range(24):
            adm = int(hourly_admissions[hour])
            dis = int(hourly_discharges[hour])
            census += adm - dis
            census = max(60, census)

            icu_base = 0.12 if month not in [12, 1, 2] else 0.16
            icu_occ = round(np.clip(np.random.normal(icu_base, 0.02), 0.05, 0.30), 3)

            records.append({
                "date": date.date(),
                "hour": hour,
                "admissions": adm,
                "discharges": dis,
                "current_census": census,
                "icu_occupancy": icu_occ,
                "ed_arrivals": int(hourly_ed[hour]),
            })

    return pd.DataFrame(records)


if __name__ == "__main__":
    import os
    out_dir = os.path.join(os.path.dirname(__file__), "..", "outputs")
    os.makedirs(out_dir, exist_ok=True)

    print("Generating synthetic hospital operations data...")

    surgeries = generate_surgeries(n_records=15000)
    daily_ops = generate_daily_operations()
    patient_flow = generate_patient_flow()

    surgeries.to_csv(os.path.join(out_dir, "surgeries.csv"), index=False)
    daily_ops.to_csv(os.path.join(out_dir, "daily_operations.csv"), index=False)
    patient_flow.to_csv(os.path.join(out_dir, "patient_flow.csv"), index=False)

    print(f"Generated {len(surgeries):,} surgery records")
    print(f"Generated {len(daily_ops):,} daily operations records")
    print(f"Generated {len(patient_flow):,} hourly patient flow records")
    print(f"Saved to {out_dir}/")
