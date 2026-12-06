"""
Feature engineering for hospital operations time series.

Builds temporal, cyclical, and operational features for surgery duration
prediction and discharge forecasting.
"""

import numpy as np
import pandas as pd
from typing import Optional


class HospitalFeatureEngineer:
    """
    Transforms raw hospital operations data into ML-ready features.

    Handles:
    - Lag features capturing recent operational history
    - Rolling statistics over configurable windows
    - Cyclical encoding of time-of-week (sin/cos) to avoid ordinal artifacts
    - Complexity scoring for case mix adjustment
    - Surgeon-level historical overrun rates
    """

    # Ordered complexity levels for ordinal encoding
    COMPLEXITY_SCORES = {"low": 1, "medium": 2, "high": 3, "critical": 4}

    def build_surgery_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Build feature set for surgery duration / overrun prediction.

        Input columns expected:
            surgery_date, surgeon_id, specialty, scheduled_duration_min,
            actual_duration_min, start_hour, case_complexity, day_of_week,
            overrun_flag, patient_age_group

        Returns the input DataFrame with additional feature columns appended.
        """
        df = df.copy()
        df["surgery_date"] = pd.to_datetime(df["surgery_date"])
        df = df.sort_values("surgery_date").reset_index(drop=True)

        # ── Cyclical time-of-week encoding ──────────────────────────────────
        # Map day name → integer (0=Monday … 6=Sunday)
        day_map = {
            "Monday": 0, "Tuesday": 1, "Wednesday": 2,
            "Thursday": 3, "Friday": 4, "Saturday": 5, "Sunday": 6,
        }
        dow_int = df["day_of_week"].map(day_map).fillna(0)
        df["dow_sin"] = np.sin(2 * np.pi * dow_int / 7)
        df["dow_cos"] = np.cos(2 * np.pi * dow_int / 7)

        # ── Cyclical hour-of-day encoding ───────────────────────────────────
        df["hour_sin"] = np.sin(2 * np.pi * df["start_hour"] / 24)
        df["hour_cos"] = np.cos(2 * np.pi * df["start_hour"] / 24)

        # ── Cyclical month encoding ──────────────────────────────────────────
        df["month"] = df["surgery_date"].dt.month
        df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
        df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

        # ── Complexity score ────────────────────────────────────────────────
        df["complexity_score"] = df["case_complexity"].map(self.COMPLEXITY_SCORES).fillna(2)

        # ── Time-of-day bucket ───────────────────────────────────────────────
        def time_bucket(hour):
            if 7 <= hour < 11:
                return "morning"
            elif 11 <= hour < 14:
                return "midday"
            else:
                return "afternoon"

        df["time_of_day_bucket"] = df["start_hour"].apply(time_bucket)
        df["tod_morning"] = (df["time_of_day_bucket"] == "morning").astype(int)
        df["tod_midday"] = (df["time_of_day_bucket"] == "midday").astype(int)
        df["tod_afternoon"] = (df["time_of_day_bucket"] == "afternoon").astype(int)

        # ── Patient age group encoding ───────────────────────────────────────
        age_map = {"18-40": 1, "41-60": 2, "61-75": 3, "75+": 4}
        df["age_score"] = df["patient_age_group"].map(age_map).fillna(2)

        # ── Specialty one-hot ────────────────────────────────────────────────
        specialty_dummies = pd.get_dummies(df["specialty"], prefix="spec", dtype=int)
        df = pd.concat([df, specialty_dummies], axis=1)

        # ── Surgeon historical overrun rate (computed on full dataset) ───────
        surgeon_stats = (
            df.groupby("surgeon_id")["overrun_flag"]
            .mean()
            .rename("surgeon_historical_overrun_rate")
        )
        df = df.merge(surgeon_stats, on="surgeon_id", how="left")

        # ── Daily-level aggregation for lag features ─────────────────────────
        daily_overrun = (
            df.groupby("surgery_date")["overrun_flag"]
            .mean()
            .reset_index()
            .rename(columns={"overrun_flag": "daily_overrun_rate"})
        )

        # 7-day rolling average of daily overrun rate (lagged by 1 day)
        daily_overrun = daily_overrun.sort_values("surgery_date")
        daily_overrun["last_7_days_avg_overrun"] = (
            daily_overrun["daily_overrun_rate"]
            .shift(1)
            .rolling(window=7, min_periods=1)
            .mean()
        )
        df = df.merge(daily_overrun[["surgery_date", "last_7_days_avg_overrun"]], on="surgery_date", how="left")

        # ── 14-day rolling avg duration by specialty ─────────────────────────
        specialty_daily_dur = (
            df.groupby(["surgery_date", "specialty"])["actual_duration_min"]
            .mean()
            .reset_index()
            .rename(columns={"actual_duration_min": "daily_avg_dur_by_specialty"})
        )
        specialty_daily_dur = specialty_daily_dur.sort_values("surgery_date")
        specialty_daily_dur["rolling_14d_avg_dur_specialty"] = (
            specialty_daily_dur.groupby("specialty")["daily_avg_dur_by_specialty"]
            .transform(lambda x: x.shift(1).rolling(14, min_periods=1).mean())
        )
        df = df.merge(
            specialty_daily_dur[["surgery_date", "specialty", "rolling_14d_avg_dur_specialty"]],
            on=["surgery_date", "specialty"],
            how="left",
        )

        # ── Scheduled duration log-transform ────────────────────────────────
        df["log_scheduled_duration"] = np.log1p(df["scheduled_duration_min"])

        # Fill any residual NaNs from rolling windows
        lag_cols = [
            "last_7_days_avg_overrun",
            "rolling_14d_avg_dur_specialty",
            "surgeon_historical_overrun_rate",
        ]
        df[lag_cols] = df[lag_cols].fillna(df[lag_cols].median())

        return df

    def build_discharge_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Build feature set for daily discharge / patient flow prediction.

        Input columns expected (daily_operations schema):
            date, bed_occupancy_rate, discharge_count, total_surgeries,
            staff_on_duty, emergency_cases

        Returns the input DataFrame with additional feature columns.
        """
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)

        # ── Bed pressure ─────────────────────────────────────────────────────
        df["bed_pressure"] = df["bed_occupancy_rate"] * 100

        # ── Weekend effect ───────────────────────────────────────────────────
        df["weekend_effect"] = (df["date"].dt.dayofweek >= 5).astype(int)

        # ── Monday indicator ─────────────────────────────────────────────────
        df["is_monday"] = (df["date"].dt.dayofweek == 0).astype(int)

        # ── Cyclical day-of-week ─────────────────────────────────────────────
        dow = df["date"].dt.dayofweek
        df["dow_sin"] = np.sin(2 * np.pi * dow / 7)
        df["dow_cos"] = np.cos(2 * np.pi * dow / 7)

        # ── Seasonal index: month-based adjustment factor ────────────────────
        # Flu season (Dec-Feb) → higher census → higher discharge pressure
        month = df["date"].dt.month
        seasonal_lookup = {
            1: 1.12, 2: 1.10, 3: 1.02, 4: 0.98,
            5: 0.95, 6: 0.92, 7: 0.90, 8: 0.91,
            9: 0.97, 10: 1.00, 11: 1.05, 12: 1.14,
        }
        df["seasonal_index"] = month.map(seasonal_lookup)

        # ── 7-day trend in census (flow momentum) ────────────────────────────
        # Proxy census from bed_occupancy_rate trend
        df["flow_momentum"] = (
            df["bed_occupancy_rate"]
            .rolling(window=7, min_periods=1)
            .apply(lambda x: (x.iloc[-1] - x.iloc[0]) / max(len(x) - 1, 1), raw=False)
        )

        # ── Lag features ─────────────────────────────────────────────────────
        df["discharge_lag1"] = df["discharge_count"].shift(1)
        df["discharge_lag7"] = df["discharge_count"].shift(7)
        df["discharge_roll7"] = (
            df["discharge_count"].shift(1).rolling(7, min_periods=1).mean()
        )
        df["occupancy_lag1"] = df["bed_occupancy_rate"].shift(1)

        # ── Surgery load pressure ────────────────────────────────────────────
        df["surgery_load"] = df["total_surgeries"].rolling(3, min_periods=1).mean()

        # ── Staff ratio ──────────────────────────────────────────────────────
        df["staff_per_surgery"] = df["staff_on_duty"] / df["total_surgeries"].clip(lower=1)

        # Fill NAs from lag/rolling
        fill_cols = [
            "discharge_lag1", "discharge_lag7", "discharge_roll7",
            "occupancy_lag1", "flow_momentum",
        ]
        for col in fill_cols:
            df[col] = df[col].fillna(df[col].median())

        return df

    def get_feature_names_surgery(self) -> list:
        """Return the ML feature columns for surgery duration prediction."""
        return [
            "scheduled_duration_min",
            "log_scheduled_duration",
            "complexity_score",
            "age_score",
            "start_hour",
            "hour_sin",
            "hour_cos",
            "dow_sin",
            "dow_cos",
            "month_sin",
            "month_cos",
            "tod_morning",
            "tod_midday",
            "tod_afternoon",
            "surgeon_historical_overrun_rate",
            "last_7_days_avg_overrun",
            "rolling_14d_avg_dur_specialty",
        ]

    def get_feature_names_discharge(self) -> list:
        """Return the ML feature columns for discharge prediction."""
        return [
            "bed_pressure",
            "weekend_effect",
            "is_monday",
            "dow_sin",
            "dow_cos",
            "seasonal_index",
            "flow_momentum",
            "discharge_lag1",
            "discharge_lag7",
            "discharge_roll7",
            "occupancy_lag1",
            "surgery_load",
            "staff_per_surgery",
            "emergency_cases",
        ]
