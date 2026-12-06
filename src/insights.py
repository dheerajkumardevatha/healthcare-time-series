"""
Operational insights for hospital management.

Translates model outputs into actionable scheduling and capacity recommendations.
"""

from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


class OperationalInsights:
    """
    Convert raw forecasts and historical data into operations-ready recommendations.

    Designed for two audiences:
    - OR schedulers: overrun risk, complexity patterns
    - Bed management: discharge bottlenecks, occupancy risk windows
    """

    # ── Overrun risk factor analysis ─────────────────────────────────────────

    def overrun_risk_factors(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Identify which combinations of specialty + complexity + time_of_day
        drive surgical overruns.

        Parameters
        ----------
        df : pd.DataFrame — surgery records with overrun_flag, specialty,
            case_complexity, time_of_day_bucket columns.

        Returns
        -------
        pd.DataFrame — ranked by overrun rate, with volume and risk label.
        """
        required = ["specialty", "case_complexity", "overrun_flag"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")

        tod_col = "time_of_day_bucket" if "time_of_day_bucket" in df.columns else None

        group_cols = ["specialty", "case_complexity"]
        if tod_col:
            group_cols.append(tod_col)

        agg = (
            df.groupby(group_cols)
            .agg(
                volume=("overrun_flag", "count"),
                overrun_rate=("overrun_flag", "mean"),
            )
            .reset_index()
        )
        agg["overrun_rate_pct"] = (agg["overrun_rate"] * 100).round(1)
        agg = agg.sort_values(["overrun_rate", "volume"], ascending=[False, False])
        agg = agg[agg["volume"] >= 10]  # filter out noise from tiny cells

        # Risk label
        def risk_label(rate):
            if rate >= 0.40:
                return "🔴 High"
            elif rate >= 0.25:
                return "🟡 Medium"
            else:
                return "🟢 Low"

        agg["risk_level"] = agg["overrun_rate"].apply(risk_label)
        return agg.reset_index(drop=True)

    def plot_overrun_heatmap(self, df: pd.DataFrame) -> plt.Figure:
        """
        Heatmap of overrun rate by specialty × complexity.
        """
        pivot = (
            df.groupby(["specialty", "case_complexity"])["overrun_flag"]
            .mean()
            .unstack(fill_value=0)
        )
        # Reorder complexity columns logically
        col_order = [c for c in ["low", "medium", "high", "critical"] if c in pivot.columns]
        pivot = pivot[col_order]

        fig, ax = plt.subplots(figsize=(9, 5))
        sns.heatmap(
            pivot * 100,
            annot=True,
            fmt=".1f",
            cmap="YlOrRd",
            linewidths=0.5,
            ax=ax,
            cbar_kws={"label": "Overrun Rate (%)"},
        )
        ax.set_title("Surgery Overrun Rate (%) by Specialty & Complexity", fontsize=13, fontweight="bold")
        ax.set_xlabel("Case Complexity")
        ax.set_ylabel("Specialty")
        fig.tight_layout()
        return fig

    # ── Capacity forecast summary ────────────────────────────────────────────

    def capacity_forecast_summary(self, forecast_df: pd.DataFrame) -> str:
        """
        Generate a plain-language capacity summary for the next 7 days.

        Parameters
        ----------
        forecast_df : pd.DataFrame — must contain columns:
            date (or DatetimeIndex), forecast (surgery volume),
            optionally overrun_forecast.

        Returns
        -------
        str — human-readable summary paragraph.
        """
        if isinstance(forecast_df.index, pd.DatetimeIndex):
            dates = forecast_df.index
            volumes = forecast_df["forecast"].values if "forecast" in forecast_df.columns else forecast_df.iloc[:, 0].values
        else:
            dates = pd.to_datetime(forecast_df["date"]) if "date" in forecast_df.columns else pd.RangeIndex(len(forecast_df))
            volumes = forecast_df["forecast"].values if "forecast" in forecast_df.columns else forecast_df.iloc[:, -1].values

        next7 = volumes[:7]
        avg_vol = np.mean(next7)
        peak_idx = int(np.argmax(next7))
        peak_day = dates[peak_idx] if hasattr(dates, '__getitem__') else f"Day {peak_idx + 1}"
        peak_vol = next7[peak_idx]

        overrun_7d = None
        if "overrun_forecast" in forecast_df.columns:
            overrun_7d = float(np.mean(forecast_df["overrun_forecast"].values[:7])) * 100

        lines = [
            f"Next 7 days: average {avg_vol:.1f} surgeries/day "
            f"(peak {peak_vol:.0f} on {str(peak_day)[:10]}).",
        ]
        if overrun_7d is not None:
            lines.append(f"Projected overrun rate: {overrun_7d:.1f}%.")
        else:
            lines.append("Tip: add 'overrun_forecast' column for overrun rate projection.")

        lines += [
            "",
            "Scheduling recommendations:",
            "  • Assign high-complexity cardiac/neuro cases before 11 AM to absorb overrun slack.",
            "  • Reserve 2 overflow OR slots on Monday and peak days.",
            "  • Alert bed management 48 h ahead when forecast volume > 28 surgeries/day.",
        ]

        return "\n".join(lines)

    # ── Discharge bottleneck analysis ────────────────────────────────────────

    def discharge_bottleneck_analysis(self, flow_df: pd.DataFrame) -> dict:
        """
        Identify peak discharge hours, bed pressure risk days, and
        generate scheduling recommendations.

        Parameters
        ----------
        flow_df : pd.DataFrame — patient_flow schema:
            date, hour, admissions, discharges, current_census,
            icu_occupancy, ed_arrivals.

        Returns
        -------
        dict with keys:
            peak_discharge_hours, bed_pressure_days, recommendations, summary_df
        """
        required = ["hour", "discharges", "current_census"]
        missing = [c for c in required if c not in flow_df.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")

        # Peak discharge hours (average across all days)
        hourly = (
            flow_df.groupby("hour")
            .agg(avg_discharges=("discharges", "mean"), avg_census=("current_census", "mean"))
            .reset_index()
        )
        peak_hours = hourly.nlargest(3, "avg_discharges")["hour"].tolist()

        # Bed pressure risk days: days where avg census is in top 15%
        if "date" in flow_df.columns:
            daily_census = flow_df.groupby("date")["current_census"].mean()
            threshold = daily_census.quantile(0.85)
            high_pressure_days = daily_census[daily_census >= threshold]
            # Day-of-week distribution of high pressure
            high_pressure_df = high_pressure_days.reset_index()
            high_pressure_df["date"] = pd.to_datetime(high_pressure_df["date"])
            high_pressure_df["day_of_week"] = high_pressure_df["date"].dt.day_name()
            dow_risk = high_pressure_df["day_of_week"].value_counts().to_dict()
        else:
            dow_risk = {}
            threshold = 0

        summary_df = hourly.copy()
        summary_df["discharge_intensity"] = (
            summary_df["avg_discharges"] / summary_df["avg_discharges"].max() * 100
        ).round(1)

        recs = [
            f"Peak discharge hours: {peak_hours} — ensure social work and transport are staffed during these windows.",
            f"Bed pressure threshold (top 15%): census ≥ {threshold:.0f} patients.",
        ]

        if dow_risk:
            top_dow = max(dow_risk, key=dow_risk.get)
            recs.append(
                f"Highest bed pressure day: {top_dow} — prioritise discharge planning the evening before."
            )

        recs += [
            "Recommendation: start discharge rounds at 8 AM to shift peak from 11-13 to 9-11.",
            "Recommendation: pre-screen next-day discharges by 15:00 to reduce morning bottleneck.",
        ]

        return {
            "peak_discharge_hours": peak_hours,
            "bed_pressure_threshold": float(threshold),
            "day_of_week_risk": dow_risk,
            "recommendations": recs,
            "summary_df": summary_df,
        }

    def plot_patient_flow_heatmap(self, flow_df: pd.DataFrame) -> plt.Figure:
        """
        Heatmap of average hourly census by day-of-week × hour.
        """
        df = flow_df.copy()
        df["date"] = pd.to_datetime(df["date"])
        df["day_of_week"] = df["date"].dt.day_name()

        dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

        pivot = (
            df.groupby(["day_of_week", "hour"])["current_census"]
            .mean()
            .unstack(fill_value=0)
        )
        pivot = pivot.reindex([d for d in dow_order if d in pivot.index])

        fig, ax = plt.subplots(figsize=(16, 5))
        sns.heatmap(
            pivot,
            cmap="Blues",
            annot=False,
            linewidths=0.3,
            ax=ax,
            cbar_kws={"label": "Avg Census"},
        )
        ax.set_title("Patient Census by Day of Week × Hour", fontsize=13, fontweight="bold")
        ax.set_xlabel("Hour of Day")
        ax.set_ylabel("Day of Week")
        fig.tight_layout()
        return fig
