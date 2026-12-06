"""
Forecast evaluation utilities.

Provides standard error metrics (MAE, RMSE, MAPE, coverage) and
visualization helpers for comparing models and diagnosing residuals.
"""

import warnings
from typing import Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

# Consistent colour palette across all plots
PALETTE = {
    "actual": "#2C3E50",
    "sarima": "#E74C3C",
    "prophet": "#3498DB",
    "xgboost": "#2ECC71",
    "interval": "#AED6F1",
    "residual": "#7F8C8D",
}


class ForecastEvaluator:
    """
    Compute forecast accuracy metrics and generate diagnostic plots.
    """

    # ── Scalar metrics ───────────────────────────────────────────────────────

    def mae(self, actual: np.ndarray, predicted: np.ndarray) -> float:
        """Mean Absolute Error."""
        actual, predicted = np.array(actual), np.array(predicted)
        return float(np.mean(np.abs(actual - predicted)))

    def rmse(self, actual: np.ndarray, predicted: np.ndarray) -> float:
        """Root Mean Squared Error."""
        actual, predicted = np.array(actual), np.array(predicted)
        return float(np.sqrt(np.mean((actual - predicted) ** 2)))

    def mape(self, actual: np.ndarray, predicted: np.ndarray) -> float:
        """
        Mean Absolute Percentage Error.
        Zeros in `actual` are excluded to avoid division-by-zero.
        """
        actual, predicted = np.array(actual), np.array(predicted)
        mask = actual != 0
        return float(np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100)

    def coverage(
        self,
        actual: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
    ) -> float:
        """
        Empirical coverage: fraction of actuals within [lower, upper].
        For a 95% interval, well-calibrated coverage should be ~0.95.
        """
        actual = np.array(actual)
        lower = np.array(lower)
        upper = np.array(upper)
        return float(np.mean((actual >= lower) & (actual <= upper)))

    # ── Comparison table ────────────────────────────────────────────────────

    def compare_models(self, results: Dict[str, dict]) -> pd.DataFrame:
        """
        Build a formatted comparison table.

        Parameters
        ----------
        results : dict keyed by model name, each value a dict with keys:
            actual, predicted, lower (optional), upper (optional),
            training_time_s (optional)

        Returns
        -------
        pd.DataFrame — Model | MAE | RMSE | MAPE | Coverage | Training_Time_s
        """
        rows = []
        for model_name, res in results.items():
            actual = res["actual"]
            predicted = res["predicted"]

            row = {
                "Model": model_name,
                "MAE": round(self.mae(actual, predicted), 2),
                "RMSE": round(self.rmse(actual, predicted), 2),
                "MAPE (%)": round(self.mape(actual, predicted), 2),
            }

            if "lower" in res and "upper" in res:
                row["Coverage (95% PI)"] = round(
                    self.coverage(actual, res["lower"], res["upper"]), 3
                )
            else:
                row["Coverage (95% PI)"] = "—"

            row["Training Time (s)"] = round(res.get("training_time_s", 0), 2)
            rows.append(row)

        return pd.DataFrame(rows)

    # ── Visualisations ───────────────────────────────────────────────────────

    def plot_forecast_vs_actual(
        self,
        actual: pd.Series,
        forecast_df: pd.DataFrame,
        title: str = "Forecast vs Actual",
    ) -> plt.Figure:
        """
        Time series plot with actual values and one or more model forecasts.

        Parameters
        ----------
        actual : pd.Series — ground truth with DatetimeIndex.
        forecast_df : pd.DataFrame — columns named after each model,
            index aligned with `actual`. Optionally contains
            '{model}_lower' and '{model}_upper' columns for shading.
        title : str

        Returns
        -------
        matplotlib Figure
        """
        fig, ax = plt.subplots(figsize=(14, 5))

        ax.plot(actual.index, actual.values, color=PALETTE["actual"],
                linewidth=2, label="Actual", zorder=5)

        model_colours = [PALETTE["sarima"], PALETTE["prophet"], PALETTE["xgboost"],
                         "#9B59B6", "#F39C12"]

        forecast_cols = [c for c in forecast_df.columns
                         if not c.endswith("_lower") and not c.endswith("_upper")]

        for i, col in enumerate(forecast_cols):
            colour = model_colours[i % len(model_colours)]
            ax.plot(forecast_df.index, forecast_df[col],
                    color=colour, linewidth=1.8, linestyle="--",
                    label=col, zorder=4)

            lower_col = f"{col}_lower"
            upper_col = f"{col}_upper"
            if lower_col in forecast_df.columns and upper_col in forecast_df.columns:
                ax.fill_between(
                    forecast_df.index,
                    forecast_df[lower_col],
                    forecast_df[upper_col],
                    color=colour,
                    alpha=0.12,
                    label=f"{col} 95% PI",
                )

        ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
        ax.set_xlabel("Date")
        ax.set_ylabel("Value")
        ax.legend(loc="upper left", fontsize=9)
        ax.grid(True, alpha=0.3, linestyle=":")
        sns.despine(ax=ax)
        fig.tight_layout()
        return fig

    def plot_residuals(
        self,
        actual: np.ndarray,
        predicted: np.ndarray,
        model_name: str = "Model",
    ) -> plt.Figure:
        """
        Residual diagnostics: distribution histogram + ACF plot.

        Returns
        -------
        matplotlib Figure with two subplots.
        """
        from statsmodels.graphics.tsaplots import plot_acf

        actual = np.array(actual)
        predicted = np.array(predicted)
        residuals = actual - predicted

        fig = plt.figure(figsize=(13, 4))
        gs = gridspec.GridSpec(1, 2, figure=fig)

        # Left: distribution
        ax_hist = fig.add_subplot(gs[0])
        ax_hist.hist(residuals, bins=40, color=PALETTE["residual"],
                     edgecolor="white", alpha=0.85)
        mu, std = np.mean(residuals), np.std(residuals)
        x_range = np.linspace(residuals.min(), residuals.max(), 200)
        from scipy.stats import norm as sp_norm
        ax_hist.plot(x_range, sp_norm.pdf(x_range, mu, std) * len(residuals) * (residuals.max() - residuals.min()) / 40,
                     color="#E74C3C", linewidth=2, label=f"Normal fit\nμ={mu:.1f}, σ={std:.1f}")
        ax_hist.axvline(0, color="#2C3E50", linewidth=1.2, linestyle="--")
        ax_hist.set_title(f"{model_name} — Residual Distribution", fontsize=12)
        ax_hist.set_xlabel("Residual")
        ax_hist.set_ylabel("Count")
        ax_hist.legend(fontsize=9)
        sns.despine(ax=ax_hist)

        # Right: ACF
        ax_acf = fig.add_subplot(gs[1])
        plot_acf(residuals, lags=min(30, len(residuals) // 2 - 1),
                 ax=ax_acf, color=PALETTE["residual"], alpha=0.05)
        ax_acf.set_title(f"{model_name} — Residual ACF", fontsize=12)
        sns.despine(ax=ax_acf)

        fig.suptitle(f"Residual Diagnostics — {model_name}", fontsize=13, fontweight="bold", y=1.02)
        fig.tight_layout()
        return fig

    def plot_model_comparison_bar(
        self, comparison_df: pd.DataFrame, metric: str = "MAE"
    ) -> plt.Figure:
        """Bar chart comparing models on a single metric."""
        fig, ax = plt.subplots(figsize=(8, 4))
        colours = [PALETTE["sarima"], PALETTE["prophet"], PALETTE["xgboost"],
                   "#9B59B6", "#F39C12"]

        bars = ax.bar(
            comparison_df["Model"],
            comparison_df[metric],
            color=colours[:len(comparison_df)],
            edgecolor="white",
            linewidth=0.8,
        )
        for bar, val in zip(bars, comparison_df[metric]):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + comparison_df[metric].max() * 0.01,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=10)

        ax.set_title(f"Model Comparison — {metric}", fontsize=13, fontweight="bold")
        ax.set_ylabel(metric)
        ax.set_xlabel("")
        sns.despine(ax=ax)
        fig.tight_layout()
        return fig
