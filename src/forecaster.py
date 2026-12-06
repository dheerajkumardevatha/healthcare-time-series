"""
Forecasting models for hospital operations time series.

Three complementary approaches:
  SARIMAForecaster      — classic seasonal ARIMA for daily surgical volume
  ProphetForecaster     — Facebook Prophet with custom seasonalities and regressors
  SurgeryDurationPredictor — GradientBoosting regressor with bootstrap prediction intervals
"""

import time
import warnings
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

warnings.filterwarnings("ignore")


class SARIMAForecaster:
    """
    Seasonal ARIMA model for daily surgical volume and overrun rates.

    Uses statsmodels SARIMAX under the hood. Weekly seasonality (s=7)
    is the dominant cycle in hospital operations data.
    """

    def __init__(self):
        self.model = None
        self.result = None
        self.fitted_values = None
        self._training_series = None

    def fit(
        self,
        series: pd.Series,
        order: Tuple[int, int, int] = (1, 1, 1),
        seasonal_order: Tuple[int, int, int, int] = (1, 1, 1, 7),
    ) -> "SARIMAForecaster":
        """
        Fit SARIMA model to a univariate time series.

        Parameters
        ----------
        series : pd.Series
            Time series with DatetimeIndex (daily frequency recommended).
        order : (p, d, q) ARIMA non-seasonal order.
        seasonal_order : (P, D, Q, s) seasonal order; s=7 for weekly.
        """
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        self._training_series = series.copy()

        self.model = SARIMAX(
            series,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        self.result = self.model.fit(disp=False, maxiter=200)
        self.fitted_values = self.result.fittedvalues
        return self

    def predict(self, steps: int = 30) -> pd.DataFrame:
        """
        Forecast `steps` periods ahead with 95% prediction intervals.

        Returns
        -------
        pd.DataFrame with columns: forecast, lower_95, upper_95
        """
        if self.result is None:
            raise RuntimeError("Call fit() before predict().")

        forecast = self.result.get_forecast(steps=steps)
        summary = forecast.summary_frame(alpha=0.05)

        return pd.DataFrame({
            "forecast": summary["mean"].values,
            "lower_95": summary["mean_ci_lower"].values,
            "upper_95": summary["mean_ci_upper"].values,
        })

    def get_diagnostics(self) -> dict:
        """
        Return model quality diagnostics.

        Returns
        -------
        dict with keys: AIC, BIC, ljung_box_pvalue, n_params
        """
        if self.result is None:
            raise RuntimeError("Call fit() before get_diagnostics().")

        from statsmodels.stats.diagnostic import acorr_ljungbox

        resid = self.result.resid.dropna()
        lb = acorr_ljungbox(resid, lags=[10], return_df=True)
        lb_pvalue = float(lb["lb_pvalue"].iloc[0])

        return {
            "AIC": round(self.result.aic, 2),
            "BIC": round(self.result.bic, 2),
            "ljung_box_pvalue": round(lb_pvalue, 4),
            "n_params": self.result.df_model,
        }


class ProphetForecaster:
    """
    Facebook Prophet model for surgery volume forecasting.

    Adds:
    - Weekly and yearly seasonality
    - Optional external regressors (staff_on_duty, emergency_cases)
    - Holiday / special-day effects (US holidays as proxy for reduced elective volume)
    """

    def __init__(self):
        self.model = None
        self.forecast = None
        self._regressors = []

    def fit(
        self,
        df: pd.DataFrame,
        regressors: Optional[list] = None,
    ) -> "ProphetForecaster":
        """
        Fit Prophet model.

        Parameters
        ----------
        df : pd.DataFrame
            Must contain columns 'ds' (datetime) and 'y' (target).
            Optionally contains regressor columns.
        regressors : list of str, optional
            Column names to add as extra regressors.
        """
        from prophet import Prophet

        self._regressors = regressors or []

        self.model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
            seasonality_mode="multiplicative",
            changepoint_prior_scale=0.05,
            seasonality_prior_scale=10.0,
            interval_width=0.95,
        )

        # Monthly seasonality (Fourier order 3 — captures monthly patterns in scheduling)
        self.model.add_seasonality(name="monthly", period=30.5, fourier_order=3)

        for reg in self._regressors:
            self.model.add_regressor(reg)

        self.model.fit(df)
        return self

    def predict(self, periods: int = 30, future_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Forecast `periods` days ahead.

        Parameters
        ----------
        periods : int
            Number of future periods to forecast (ignored if future_df is provided).
        future_df : pd.DataFrame, optional
            Pre-built future dataframe (must include regressor columns if used).

        Returns
        -------
        pd.DataFrame — full Prophet forecast dataframe.
        """
        if self.model is None:
            raise RuntimeError("Call fit() before predict().")

        if future_df is None:
            future_df = self.model.make_future_dataframe(periods=periods)
            # Fill regressors with median if not provided
            for reg in self._regressors:
                # Will be filled externally; fill with 0 as safe default
                if reg not in future_df.columns:
                    future_df[reg] = 0

        self.forecast = self.model.predict(future_df)
        return self.forecast

    def plot_components(self) -> plt.Figure:
        """Plot trend + seasonality components."""
        if self.forecast is None:
            raise RuntimeError("Call predict() before plot_components().")
        fig = self.model.plot_components(self.forecast)
        return fig


class SurgeryDurationPredictor:
    """
    GradientBoosting regressor that predicts actual surgery duration from pre-operative
    features (complexity, specialty, surgeon, scheduled time, etc.).

    Prediction intervals are derived from bootstrap resampling of the
    training residuals, which is more reliable than quantile regression
    when the error distribution is heteroskedastic.
    """

    def __init__(self, n_bootstrap: int = 100, random_state: int = 42):
        self.n_bootstrap = n_bootstrap
        self.random_state = random_state
        self.model = None
        self._residuals = None
        self._X_train = None
        self._y_train = None

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "SurgeryDurationPredictor":
        """
        Fit GradientBoosting regressor.

        Parameters
        ----------
        X_train : pd.DataFrame — feature matrix.
        y_train : pd.Series — actual surgery duration in minutes.
        """
        from sklearn.ensemble import GradientBoostingRegressor

        self._X_train = X_train.copy()
        self._y_train = y_train.copy()

        self.model = GradientBoostingRegressor(
            n_estimators=400,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            min_samples_leaf=5,
            random_state=self.random_state,
        )
        self.model.fit(X_train, y_train)

        # Compute in-sample residuals for bootstrap intervals
        preds = self.model.predict(X_train)
        self._residuals = y_train.values - preds
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return point predictions."""
        if self.model is None:
            raise RuntimeError("Call fit() before predict().")
        return self.model.predict(X)

    def get_prediction_interval(
        self, X: pd.DataFrame, confidence: float = 0.95
    ) -> pd.DataFrame:
        """
        Bootstrap-based prediction intervals.

        For each test point, adds a random sample of training residuals
        to the point prediction n_bootstrap times, then takes the
        (alpha/2, 1-alpha/2) quantiles.

        Returns
        -------
        pd.DataFrame with columns: predicted, lower_bound, upper_bound
        """
        if self.model is None or self._residuals is None:
            raise RuntimeError("Call fit() before get_prediction_interval().")

        alpha = 1 - confidence
        point_preds = self.model.predict(X)
        rng = np.random.default_rng(self.random_state)

        lower_bounds = []
        upper_bounds = []

        for pred in point_preds:
            bootstrap_preds = pred + rng.choice(self._residuals, size=self.n_bootstrap, replace=True)
            lower_bounds.append(np.quantile(bootstrap_preds, alpha / 2))
            upper_bounds.append(np.quantile(bootstrap_preds, 1 - alpha / 2))

        return pd.DataFrame({
            "predicted": point_preds,
            "lower_bound": lower_bounds,
            "upper_bound": upper_bounds,
        })

    def get_feature_importance(self, feature_names: list) -> pd.DataFrame:
        """Return feature importance sorted by gain."""
        if self.model is None:
            raise RuntimeError("Call fit() before get_feature_importance().")

        importance = self.model.feature_importances_
        return (
            pd.DataFrame({"feature": feature_names, "importance": importance})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )
