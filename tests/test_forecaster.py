"""
Unit tests for the healthcare time series forecasting package.

Run with: pytest tests/ -v
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Allow running from repo root without installing the package
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.generate_data import generate_surgeries, generate_daily_operations, generate_patient_flow
from src.feature_engineering import HospitalFeatureEngineer
from src.forecaster import SARIMAForecaster, ProphetForecaster, SurgeryDurationPredictor
from src.evaluator import ForecastEvaluator
from src.insights import OperationalInsights


# ── Fixtures ──────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def surgeries():
    return generate_surgeries(n_records=500)


@pytest.fixture(scope="session")
def daily_ops():
    return generate_daily_operations(days=180)


@pytest.fixture(scope="session")
def patient_flow():
    return generate_patient_flow(days=60)


@pytest.fixture(scope="session")
def surgery_features(surgeries):
    fe = HospitalFeatureEngineer()
    return fe.build_surgery_features(surgeries)


@pytest.fixture(scope="session")
def discharge_features(daily_ops):
    fe = HospitalFeatureEngineer()
    return fe.build_discharge_features(daily_ops)


# ── Data generation tests ─────────────────────────────────────────────────

class TestDataGeneration:
    def test_surgery_record_count(self, surgeries):
        assert len(surgeries) == 500

    def test_surgery_columns(self, surgeries):
        expected = [
            "surgery_id", "surgery_date", "day_of_week", "surgeon_id",
            "specialty", "scheduled_duration_min", "actual_duration_min",
            "start_hour", "case_complexity", "anesthesia_type",
            "patient_age_group", "room_id", "overrun_flag",
        ]
        for col in expected:
            assert col in surgeries.columns, f"Missing column: {col}"

    def test_surgeon_range(self, surgeries):
        surgeons = surgeries["surgeon_id"].unique()
        for s in surgeons:
            assert s.startswith("S"), f"Unexpected surgeon id format: {s}"

    def test_overrun_flag_binary(self, surgeries):
        assert set(surgeries["overrun_flag"].unique()).issubset({0, 1})

    def test_overrun_flag_logic(self, surgeries):
        """overrun_flag must be 1 when actual > scheduled * 1.1"""
        over = surgeries[surgeries["overrun_flag"] == 1]
        assert (over["actual_duration_min"] > over["scheduled_duration_min"] * 1.1).all()

    def test_daily_ops_shape(self, daily_ops):
        assert len(daily_ops) == 180
        assert "total_surgeries" in daily_ops.columns
        assert "bed_occupancy_rate" in daily_ops.columns

    def test_bed_occupancy_range(self, daily_ops):
        assert daily_ops["bed_occupancy_rate"].between(0.4, 1.0).all()

    def test_patient_flow_hours(self, patient_flow):
        assert patient_flow["hour"].between(0, 23).all()

    def test_no_negative_admissions(self, patient_flow):
        assert (patient_flow["admissions"] >= 0).all()


# ── Feature engineering tests ─────────────────────────────────────────────

class TestFeatureEngineering:
    def test_cyclical_encoding_range(self, surgery_features):
        for col in ["dow_sin", "dow_cos", "hour_sin", "hour_cos"]:
            assert surgery_features[col].between(-1.001, 1.001).all(), \
                f"{col} values outside [-1, 1]"

    def test_complexity_score_values(self, surgery_features):
        assert surgery_features["complexity_score"].isin([1, 2, 3, 4]).all()

    def test_no_inf_values(self, surgery_features):
        numeric = surgery_features.select_dtypes(include=[np.number])
        assert not np.isinf(numeric.values).any()

    def test_surgeon_overrun_rate_in_range(self, surgery_features):
        col = "surgeon_historical_overrun_rate"
        assert col in surgery_features.columns
        assert surgery_features[col].between(0, 1).all()

    def test_discharge_features_columns(self, discharge_features):
        fe = HospitalFeatureEngineer()
        for col in fe.get_feature_names_discharge():
            assert col in discharge_features.columns, f"Missing: {col}"

    def test_seasonal_index_values(self, discharge_features):
        assert discharge_features["seasonal_index"].between(0.8, 1.3).all()

    def test_no_nan_in_key_features(self, surgery_features):
        fe = HospitalFeatureEngineer()
        feature_cols = [c for c in fe.get_feature_names_surgery() if c in surgery_features.columns]
        nan_counts = surgery_features[feature_cols].isna().sum()
        assert nan_counts.sum() == 0, f"NaN values found:\n{nan_counts[nan_counts > 0]}"


# ── SARIMA forecaster tests ───────────────────────────────────────────────

class TestSARIMAForecaster:
    @pytest.fixture(scope="class")
    def fitted_sarima(self, daily_ops):
        ts = pd.Series(
            daily_ops["total_surgeries"].values,
            index=pd.date_range("2022-01-01", periods=len(daily_ops), freq="D"),
        )
        model = SARIMAForecaster()
        model.fit(ts[:-30], order=(1, 1, 1), seasonal_order=(1, 1, 0, 7))
        return model

    def test_fit_returns_self(self, daily_ops):
        ts = pd.Series(
            daily_ops["total_surgeries"].values[:90],
            index=pd.date_range("2022-01-01", periods=90, freq="D"),
        )
        model = SARIMAForecaster()
        result = model.fit(ts, order=(1, 1, 1), seasonal_order=(0, 1, 0, 7))
        assert result is model

    def test_predict_shape(self, fitted_sarima):
        pred = fitted_sarima.predict(steps=30)
        assert isinstance(pred, pd.DataFrame)
        assert len(pred) == 30
        assert "forecast" in pred.columns
        assert "lower_95" in pred.columns
        assert "upper_95" in pred.columns

    def test_prediction_intervals_valid(self, fitted_sarima):
        pred = fitted_sarima.predict(steps=14)
        assert (pred["upper_95"] >= pred["forecast"]).all()
        assert (pred["forecast"] >= pred["lower_95"]).all()

    def test_diagnostics_keys(self, fitted_sarima):
        diag = fitted_sarima.get_diagnostics()
        for key in ["AIC", "BIC", "ljung_box_pvalue"]:
            assert key in diag

    def test_predict_before_fit_raises(self):
        model = SARIMAForecaster()
        with pytest.raises(RuntimeError):
            model.predict(steps=7)


# ── Prophet forecaster tests ──────────────────────────────────────────────

class TestProphetForecaster:
    @pytest.fixture(scope="class")
    def fitted_prophet(self, daily_ops):
        df = pd.DataFrame({
            "ds": pd.date_range("2022-01-01", periods=len(daily_ops), freq="D"),
            "y": daily_ops["total_surgeries"].values,
        })
        model = ProphetForecaster()
        model.fit(df.iloc[:-30])
        return model, len(daily_ops) - 30

    def test_predict_shape(self, fitted_prophet):
        model, train_len = fitted_prophet
        pred = model.predict(periods=14)
        # Prophet returns training + future rows
        assert len(pred) >= 14

    def test_forecast_has_required_columns(self, fitted_prophet):
        model, _ = fitted_prophet
        pred = model.predict(periods=14)
        for col in ["yhat", "yhat_lower", "yhat_upper", "ds"]:
            assert col in pred.columns

    def test_prediction_intervals_valid(self, fitted_prophet):
        model, _ = fitted_prophet
        pred = model.predict(periods=7).tail(7)
        assert (pred["yhat_upper"] >= pred["yhat"]).all()
        assert (pred["yhat"] >= pred["yhat_lower"]).all()


# ── XGBoost duration predictor tests ─────────────────────────────────────

class TestSurgeryDurationPredictor:
    @pytest.fixture(scope="class")
    def trained_model(self, surgery_features):
        fe = HospitalFeatureEngineer()
        feature_cols = [c for c in fe.get_feature_names_surgery() if c in surgery_features.columns]
        df = surgery_features[feature_cols + ["actual_duration_min"]].dropna()
        X = df[feature_cols]
        y = df["actual_duration_min"]
        model = SurgeryDurationPredictor(n_bootstrap=50)
        model.fit(X.iloc[:400], y.iloc[:400])
        return model, X.iloc[400:], y.iloc[400:], feature_cols

    def test_predict_shape(self, trained_model):
        model, X_test, y_test, _ = trained_model
        preds = model.predict(X_test)
        assert len(preds) == len(X_test)

    def test_prediction_interval_shape(self, trained_model):
        model, X_test, _, _ = trained_model
        pi = model.get_prediction_interval(X_test.head(20))
        assert isinstance(pi, pd.DataFrame)
        assert len(pi) == 20
        assert all(c in pi.columns for c in ["predicted", "lower_bound", "upper_bound"])

    def test_prediction_interval_ordering(self, trained_model):
        model, X_test, _, _ = trained_model
        pi = model.get_prediction_interval(X_test.head(50))
        assert (pi["upper_bound"] >= pi["predicted"]).all()
        assert (pi["predicted"] >= pi["lower_bound"]).all()

    def test_mae_reasonable(self, trained_model):
        """MAE < 40 min on small synthetic dataset is acceptable."""
        model, X_test, y_test, _ = trained_model
        preds = model.predict(X_test)
        mae = float(np.mean(np.abs(y_test.values - preds)))
        assert mae < 40, f"MAE {mae:.1f} exceeds threshold of 40 min"

    def test_feature_importance_length(self, trained_model):
        model, _, _, feature_cols = trained_model
        fi = model.get_feature_importance(feature_cols)
        assert len(fi) == len(feature_cols)
        assert "feature" in fi.columns
        assert "importance" in fi.columns

    def test_predict_before_fit_raises(self):
        model = SurgeryDurationPredictor()
        X = pd.DataFrame({"a": [1, 2, 3]})
        with pytest.raises(RuntimeError):
            model.predict(X)


# ── Evaluator tests ───────────────────────────────────────────────────────

class TestForecastEvaluator:
    def setup_method(self):
        self.ev = ForecastEvaluator()
        self.actual = np.array([10, 20, 30, 40, 50], dtype=float)
        self.predicted = np.array([12, 18, 32, 38, 52], dtype=float)

    def test_mae(self):
        assert self.ev.mae(self.actual, self.predicted) == pytest.approx(2.4, abs=0.01)

    def test_rmse_gt_mae(self):
        assert self.ev.rmse(self.actual, self.predicted) >= self.ev.mae(self.actual, self.predicted)

    def test_mape_positive(self):
        assert self.ev.mape(self.actual, self.predicted) > 0

    def test_perfect_coverage(self):
        lower = self.actual - 5
        upper = self.actual + 5
        assert self.ev.coverage(self.actual, lower, upper) == pytest.approx(1.0)

    def test_zero_coverage(self):
        lower = self.actual + 100
        upper = self.actual + 200
        assert self.ev.coverage(self.actual, lower, upper) == pytest.approx(0.0)

    def test_compare_models_columns(self):
        results = {
            "ModelA": {"actual": self.actual, "predicted": self.predicted},
            "ModelB": {"actual": self.actual, "predicted": self.predicted * 1.1},
        }
        df = self.ev.compare_models(results)
        assert "Model" in df.columns
        assert "MAE" in df.columns
        assert "RMSE" in df.columns
        assert len(df) == 2

    def test_mape_ignores_zeros(self):
        """Should not raise on zero actuals."""
        actual = np.array([0, 10, 20], dtype=float)
        predicted = np.array([1, 11, 21], dtype=float)
        mape = self.ev.mape(actual, predicted)
        assert np.isfinite(mape)


# ── Insights tests ────────────────────────────────────────────────────────

class TestOperationalInsights:
    def setup_method(self):
        self.ins = OperationalInsights()

    def test_overrun_risk_factors_returns_dataframe(self, surgery_features):
        df = self.ins.overrun_risk_factors(surgery_features)
        assert isinstance(df, pd.DataFrame)
        assert "overrun_rate_pct" in df.columns
        assert "risk_level" in df.columns

    def test_overrun_risk_sorted_descending(self, surgery_features):
        df = self.ins.overrun_risk_factors(surgery_features)
        assert (df["overrun_rate"].diff().dropna() <= 0).all()

    def test_capacity_forecast_summary_string(self):
        fc_df = pd.DataFrame({
            "forecast": np.random.normal(22, 3, 30),
        }, index=pd.date_range("2024-02-01", periods=30, freq="D"))
        summary = self.ins.capacity_forecast_summary(fc_df)
        assert isinstance(summary, str)
        assert "surgeries/day" in summary

    def test_discharge_bottleneck_keys(self, patient_flow):
        result = self.ins.discharge_bottleneck_analysis(patient_flow)
        assert "peak_discharge_hours" in result
        assert "recommendations" in result
        assert "summary_df" in result
        assert isinstance(result["peak_discharge_hours"], list)
        assert len(result["peak_discharge_hours"]) == 3

    def test_missing_column_raises(self):
        bad_df = pd.DataFrame({"hour": [0, 1], "admissions": [5, 3]})
        with pytest.raises(ValueError):
            self.ins.discharge_bottleneck_analysis(bad_df)
