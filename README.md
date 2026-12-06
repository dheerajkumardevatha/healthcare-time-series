# healthcare-time-series

Time series forecasting for hospital operations — surgery duration prediction, daily volume forecasting, and patient flow capacity planning.

At Core Mobile I built models to predict surgery duration and patient discharge time for US hospital clients. The data was surgical procedure records: CPT codes (standardised 5-digit procedure identifiers), ASA risk scores, surgeon historical performance, comorbidity flags, and OR operational patterns. Everything ran under HIPAA and FISMA compliance — de-identified patient tokens, role-based access, full audit logging.

This repo uses synthetic data with the same structure to show the forecasting approach. No real patient data.

---

## The core challenge: small data, high stakes

A hospital sees 5,000–8,000 surgeries a year. Not millions. The statistical regime is completely different from e-commerce or gaming analytics — you can't throw gradient boosting at 500 rows and trust the cross-validation.

The constraints that shaped the model choices:
- **Small n** — keep models simple, avoid overfitting, use leave-one-out CV
- **Interpretability** — surgeons and schedulers need to understand why the model predicted what it predicted
- **Irregular seasonality** — Monday backlog effect, holiday slumps, flu season spikes in emergency cases
- **Surgeon variability** — the same procedure takes different surgeons different amounts of time, with different consistency

---

## Quick start

```bash
pip install -r requirements.txt
python demo.py
```

Output:
```
Generated 15,000 surgery records, 730 days operations data
SARIMA forecast — MAE: 3.44 surgeries/day, 95% PI coverage: 98.9%
Prophet forecast — MAE: 2.72 surgeries/day
Surgery duration prediction — MAE: 12.2 minutes
Top overrun risk: Cardiac + High complexity + Afternoon slot (overrun rate 34%)
Next-week capacity: avg 24 surgeries/day, Thursday highest risk
Charts saved to outputs/
```

---

## Model comparison

**SARIMA** handles the statistical time series structure — autocorrelation, trend, weekly seasonality. Good at capturing the Monday backlog pattern. Interpretable parameters.

**Prophet** handles multiple seasonalities and irregular holiday effects more flexibly. Better at the flu-season spike in emergency cases. Easier to add external regressors (staff on duty, emergency case count).

On this synthetic dataset, Prophet edges out SARIMA on MAE (2.72 vs 3.44 surgeries/day). In practice, the right choice depends on how irregular your calendar effects are.

**Surgery duration** uses a GradientBoosting regressor on pre-operative features: procedure type, ASA score, surgeon identity, case complexity, time of day, day of week. MAE of ~12 minutes on a mean duration of ~95 minutes — useful for OR scheduling but not precise enough to rely on for 15-minute slot allocation.

---

## Operational insights

The model output isn't just a forecast number. The `OperationalInsights` class converts it into scheduling recommendations:

```
Top overrun risk combinations:
  Cardiac × High complexity × Afternoon  → 34% overrun rate
  Neuro × Critical × Monday              → 29% overrun rate

Recommendation: Reserve 2 overflow OR slots on Monday and peak days.
Alert bed management 48h ahead when forecast volume > 28 surgeries/day.
Peak discharge hours: 11am–1pm — ensure transport and social work are staffed.
```

---

## Notebooks

- `01_eda_hospital_operations.ipynb` — surgery volume patterns, overrun analysis by specialty and surgeon
- `02_surgery_time_forecast.ipynb` — SARIMA vs Prophet comparison, 30-day forecast with intervals
- `03_discharge_prediction.ipynb` — bed occupancy risk calendar, discharge bottleneck analysis

---

## Stack
Prophet · statsmodels (SARIMA) · scikit-learn · pandas · numpy · matplotlib · seaborn
