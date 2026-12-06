"""
Helper script to generate the three Jupyter notebooks programmatically.
Run once: python notebooks/build_notebooks.py
"""
import json
import os

NB_DIR = os.path.dirname(os.path.abspath(__file__))


def nb(cells):
    """Create a minimal valid nbformat 4 notebook."""
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "cells": cells,
    }


def md(source):
    return {"cell_type": "markdown", "id": os.urandom(4).hex(), "metadata": {}, "source": source}


def code(source):
    return {
        "cell_type": "code",
        "id": os.urandom(4).hex(),
        "metadata": {},
        "source": source,
        "outputs": [],
        "execution_count": None,
    }


# ══════════════════════════════════════════════════════════════════════════
# Notebook 1 — EDA: Hospital Operations
# ══════════════════════════════════════════════════════════════════════════

nb1_cells = [
    md("# 01 · EDA — Hospital Operations\n\n"
       "Exploratory analysis of synthetic hospital operations data: surgery volume patterns, "
       "specialty distribution, overrun drivers, surgeon performance, and seasonal decomposition."),

    code("""\
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose

from data.generate_data import generate_surgeries, generate_daily_operations

sns.set_theme(style='whitegrid', palette='muted')
plt.rcParams['figure.dpi'] = 110

# Generate data
surgeries = generate_surgeries(n_records=15_000)
daily_ops = generate_daily_operations()
daily_ops['date'] = pd.to_datetime(daily_ops['date'])

print(f"Surgeries: {len(surgeries):,} records")
print(f"Daily ops: {len(daily_ops):,} days ({daily_ops['date'].min().date()} → {daily_ops['date'].max().date()})")
surgeries.head(3)
"""),

    code("""\
# ── Cell 2: Surgery volume by day-of-week heatmap ──────────────────────
surgeries['surgery_date'] = pd.to_datetime(surgeries['surgery_date'])
surgeries['week'] = surgeries['surgery_date'].dt.isocalendar().week.astype(int)
surgeries['year'] = surgeries['surgery_date'].dt.isocalendar().year.astype(int)
surgeries['dow'] = surgeries['surgery_date'].dt.day_name()

dow_order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']

pivot = (
    surgeries.groupby(['year','week','dow'])
    .size()
    .reset_index(name='count')
    .groupby(['dow'])['count']
    .mean()
    .reindex(dow_order)
)

fig, ax = plt.subplots(figsize=(10, 4))
bars = ax.bar(dow_order, pivot.values, 
              color=['#2ECC71' if d not in ['Saturday','Sunday'] else '#E74C3C' for d in dow_order])
ax.set_title('Average Daily Surgery Volume by Day of Week', fontsize=13, fontweight='bold')
ax.set_ylabel('Avg Surgeries per Day')
for bar, val in zip(bars, pivot.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3, 
            f'{val:.1f}', ha='center', fontsize=9)
sns.despine()
plt.tight_layout()
plt.show()
print("Monday shows highest volume due to weekend backlog effect.")
"""),

    code("""\
# ── Cell 3: Specialty distribution and overrun rates ──────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 4))

# Volume by specialty
vol = surgeries['specialty'].value_counts()
axes[0].bar(vol.index, vol.values, color=sns.color_palette('Set2', len(vol)))
axes[0].set_title('Surgery Volume by Specialty', fontweight='bold')
axes[0].set_ylabel('Count')
axes[0].tick_params(axis='x', rotation=15)
sns.despine(ax=axes[0])

# Overrun rate by specialty
overrun = surgeries.groupby('specialty')['overrun_flag'].mean().sort_values(ascending=False)
axes[1].bar(overrun.index, overrun.values * 100,
            color=['#E74C3C' if v > 25 else '#3498DB' for v in overrun.values * 100])
axes[1].axhline(overrun.mean() * 100, color='black', linestyle='--', linewidth=1.2, 
                label=f'Mean {overrun.mean()*100:.1f}%')
axes[1].set_title('Overrun Rate (%) by Specialty', fontweight='bold')
axes[1].set_ylabel('Overrun Rate (%)')
axes[1].legend()
axes[1].tick_params(axis='x', rotation=15)
sns.despine(ax=axes[1])

plt.suptitle('Specialty Analysis', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()
"""),

    code("""\
# ── Cell 4: Surgeon performance comparison (anonymised) ────────────────
surgeon_stats = (
    surgeries.groupby('surgeon_id')
    .agg(
        volume=('surgery_id', 'count'),
        overrun_rate=('overrun_flag', 'mean'),
        avg_duration=('actual_duration_min', 'mean'),
    )
    .sort_values('overrun_rate', ascending=False)
)

fig, ax = plt.subplots(figsize=(14, 4))
colours = ['#E74C3C' if r > 0.30 else '#F39C12' if r > 0.22 else '#2ECC71' 
           for r in surgeon_stats['overrun_rate']]
bars = ax.bar(surgeon_stats.index, surgeon_stats['overrun_rate'] * 100, color=colours)
ax.axhline(surgeon_stats['overrun_rate'].mean() * 100, color='#2C3E50',
           linestyle='--', linewidth=1.5, label=f"Mean {surgeon_stats['overrun_rate'].mean()*100:.1f}%")
ax.set_title('Surgeon Overrun Rate (%) — Anonymised', fontsize=13, fontweight='bold')
ax.set_ylabel('Overrun Rate (%)')
ax.set_xlabel('Surgeon ID')
ax.legend()
ax.tick_params(axis='x', rotation=45)
sns.despine()
plt.tight_layout()
plt.show()

high_risk = surgeon_stats[surgeon_stats['overrun_rate'] > 0.30]
print(f"High-risk surgeons (>30% overrun): {list(high_risk.index)}")
"""),

    code("""\
# ── Cell 5: Time-of-day pattern ────────────────────────────────────────
hour_stats = (
    surgeries.groupby('start_hour')
    .agg(
        volume=('surgery_id', 'count'),
        overrun_rate=('overrun_flag', 'mean'),
        avg_duration=('actual_duration_min', 'mean'),
    )
    .reset_index()
)

fig, ax1 = plt.subplots(figsize=(12, 4))
ax2 = ax1.twinx()

ax1.bar(hour_stats['start_hour'], hour_stats['volume'], 
        color='#3498DB', alpha=0.6, label='Volume')
ax2.plot(hour_stats['start_hour'], hour_stats['overrun_rate'] * 100,
         color='#E74C3C', linewidth=2.5, marker='o', markersize=5, label='Overrun %')

ax1.set_title('Surgery Volume and Overrun Rate by Start Hour', fontsize=13, fontweight='bold')
ax1.set_xlabel('Hour of Day')
ax1.set_ylabel('Surgery Count', color='#3498DB')
ax2.set_ylabel('Overrun Rate (%)', color='#E74C3C')

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
sns.despine(right=False)
plt.tight_layout()
plt.show()

peak_hour = hour_stats.loc[hour_stats['volume'].idxmax(), 'start_hour']
print(f"Peak surgery start hour: {peak_hour}:00")
"""),

    code("""\
# ── Cell 6: Complexity × specialty overrun heatmap ─────────────────────
pivot_overrun = (
    surgeries.groupby(['specialty', 'case_complexity'])['overrun_flag']
    .mean()
    .unstack(fill_value=0)
)
col_order = [c for c in ['low','medium','high','critical'] if c in pivot_overrun.columns]
pivot_overrun = pivot_overrun[col_order]

fig, ax = plt.subplots(figsize=(9, 5))
sns.heatmap(pivot_overrun * 100, annot=True, fmt='.1f', cmap='YlOrRd',
            linewidths=0.5, ax=ax, cbar_kws={'label': 'Overrun Rate (%)'})
ax.set_title('Overrun Rate (%) by Specialty × Complexity', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.show()
"""),

    code("""\
# ── Cell 7: Monthly surgery volume trend ──────────────────────────────
daily_ops['month'] = daily_ops['date'].dt.to_period('M')
monthly = daily_ops.groupby('month')['total_surgeries'].sum().reset_index()
monthly['month_str'] = monthly['month'].astype(str)

fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(monthly['month_str'], monthly['total_surgeries'], 
        color='#2C3E50', linewidth=2, marker='o', markersize=4)
ax.fill_between(range(len(monthly)), monthly['total_surgeries'],
                alpha=0.15, color='#3498DB')
ax.set_xticklabels(monthly['month_str'], rotation=45, ha='right', fontsize=8)
ax.set_title('Monthly Total Surgery Volume', fontsize=13, fontweight='bold')
ax.set_ylabel('Total Surgeries')
ax.set_xlabel('Month')
sns.despine()
plt.tight_layout()
plt.show()
"""),

    code("""\
# ── Cell 8: Seasonal decomposition ─────────────────────────────────────
ts = daily_ops.set_index('date')['total_surgeries'].asfreq('D').fillna(method='ffill')

decomp = seasonal_decompose(ts, model='additive', period=7)

fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
components = [
    (ts, 'Observed', '#2C3E50'),
    (decomp.trend, 'Trend', '#3498DB'),
    (decomp.seasonal, 'Seasonal (weekly)', '#2ECC71'),
    (decomp.resid, 'Residual', '#E74C3C'),
]
for ax, (data, label, colour) in zip(axes, components):
    ax.plot(data, color=colour, linewidth=1.2)
    ax.set_ylabel(label, fontsize=10)
    ax.grid(True, alpha=0.3)
    sns.despine(ax=ax)

axes[0].set_title('Seasonal Decomposition — Daily Surgery Volume (Additive, period=7)',
                  fontsize=13, fontweight='bold')
plt.tight_layout()
plt.show()
print("Weekly pattern dominates; trend shows gradual volume growth over the 2-year period.")
"""),

    code("""\
# ── Cell 9: Bed occupancy and discharge correlation ────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 4))

# Occupancy over time
axes[0].plot(daily_ops['date'], daily_ops['bed_occupancy_rate'],
             color='#9B59B6', linewidth=0.8, alpha=0.7)
monthly_occ = daily_ops.set_index('date')['bed_occupancy_rate'].resample('M').mean()
axes[0].plot(monthly_occ.index, monthly_occ.values,
             color='#2C3E50', linewidth=2.5, label='Monthly avg')
axes[0].set_title('Bed Occupancy Rate Over Time', fontweight='bold')
axes[0].set_ylabel('Occupancy Rate')
axes[0].legend()
sns.despine(ax=axes[0])

# Scatter: occupancy vs discharge
axes[1].scatter(daily_ops['bed_occupancy_rate'], daily_ops['discharge_count'],
                alpha=0.3, color='#3498DB', s=15)
z = np.polyfit(daily_ops['bed_occupancy_rate'], daily_ops['discharge_count'], 1)
p = np.poly1d(z)
x_range = np.linspace(daily_ops['bed_occupancy_rate'].min(), daily_ops['bed_occupancy_rate'].max(), 100)
axes[1].plot(x_range, p(x_range), color='#E74C3C', linewidth=2, label='Trend')
corr = daily_ops['bed_occupancy_rate'].corr(daily_ops['discharge_count'])
axes[1].set_title(f'Bed Occupancy vs Discharge Count (r={corr:.2f})', fontweight='bold')
axes[1].set_xlabel('Bed Occupancy Rate')
axes[1].set_ylabel('Daily Discharges')
axes[1].legend()
sns.despine(ax=axes[1])

plt.tight_layout()
plt.show()
"""),

    code("""\
# ── Cell 10: EDA Summary ──────────────────────────────────────────────
print("=" * 60)
print("EDA SUMMARY — Key Findings")
print("=" * 60)
print(f"Total surgeries: {len(surgeries):,}")
print(f"Overall overrun rate: {surgeries['overrun_flag'].mean()*100:.1f}%")
print(f"\\nOverrun by specialty:")
for spec, rate in surgeries.groupby('specialty')['overrun_flag'].mean().sort_values(ascending=False).items():
    print(f"  {spec:<12} {rate*100:.1f}%")
print(f"\\nPeak surgery day: Monday ({pivot['Monday']:.1f} avg)")
print(f"Weekend volume reduction: {(1 - pivot[['Saturday','Sunday']].mean() / pivot[['Monday','Tuesday','Wednesday','Thursday','Friday']].mean()):.0%}")
print(f"\\nBed occupancy range: {daily_ops['bed_occupancy_rate'].min():.2f} – {daily_ops['bed_occupancy_rate'].max():.2f}")
print(f"Flu season avg occupancy (Dec-Feb): {daily_ops[daily_ops['date'].dt.month.isin([12,1,2])]['bed_occupancy_rate'].mean():.2f}")
print(f"Summer avg occupancy (Jun-Aug):     {daily_ops[daily_ops['date'].dt.month.isin([6,7,8])]['bed_occupancy_rate'].mean():.2f}")
"""),
]

# ══════════════════════════════════════════════════════════════════════════
# Notebook 2 — Surgery Time Forecast
# ══════════════════════════════════════════════════════════════════════════

nb2_cells = [
    md("# 02 · Surgery Volume Forecast\n\n"
       "Compare SARIMA and Prophet for forecasting daily surgical volume. "
       "Evaluate 90-day held-out test period with prediction intervals."),

    code("""\
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from data.generate_data import generate_daily_operations
from src.forecaster import SARIMAForecaster, ProphetForecaster
from src.evaluator import ForecastEvaluator

sns.set_theme(style='whitegrid')
plt.rcParams['figure.dpi'] = 110

daily_ops = generate_daily_operations()
daily_ops['date'] = pd.to_datetime(daily_ops['date'])
ts = daily_ops.set_index('date')['total_surgeries'].asfreq('D')

# 90-day test window
train_ts = ts[:-90]
test_ts  = ts[-90:]

print(f"Training: {len(train_ts)} days | Test: {len(test_ts)} days")
print(f"Train range: {train_ts.index[0].date()} → {train_ts.index[-1].date()}")
print(f"Test range:  {test_ts.index[0].date()}  → {test_ts.index[-1].date()}")
"""),

    code("""\
# ── Cell 2: Visualise the full time series ─────────────────────────────
fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(train_ts.index, train_ts.values, color='#2C3E50', linewidth=0.9, label='Training')
ax.plot(test_ts.index,  test_ts.values,  color='#E74C3C', linewidth=1.2, label='Test (90 days)')
ax.axvline(train_ts.index[-1], color='grey', linestyle='--', linewidth=1)
ax.set_title('Daily Surgery Volume — Full Time Series', fontsize=13, fontweight='bold')
ax.set_ylabel('Total Surgeries')
ax.legend()
sns.despine()
plt.tight_layout()
plt.show()
"""),

    code("""\
# ── Cell 3: SARIMA fit and diagnostics ────────────────────────────────
sarima = SARIMAForecaster()
sarima.fit(train_ts, order=(1,1,1), seasonal_order=(1,1,0,7))

diag = sarima.get_diagnostics()
print("SARIMA Diagnostics")
print(f"  AIC:             {diag['AIC']}")
print(f"  BIC:             {diag['BIC']}")
print(f"  Ljung-Box p:     {diag['ljung_box_pvalue']}  (>0.05 = no autocorrelation in residuals)")
print(f"  Model params:    {diag['n_params']}")

# Residual plot
from statsmodels.graphics.tsaplots import plot_acf
resid = sarima.result.resid.dropna()
fig, axes = plt.subplots(1, 2, figsize=(13, 3))
axes[0].plot(resid.index, resid.values, color='#7F8C8D', linewidth=0.8)
axes[0].axhline(0, color='red', linestyle='--', linewidth=1)
axes[0].set_title('SARIMA Residuals')
plot_acf(resid, lags=30, ax=axes[1], color='#3498DB', alpha=0.05)
axes[1].set_title('Residual ACF')
plt.tight_layout()
plt.show()
"""),

    code("""\
# ── Cell 4: Prophet fit and components ────────────────────────────────
prophet_train_df = train_ts.reset_index().rename(
    columns={'date': 'ds', 'total_surgeries': 'y'}
)

prophet = ProphetForecaster()
prophet.fit(prophet_train_df)

# Plot components
future = prophet.model.make_future_dataframe(periods=90)
forecast_full = prophet.predict(future_df=future)
fig = prophet.plot_components()
fig.suptitle('Prophet — Trend & Seasonality Components', fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
plt.show()
"""),

    code("""\
# ── Cell 5: Forecast comparison chart ─────────────────────────────────
sarima_pred = sarima.predict(steps=90)
prophet_test_rows = forecast_full.tail(90)

sarima_fc  = sarima_pred['forecast'].values
sarima_lo  = sarima_pred['lower_95'].values
sarima_hi  = sarima_pred['upper_95'].values
prophet_fc = prophet_test_rows['yhat'].values
prophet_lo = prophet_test_rows['yhat_lower'].values
prophet_hi = prophet_test_rows['yhat_upper'].values

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(test_ts.index, test_ts.values, color='#2C3E50', linewidth=2.2, label='Actual', zorder=5)
ax.plot(test_ts.index, sarima_fc,  color='#E74C3C', linewidth=1.8, linestyle='--', label='SARIMA')
ax.fill_between(test_ts.index, sarima_lo, sarima_hi, color='#E74C3C', alpha=0.12)
ax.plot(test_ts.index, prophet_fc, color='#3498DB', linewidth=1.8, linestyle='--', label='Prophet')
ax.fill_between(test_ts.index, prophet_lo, prophet_hi, color='#3498DB', alpha=0.12)
ax.set_title('Daily Surgery Volume — SARIMA vs Prophet (90-day test window)', fontsize=13, fontweight='bold')
ax.set_xlabel('Date')
ax.set_ylabel('Total Surgeries')
ax.legend()
sns.despine()
plt.tight_layout()
plt.show()
"""),

    code("""\
# ── Cell 6: Error metrics table ────────────────────────────────────────
ev = ForecastEvaluator()
actual = test_ts.values

results = {
    'SARIMA': {
        'actual': actual, 'predicted': sarima_fc,
        'lower': sarima_lo, 'upper': sarima_hi,
    },
    'Prophet': {
        'actual': actual, 'predicted': prophet_fc,
        'lower': prophet_lo, 'upper': prophet_hi,
    },
}
comparison = ev.compare_models(results)
print("\\nModel Comparison Table")
print(comparison.to_string(index=False))
"""),

    code("""\
# ── Cell 7: 30-day forward forecast with intervals ────────────────────
sarima_30 = sarima.predict(steps=30)
future_30 = prophet.model.make_future_dataframe(periods=90 + 30)
prophet_30_full = prophet.predict(future_df=future_30)
prophet_30_rows = prophet_30_full.tail(30)

future_index = pd.date_range(
    start=ts.index[-1] + pd.Timedelta(days=1), periods=30, freq='D'
)

fig, ax = plt.subplots(figsize=(14, 5))
# Show last 90 actual days as context
ax.plot(ts.index[-90:], ts.values[-90:], color='#2C3E50', linewidth=2, label='Recent Actual')
ax.plot(future_index, sarima_30['forecast'].values, 
        color='#E74C3C', linewidth=2, linestyle='--', label='SARIMA Forecast')
ax.fill_between(future_index, sarima_30['lower_95'], sarima_30['upper_95'],
                color='#E74C3C', alpha=0.15, label='SARIMA 95% PI')
ax.plot(future_index, prophet_30_rows['yhat'].values,
        color='#3498DB', linewidth=2, linestyle='--', label='Prophet Forecast')
ax.fill_between(future_index, prophet_30_rows['yhat_lower'], prophet_30_rows['yhat_upper'],
                color='#3498DB', alpha=0.15, label='Prophet 95% PI')
ax.axvline(ts.index[-1], color='grey', linestyle=':', linewidth=1.5, label='Forecast start')
ax.set_title('30-Day Surgery Volume Forecast with 95% Prediction Intervals', 
             fontsize=13, fontweight='bold')
ax.set_ylabel('Total Surgeries')
ax.legend(fontsize=9)
sns.despine()
plt.tight_layout()
plt.show()

print(f"30-day avg forecast — SARIMA:  {sarima_30['forecast'].mean():.1f} surgeries/day")
print(f"30-day avg forecast — Prophet: {prophet_30_rows['yhat'].mean():.1f} surgeries/day")
"""),

    code("""\
# ── Cell 8: Residual diagnostics for best model ────────────────────────
best_model = 'SARIMA' if ev.mae(actual, sarima_fc) < ev.mae(actual, prophet_fc) else 'Prophet'
best_preds = sarima_fc if best_model == 'SARIMA' else prophet_fc
print(f"Better model on 90-day test: {best_model}")

fig = ev.plot_residuals(actual, best_preds, model_name=best_model)
plt.tight_layout()
plt.show()
"""),

    code("""\
# ── Cell 9: Weekly seasonality deep-dive ──────────────────────────────
test_df = pd.DataFrame({'actual': test_ts.values,
                        'sarima': sarima_fc, 'prophet': prophet_fc},
                       index=test_ts.index)
test_df['dow'] = test_df.index.day_name()
dow_order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for ax, model, colour in zip(axes, ['sarima', 'prophet'], ['#E74C3C', '#3498DB']):
    test_df['error'] = np.abs(test_df['actual'] - test_df[model])
    dow_err = test_df.groupby('dow')['error'].mean().reindex(dow_order)
    ax.bar(dow_order, dow_err.values, color=colour, alpha=0.8)
    ax.set_title(f'{model.upper()} — Mean Abs Error by Day of Week', fontweight='bold')
    ax.set_ylabel('MAE (surgeries/day)')
    ax.tick_params(axis='x', rotation=30)
    sns.despine(ax=ax)

plt.suptitle('Forecast Error by Day of Week', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.show()
"""),

    code("""\
# ── Cell 10: Summary ──────────────────────────────────────────────────
print("=" * 55)
print("FORECAST SUMMARY")
print("=" * 55)
print(comparison.to_string(index=False))
print()
print("Key observations:")
print(f"  • Both models capture the strong weekly cycle (s=7).")
print(f"  • SARIMA AIC: {sarima.get_diagnostics()['AIC']}")
print(f"  • Prophet automatically detects yearly seasonality.")
print(f"  • 95% PI coverage: SARIMA={ev.coverage(actual,sarima_lo,sarima_hi):.1%}, "
      f"Prophet={ev.coverage(actual,prophet_lo,prophet_hi):.1%}")
"""),
]

# ══════════════════════════════════════════════════════════════════════════
# Notebook 3 — Discharge Prediction
# ══════════════════════════════════════════════════════════════════════════

nb3_cells = [
    md("# 03 · Discharge Prediction & Bed Management\n\n"
       "XGBoost discharge count prediction, bed occupancy risk calendar, "
       "and hourly patient flow analysis for operational scheduling."),

    code("""\
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

from data.generate_data import generate_daily_operations, generate_patient_flow
from src.feature_engineering import HospitalFeatureEngineer
from src.forecaster import SurgeryDurationPredictor
from src.evaluator import ForecastEvaluator
from src.insights import OperationalInsights

sns.set_theme(style='whitegrid')
plt.rcParams['figure.dpi'] = 110

daily_ops   = generate_daily_operations()
patient_flow = generate_patient_flow()
daily_ops['date']   = pd.to_datetime(daily_ops['date'])
patient_flow['date'] = pd.to_datetime(patient_flow['date'])

print(f"Daily ops: {len(daily_ops)} days | Patient flow: {len(patient_flow):,} hourly records")
daily_ops.head(3)
"""),

    code("""\
# ── Cell 2: Daily discharge patterns by hour ──────────────────────────
hourly_avg = patient_flow.groupby('hour').agg(
    avg_admissions=('admissions', 'mean'),
    avg_discharges=('discharges', 'mean'),
    avg_census=('current_census', 'mean'),
).reset_index()

fig, ax1 = plt.subplots(figsize=(13, 4))
ax2 = ax1.twinx()

width = 0.35
x = np.arange(24)
ax1.bar(x - width/2, hourly_avg['avg_admissions'], width, 
        color='#3498DB', alpha=0.75, label='Avg Admissions')
ax1.bar(x + width/2, hourly_avg['avg_discharges'], width,
        color='#2ECC71', alpha=0.75, label='Avg Discharges')
ax2.plot(x, hourly_avg['avg_census'], color='#E74C3C', linewidth=2.5, 
         marker='o', markersize=4, label='Avg Census')

ax1.set_title('Hourly Patient Flow Patterns', fontsize=13, fontweight='bold')
ax1.set_xlabel('Hour of Day')
ax1.set_ylabel('Avg Admissions / Discharges')
ax2.set_ylabel('Avg Census', color='#E74C3C')
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
ax1.set_xticks(x)
sns.despine(right=False)
plt.tight_layout()
plt.show()
"""),

    code("""\
# ── Cell 3: Feature engineering for discharge prediction ──────────────
fe = HospitalFeatureEngineer()
ops_feat = fe.build_discharge_features(daily_ops)

discharge_feature_cols = [c for c in fe.get_feature_names_discharge() 
                           if c in ops_feat.columns]
print(f"Discharge features: {discharge_feature_cols}")

target = 'discharge_count'
model_df = ops_feat[discharge_feature_cols + [target]].dropna()

X = model_df[discharge_feature_cols]
y = model_df[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, 
                                                      random_state=42, shuffle=False)
print(f"\\nTrain: {len(X_train)} | Test: {len(X_test)}")
"""),

    code("""\
# ── Cell 4: Fit XGBoost and get feature importance ────────────────────
model = SurgeryDurationPredictor(n_bootstrap=100)
model.fit(X_train, y_train)

importance_df = model.get_feature_importance(discharge_feature_cols)

fig, ax = plt.subplots(figsize=(10, 5))
colours = sns.color_palette('RdYlGn_r', len(importance_df))
bars = ax.barh(importance_df['feature'][::-1], importance_df['importance'][::-1], 
               color=colours)
ax.set_title('Feature Importance — Discharge Prediction Model', fontsize=13, fontweight='bold')
ax.set_xlabel('Importance Score')
sns.despine()
plt.tight_layout()
plt.show()

print("\\nTop 5 discharge predictors:")
for _, row in importance_df.head(5).iterrows():
    print(f"  {row['feature']:<35} {row['importance']:.4f}")
"""),

    code("""\
# ── Cell 5: Prediction vs actual with intervals ───────────────────────
ev = ForecastEvaluator()
preds = model.predict(X_test)
pi = model.get_prediction_interval(X_test, confidence=0.95)

test_dates = ops_feat.iloc[len(X_train):len(X_train)+len(X_test)]['date'].values
mae  = ev.mae(y_test.values, preds)
rmse = ev.rmse(y_test.values, preds)
mape = ev.mape(y_test.values, preds)
cov  = ev.coverage(y_test.values, pi['lower_bound'].values, pi['upper_bound'].values)

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(test_dates, y_test.values, color='#2C3E50', linewidth=2, label='Actual', zorder=5)
ax.plot(test_dates, preds, color='#E74C3C', linewidth=1.8, linestyle='--', label='Predicted')
ax.fill_between(test_dates, pi['lower_bound'], pi['upper_bound'],
                color='#E74C3C', alpha=0.15, label='95% PI')
ax.set_title(f'Discharge Count — Predicted vs Actual\\nMAE={mae:.1f} | RMSE={rmse:.1f} | MAPE={mape:.1f}% | 95% PI Coverage={cov:.1%}',
             fontsize=12, fontweight='bold')
ax.set_ylabel('Daily Discharges')
ax.legend()
sns.despine()
plt.tight_layout()
plt.show()
"""),

    code("""\
# ── Cell 6: Bed occupancy risk calendar ───────────────────────────────
daily_ops_indexed = daily_ops.copy()
daily_ops_indexed['year'] = daily_ops_indexed['date'].dt.year
daily_ops_indexed['month'] = daily_ops_indexed['date'].dt.month
daily_ops_indexed['dom'] = daily_ops_indexed['date'].dt.day

# Monthly pivot of occupancy
year = daily_ops_indexed['year'].iloc[-365]  # second year
year_data = daily_ops_indexed[daily_ops_indexed['year'] == year]

pivot_occ = year_data.pivot_table(
    index='month', columns='dom', values='bed_occupancy_rate', aggfunc='mean'
)

fig, ax = plt.subplots(figsize=(16, 6))
sns.heatmap(pivot_occ, cmap='RdYlGn_r', vmin=0.6, vmax=0.98,
            linewidths=0.3, ax=ax, cbar_kws={'label': 'Bed Occupancy Rate'},
            annot=False)
month_names = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
ax.set_yticklabels(month_names[:len(pivot_occ)], rotation=0)
ax.set_title(f'Bed Occupancy Risk Calendar ({year})', fontsize=13, fontweight='bold')
ax.set_xlabel('Day of Month')
ax.set_ylabel('Month')
plt.tight_layout()
plt.show()

high_risk_days = year_data[year_data['bed_occupancy_rate'] >= 0.90]
print(f"High occupancy days (≥90%) in {year}: {len(high_risk_days)}")
print(f"Most common month: {high_risk_days['date'].dt.month_name().mode()[0]}")
"""),

    code("""\
# ── Cell 7: Hourly patient flow heatmap ───────────────────────────────
ins = OperationalInsights()
fig = ins.plot_patient_flow_heatmap(patient_flow)
plt.show()
"""),

    code("""\
# ── Cell 8: Operational recommendations ──────────────────────────────
bottleneck = ins.discharge_bottleneck_analysis(patient_flow)

print("=" * 60)
print("DISCHARGE BOTTLENECK ANALYSIS")
print("=" * 60)
print(f"\\nPeak discharge hours:          {bottleneck['peak_discharge_hours']}")
print(f"Bed pressure threshold (85th):  census ≥ {bottleneck['bed_pressure_threshold']:.0f}")

print("\\nDay-of-week high-pressure distribution:")
for day, count in sorted(bottleneck['day_of_week_risk'].items(), 
                          key=lambda x: -x[1])[:5]:
    print(f"  {day:<12} {count} high-pressure days")

print("\\nOperational Recommendations:")
for rec in bottleneck['recommendations']:
    print(f"  • {rec}")

print(f"\\nModel performance summary:")
print(f"  Discharge MAE:  {mae:.1f} patients/day")
print(f"  Discharge RMSE: {rmse:.1f} patients/day")
print(f"  MAPE:           {mape:.1f}%")
print(f"  95% PI Coverage: {cov:.1%}")
"""),
]

# ── Write notebooks ──────────────────────────────────────────────────────

notebooks = {
    "01_eda_hospital_operations.ipynb": nb(nb1_cells),
    "02_surgery_time_forecast.ipynb":   nb(nb2_cells),
    "03_discharge_prediction.ipynb":    nb(nb3_cells),
}

for fname, notebook in notebooks.items():
    path = os.path.join(NB_DIR, fname)
    with open(path, "w") as f:
        json.dump(notebook, f, indent=1)
    print(f"Written: {path}")

print("\\nAll notebooks generated successfully.")
