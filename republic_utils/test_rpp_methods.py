# Test notebook (py format, open as notebook in VS Code) to compare old (global) vs new (rolling) expected-presence RPP.
# Run this after you have the republic_utils/rpp_plotting.py module available.

# %% [markdown]
# Test RPP methods: global vs rolling expected-presence
# - Generates synthetic presence data for multiple deputies
# - Generates synthetic mention dates for a target entity
# - Computes RPP per year with expected_method='global' and expected_method='rolling'
# - Plots comparison (per-deputy RPP over years) and a difference heatmap.

# %%
import sys, os
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import importlib

# adjust import path to your repo location if needed
ROOT = Path('/Users/rikhoekstra/surfdrive (2)/Republic/GNB_artikel').resolve()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from republic_utils import rpp_plotting
importlib.reload(rpp_plotting)

# %% [markdown]
# Create synthetic presence matrix:
# - daily index for two years
# - N deputies with per-deputy base probability + seasonal variation + noise
# - presence matrix contains 0/1 (present) values.

# %%
rng = np.random.default_rng(42)
start = pd.Timestamp("2019-01-01")
end = pd.Timestamp("2020-12-31")
dates = pd.date_range(start, end, freq="D")
period_index = pd.PeriodIndex(dates, freq='D')

N_DEPUTIES = 40
deputy_ids = np.arange(1000, 1000 + N_DEPUTIES)

# base presence probabilities per deputy
base_probs = rng.uniform(0.05, 0.35, size=N_DEPUTIES)

# seasonal pattern: sin wave across year (more presence mid-year)
day_of_year = dates.dayofyear.values
seasonal = 0.10 * np.sin(2 * np.pi * day_of_year / 365.25)

# better: create matrix (n_days, N_DEPUTIES)
probs = np.zeros((len(dates), N_DEPUTIES))
for j in range(N_DEPUTIES):
    probs[:, j] = base_probs[j] + seasonal + rng.normal(0, 0.02, size=len(dates))

# clip
probs = np.clip(probs, 0.0, 0.95)

# sample presence (0/1)
presence_arr = rng.binomial(1, probs)

presence_df = pd.DataFrame(presence_arr, index=period_index, columns=[str(i) for i in deputy_ids])

# %% [markdown]
# Create synthetic mention dates for a target: clustered mentions around some months
# Use custom_dates for animate_rpp_evolution wrapper or calculate_rpp_for_period.

# %%
# pick 80 mention dates across the two years with clustering
all_dates = pd.Series(dates)
cluster_centers = [pd.Timestamp('2019-03-15'), pd.Timestamp('2019-10-01'), pd.Timestamp('2020-06-10')]
mention_dates = []
for center in cluster_centers:
    # around each center pick ~25 mentions
    center_idx = np.searchsorted(dates, center)
    rel = rng.integers(-20, 20, size=25)
    idxs = np.clip(center_idx + rel, 0, len(dates)-1)
    mention_dates.extend(dates[idxs].tolist())

# add some random additional mentions
mention_dates.extend(rng.choice(dates, size=10).tolist())
mention_dates = sorted(list(set(pd.to_datetime(mention_dates))))
mention_periods = [pd.Period(d, freq='D') for d in mention_dates]

# %% [markdown]
# Helper: compute RPP per year using module function (global vs rolling)
# Note: rpp_plotting.calculate_rpp_for_period expects Period start/end and presence indexed by PeriodIndex

# %%
years = [2019, 2020]
def compute_rpp_by_method(method, rolling_days=365):
    rows = []
    for year in years:
        start_p = pd.Period(f"{year}-01-01", freq='D')
        end_p = pd.Period(f"{year}-12-31", freq='D')
        rpp_series = rpp_plotting.calculate_rpp_for_period(
            start_p, end_p, presence_df, mention_periods,
            expected_method=method, rolling_window_days=rolling_days
        )
        if rpp_series is None:
            continue
        # rpp_series is pandas Series indexed by deputy (strings)
        for dep, score in rpp_series.items():
            rows.append({'year': year, 'deputy': str(dep), 'rpp': float(score)})
    return pd.DataFrame(rows)

df_global = compute_rpp_by_method('global')
df_rolling_30 = compute_rpp_by_method('rolling', rolling_days=30)
df_rolling_365 = compute_rpp_by_method('rolling', rolling_days=365)

# %% [markdown]
# Select top deputies to visualize (by absolute mean RPP difference between methods)
# Create pivoted tables and compute differences.

# %%
pivot_global = df_global.pivot(index='deputy', columns='year', values='rpp').fillna(0)
pivot_rolling30 = df_rolling_30.pivot(index='deputy', columns='year', values='rpp').fillna(0)
pivot_rolling365 = df_rolling_365.pivot(index='deputy', columns='year', values='rpp').fillna(0)

# difference (rolling365 - global) mean absolute across years
diff365 = (pivot_rolling365 - pivot_global).abs().mean(axis=1).sort_values(ascending=False)
top_deputies = diff365.head(12).index.tolist()

# %% [markdown]
# Plot per-deputy RPP over years for global vs rolling (365)
# One small interactive figure per deputy combined.

# %%
fig = go.Figure()
for dep in top_deputies:
    g = pivot_global.loc[dep] if dep in pivot_global.index else pd.Series(0, index=years)
    r = pivot_rolling365.loc[dep] if dep in pivot_rolling365.index else pd.Series(0, index=years)
    fig.add_trace(go.Scatter(x=years, y=g.values, mode='lines+markers', name=f"{dep} (global)", line=dict(dash='dash')))
    fig.add_trace(go.Scatter(x=years, y=r.values, mode='lines+markers', name=f"{dep} (rolling365)"))
fig.update_layout(title="Top deputies: RPP (global vs rolling365)", xaxis_title="Year", yaxis_title="RPP")
fig.show()

# %% [markdown]
# Heatmap of differences (rolling365 - global) for selected deputies

# %%
diff_mat = (pivot_rolling30 - pivot_global).loc[top_deputies].fillna(0)
heat = px.imshow(diff_mat.values,
                x=diff_mat.columns.astype(str),
                y=diff_mat.index,
                color_continuous_scale='RdBu',
                zmin=-np.max(np.abs(diff_mat.values)),
                zmax=np.max(np.abs(diff_mat.values)),
                labels=dict(x="Year", y="Deputy", color="rolling365 - global"))
heat.update_layout(title="RPP difference (rolling30 − global) for top deputies")
heat.show()

# %% [markdown]
# Quick summary table: side-by-side numeric comparison for top deputies

# %%
summary = pd.concat([
    pivot_global.loc[top_deputies].rename(columns=lambda y: f"{y}_global"),
    pivot_rolling30.loc[top_deputies].rename(columns=lambda y: f"{y}_rolling30")
], axis=1).fillna(0)
print(summary)

# %% [markdown]
# Save interactive HTML export for inspection

# %%
out_dir = ROOT / "notebooks" / "outputs"
out_dir.mkdir(parents=True, exist_ok=True)
fig.write_html(out_dir / "rpp_top_comparison_global_vs_rolling30.html")
heat.write_html(out_dir / "rpp_diff_heatmap_rolling30_vs_global.html")
print("Saved HTML outputs to", out_dir)
# %%
