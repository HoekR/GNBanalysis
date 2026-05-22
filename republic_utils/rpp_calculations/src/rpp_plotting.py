import pandas as pd
import plotly.express as px
from typing import Iterable, Optional, Mapping, Any

from . import rpp_calculations as rc


def animate_rpp_evolution(presence_df: pd.DataFrame,
                          delegate_map: Mapping,
                          target_ids: Optional[Iterable] = None,
                          mentions_df: Optional[pd.DataFrame] = None,
                          custom_dates: Optional[Iterable] = None,
                          years: Iterable = range(1626, 1631),
                          top_n: int = 20,
                          title: str = "RPP Evolution",
                          expected_method: str = 'rolling',
                          rolling_window_days: int = 365) -> Any:
    """
    Animated bar plot of RPP evolution.

    Delegates heavy computation to rpp_calculations. Uses vectorized pandas ops.
    """
    if custom_dates is not None:
        relevant_dates = list(custom_dates)
    elif target_ids is not None and mentions_df is not None:
        if not isinstance(target_ids, (list, tuple, set)):
            target_ids = [target_ids]
        cols = [c for c in mentions_df.columns if str(c) in set(map(str, target_ids))]
        if not cols:
            raise ValueError("None of the target_ids found in mentions_df columns")
        mask = mentions_df[cols].sum(axis=1) > 0
        relevant_dates = mentions_df.loc[mask, 'date'].unique().tolist()
    else:
        raise ValueError("Provide custom_dates OR (target_ids and mentions_df)")

    if len(relevant_dates) == 0:
        print("No relevant dates found.")
        return None

    use_periods = rc._should_use_periods(presence_df.index, relevant_dates)
    if use_periods:
        if not isinstance(presence_df.index, pd.PeriodIndex):
            presence_df = presence_df.copy()
            presence_df.index = rc._to_period_index(presence_df.index)
        relevant_dates = [pd.Period(str(d), freq='D') for d in relevant_dates]
    else:
        presence_df = presence_df.copy()
        try:
            presence_df.index = pd.to_datetime(presence_df.index).to_period('D')
            # coerce relevant_dates robustly by converting each element to string first
            relevant_dates = pd.to_datetime([str(d) for d in relevant_dates]).to_period('D').tolist()
        except Exception:
            presence_df.index = rc._to_period_index(presence_df.index)
            relevant_dates = [rc._to_period_index([d])[0] for d in relevant_dates]

    rows = []
    for year in years:
        start = pd.Period(f"{year}-01-01", freq='D')
        end = pd.Period(f"{year}-12-31", freq='D')
        series = rc.calculate_rpp_for_period(start, end, presence_df, relevant_dates,
                                             expected_method=expected_method,
                                             rolling_window_days=rolling_window_days)
        if series is None:
            continue
        df = series.reset_index()
        df.columns = ['Deputy_col', 'RPP']
        def map_name(k):
            try:
                return delegate_map.get(int(k), delegate_map.get(str(k), str(k)))
            except Exception:
                return delegate_map.get(str(k), str(k))
        df['Deputy'] = df['Deputy_col'].map(map_name)
        df['Year'] = year
        rows.append(df[['Year', 'Deputy', 'RPP']])

    if not rows:
        print("No RPP computed for any year.")
        return None

    rpp_df = pd.concat(rows, ignore_index=True)

    top_deputies = (rpp_df.groupby('Deputy')['RPP']
                    .mean()
                    .sort_values(ascending=False)
                    .head(top_n)
                    .index.tolist())
    filtered = rpp_df[rpp_df['Deputy'].isin(top_deputies)].copy()

    q02 = filtered['RPP'].quantile(0.02)
    q98 = filtered['RPP'].quantile(0.98)
    y_min = min(q02, -0.5) * 1.1
    y_max = max(q98, 0.5) * 1.1

    order = filtered.groupby('Deputy')['RPP'].mean().sort_values(ascending=False).index.tolist()

    fig = px.bar(filtered, x='Deputy', y='RPP', animation_frame='Year',
                 category_orders={'Deputy': order},
                 range_y=[y_min, y_max],
                 title=title,
                 color='RPP',
                 color_continuous_scale=px.colors.diverging.Tealrose,
                 color_continuous_midpoint=0)
    fig.update_layout(xaxis_tickangle=-45)
    return fig
