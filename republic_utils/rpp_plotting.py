import pandas as pd
import numpy as np
import plotly.express as px
from typing import Dict, Iterable, Tuple, Union, Optional
from republic_utils.rpp_calculations import build_mentions_df, rpp_from_passport


# def calculate_rpp_for_period(start_date, end_date, presence_matrix, relevant_dates):
#     """
#     Calculates RPP for a set of dates within a specific period (e.g., a year).
#     """
#     # Filter presence for the period
#     period_mask = (presence_matrix.index >= start_date) & (presence_matrix.index <= end_date)
#     period_presence = presence_matrix.loc[period_mask]
    
#     if period_presence.empty:
#         return None

#     # Filter relevant dates that fall within this period
#     # relevant_dates should be a collection of pd.Period or compatible objects
#     period_relevant_dates = [d for d in relevant_dates if start_date <= d <= end_date]
    
#     if not period_relevant_dates:
#         return None

#     # Calculate Observed (O): Sum of deputy presence on days the entity was mentioned
#     observed_presence = period_presence.loc[period_presence.index.isin(period_relevant_dates)].sum()
    
#     # Calculate Expected (E): Total mentions * (Probability of deputy being present)
#     n_days_period = len(period_presence)
#     prob_deputy = period_presence.sum() / n_days_period
#     total_mentions = len(period_relevant_dates)
#     expected_presence = total_mentions * prob_deputy
    
#     # RPP = (O - E) / E
#     rpp = (observed_presence - expected_presence) / expected_presence
#     rpp = rpp.fillna(0).replace([np.inf, -np.inf], 0)
    
#     return rpp


def calculate_rpp_for_period(start_date, end_date, presence_matrix, relevant_dates, *,
                             expected_method='rolling', rolling_window_days=365):
    """
    Calculates RPP for a set of dates within a specific period (e.g., a year).

    New args:
        expected_method: 'global' uses total_mentions * overall_prob_in_period
                         'rolling' (default) uses a rolling mean probability (window in days) and sums
                         the daywise probabilities for the mention dates as expected presence.
        rolling_window_days: integer number of days for the rolling window (used when expected_method=='rolling')
    """
    # Ensure index is PeriodIndex (daily)
    if not isinstance(presence_matrix.index, pd.PeriodIndex):
        pm = presence_matrix.copy()
        pm.index = pd.PeriodIndex(pm.index, freq='D')
    else:
        pm = presence_matrix

    # Filter presence for the period
    period_mask = (pm.index >= start_date) & (pm.index <= end_date)
    period_presence = pm.loc[period_mask]

    if period_presence.empty:
        return None

    # Filter relevant dates that fall within this period
    period_relevant_dates = [d for d in relevant_dates if start_date <= d <= end_date]
    if not period_relevant_dates:
        return None

    # Make sure we only use dates that exist in the presence index
    available_dates = [d for d in period_relevant_dates if d in period_presence.index]
    if not available_dates:
        return None

    # Observed (O): sum of deputy presence on days the entity was mentioned
    observed_presence = period_presence.loc[period_presence.index.isin(available_dates)].sum()

    # Expected (E):
    if expected_method == 'global':
        # Total mentions * (Probability of deputy being present over the whole period)
        n_days_period = len(period_presence)
        prob_deputy = period_presence.sum() / n_days_period
        total_mentions = len(available_dates)
        expected_presence = total_mentions * prob_deputy
    elif expected_method == 'rolling':
        # Compute rolling mean probability per day, then expected presence is the sum of
        # the rolling probabilities on the mention dates (i.e., expected number of presences
        # across those dates).
        # rolling_window_days must be >= 1
        window = max(1, int(rolling_window_days))
        rolling_prob = period_presence.rolling(window=window, min_periods=1).mean()
        # sum per deputy over the available mention dates
        expected_presence = rolling_prob.loc[rolling_prob.index.isin(available_dates)].sum()
    else:
        raise ValueError("expected_method must be 'global' or 'rolling'")

    # RPP = (O - E) / E
    # align observed and expected (both Series indexed by deputy)
    # if expected is zero, avoid division by zero -> set RPP to 0
    expected_presence = expected_presence.replace({0: np.nan})
    rpp = (observed_presence - expected_presence) / expected_presence
    rpp = rpp.fillna(0).replace([np.inf, -np.inf], 0)

    return rpp

# def animate_rpp_evolution(presence_df, delegate_map, 
#                           target_ids=None, mentions_df=None, custom_dates=None,
#                           years=range(1626, 1631), top_n=20, title="RPP Evolution",
#                           expected_method='global', rolling_window_days=365):
#     """
#     Generates an animated RPP plot for a person or entity over time.

#     New args (forwarded to calculate_rpp_for_period):
#         expected_method: 'global' or 'rolling'
#         rolling_window_days: window length in days when expected_method == 'rolling'
#     """
#     # ...existing code up to per-year loop...

#     for year in years:
#         start = pd.Period(f"{year}-01-01", freq='D')
#         end = pd.Period(f"{year}-12-31", freq='D')
        
#         rpp_series = calculate_rpp_for_period(start, end, presence_df, relevant_dates,
#                                               expected_method=expected_method,
#                                               rolling_window_days=rolling_window_days)
        
#         if rpp_series is not None:
#             for dep_id, score in rpp_series.items():
#                 dep_name = delegate_map.get(int(dep_id), str(dep_id))
#                 rpp_data.append({
#                     'Year': year,
#                     'Deputy': dep_name,
#                     'RPP': score
#                 })


def build_mentions_df(person_dates: Dict[Union[str,int], Iterable], index: pd.PeriodIndex) -> pd.DataFrame:
    """Build mentions DataFrame (index must be pd.PeriodIndex)."""
    if not isinstance(index, pd.PeriodIndex):
        raise ValueError('index must be a pd.PeriodIndex')
    cols = list(person_dates.keys())
    M = pd.DataFrame(0, index=index, columns=[str(c) for c in cols], dtype=int)
    for pid, dates in person_dates.items():
        # handle None or empty iterables safely (pandas Index has ambiguous truth value)
        if dates is None:
            continue
        try:
            if len(dates) == 0:
                continue
        except Exception:
            pass
        pdts = pd.PeriodIndex(dates, freq='D')
        inx = pdts.intersection(index)
        if len(inx):
            M.loc[inx, str(pid)] = 1
    return M


def rpp_from_passport(full_presence: pd.DataFrame, mentions_df: pd.DataFrame, *,
                      expected_method: str = 'rolling', rolling_window_days: int = 365,
                      min_mentions: int = 1, eps: float = 1e-9, fillna_zero: bool = True,
                      return_components: bool = False):
    """Compute RPP given presence and a mentions DataFrame. Both indices must be pd.PeriodIndex."""
    if not isinstance(full_presence.index, pd.PeriodIndex) or not isinstance(mentions_df.index, pd.PeriodIndex):
        raise ValueError('both full_presence and mentions_df must use pd.PeriodIndex')
    mentions = mentions_df.apply(pd.to_numeric, errors='coerce').fillna(0).astype(int)
    mentions = mentions.loc[:, (mentions.sum(axis=0) >= min_mentions)]
    if mentions.shape[1] == 0:
        return (pd.DataFrame(), pd.DataFrame(), pd.DataFrame()) if return_components else pd.DataFrame()
    presence_sub = full_presence.reindex(mentions.index).fillna(0)
    observed = mentions.T.dot(presence_sub)
    if expected_method == 'global':
        n = len(presence_sub)
        prob = presence_sub.sum(axis=0) / float(n) if n else 0
        total = mentions.sum(axis=0)
        expected = pd.DataFrame(np.outer(total.values, prob.values), index=total.index, columns=prob.index)
    elif expected_method == 'rolling':
        w = max(1, int(rolling_window_days))
        rolling_prob = presence_sub.rolling(window=w, min_periods=1).mean()
        expected = mentions.T.dot(rolling_prob)
    else:
        raise ValueError("expected_method must be 'global' or 'rolling'")
    expected_safe = expected.replace({0: np.nan}).clip(lower=eps) if eps and eps > 0 else expected.replace({0: np.nan})
    rpp = (observed - expected) / expected_safe
    rpp = rpp.replace([np.inf, -np.inf], np.nan)
    if fillna_zero:
        rpp = rpp.fillna(0)
    if return_components:
        return rpp, observed, expected
    return rpp


def calculate_rpp_for_period(
    start_date,
    end_date,
    full_presence: pd.DataFrame,
    p_dates: Iterable,
    expected_method: str = "rolling",
    rolling_window_days: int = 365,
    eps: float = 1e-9
) -> Optional[pd.Series]:
    """
    Convenience wrapper returning RPP Series for a single person.

    Signature kept similar to earlier notebook usage:
      calculate_rpp_for_period(start_date, end_date, full_presence, p_dates)

    Returns a pandas Series indexed by politician columns (same order as full_presence.columns).
    """
    # build a single-person dict and restrict passport_dates to range using Period methods
    try:
        start_p = pd.Period(str(start_date), freq='D')
        end_p = pd.Period(str(end_date), freq='D')
        passport_idx = pd.period_range(start=start_p, end=end_p, freq='D')
    except Exception:
        passport_idx = None

    person_dates = {0: p_dates}  # temporary key
    if passport_idx is None:
        return None
    mentions_df = build_mentions_df(person_dates, passport_idx)
    rpp = rpp_from_passport(
        full_presence=full_presence,
        mentions_df=mentions_df,
        expected_method=expected_method,
        rolling_window_days=rolling_window_days,
        min_mentions=1,
        eps=eps,
        fillna_zero=False,
        return_components=False
    )
    if rpp.empty:
        return None
    # extract the single row (key 0) and set name None so caller can assign
    row = rpp.iloc[0]
    row.name = None
    return row



def animate_rpp_evolution(presence_df, delegate_map, 
                          target_ids=None, mentions_df=None, custom_dates=None,
                          years=range(1626, 1631), top_n=20, title="RPP Evolution"):
    """
    Generates an animated RPP plot for a person or entity over time.

    Args:
        presence_df (pd.DataFrame): Deputy presence matrix (index=dates, columns=deputy_ids).
        delegate_map (dict): Mapping from deputy_id to deputy_name.
        target_ids (list/str/int, optional): ID(s) to look up in mentions_df.
        mentions_df (pd.DataFrame, optional): Data with 'date' column and person columns.
        custom_dates (list, optional): List of dates (pd.Period or str) to use directly.
        years (iterable): Years to animate.
        top_n (int): Number of top deputies to display.
        title (str): Title of the plot.
    """
    
    # 1. Prepare Dates of Interest
    relevant_dates = []
    
    if custom_dates is not None:
        # Use provided dates directly
        relevant_dates = [pd.Period(str(d), freq='D') for d in custom_dates]
    elif target_ids is not None and mentions_df is not None:
        # Look up dates from mentions_df
        if not isinstance(target_ids, list):
            target_ids = [target_ids]
            
        # Ensure date column is Period
        if not isinstance(mentions_df['date'].iloc[0], pd.Period):
             mentions_df = mentions_df.copy()
             mentions_df['date'] = mentions_df['date'].apply(lambda x: pd.Period(str(x), freq='D'))
        
        # Find rows where ANY of the target_ids are mentioned (>0)
        # Handle column names (str vs int)
        cols_to_check = [tid if tid in mentions_df.columns else str(tid) for tid in target_ids]
        cols_to_check = [c for c in cols_to_check if c in mentions_df.columns]
        
        if not cols_to_check:
            print(f"Warning: None of the target IDs {target_ids} found in mentions data.")
            return None
            
        mask = mentions_df[cols_to_check].sum(axis=1) > 0
        relevant_dates = mentions_df.loc[mask, 'date'].unique()
    else:
        raise ValueError("Must provide either 'custom_dates' OR 'target_ids' and 'mentions_df'.")

    if len(relevant_dates) == 0:
        print("No relevant dates found for the given input.")
        return None

    # 2. Ensure Presence Index is Period
    if not isinstance(presence_df.index[0], pd.Period):
        presence_df = presence_df.copy()
        presence_df.index = pd.PeriodIndex(presence_df.index, freq='D')

    # 3. Calculate RPP per Year
    rpp_data = []
    
    for year in years:
        start = pd.Period(f"{year}-01-01", freq='D')
        end = pd.Period(f"{year}-12-31", freq='D')
        
        rpp_series = calculate_rpp_for_period(start, end, presence_df, relevant_dates)
        
        if rpp_series is not None:
            for dep_id, score in rpp_series.items():
                dep_name = delegate_map.get(int(dep_id), str(dep_id))
                rpp_data.append({
                    'Year': year,
                    'Deputy': dep_name,
                    'RPP': score
                })

    if not rpp_data:
        print("No RPP data could be calculated (check date overlap).")
        return None

    rpp_df = pd.DataFrame(rpp_data)

    # 4. Filter Top Deputies (Consistent across years)
    # We select the top N deputies based on their AVERAGE RPP across all years
    top_deputies = rpp_df.groupby('Deputy')['RPP'].mean().sort_values(ascending=False).head(top_n).index
    filtered_rpp_df = rpp_df[rpp_df['Deputy'].isin(top_deputies)]

    # 5. Determine Fixed Order and Axis Limits
    fixed_order = filtered_rpp_df.groupby('Deputy')['RPP'].mean().sort_values(ascending=False).index.tolist()
    
    # Robust scaling (2nd to 98th percentile)
    y_min = filtered_rpp_df['RPP'].quantile(0.02)
    y_max = filtered_rpp_df['RPP'].quantile(0.98)
    y_limit_min = min(y_min, -0.5) * 1.1
    y_limit_max = max(y_max, 0.5) * 1.1

    # 6. Create Plot
    fig = px.bar(filtered_rpp_df, 
                 x="Deputy", 
                 y="RPP", 
                 animation_frame="Year", 
                 range_y=[y_limit_min, y_limit_max],
                 title=title,
                 color="RPP",
                 color_continuous_scale=px.colors.diverging.Tealrose,
                 color_continuous_midpoint=0,
                 range_color=[y_limit_min, y_limit_max],
                 category_orders={"Deputy": fixed_order})

    fig.update_layout(xaxis_tickangle=-45)
    return fig