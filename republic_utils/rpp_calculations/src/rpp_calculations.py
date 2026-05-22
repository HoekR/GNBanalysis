import pandas as pd
import numpy as np
from typing import Dict, Iterable, Tuple, Union, Optional


def _should_use_periods(presence_idx, *date_iters) -> bool:
    """
    Return True when any date in presence_idx or date_iters appears to be before 1678
    or cannot safely be represented as a pandas Timestamp (OutOfBounds).
    """
    def _check_index(idx):
        if idx is None:
            return False
        # Normalize container types
        try:
            # keep PeriodIndex shortcut
            if isinstance(idx, pd.PeriodIndex):
                try:
                    return idx.min().year < 1678
                except Exception:
                    return True
            # coerce to pandas Index for uniform inspection
            idx_index = pd.Index(idx)
        except Exception:
            # fallback: inspect as iterable
            try:
                seq = list(idx)
            except Exception:
                return True
            idx_index = pd.Index(seq)

        # If the index contains Period objects, inspect their year directly
        try:
            sample = idx_index[:10].tolist()
            if any(isinstance(x, pd.Period) for x in sample):
                years = [int(x.year) for x in idx_index if isinstance(x, pd.Period)]
                return bool(years) and min(years) < 1678
        except Exception:
            pass

        # Try safe string parsing to datetimes
        try:
            ts = pd.to_datetime(idx_index.astype(str))
            if ts.empty or pd.isna(ts.min()):
                return True
            return ts.min().year < 1678
        except (pd.errors.OutOfBoundsDatetime, OverflowError, ValueError):
            return True
        except Exception:
            # last-resort heuristic: inspect string prefixes
            try:
                for v in idx_index:
                    s = str(v)
                    if len(s) >= 4:
                        y = int(s[:4])
                        if y < 1678:
                            return True
            except Exception:
                return True
            return False

    if _check_index(presence_idx):
        return True
    for it in date_iters:
        if it is None:
            continue
        try:
            candidate = it if isinstance(it, (pd.Index, pd.PeriodIndex, pd.DatetimeIndex)) else list(it)
            if _check_index(candidate):
                return True
        except Exception:
            return True
    return False

def _to_period_index(idx) -> pd.PeriodIndex:
    """Coerce an index-like to PeriodIndex(freq='D') using string conversion fallback."""
    if isinstance(idx, pd.PeriodIndex):
        return idx
    # handle None or empty
    if idx is None:
        return pd.PeriodIndex([], freq='D')
    # If it's a single Period or Timestamp, wrap into list
    try:
        if isinstance(idx, (pd.Period, pd.Timestamp)):
            return pd.PeriodIndex([str(idx)], freq='D')
    except Exception:
        pass
    # Convert iterable -> strings -> parse -> to_period
    try:
        items = list(idx) if not isinstance(idx, (str, bytes)) else [idx]
    except Exception:
        items = [idx]
    str_items = [str(x) for x in items]
    try:
        return pd.PeriodIndex(str_items)
    except Exception:
        return pd.PeriodIndex(str_items, freq='D')


def calculate_rpp_for_period(start_date, end_date, presence_matrix, relevant_dates, *,
                             expected_method='rolling', rolling_window_days=365, eps: float = 1e-9):
    """
    Calculates RPP for a set of dates within a specific period.
    """
    use_periods = _should_use_periods(presence_matrix.index, relevant_dates, [start_date, end_date])

    # Normalize presence to PeriodIndex for internal calculations to avoid Timestamp issues
    if not isinstance(presence_matrix.index, pd.PeriodIndex):
        pm = presence_matrix.copy()
        pm.index = _to_period_index(presence_matrix.index)
    else:
        pm = presence_matrix

    start = pd.Period(str(start_date), freq='D')
    end = pd.Period(str(end_date), freq='D')

    # convert relevant_dates to Periods
    try:
        mentions = _to_period_index(list(relevant_dates)).tolist()
    except Exception:
        mentions = [pd.Period(str(d), freq='D') for d in relevant_dates]

    period_mask = (pm.index >= start) & (pm.index <= end)
    period_presence = pm.loc[period_mask]
    if period_presence.empty:
        return None

    available_dates = [d for d in mentions if (d >= start and d <= end and d in period_presence.index)]
    if not available_dates:
        return None

    observed_presence = period_presence.loc[period_presence.index.isin(available_dates)].sum()

    if expected_method == 'global':
        n_days_period = len(period_presence)
        if n_days_period == 0:
            expected_presence = pd.Series(0.0, index=period_presence.columns)
        else:
            prob_deputy = period_presence.sum() / float(n_days_period)
            total_mentions = len(available_dates)
            expected_presence = prob_deputy * float(total_mentions)
    elif expected_method == 'rolling':
        window = max(1, int(rolling_window_days))
        rolling_prob = period_presence.rolling(window=window, min_periods=1).mean()
        expected_presence = rolling_prob.loc[rolling_prob.index.isin(available_dates)].sum()
    else:
        raise ValueError("expected_method must be 'global' or 'rolling'")

    expected_presence = expected_presence.replace({0: np.nan})
    if eps and eps > 0:
        expected_presence = expected_presence.clip(lower=eps)

    rpp = (observed_presence - expected_presence) / expected_presence
    rpp = rpp.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return rpp


def rpp_matrix_from_person_dates(
    full_presence: pd.DataFrame,
    person_dates: Union[Dict[Union[str,int], Iterable], pd.DataFrame, pd.Series],
    passport_dates: Optional[Iterable] = None,
    expected_method: str = "rolling",
    rolling_window_days: int = 365,
    min_mentions: int = 1,
    eps: float = 1e-9,
    fillna_zero: bool = True,
    return_components: bool = False
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    """
    Vectorised RPP matrix builder.

    Uses vectorized construction for mentions when person_dates is a dict.
    """
    # Decide whether to use Periods (presence & person dates)
    sample_dates_for_check = None
    if isinstance(person_dates, dict):
        for v in person_dates.values():
            sample_dates_for_check = v
            break
    else:
        sample_dates_for_check = getattr(person_dates, 'index', None)

    use_periods = _should_use_periods(full_presence.index, sample_dates_for_check, passport_dates)

    # Normalize full_presence index safely to PeriodIndex
    if not isinstance(full_presence.index, pd.PeriodIndex):
        full_presence = full_presence.copy()
        full_presence.index = _to_period_index(full_presence.index)
    else:
        full_presence = full_presence.copy()

    # Build mentions_df (dates x persons) - vectorized construction for dict input
    if isinstance(person_dates, dict):
        pairs = []
        for pid, dates in person_dates.items():
            if dates is None:
                continue
            for d in dates:
                pairs.append((d, pid))

        if pairs:
            pairs_df = pd.DataFrame(pairs, columns=['date', 'pid'])
            try:
                pairs_df['date'] = _to_period_index(pairs_df['date'])
            except Exception:
                pairs_df['date'] = pairs_df['date'].astype(str).apply(lambda s: pd.Period(s, freq='D'))

            mentions_df = (pairs_df
                           .pivot_table(index='date', columns='pid', values='pid', aggfunc='count', fill_value=0)
                           .astype(int))
            all_pids = list(person_dates.keys())
            mentions_df = mentions_df.reindex(columns=all_pids, fill_value=0)
        else:
            if passport_dates is not None:
                idx = _to_period_index(passport_dates)
            else:
                idx = pd.PeriodIndex([], freq='D')
            mentions_df = pd.DataFrame(0, index=idx, columns=list(person_dates.keys()))

        mentions_df.index = _to_period_index(mentions_df.index)
    else:
        mentions_df = pd.DataFrame(person_dates).copy()
        mentions_df.index = _to_period_index(mentions_df.index)

        if passport_dates is not None:
            passport_idx = _to_period_index(passport_dates)
            mentions_df = mentions_df.reindex(passport_idx, fill_value=0)

    # ensure numeric-and-binary
    mentions_df = mentions_df.apply(pd.to_numeric, errors='coerce').fillna(0).astype(int)

    # restrict to passport_dates if provided (consistent reindex)
    if passport_dates is not None:
        passport_idx = _to_period_index(passport_dates)
        mentions_df = mentions_df.reindex(passport_idx, fill_value=0)

    # drop persons with too few mentions
    mention_counts = (mentions_df > 0).sum(axis=0)
    keep = mention_counts[mention_counts >= min_mentions].index.tolist()
    mentions_df = mentions_df[keep]
    if mentions_df.shape[1] == 0:
        return (pd.DataFrame(), pd.DataFrame(), pd.DataFrame()) if return_components else pd.DataFrame()

    mentions_bin = (mentions_df > 0).astype(int)

    # align presence to mention dates
    presence_sub = full_presence.reindex(mentions_bin.index).fillna(0)

    # observed: persons x politicians (vectorized)
    observed = mentions_bin.T.dot(presence_sub)

    # expected (vectorized)
    if expected_method == 'global':
        n_days = len(presence_sub)
        if n_days == 0:
            expected = pd.DataFrame(0.0, index=mentions_bin.columns, columns=presence_sub.columns)
        else:
            prob_politician = presence_sub.sum(axis=0) / float(n_days)
            total_mentions = mentions_bin.sum(axis=0)
            expected = pd.DataFrame(
                np.outer(total_mentions.values, prob_politician.values),
                index=total_mentions.index,
                columns=prob_politician.index
            )
    elif expected_method == 'rolling':
        window = max(1, int(rolling_window_days))
        rolling_prob = presence_sub.rolling(window=window, min_periods=1).mean()
        expected = mentions_bin.T.dot(rolling_prob)
    else:
        raise ValueError("expected_method must be 'global' or 'rolling'")

    expected_safe = expected.replace({0: np.nan})
    if eps and eps > 0:
        expected_safe = expected_safe.clip(lower=eps)

    rpp_df = (observed - expected) / expected_safe
    rpp_df = rpp_df.replace([np.inf, -np.inf], np.nan)
    if fillna_zero:
        rpp_df = rpp_df.fillna(0.0)

    try:
        if len(keep) > 0 and all(str(x).isdigit() for x in keep):
            rpp_df.index = [int(x) for x in rpp_df.index]
    except Exception:
        pass

    if return_components:
        return rpp_df, observed, expected
    return rpp_df
```# filepath: /Users/rikhoekstra/surfdrive (2)/Republic/GNB_artikel/republic_utils/rpp_calculations/src/rpp_calculations.py
import pandas as pd
import numpy as np
from typing import Dict, Iterable, Tuple, Union, Optional

# ...existing code...

def _should_use_periods(presence_idx, *date_iters) -> bool:
    """
    Return True when any date in presence_idx or date_iters appears to be before 1678
    or cannot safely be represented as a pandas Timestamp (OutOfBounds).
    """
    def _check_index(idx):
        if idx is None:
            return False
        # Normalize container types
        try:
            # keep PeriodIndex shortcut
            if isinstance(idx, pd.PeriodIndex):
                try:
                    return idx.min().year < 1678
                except Exception:
                    return True
            # coerce to pandas Index for uniform inspection
            idx_index = pd.Index(idx)
        except Exception:
            # fallback: inspect as iterable
            try:
                seq = list(idx)
            except Exception:
                return True
            idx_index = pd.Index(seq)

        # If the index contains Period objects, inspect their year directly
        try:
            sample = idx_index[:10].tolist()
            if any(isinstance(x, pd.Period) for x in sample):
                years = [int(x.year) for x in idx_index if isinstance(x, pd.Period)]
                return bool(years) and min(years) < 1678
        except Exception:
            pass

        # Try safe string parsing to datetimes
        try:
            ts = pd.to_datetime(idx_index.astype(str))
            if ts.empty or pd.isna(ts.min()):
                return True
            return ts.min().year < 1678
        except (pd.errors.OutOfBoundsDatetime, OverflowError, ValueError):
            return True
        except Exception:
            # last-resort heuristic: inspect string prefixes
            try:
                for v in idx_index:
                    s = str(v)
                    if len(s) >= 4:
                        y = int(s[:4])
                        if y < 1678:
                            return True
            except Exception:
                return True
            return False

    if _check_index(presence_idx):
        return True
    for it in date_iters:
        if it is None:
            continue
        try:
            candidate = it if isinstance(it, (pd.Index, pd.PeriodIndex, pd.DatetimeIndex)) else list(it)
            if _check_index(candidate):
                return True
        except Exception:
            return True
    return False

def _to_period_index(idx) -> pd.PeriodIndex:
    """Coerce an index-like to PeriodIndex(freq='D') using string conversion fallback."""
    if isinstance(idx, pd.PeriodIndex):
        return idx
    # handle None or empty
    if idx is None:
        return pd.PeriodIndex([], freq='D')
    # If it's a single Period or Timestamp, wrap into list
    try:
        if isinstance(idx, (pd.Period, pd.Timestamp)):
            return pd.PeriodIndex([str(idx)], freq='D')
    except Exception:
        pass
    # Convert iterable -> strings -> parse -> to_period
    try:
        items = list(idx) if not isinstance(idx, (str, bytes)) else [idx]
    except Exception:
        items = [idx]
    str_items = [str(x) for x in items]
    try:
        return pd.to_datetime(pd.Index(str_items)).to_period('D')
    except Exception:
        return pd.PeriodIndex(str_items, freq='D')


def calculate_rpp_for_period(start_date, end_date, presence_matrix, relevant_dates, *,
                             expected_method='rolling', rolling_window_days=365, eps: float = 1e-9):
    """
    Calculates RPP for a set of dates within a specific period.
    """
    use_periods = _should_use_periods(presence_matrix.index, relevant_dates, [start_date, end_date])

    # Normalize presence to PeriodIndex for internal calculations to avoid Timestamp issues
    if not isinstance(presence_matrix.index, pd.PeriodIndex):
        pm = presence_matrix.copy()
        pm.index = _to_period_index(presence_matrix.index)
    else:
        pm = presence_matrix

    start = pd.Period(str(start_date), freq='D')
    end = pd.Period(str(end_date), freq='D')

    # convert relevant_dates to Periods
    try:
        mentions = _to_period_index(list(relevant_dates)).tolist()
    except Exception:
        mentions = [pd.Period(str(d), freq='D') for d in relevant_dates]

    period_mask = (pm.index >= start) & (pm.index <= end)
    period_presence = pm.loc[period_mask]
    if period_presence.empty:
        return None

    available_dates = [d for d in mentions if (d >= start and d <= end and d in period_presence.index)]
    if not available_dates:
        return None

    observed_presence = period_presence.loc[period_presence.index.isin(available_dates)].sum()

    if expected_method == 'global':
        n_days_period = len(period_presence)
        if n_days_period == 0:
            expected_presence = pd.Series(0.0, index=period_presence.columns)
        else:
            prob_deputy = period_presence.sum() / float(n_days_period)
            total_mentions = len(available_dates)
            expected_presence = prob_deputy * float(total_mentions)
    elif expected_method == 'rolling':
        window = max(1, int(rolling_window_days))
        rolling_prob = period_presence.rolling(window=window, min_periods=1).mean()
        expected_presence = rolling_prob.loc[rolling_prob.index.isin(available_dates)].sum()
    else:
        raise ValueError("expected_method must be 'global' or 'rolling'")

    expected_presence = expected_presence.replace({0: np.nan})
    if eps and eps > 0:
        expected_presence = expected_presence.clip(lower=eps)

    rpp = (observed_presence - expected_presence) / expected_presence
    rpp = rpp.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return rpp


def rpp_matrix_from_person_dates(
    full_presence: pd.DataFrame,
    person_dates: Union[Dict[Union[str,int], Iterable], pd.DataFrame, pd.Series],
    passport_dates: Optional[Iterable] = None,
    expected_method: str = "rolling",
    rolling_window_days: int = 365,
    min_mentions: int = 1,
    eps: float = 1e-9,
    fillna_zero: bool = True,
    return_components: bool = False
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    """
    Vectorised RPP matrix builder.

    Uses vectorized construction for mentions when person_dates is a dict.
    """
    # Decide whether to use Periods (presence & person dates)
    sample_dates_for_check = None
    if isinstance(person_dates, dict):
        for v in person_dates.values():
            sample_dates_for_check = v
            break
    else:
        sample_dates_for_check = getattr(person_dates, 'index', None)

    use_periods = _should_use_periods(full_presence.index, sample_dates_for_check, passport_dates)

    # Normalize full_presence index safely to PeriodIndex
    if not isinstance(full_presence.index, pd.PeriodIndex):
        full_presence = full_presence.copy()
        full_presence.index = _to_period_index(full_presence.index)
    else:
        full_presence = full_presence.copy()

    # Build mentions_df (dates x persons) - vectorized construction for dict input
    if isinstance(person_dates, dict):
        pairs = []
        for pid, dates in person_dates.items():
            if dates is None:
                continue
            for d in dates:
                pairs.append((d, pid))

        if pairs:
            pairs_df = pd.DataFrame(pairs, columns=['date', 'pid'])
            try:
                pairs_df['date'] = _to_period_index(pairs_df['date'])
            except Exception:
                pairs_df['date'] = pairs_df['date'].astype(str).apply(lambda s: pd.Period(s, freq='D'))

            mentions_df = (pairs_df
                           .pivot_table(index='date', columns='pid', values='pid', aggfunc='count', fill_value=0)
                           .astype(int))
            all_pids = list(person_dates.keys())
            mentions_df = mentions_df.reindex(columns=all_pids, fill_value=0)
        else:
            if passport_dates is not None:
                idx = _to_period_index(passport_dates)
            else:
                idx = pd.PeriodIndex([], freq='D')
            mentions_df = pd.DataFrame(0, index=idx, columns=list(person_dates.keys()))

        mentions_df.index = _to_period_index(mentions_df.index)
    else:
        mentions_df = pd.DataFrame(person_dates).copy()
        mentions_df.index = _to_period_index(mentions_df.index)

        if passport_dates is not None:
            passport_idx = _to_period_index(passport_dates)
            mentions_df = mentions_df.reindex(passport_idx, fill_value=0)

    # ensure numeric-and-binary
    mentions_df = mentions_df.apply(pd.to_numeric, errors='coerce').fillna(0).astype(int)

    # restrict to passport_dates if provided (consistent reindex)
    if passport_dates is not None:
        passport_idx = _to_period_index(passport_dates)
        mentions_df = mentions_df.reindex(passport_idx, fill_value=0)

    # drop persons with too few mentions
    mention_counts = (mentions_df > 0).sum(axis=0)
    keep = mention_counts[mention_counts >= min_mentions].index.tolist()
    mentions_df = mentions_df[keep]
    if mentions_df.shape[1] == 0:
        return (pd.DataFrame(), pd.DataFrame(), pd.DataFrame()) if return_components else pd.DataFrame()

    mentions_bin = (mentions_df > 0).astype(int)

    # align presence to mention dates
    presence_sub = full_presence.reindex(mentions_bin.index).fillna(0)

    # observed: persons x politicians (vectorized)
    observed = mentions_bin.T.dot(presence_sub)

    # expected (vectorized)
    if expected_method == 'global':
        n_days = len(presence_sub)
        if n_days == 0:
            expected = pd.DataFrame(0.0, index=mentions_bin.columns, columns=presence_sub.columns)
        else:
            prob_politician = presence_sub.sum(axis=0) / float(n_days)
            total_mentions = mentions_bin.sum(axis=0)
            expected = pd.DataFrame(
                np.outer(total_mentions.values, prob_politician.values),
                index=total_mentions.index,
                columns=prob_politician.index
            )
    elif expected_method == 'rolling':
        window = max(1, int(rolling_window_days))
        rolling_prob = presence_sub.rolling(window=window, min_periods=1).mean()
        expected = mentions_bin.T.dot(rolling_prob)
    else:
        raise ValueError("expected_method must be 'global' or 'rolling'")

    expected_safe = expected.replace({0: np.nan})
    if eps and eps > 0:
        expected_safe = expected_safe.clip(lower=eps)

    rpp_df = (observed - expected) / expected_safe
    rpp_df = rpp_df.replace([np.inf, -np.inf], np.nan)
    if fillna_zero:
        rpp_df = rpp_df.fillna(0.0)

    try:
        if len(keep) > 0 and all(str(x).isdigit() for x in keep):
            rpp_df.index = [int(x) for x in rpp_df.index]
    except Exception:
        pass

    if return_components:
        return rpp_df, observed, expected
    return rpp_df