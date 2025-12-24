import pandas as pd

def create_period(row):
    """
    Creates a pandas Period object from year, month, and day columns.
    Handles potential errors by returning NaT (Not a Time).
    """
    try:
        return pd.Period(f"{int(row['jaar'])}-{int(row['maand'])}-{int(row['dag'])}")
    except (ValueError, TypeError):
        return pd.NaT


def get_safe_date_index(dates):
    """
    Convert an iterable of dates to a pandas Index.
    Returns a PeriodIndex (freq='D') if any date is before 1678,
    otherwise returns a DatetimeIndex.
    """
    # Ensure input is list-like
    if not isinstance(dates, (pd.Index, pd.Series)):
        dates = pd.Index(dates)

    try:
        # Try creating a PeriodIndex first as it handles older dates well
        pi = pd.PeriodIndex(dates, freq='D')
        
        # If any year < 1678, keep as PeriodIndex
        # We check for valid periods (not NaT)
        valid_pi = pi[pi.notna()]
        if not valid_pi.empty and (valid_pi.year < 1678).any():
            return pi
            
        # Otherwise, convert to DatetimeIndex
        # This is safe because we checked the year range
        return pi.to_timestamp()
    except Exception:
        # Fallback: try standard to_datetime
        return pd.to_datetime(dates, errors='coerce')
