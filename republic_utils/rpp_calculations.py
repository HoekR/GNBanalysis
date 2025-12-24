import pandas as pd
import numpy as np
from typing import Dict, Iterable, Union, Optional, Tuple, List
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def build_mentions_df(person_dates: Dict[Union[str, int], Iterable], index: pd.PeriodIndex) -> pd.DataFrame:
    """Build mentions DataFrame (index must be pd.PeriodIndex)."""
    if not isinstance(index, pd.PeriodIndex):
        raise ValueError('index must be a pd.PeriodIndex')
    cols = list(person_dates.keys())
    M = pd.DataFrame(0, index=index, columns=[str(c) for c in cols], dtype=int)
    for pid, dates in person_dates.items():
        if not dates:
            continue
        try:
            pdts = pd.PeriodIndex([pd.Period(str(d), freq='D') for d in dates], freq='D')
        except Exception:
            continue
        inx = pdts.intersection(index)
        if len(inx):
            M.loc[inx, str(pid)] = 1
    return M


def build_mentions_df_from_events(events_df: pd.DataFrame, date_col: str, id_col: str, index: pd.PeriodIndex) -> pd.DataFrame:
    """Build mentions DataFrame from event rows using vectorized pandas operations.

    events_df: DataFrame with at least columns `date_col` and `id_col`.
    `date_col` values are coerced to strings and then to `pd.Period` with freq='D'.
    Returns a DataFrame indexed by `index` (pd.PeriodIndex) with columns for each id (as str)
    and integer counts (0/1 for mentions presence).
    """
    if not isinstance(index, pd.PeriodIndex):
        raise ValueError('index must be a pd.PeriodIndex')
    if date_col not in events_df.columns or id_col not in events_df.columns:
        raise ValueError('date_col and id_col must be columns in events_df')
    if events_df.empty:
        return pd.DataFrame(index=index)

    try:
        periods = pd.PeriodIndex(events_df[date_col].astype(str), freq='D')
    except Exception as e:
        raise ValueError(f'Could not coerce {date_col} values to Period: {e}')

    ev = events_df.copy()
    ev = ev.assign(_period=periods)
    ev = ev[ev['_period'].isin(index)]
    if ev.empty:
        return pd.DataFrame(index=index)

    grouped = ev.groupby(['_period', id_col]).size()
    pivot = grouped.unstack(fill_value=0)
    pivot.index = pd.PeriodIndex(pivot.index, freq='D')
    pivot = pivot.reindex(index, fill_value=0)
    pivot.columns = pivot.columns.astype(str)
    return pivot


def rpp_from_passport(full_presence: pd.DataFrame, mentions_df: pd.DataFrame, *,
                      expected_method: str = 'rolling', rolling_window_days: int = 365,
                      min_mentions: int = 1, eps: float = 1e-9, fillna_zero: bool = True,
                      return_components: bool = False):
    """Compute RPP given presence and a mentions DataFrame. Both indices must be pd.PeriodIndex.

    This implementation avoids `to_datetime` and relies on PeriodIndex semantics.
    """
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


def _l2_normalize_rows(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


def compute_composite_from_passport_df(rpp_df: pd.DataFrame, *, role_sep: str = '_') -> pd.DataFrame:
    """Compute per-person composite RPP DataFrame from a passport RPP matrix.

    Lightweight, dependency-free wrapper mirroring scripts/compute_composite_rpp.py.
    Returns a DataFrame indexed by person id (string) with L2-normalized rows.
    """
    if rpp_df is None or rpp_df.shape[0] == 0:
        return pd.DataFrame()

    cols = list(rpp_df.columns)
    roles = sorted({c.split(role_sep, 1)[0] for c in cols if role_sep in c})
    if not roles:
        raise ValueError('No role-prefixed columns detected')

    role_cols = {r: [c for c in cols if c.startswith(r + role_sep)] for r in roles}

    # keep only numeric person rows (persons have numeric ids)
    is_person = rpp_df.index.to_series().astype(str).str.match(r'^\d+$', na=False)
    persons = rpp_df.loc[is_person].copy()

    feature_cols = sorted(set().union(*role_cols.values()))
    composite = pd.DataFrame(0.0, index=persons.index.map(str), columns=feature_cols, dtype=float)

    for pid, row in persons.iterrows():
        weighted = np.zeros(len(feature_cols), dtype=float)
        total_w = 0.0
        for r in roles:
            cols_r = role_cols[r]
            try:
                vec = row.reindex(cols_r).to_numpy(dtype=float)
            except Exception:
                vec = np.array([np.nan] * len(cols_r), dtype=float)
            count = float(np.nansum(~np.isnan(vec)))
            w = float(np.log1p(count))
            if w <= 0:
                continue
            aligned = pd.Series(row).reindex(feature_cols).fillna(0).to_numpy(dtype=float)
            mask = np.array([1.0 if c in cols_r else 0.0 for c in feature_cols], dtype=float)
            role_vec = aligned * mask
            weighted += w * role_vec
            total_w += w
        if total_w > 0:
            composite.loc[str(pid)] = weighted / total_w
        else:
            composite.loc[str(pid)] = 0.0

    composite = composite.fillna(0.0)
    arr = composite.to_numpy(dtype=float)
    if arr.size == 0:
        return composite
    arr_normed = _l2_normalize_rows(arr)
    composite.iloc[:, :] = arr_normed
    return composite


def compute_per_role_vector_from_passport(rpp_df: pd.DataFrame, person_id: Union[str, int], role: str, *, role_sep: str = '_', feature_weighting: str = 'log1p') -> pd.DataFrame:
    """Compute the per-role composite vector for a single person.

    Returns DataFrame with columns `feature` and `value`.
    """
    cols = list(rpp_df.columns)
    role_names = sorted({c.split(role_sep, 1)[0] for c in cols if role_sep in c})
    if role not in role_names:
        raise KeyError(f'Role "{role}" not found; available: {sorted(role_names)}')
    cols_r = [c for c in cols if c.startswith(role + role_sep)]
    counts = (rpp_df[cols_r] != 0).sum(axis=0).astype(float)
    weights = np.log1p(counts.values) if feature_weighting == 'log1p' else np.ones(len(cols_r), dtype=float)
    pid_s = str(person_id)
    # find row
    idx_bool = rpp_df.index.map(str) == pid_s
    if not idx_bool.any():
        raise KeyError(f'Person id {pid_s} not present in passport RPP matrix')
    vals = rpp_df.loc[idx_bool, cols_r].iloc[0].fillna(0).to_numpy(dtype=float)
    weighted = vals * weights
    norm = np.linalg.norm(weighted)
    if norm > 0:
        weighted = weighted / norm
    return pd.DataFrame({'feature': cols_r, 'value': weighted})


def merge_person_roles_from_passport(rpp_df: pd.DataFrame, person_id: Union[str, int], roles_to_use: Iterable, *, role_sep: str = '_', feature_weighting: str = 'log1p', role_weights: Optional[Iterable] = None, feature_order: Optional[Iterable] = None) -> pd.DataFrame:
    """Merge role-specific vectors for a person into a single composite vector.

    Returns DataFrame with columns `feature` and `value`.
    """
    cols = list(rpp_df.columns)
    role_cols_map = {r: [c for c in cols if c.startswith(r + role_sep)] for r in roles_to_use}

    if feature_order is None:
        feature_order = []
        for r in roles_to_use:
            feature_order.extend(role_cols_map.get(r, []))
    seen = set()
    features = [f for f in feature_order if not (f in seen or seen.add(f))]

    vectors = []
    for r in roles_to_use:
        cols_r = role_cols_map.get(r, [])
        if not cols_r:
            vectors.append(np.zeros(len(features), dtype=float))
            continue
        pid_s = str(person_id)
        idx_bool = rpp_df.index.map(str) == pid_s
        if idx_bool.any():
            vals = rpp_df.loc[idx_bool, cols_r].iloc[0].fillna(0).to_numpy(dtype=float)
        else:
            vals = np.zeros(len(cols_r), dtype=float)
        if feature_weighting == 'log1p':
            counts = (rpp_df[cols_r] != 0).sum(axis=0).astype(float)
            fw = np.log1p(counts.values)
        else:
            fw = np.ones(len(cols_r), dtype=float)
        weighted = vals * fw
        aligned = np.zeros(len(features), dtype=float)
        col_index = {c: i for i, c in enumerate(cols_r)}
        for i, f in enumerate(features):
            if f in col_index:
                aligned[i] = weighted[col_index[f]]
        vectors.append(aligned)

    if role_weights is None:
        role_weights = [1.0] * len(roles_to_use)

    combined = np.zeros(len(features), dtype=float)
    for w, vec in zip(role_weights, vectors):
        combined += w * vec

    norm = np.linalg.norm(combined)
    if norm > 0:
        combined = combined / norm
    return pd.DataFrame({'feature': features, 'value': combined})


def cluster_dataframe(df: pd.DataFrame, n_clusters: int = 4, random_state: int = 42) -> Tuple[np.ndarray, KMeans]:
    """Cluster rows of a DataFrame using KMeans and return labels and fitted model.

    This helper is intentionally simple and self-contained so callers (including
    notebooks) do not need to manipulate kernel globals. The function fills NaNs
    with zeros before clustering and guards the requested `n_clusters` to a
    sensible range based on the number of rows.

    Returns
    -------
    labels : np.ndarray
        Integer cluster labels aligned with `df.index` order.
    model : sklearn.cluster.KMeans
        Fitted KMeans instance.
    """
    if df is None or getattr(df, 'shape', (0, 0))[0] < 1:
        raise ValueError('DataFrame must contain at least one row to cluster')
    X = df.fillna(0).to_numpy(dtype=float)
    k = min(max(2, int(n_clusters)), max(2, X.shape[0] // 2))
    km = KMeans(n_clusters=k, random_state=int(random_state))
    km.fit(X)
    return km.labels_, km


def elbow_inertia(df: pd.DataFrame, k_min: int = 2, k_max: int = 10, random_state: int = 42) -> List[Tuple[int, float]]:
    """Compute inertia (sum of squared distances) for k in [k_min..k_max].

    Returns a list of tuples (k, inertia) sorted by k ascending. Useful for elbow plots.
    """
    if df is None or getattr(df, 'shape', (0, 0))[0] < 2:
        return []
    X = df.fillna(0).to_numpy(dtype=float)
    results: List[Tuple[int, float]] = []
    k_max_safe = min(int(k_max), max(2, X.shape[0] // 2))
    k_min_safe = max(2, int(k_min))
    for k in range(k_min_safe, k_max_safe + 1):
        km = KMeans(n_clusters=k, random_state=int(random_state)).fit(X)
        results.append((k, float(km.inertia_)))
    return results


def optimal_k_silhouette(df: pd.DataFrame, k_min: int = 2, k_max: int = 10, random_state: int = 42) -> Tuple[Optional[int], List[Tuple[int, float]]]:
    """Compute silhouette scores for k in [k_min..k_max] and return best k.

    Returns (best_k, list_of_(k,score)). If silhouette cannot be computed for any k,
    best_k will be None.
    """
    if df is None or getattr(df, 'shape', (0, 0))[0] < 2:
        return None, []
    X = df.fillna(0).to_numpy(dtype=float)
    k_max_safe = min(int(k_max), max(2, X.shape[0] // 2))
    k_min_safe = max(2, int(k_min))
    scores: List[Tuple[int, float]] = []
    best_k: Optional[int] = None
    best_score = -1.0
    for k in range(k_min_safe, k_max_safe + 1):
        # silhouette requires at least 2 clusters and < n_samples clusters
        if k >= X.shape[0]:
            break
        km = KMeans(n_clusters=k, random_state=int(random_state)).fit(X)
        try:
            sc = float(silhouette_score(X, km.labels_))
        except Exception:
            sc = float('nan')
        scores.append((k, sc))
        if not np.isnan(sc) and sc > best_score:
            best_score = sc
            best_k = k
    return best_k, scores


def suggest_k(df: pd.DataFrame, method: str = 'silhouette', k_min: int = 2, k_max: int = 10, random_state: int = 42):
    """Suggest a sensible cluster count using the selected method.

    method: 'silhouette' (default) or 'elbow'. Returns a dict with method results.
    For 'silhouette' returns {'best_k': int or None, 'scores': [(k,score),...]}
    For 'elbow' returns {'inertia': [(k,inertia),...]}.
    """
    method = str(method).lower()
    if method == 'silhouette':
        best_k, scores = optimal_k_silhouette(df, k_min=k_min, k_max=k_max, random_state=random_state)
        return {'best_k': best_k, 'scores': scores}
    elif method == 'elbow':
        inert = elbow_inertia(df, k_min=k_min, k_max=k_max, random_state=random_state)
        return {'inertia': inert}
    else:
        raise ValueError('Unknown method: choose "silhouette" or "elbow"')


# ============================================================================
# Data Loading & Embedding Helpers
# ============================================================================

def load_source_data(data_root: str = 'data/source'):
    """Load all source data files with consistent dtypes.
    
    Returns a dict with keys: persons_info, presidents_info, deputies_info,
    president_presence, deputy_presence, paspoorten.
    """
    from pathlib import Path
    
    data_root = Path(data_root)
    print('Loading source data...')
    
    # Load person info
    persons_info = pd.read_json(data_root / 'persons_info.json')
    if 'Id_persoon' in persons_info.columns:
        persons_info['Id_persoon'] = persons_info['Id_persoon'].astype(str)
    
    # Load politicians info
    presidents_info = pd.read_json(data_root / 'presidents_info.json')
    deputies_info = pd.read_json(data_root / 'deputies_info.json')
    for df in [presidents_info, deputies_info]:
        if 'id' in df.columns:
            df['id'] = df['id'].astype(str)
    
    # Load presence data
    try:
        president_presence = pd.read_parquet(data_root / 'president_presence.parquet')
        deputy_presence = pd.read_parquet(data_root / 'deputy_presence.parquet')
    except FileNotFoundError:
        president_presence = pd.read_csv(data_root / 'president_presence.csv')
        deputy_presence = pd.read_csv(data_root / 'deputy_presence.csv')
       
    
    # Load paspoorten (enriched dataframe)
    paspoorten_candidates = list(data_root.glob('df_enriched_updated_*.parquet'))
    if paspoorten_candidates:
        paspoorten = pd.read_parquet(sorted(paspoorten_candidates)[-1])
    else:
        raise FileNotFoundError('No df_enriched_updated parquet found in data/source')
    
    print(f'  persons_info: {persons_info.shape}')
    print(f'  presidents_info: {presidents_info.shape}')
    print(f'  deputies_info: {deputies_info.shape}')
    print(f'  president_presence: {president_presence.shape}')
    print(f'  deputy_presence: {deputy_presence.shape}')
    print(f'  paspoorten: {paspoorten.shape}')
    
    return {
        'persons_info': persons_info,
        'presidents_info': presidents_info,
        'deputies_info': deputies_info,
        'president_presence': president_presence,
        'deputy_presence': deputy_presence,
        'paspoorten': paspoorten
    }


def compute_embeddings(matrix: pd.DataFrame, method: str = 'pca', n_components: int = 2, 
                      random_state: int = 42, **kwargs) -> Tuple[pd.DataFrame, object]:
    """Compute 2D embeddings for a matrix using PCA, t-SNE, or UMAP.
    
    Args:
        matrix: DataFrame to embed (rows are samples)
        method: 'pca', 'tsne', or 'umap'
        n_components: number of embedding dimensions (default 2)
        random_state: random seed
        **kwargs: method-specific params (perplexity for tsne, n_neighbors for umap)
    
    Returns:
        (embedding_df, model): DataFrame with embedding columns and fitted model
    """
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    
    X = matrix.fillna(0).to_numpy(dtype=float)
    
    if method == 'pca':
        model = PCA(n_components=n_components, random_state=random_state)
    elif method == 'tsne':
        perplexity = min(kwargs.get('perplexity', 30), max(5, X.shape[0] // 3))
        model = TSNE(n_components=n_components, random_state=random_state, perplexity=perplexity)
    elif method == 'umap':
        try:
            from umap import UMAP
            n_neighbors = min(kwargs.get('n_neighbors', 15), max(2, X.shape[0] - 1))
            model = UMAP(n_components=n_components, random_state=random_state, n_neighbors=n_neighbors)
        except ImportError:
            print('UMAP not available, falling back to PCA')
            method = 'pca'
            model = PCA(n_components=n_components, random_state=random_state)
    else:
        raise ValueError(f'Unknown method: {method}')
    
    proj = model.fit_transform(X)
    df = pd.DataFrame(proj, columns=[f'{method}_{i+1}' for i in range(n_components)], index=matrix.index)
    return df, model


def plot_clustering_scatter(embedding_df: pd.DataFrame, cluster_col: str, title: str = 'Clustering Scatter',
                            size_col: Optional[str] = None, hover_name_col: Optional[str] = None, 
                            color_discrete_map: Optional[dict] = None):
    """Create an interactive Plotly scatter plot of embeddings colored by cluster.
    
    Args:
        embedding_df: DataFrame with embedding columns (ending in _1, _2) and cluster_col
        cluster_col: name of column containing cluster labels
        title: plot title
        size_col: optional column for marker size
        hover_name_col: optional column for hover labels
        color_discrete_map: optional dict mapping cluster values to colors
    
    Returns:
        plotly Figure object
    """
    import plotly.express as px
    
    plot_df = embedding_df.copy()
    plot_df[cluster_col] = plot_df[cluster_col].astype(str)
    
    # Auto-detect x/y columns (first pair ending in _1, _2)
    x_col = [c for c in plot_df.columns if c.endswith('_1')][0]
    y_col = [c for c in plot_df.columns if c.endswith('_2')][0]
    
    fig = px.scatter(
        plot_df,
        x=x_col, y=y_col,
        color=cluster_col,
        size=size_col,
        hover_name=hover_name_col,
        title=title,
        color_discrete_map=color_discrete_map
    )
    return fig


def compute_composite_signed(rpp_matrix: pd.DataFrame) -> pd.DataFrame:
    """Compute composite: Signed Log transform + L2 row normalization.
    
    Transformation: sign(x) * log(1 + |x|)
    Preserves negative values (avoidance) while compressing outliers.
    """
    if rpp_matrix is None or rpp_matrix.empty:
        return pd.DataFrame()
        
    # 1. Apply Signed Log transformation
    X = rpp_matrix.fillna(0)
    transformed = np.sign(X) * np.log1p(np.abs(X))
    
    # 2. L2 normalize each row
    norms = np.linalg.norm(transformed.values, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    normalized = transformed.values / norms
    
    return pd.DataFrame(normalized, index=rpp_matrix.index, columns=rpp_matrix.columns)