import numpy as np
import pandas as pd
import networkx as nx
from itertools import combinations
from typing import Tuple

delegate_names = pd.read_parquet("data/delegate_names.parquet").squeeze()
delegates_df = pd.read_parquet('data/delegates_df.parquet')


def get_delegate_name(deputy_id):
    return delegate_names.get(str(deputy_id), str(deputy_id))

def get_delegate_province(deputy_id):
    province = delegates_df.set_index('id').loc[int(deputy_id), 'province']
    return province if pd.notna(province) else 'Unknown'

def get_delegate_by_name(name):
    match = delegates_df[delegates_df['person'].str.contains(name, case=False, na=False)]
    if not match.empty:
        return match.iloc[0]['id']
    return None


# def calculate_ppmi_nppmi(presence_df: pd.DataFrame, k: int = 1):
#     n = len(presence_df)
#     p_i = presence_df.sum(axis=0) / n
#     p_joint = (presence_df.T.dot(presence_df)) / n
#     with np.errstate(divide='ignore', invalid='ignore'):
#         pmi = np.log2(np.where(p_joint > 0, p_joint / (p_i.values[:, None] * p_i.values[None, :]), 1.0))
#     pmi = pd.DataFrame(pmi, index=presence_df.columns, columns=presence_df.columns).fillna(0)
#     ppmi = pmi.clip(lower=0)
#     denom = -np.log2(p_joint.replace(0, np.nan))
#     npmi = pmi.div(denom).replace([np.inf, -np.inf, np.nan], 0)
#     nppmi = npmi.clip(lower=0)
#     return ppmi, nppmi

def calculate_ppmi_nppmi(presence_df: pd.DataFrame, k: int = 1) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    presence_df: rows = sessions/dates, columns = deputy_id (strings) with 0/1
    returns: (ppmi_matrix, nppmi_matrix) indexed by deputy_id
    """
    # p_joint, p_i, p_j
    n = len(presence_df)
    p_i = presence_df.sum(axis=0) / n
    p_joint = (presence_df.T.dot(presence_df)) / n
    # avoid log(0)
    with np.errstate(divide='ignore', invalid='ignore'):
         pmi = np.log2(np.where(p_joint > 0, p_joint / (p_i.values[:, None] * p_i.values[None, :]), 1.0))
    pmi = pd.DataFrame(pmi, index=presence_df.columns, columns=presence_df.columns).fillna(0)
    # k-adjustment if used elsewhere - here we keep standard PMI then clip
    ppmi = pmi.clip(lower=0)
    # Normalized PMI (npmi): divide by -log(p_joint) where p_joint>0
    denom = -np.log2(p_joint.replace(0, np.nan))
    npmi = pmi.div(denom).replace([np.inf, -np.inf, np.nan], 0)
    nppmi = npmi.clip(lower=0)
    return ppmi, nppmi

def build_graph_from_matrix(mat: pd.DataFrame, threshold: float = 0.0, use_abs: bool = False) -> nx.Graph:
    """
    Create undirected Graph from square DataFrame mat (index/columns).
    threshold: edges only if (abs(weight) if use_abs else weight) > threshold
    """
    G = nx.Graph()
    G.add_nodes_from(mat.index.tolist())
    for i, j in combinations(mat.index, 2):
        w = mat.at[i, j]
        test = abs(w) if use_abs else w
        if test > threshold:
            G.add_edge(i, j, weight=float(w))
    return G

def map_names_to_ids(names: list, delegates_df: pd.DataFrame, name_col: str = 'naam', id_col: str = 'persoon_id'):
    """
    Safe mapping of human names to internal IDs. Returns list of ids in same order as names.
    Raises informative KeyError with missing names.
    """
    if name_col not in delegates_df.columns or id_col not in delegates_df.columns:
        raise KeyError(f"delegates_df missing expected columns: {name_col}, {id_col}")
    lookup = delegates_df.set_index(name_col)[id_col].to_dict()
    missing = [n for n in names if n not in lookup]
    if missing:
        raise KeyError(f"Missing {len(missing)} names in delegates_df: {missing[:10]}{'...' if len(missing)>10 else ''}")
    return [lookup[n] for n in names]