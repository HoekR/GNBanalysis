#!/usr/bin/env python3
"""Compute a per-person, per-role composite RPP vector.

Weights: `weight = log1p(count)` where `count` is the number of non-zero occurrences
for each feature within the role across the passport RPP matrix. The resulting
vector is L2-normalized.

Saves output as CSV and parquet under `results/individual/composite_rpp/per_role/`.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import sys


def load_latest_passport(data_root: Path) -> pd.DataFrame:
    files = sorted(list(data_root.glob('*.parquet')))
    if not files:
        raise FileNotFoundError(f'No passport parquet files found in {data_root}')
    df = pd.read_parquet(files[-1])
    df.index = df.index.map(lambda x: str(x))
    return df


def detect_roles(rpp_df: pd.DataFrame):
    cols = list(rpp_df.columns)
    roles = sorted({c.split('_', 1)[0] for c in cols if '_' in c})
    role_cols = {r: [c for c in cols if c.startswith(r + '_')] for r in roles}
    return roles, role_cols


def compute_per_role_vector(rpp: pd.DataFrame, pid: str, role: str, role_cols_map: dict) -> pd.DataFrame:
    if role not in role_cols_map:
        raise KeyError(f'Role "{role}" not found; available: {sorted(role_cols_map.keys())}')
    cols_r = role_cols_map[role]
    # counts per feature (how many non-zero across people)
    counts = (rpp[cols_r] != 0).sum(axis=0).astype(float)
    weights = np.log1p(counts.values)

    if pid not in rpp.index:
        raise KeyError(f'Person id {pid} not present in passport RPP matrix')

    vals = rpp.loc[pid, cols_r].fillna(0).to_numpy(dtype=float)
    weighted = vals * weights
    norm = np.linalg.norm(weighted)
    if norm > 0:
        weighted = weighted / norm

    df_out = pd.DataFrame({'feature': cols_r, 'value': weighted})
    return df_out


def main(argv=None):
    p = argparse.ArgumentParser(description='Compute per-person per-role composite RPP vector')
    p.add_argument('--person-id', '-p', required=True, help='Person numeric id')
    p.add_argument('--role', '-r', required=True, help='Role short name (e.g. deputy, president)')
    p.add_argument('--data-root', default='results/individual/passport_rpp_matrix', help='Directory with passport parquet files')
    p.add_argument('--out-dir', default='results/individual/composite_rpp/per_role', help='Output directory')
    p.add_argument('--csv', action='store_true', help='Also write CSV (default: yes)')
    args = p.parse_args(argv)

    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rpp = load_latest_passport(data_root)
    roles, role_cols = detect_roles(rpp)

    pid_s = str(args.person_id)
    df_vec = compute_per_role_vector(rpp, pid_s, args.role, role_cols)

    base = out_dir / f'person_{pid_s}_{args.role}'
    csv_path = base.with_suffix('.csv')
    pq_path = base.with_suffix('.parquet')

    df_vec.to_parquet(pq_path, index=False)
    # write csv for easy inspection
    df_vec.to_csv(csv_path, index=False)

    print('Wrote', pq_path)
    print('Wrote', csv_path)


if __name__ == '__main__':
    main()
