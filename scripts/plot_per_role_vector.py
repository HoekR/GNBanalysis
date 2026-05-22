#!/usr/bin/env python3
"""Plot per-role composite vector CSV/parquet produced by compute_per_role_composite.py

Usage:
    python scripts/plot_per_role_vector.py --person-id 100217 --role delegate
"""
from pathlib import Path
import argparse
import pandas as pd
import matplotlib.pyplot as plt


def load_vector(person_id: str, role: str, in_dir: Path) -> pd.DataFrame:
    base = in_dir / f'person_{person_id}_{role}'
    csv = base.with_suffix('.csv')
    pq = base.with_suffix('.parquet')
    if csv.exists():
        return pd.read_csv(csv)
    if pq.exists():
        return pd.read_parquet(pq)
    raise FileNotFoundError(f'No vector file for {person_id} {role} in {in_dir}')


def plot_vector(df: pd.DataFrame, person_id: str, role: str, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10,4))
    plt.bar(df['feature'], df['value'], color='C0')
    plt.xticks(rotation=90, fontsize=7)
    plt.title(f'Per-role composite — {person_id} ({role})')
    plt.tight_layout()
    out = out_dir / f'person_{person_id}_{role}.png'
    plt.savefig(out)
    plt.close()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--person-id', '-p', required=True)
    p.add_argument('--role', '-r', required=True)
    p.add_argument('--in-dir', default='results/individual/composite_rpp/per_role')
    p.add_argument('--out-dir', default='results/analysis/composite_rpp/per_role_plots')
    args = p.parse_args()

    df = load_vector(str(args.person_id), args.role, Path(args.in_dir))
    out = plot_vector(df, str(args.person_id), args.role, Path(args.out_dir))
    print('Wrote', out)


if __name__ == '__main__':
    main()
