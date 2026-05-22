#!/usr/bin/env python3
"""Merge a person's role-specific RPP vectors into a single composite.

Algorithm (defaults):
- feature weighting: per-role `log1p(count)` where count is non-zero occurrences
  for that feature within the role
- role scalar weights: equal (1.0 each)
- combine weighted role vectors, then L2-normalize final vector

Saves CSV/parquet and an optional PNG. Writes a small YAML metadata file describing inputs.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import yaml
import matplotlib.pyplot as plt


def load_persons_map():
    base = Path('data/source')
    maps = {}
    # presidents_info.json and deputies_info.json may contain mappings keyed by id
    for fname in ('presidents_info.json', 'deputies_info.json', 'persons_info.json'):
        p = base / fname
        if not p.exists():
            continue
        try:
            raw = json.loads(p.read_text(encoding='utf8'))
        except Exception:
            continue
        # raw may be dict or list; try to build id->name
        if isinstance(raw, dict):
            # try common keys
            if 'Id_persoon' in raw:
                id_map = raw.get('Id_persoon', {})
                short_map = raw.get('short_name', {})
                fullname_map = raw.get('fullname', {})
                for k, pid in id_map.items():
                    if pid is None:
                        continue
                    pid_s = str(pid)
                    name = short_map.get(k) or fullname_map.get(k)
                    if name:
                        maps[pid_s] = str(name)
            else:
                for k, v in raw.items():
                    try:
                        int(k)
                        maps[str(k)] = str(v)
                    except Exception:
                        continue
        elif isinstance(raw, list):
            for row in raw:
                pid = row.get('Id_persoon') or row.get('id')
                name = row.get('short_name') or row.get('fullname') or row.get('persoon') or row.get('name')
                if pid is not None:
                    maps[str(pid)] = str(name if name is not None else pid)
    return maps


def load_latest_passport(data_root: Path) -> pd.DataFrame:
    files = sorted(list(Path(data_root).glob('*.parquet')))
    if not files:
        raise FileNotFoundError('No passport parquet files found')
    df = pd.read_parquet(files[-1])
    df.index = df.index.map(lambda x: str(x))
    return df


def load_global_ordering(comp_path: Path):
    if comp_path.exists():
        comp = pd.read_parquet(comp_path)
        return list(comp.sum(axis=0).sort_values(ascending=False).index)
    return None


def detect_roles(rpp_df: pd.DataFrame):
    cols = list(rpp_df.columns)
    roles = sorted({c.split('_', 1)[0] for c in cols if '_' in c})
    role_cols = {r: [c for c in cols if c.startswith(r + '_')] for r in roles}
    return roles, role_cols


def compute_role_feature_weights(rpp: pd.DataFrame, cols_r):
    counts = (rpp[cols_r] != 0).sum(axis=0).astype(float)
    return np.log1p(counts.values)


def merge_person_roles(rpp: pd.DataFrame, pid: str, role_cols_map: dict, roles_to_use, feature_order=None, feature_weighting='log1p', role_weights=None):
    pid_s = str(pid)
    # determine feature set
    if feature_order is None:
        # union of all role cols
        feature_order = []
        for r in roles_to_use:
            feature_order.extend(role_cols_map.get(r, []))
    # preserve order, remove duplicates
    seen = set()
    features = [f for f in feature_order if not (f in seen or seen.add(f))]

    # build per-role weighted vectors
    vectors = []
    for r in roles_to_use:
        cols_r = role_cols_map.get(r, [])
        if not cols_r:
            vec = np.zeros(len(features), dtype=float)
            vectors.append(vec)
            continue
        # extract raw values for pid across cols_r
        if pid_s in rpp.index:
            vals = rpp.loc[pid_s].reindex(cols_r).fillna(0).to_numpy(dtype=float)
        else:
            vals = np.zeros(len(cols_r), dtype=float)
        # compute feature weights for this role
        if feature_weighting == 'log1p':
            fw = compute_role_feature_weights(rpp, cols_r)
        else:
            fw = np.ones(len(cols_r), dtype=float)
        weighted = vals * fw
        # align to global features
        aligned = np.zeros(len(features), dtype=float)
        col_index = {c: i for i, c in enumerate(cols_r)}
        for i, f in enumerate(features):
            if f in col_index:
                aligned[i] = weighted[col_index[f]]
        vectors.append(aligned)

    # role scalar weights
    if role_weights is None:
        role_weights = [1.0] * len(roles_to_use)

    # combine
    combined = np.zeros(len(features), dtype=float)
    for w, vec in zip(role_weights, vectors):
        combined += w * vec

    # L2-normalize
    norm = np.linalg.norm(combined)
    if norm > 0:
        combined = combined / norm

    df_out = pd.DataFrame({'feature': features, 'value': combined})
    return df_out


def plot_vector(df: pd.DataFrame, person_id: str, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10,3))
    plt.bar(df['feature'], df['value'], color='C2')
    plt.xticks(rotation=90, fontsize=7)
    plt.title(f'Merged per-person composite — {person_id}')
    plt.tight_layout()
    out = out_dir / f'person_{person_id}_merged.png'
    plt.savefig(out)
    plt.close()
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--person-id', '-p', required=True)
    p.add_argument('--roles', default='delegate,president', help='Comma-separated roles to merge')
    p.add_argument('--data-root', default='results/individual/passport_rpp_matrix')
    p.add_argument('--composite-path', default='results/individual/composite_rpp/composite_rpp.parquet')
    p.add_argument('--out-dir', default='results/individual/composite_rpp/merged_per_person')
    p.add_argument('--plot', action='store_true', help='Emit PNG plot')
    p.add_argument('--feature-weighting', choices=['log1p', 'uniform'], default='log1p')
    p.add_argument('--role-weights', default=None, help='Comma-separated numeric role weights; overrides equal weights')
    args = p.parse_args(argv)

    rpp = load_latest_passport(Path(args.data_root))
    roles_all, role_cols = detect_roles(rpp)
    roles_to_use = [r.strip() for r in args.roles.split(',') if r.strip()]

    # feature order prefer global composite
    feature_order = load_global_ordering(Path(args.composite_path))

    if args.role_weights:
        role_weights = [float(x) for x in args.role_weights.split(',')]
    else:
        role_weights = None

    df_out = merge_person_roles(rpp, args.person_id, role_cols, roles_to_use, feature_order=feature_order, feature_weighting=args.feature_weighting, role_weights=role_weights)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / f'person_{args.person_id}_merged'
    csv = base.with_suffix('.csv')
    pq = base.with_suffix('.parquet')
    meta = base.with_suffix('.yaml')
    df_out.to_csv(csv, index=False)
    df_out.to_parquet(pq, index=False)

    meta_obj = {
        'person_id': args.person_id,
        'roles': roles_to_use,
        'feature_weighting': args.feature_weighting,
        'role_weights': role_weights or 'equal',
        'source_passport': str(args.data_root),
    }
    meta.write_text(yaml.safe_dump(meta_obj))

    print('Wrote', pq)
    print('Wrote', csv)
    print('Wrote', meta)

    if args.plot:
        out_plot = plot_vector(df_out, args.person_id, Path('results/analysis/composite_rpp/merged_plots'))
        print('Wrote', out_plot)


if __name__ == '__main__':
    main()
