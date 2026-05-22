#!/usr/bin/env python3
"""Add human-readable feature labels to per-role and merged CSVs.

Scans results/individual/composite_rpp/per_role/*.csv and
results/individual/composite_rpp/merged_per_person/*_merged.csv and writes
labeled versions with an extra `feature_label` column.
"""
from pathlib import Path
import json
import re
import pandas as pd


def build_lookup():
    base = Path('data/source')
    lookup = {}
    # presidents_info.json
    p = base / 'presidents_info.json'
    if p.exists():
        try:
            raw = json.loads(p.read_text(encoding='utf8'))
            if isinstance(raw, list):
                for row in raw:
                    pid = row.get('Id_persoon') or row.get('id')
                    name = row.get('short_name') or row.get('fullname') or row.get('name')
                    if pid is not None and name:
                        lookup[str(pid)] = name
            elif isinstance(raw, dict) and 'Id_persoon' in raw:
                id_map = raw.get('Id_persoon', {})
                short_map = raw.get('short_name', {})
                fullname_map = raw.get('fullname', {})
                for k, pid in id_map.items():
                    if pid is None:
                        continue
                    pid_s = str(pid)
                    name = short_map.get(k) or fullname_map.get(k)
                    if name:
                        lookup[pid_s] = name
        except Exception:
            pass

    # deputies_info.json
    p = base / 'deputies_info.json'
    if p.exists():
        try:
            raw = json.loads(p.read_text(encoding='utf8'))
            if isinstance(raw, list):
                for row in raw:
                    pid = row.get('Id_persoon') or row.get('id')
                    name = row.get('short_name') or row.get('fullname') or row.get('name')
                    if pid is not None and name:
                        lookup[str(pid)] = name
            elif isinstance(raw, dict) and 'Id_persoon' in raw:
                id_map = raw.get('Id_persoon', {})
                short_map = raw.get('short_name', {})
                fullname_map = raw.get('fullname', {})
                for k, pid in id_map.items():
                    if pid is None:
                        continue
                    pid_s = str(pid)
                    name = short_map.get(k) or fullname_map.get(k)
                    if name:
                        lookup[pid_s] = name
        except Exception:
            pass

    # fallback persons_info.json
    p = base / 'persons_info.json'
    if p.exists():
        try:
            raw = json.loads(p.read_text(encoding='utf8'))
            if isinstance(raw, list):
                for row in raw:
                    pid = row.get('Id_persoon') or row.get('id')
                    name = row.get('short_name') or row.get('fullname') or row.get('name')
                    if pid is not None and name and str(pid) not in lookup:
                        lookup[str(pid)] = name
            elif isinstance(raw, dict) and 'Id_persoon' in raw:
                id_map = raw.get('Id_persoon', {})
                short_map = raw.get('short_name', {})
                fullname_map = raw.get('fullname', {})
                for k, pid in id_map.items():
                    if pid is None:
                        continue
                    pid_s = str(pid)
                    if pid_s in lookup:
                        continue
                    name = short_map.get(k) or fullname_map.get(k)
                    if name:
                        lookup[pid_s] = name
        except Exception:
            pass

    return lookup


def label_features_in_df(df: pd.DataFrame, lookup: dict):
    # df expected to have 'feature' column listing feature identifiers like 'delegate_12345'
    def label_feat(f):
        if not isinstance(f, str):
            return f
        m = re.match(r'^(delegate|president)_(\d+)$', f)
        if m:
            role, pid = m.groups()
            name = lookup.get(pid)
            return f"{role}_{pid} — {name if name else pid}"
        # otherwise return raw
        return f

    df = df.copy()
    if 'feature' in df.columns:
        df['feature_label'] = df['feature'].map(label_feat)
    return df


def process():
    lookup = build_lookup()
    out_files = []
    # per-role files
    per_role_dir = Path('results/individual/composite_rpp/per_role')
    for p in sorted(per_role_dir.glob('*.csv')):
        df = pd.read_csv(p)
        df2 = label_features_in_df(df, lookup)
        out = p.with_name(p.stem + '_labeled.csv')
        df2.to_csv(out, index=False)
        out_files.append(out)

    # merged per-person
    merged_dir = Path('results/individual/composite_rpp/merged_per_person')
    for p in sorted(merged_dir.glob('*_merged.csv')):
        df = pd.read_csv(p)
        df2 = label_features_in_df(df, lookup)
        out = p.with_name(p.stem + '_labeled.csv')
        df2.to_csv(out, index=False)
        out_files.append(out)

    print('Wrote labeled files:')
    for o in out_files:
        print('-', o)


if __name__ == '__main__':
    process()
