#!/usr/bin/env python3
"""Map top-30 lowest-per-person cosine IDs to human names using persons_info.json.
Writes results/analysis/composite_rpp/top30_lowest_cosine.tsv
"""
from pathlib import Path
import json
import pandas as pd


def load_persons_map(path: Path):
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding='utf8'))
    mapping = {}
    # case 1: dict with 'Id_persoon' and 'short_name' (dict-of-columns)
    if isinstance(raw, dict) and 'Id_persoon' in raw:
        id_map = raw.get('Id_persoon', {})
        short_map = raw.get('short_name', {})
        fullname_map = raw.get('fullname', {})
        for k, pid in id_map.items():
            if pid is None:
                continue
            pid_s = str(pid)
            name = short_map.get(k) or fullname_map.get(k)
            if name:
                mapping[pid_s] = str(name)
    # case 2: list of rows
    elif isinstance(raw, list):
        for row in raw:
            pid = row.get('Id_persoon') or row.get('id')
            name = row.get('short_name') or row.get('shortname') or row.get('fullname') or row.get('persoon') or row.get('name')
            if pid is None:
                continue
            mapping[str(pid)] = str(name) if name is not None else str(pid)
    else:
        # fallback: keys are ids
        for k, v in raw.items():
            try:
                int(k)
                mapping[str(k)] = str(v)
            except Exception:
                continue
    return mapping


def main():
    tsv_path = Path('results/analysis/composite_rpp/lowest_per_person_cosine.tsv')
    if not tsv_path.exists():
        raise SystemExit('Missing lowest_per_person_cosine.tsv')
    df = pd.read_csv(tsv_path, sep='\t')
    top30 = df.head(30).copy()

    persons_json = Path('data/source/persons_info.json')
    persons_map = load_persons_map(persons_json)

    def map_name(pid):
        s = str(pid)
        # normalize common .0 suffix
        if s.endswith('.0'):
            s = s[:-2]
        return persons_map.get(s, s)

    top30['name'] = top30['person'].map(map_name)

    out = Path('results/analysis/composite_rpp/top30_lowest_cosine.tsv')
    top30.to_csv(out, sep='\t', index=False)
    print('Wrote', out)
    for i, row in top30.iterrows():
        print(f"{int(i)+1}. {row['person']} -> {row['name']} (cosine={row['cosine']:.4f})")


if __name__ == '__main__':
    main()
