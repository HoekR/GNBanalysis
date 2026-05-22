#!/usr/bin/env python3
"""Export interactive HTML and per-person CSVs for top-30 divergent persons.
Generates files under results/analysis/composite_rpp/{data,plots}.
"""
from pathlib import Path
import json
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

REPO = Path(__file__).resolve().parents[1]
TOP30 = REPO / 'results/analysis/composite_rpp/top30_lowest_cosine.tsv'
DATA_OUT = REPO / 'results/analysis/composite_rpp/data'
OUTPLOTS = REPO / 'results/analysis/composite_rpp/plots'
DATA_ROOT = REPO / 'results/individual/passport_rpp_matrix'
COMPOSITE_PATH = REPO / 'results/individual/composite_rpp/composite_rpp.parquet'
PERSONS_JSON = REPO / 'data/source/persons_info.json'

DATA_OUT.mkdir(parents=True, exist_ok=True)
OUTPLOTS.mkdir(parents=True, exist_ok=True)

def load_persons_map():
    mapping = {}
    if not PERSONS_JSON.exists():
        return mapping
    raw = json.loads(PERSONS_JSON.read_text(encoding='utf8'))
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
    elif isinstance(raw, list):
        for row in raw:
            pid = row.get('Id_persoon') or row.get('id')
            name = row.get('short_name') or row.get('fullname') or row.get('persoon') or row.get('name')
            if pid is not None:
                mapping[str(pid)] = str(name if name is not None else pid)
    else:
        for k, v in raw.items():
            try:
                int(k)
                mapping[str(k)] = str(v)
            except Exception:
                continue
    return mapping


def load_latest_passport():
    parquet_files = sorted(DATA_ROOT.glob('*.parquet'))
    if not parquet_files:
        raise FileNotFoundError('No passport_rpp_matrix parquet files found')
    rpp = pd.read_parquet(parquet_files[-1])
    rpp.index = rpp.index.map(lambda x: str(x))
    return rpp


def load_composite():
    if not COMPOSITE_PATH.exists():
        raise FileNotFoundError('Composite run missing')
    comp = pd.read_parquet(COMPOSITE_PATH)
    comp.index = comp.index.map(lambda x: str(x))
    return comp


def detect_roles(rpp_df):
    cols = list(rpp_df.columns)
    roles = sorted({c.split('_',1)[0] for c in cols if '_' in c})
    role_cols = {r: [c for c in cols if c.startswith(r + '_')] for r in roles}
    return roles, role_cols


def compute_global_ordering(composite_df):
    col_sums = composite_df.sum(axis=0)
    ordered = list(col_sums.sort_values(ascending=False).index)
    return ordered


def show_person_export(pid, top_k=100, save_html=True, save_spark=True):
    pid_s = str(pid)
    rpp = load_latest_passport()
    comp = load_composite()
    roles, role_cols = detect_roles(rpp)
    features = compute_global_ordering(comp)[:top_k]

    if pid_s not in comp.index:
        raise KeyError(f'Person {pid_s} not found in composite')

    comp_vec = comp.loc[pid_s].reindex(features).fillna(0).to_numpy(dtype=float)
    df = pd.DataFrame({'feature': features, 'composite': comp_vec})
    for r, cols_r in role_cols.items():
        if pid_s in rpp.index:
            vals = rpp.loc[pid_s].reindex(features).fillna(0).to_numpy(dtype=float)
            mask = np.array([1.0 if f in cols_r else 0.0 for f in features], dtype=float)
            df[r] = vals * mask
        else:
            df[r] = 0.0

    # main interactive bar chart
    fig = go.Figure()
    for i, r in enumerate(sorted(role_cols.keys())):
        fig.add_trace(go.Bar(name=r, x=df['feature'], y=df[r], marker_color=px.colors.qualitative.Plotly[i % len(px.colors.qualitative.Plotly)]))
    fig.add_trace(go.Bar(name='composite', x=df['feature'], y=df['composite'], marker_color='black'))
    fig.update_layout(barmode='group', xaxis_tickangle=-90, height=420,
                      title_text=f'Interactive RPP — {pid_s}')

    out_html = OUTPLOTS / f'person_{pid_s}_interactive.html'
    if save_html:
        fig.write_html(str(out_html), include_plotlyjs='cdn')

    # compact bar-spark below
    spark_fig = go.Figure()
    x = list(range(len(features)))
    bar_width = 0.6
    for i, r in enumerate(sorted(role_cols.keys())):
        spark_fig.add_trace(go.Bar(name=r, x=x, y=df[r].tolist(), marker_color=px.colors.qualitative.Plotly[i % len(px.colors.qualitative.Plotly)], width=bar_width))
    spark_fig.add_trace(go.Bar(name='composite', x=x, y=df['composite'].tolist(), marker_color='black', width=bar_width*0.8))
    spark_fig.update_layout(height=160, margin=dict(l=20, r=10, t=20, b=20),
                            title_text=f'Sparklines (bars) — {pid_s}', showlegend=True,
                            xaxis=dict(showticklabels=False), yaxis=dict(showticklabels=False))
    out_spark = OUTPLOTS / f'person_{pid_s}_sparklines.html'
    if save_spark:
        spark_fig.write_html(str(out_spark), include_plotlyjs='cdn')

    return df, out_html, out_spark


def main():
    if not TOP30.exists():
        raise FileNotFoundError('Top30 file not found. Run comparison script first.')
    top30 = pd.read_csv(TOP30, sep='\t')
    persons_map = load_persons_map()

    for i, row in top30.head(30).iterrows():
        pid = row['person']
        name = persons_map.get(str(pid), '')
        print(f'Processing {i+1}: {pid} -> {name}')
        df, html_path, spark_path = show_person_export(pid, top_k=100, save_html=True, save_spark=True)
        csv_out = DATA_OUT / f'person_{pid}_vectors.csv'
        df.to_csv(csv_out, index=False)
        print('Saved', html_path, csv_out)

if __name__ == '__main__':
    main()
