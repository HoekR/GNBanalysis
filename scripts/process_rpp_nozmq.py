#!/usr/bin/env python3
import sys
from pathlib import Path
import pandas as pd
import numpy as np
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    PLOTTING_AVAILABLE = True
except Exception:
    PLOTTING_AVAILABLE = False
from datetime import datetime
from republic_utils.rpp_analysis.io import save_result

RESULTS_DIR = Path('results/individual/passport_rpp_matrix')
# choose latest parquet in folder
parquets = sorted(RESULTS_DIR.glob('*.parquet'))
if not parquets:
    print('No parquet files found in', RESULTS_DIR)
    sys.exit(1)
parquet = parquets[-1]
print('Using', parquet)

df = pd.read_parquet(parquet)
print('Loaded shape', df.shape)

# Save the passport matrix using the project's save_result helper
run_config = {"source_parquet": str(parquet), "saved_at": datetime.utcnow().isoformat()}
run_hash, saved_path = save_result(df, kind="individual", name="passport_rpp_matrix", run_config=run_config)
print('Saved passport matrix ->', saved_path, '(run_hash=' + run_hash + ')')

# compute simple stabilized metrics without requiring zmq/Jupyter
metrics = pd.DataFrame(index=df.index)
metrics['mean_rpp'] = df.mean(axis=1)
metrics['std_rpp'] = df.std(axis=1)
metrics['abs_mean'] = metrics['mean_rpp'].abs()
metrics = metrics.sort_values('abs_mean', ascending=False)

out_tsv = parquet.with_suffix('.metrics.tsv')
metrics.to_csv(out_tsv, sep='\t')
print('Wrote metrics TSV to', out_tsv)

if PLOTTING_AVAILABLE:
    # plot top 20 by absolute mean
    topn = metrics.head(20)
    plt.figure(figsize=(10,6))
    sns.barplot(x='abs_mean', y=topn.index, data=topn.reset_index(), palette='viridis')
    plt.xlabel('Absolute mean RPP')
    plt.tight_layout()
    out_png = parquet.with_suffix('.top20_abs_mean.png')
    plt.savefig(out_png)
    print('Wrote plot to', out_png)
else:
    print('Plotting libraries not available; skipping plot.')
