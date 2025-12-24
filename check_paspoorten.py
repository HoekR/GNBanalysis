import pandas as pd
from pathlib import Path

pp = pd.read_parquet(sorted(Path('data/source').glob('df_enriched_updated_*.parquet'))[-1])
print('persons dtype:', pp['persons'].dtype)
print('Sample persons values:')
for i, val in enumerate(pp['persons'].head(20)):
    print(f'{i}: {type(val).__name__} = {repr(val)[:100]}')
