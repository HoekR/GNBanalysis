import pandas as pd
import json
from pathlib import Path

data_root = Path('data')

print("--- persons_per_date_clean.parquet ---")
try:
    ppd = pd.read_parquet(data_root / 'persons_per_date_clean.parquet')
    print(f"Shape: {ppd.shape}")
    print(f"Index: {ppd.index}")
    print(f"Columns (first 5): {ppd.columns[:5].tolist()}")
    print("Head (first 2 rows, first 5 cols):")
    print(ppd.iloc[:2, :5])
except Exception as e:
    print(f"Error: {e}")

print("\n--- all_pers_per_res.json ---")
try:
    with open(data_root / 'all_pers_per_res.json', 'r') as f:
        appr = json.load(f)
    
    if isinstance(appr, dict):
        print(f"Type: dict with {len(appr)} keys")
        first_key = list(appr.keys())[0]
        print(f"Sample key: {first_key}")
        print(f"Sample value: {appr[first_key]}")
    elif isinstance(appr, list):
        print(f"Type: list with {len(appr)} items")
        print(f"Sample item: {appr[0]}")
    else:
        print(f"Type: {type(appr)}")
except Exception as e:
    print(f"Error: {e}")
