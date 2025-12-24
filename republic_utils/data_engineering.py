"""
Data Engineering Utilities for Republic Analysis
Handles enrichment and transformation of resolution data.
"""

import pandas as pd
import numpy as np
import ast
from pathlib import Path
from typing import Optional, List, Dict
from datetime import datetime


def parse_list_column(series: pd.Series) -> pd.Series:
    """
    Safely parse string representations of lists to actual lists.
    
    Args:
        series: Pandas Series with string representations of lists
    
    Returns:
        Series with parsed lists
    """
    def parse_item(x):
        if isinstance(x, list):
            return x
        if isinstance(x, str):
            try:
                return ast.literal_eval(x)
            except:
                return []
        if pd.isna(x):
            return []
        return []
    
    return series.apply(parse_item)


def create_entity_long_table(
    df: pd.DataFrame,
    entity_column: str,
    resolution_id_col: str = 'resolution_index',
    entity_type_name: Optional[str] = None
) -> pd.DataFrame:
    """
    Convert wide-format entity column to long format.
    
    Creates a table with one row per entity mention:
    - resolution_id
    - entity_type
    - entity_id
    
    Args:
        df: DataFrame with entity column
        entity_column: Name of column containing entity lists
        resolution_id_col: Name of resolution identifier column
        entity_type_name: Name for entity type (defaults to entity_column)
    
    Returns:
        Long-format DataFrame
    """
    if entity_type_name is None:
        entity_type_name = entity_column
    
    # Ensure we have parsed lists
    df_work = df[[resolution_id_col, entity_column]].copy()
    df_work[entity_column] = parse_list_column(df_work[entity_column])
    
    # Explode to long format
    df_long = df_work.explode(entity_column)
    df_long = df_long[df_long[entity_column].notna()].copy()
    
    # Rename and add type
    df_long = df_long.rename(columns={
        resolution_id_col: 'resolution_id',
        entity_column: 'entity_id'
    })
    df_long['entity_type'] = entity_type_name
    
    # Try to convert entity_id to int where possible
    try:
        df_long['entity_id'] = pd.to_numeric(df_long['entity_id'], errors='coerce')
        df_long = df_long.dropna(subset=['entity_id'])
        df_long['entity_id'] = df_long['entity_id'].astype(int)
    except:
        df_long['entity_id'] = df_long['entity_id'].astype(str)
    
    return df_long[['resolution_id', 'entity_type', 'entity_id']]


def create_all_entity_tables(
    df: pd.DataFrame,
    entity_columns: Optional[List[str]] = None,
    resolution_id_col: str = 'resolution_index',
    output_dir: Optional[Path] = None
) -> Dict[str, pd.DataFrame]:
    """
    Create long-format tables for all entity types.
    
    Args:
        df: Enhanced dataframe with entity columns
        entity_columns: List of entity column names (auto-detects if None)
        resolution_id_col: Name of resolution identifier column
        output_dir: Directory to save CSV files (optional)
    
    Returns:
        Dictionary mapping entity type to long-format DataFrame
    """
    if entity_columns is None:
        # Auto-detect common entity columns
        entity_columns = [col for col in df.columns 
                         if col in ['institutions', 'persons', 'place', 'ships', 
                                   'deputy_ids', 'president_ids']]
    
    entity_tables = {}
    
    for col in entity_columns:
        if col not in df.columns:
            print(f"Warning: Column '{col}' not found, skipping")
            continue
        
        print(f"Processing {col}...")
        df_long = create_entity_long_table(df, col, resolution_id_col)
        entity_tables[col] = df_long
        
        print(f"  Created {len(df_long):,} rows")
        
        if output_dir:
            output_path = output_dir / f'entity_long_{col}.csv'
            df_long.to_csv(output_path, index=False)
            print(f"  Saved to {output_path}")
    
    # Also create a combined table
    if entity_tables:
        df_combined = pd.concat(entity_tables.values(), ignore_index=True)
        entity_tables['_combined'] = df_combined
        
        print(f"\nCombined table: {len(df_combined):,} total entity mentions")
        print(f"Entity types: {df_combined['entity_type'].value_counts().to_dict()}")
        
        if output_dir:
            output_path = output_dir / 'entity_long_all.csv'
            df_combined.to_csv(output_path, index=False)
            print(f"Saved combined to {output_path}")
    
    return entity_tables


def enrich_with_passport_mentions(
    df: pd.DataFrame,
    passport_mentions_path: Path,
    resolution_id_col: str = 'resolution_index'
) -> pd.DataFrame:
    """
    Add passport mention information to the enhanced dataframe.
    
    Adds columns:
    - has_passport: boolean indicating if resolution mentions a passport
    - passport_ids: list of passport IDs mentioned
    - passport_persons: list of person IDs associated with passports
    
    Args:
        df: Enhanced dataframe
        passport_mentions_path: Path to paspoort_mentions_flat.parquet
        resolution_id_col: Name of resolution identifier column
    
    Returns:
        DataFrame with added passport columns
    """
    if not passport_mentions_path.exists():
        print(f"Warning: Passport mentions file not found at {passport_mentions_path}")
        return df
    
    print(f"Loading passport mentions from {passport_mentions_path}...")
    pm = pd.read_parquet(passport_mentions_path)
    
    # Group by resolution to get lists
    if 'resolution_index' in pm.columns:
        passport_by_res = pm.groupby('resolution_index').agg({
            'paspoort_id': lambda x: list(x.unique()) if 'paspoort_id' in pm.columns else [],
            'person_id': lambda x: list(x.unique()) if 'person_id' in pm.columns else []
        }).reset_index()
        
        passport_by_res.rename(columns={
            'resolution_index': resolution_id_col,
            'paspoort_id': 'passport_ids',
            'person_id': 'passport_persons'
        }, inplace=True)
        
        # Merge with main dataframe
        df = df.merge(passport_by_res, on=resolution_id_col, how='left')
        
        # Fill NaN with empty lists
        df['passport_ids'] = df['passport_ids'].apply(lambda x: x if isinstance(x, list) else [])
        df['passport_persons'] = df['passport_persons'].apply(lambda x: x if isinstance(x, list) else [])
        df['has_passport'] = df['passport_ids'].apply(lambda x: len(x) > 0)
        
        print(f"✓ Added passport data: {df['has_passport'].sum():,} resolutions with passports")
    else:
        print("Warning: 'resolution_index' not found in passport mentions")
    
    return df


def save_enriched_dataframe(
    df: pd.DataFrame,
    output_dir: Path,
    basename: str = 'df_enriched',
    include_timestamp: bool = True
) -> Path:
    """
    Save enriched dataframe with versioning.
    
    Args:
        df: DataFrame to save
        output_dir: Output directory
        basename: Base filename
        include_timestamp: Whether to include timestamp in filename
    
    Returns:
        Path to saved file
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if include_timestamp:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{basename}_{timestamp}.csv"
    else:
        filename = f"{basename}.csv"
    
    output_path = output_dir / filename
    
    print(f"Saving {len(df):,} resolutions to {output_path}...")
    df.to_csv(output_path, index=False)
    print(f"✓ Saved ({output_path.stat().st_size / 1024 / 1024:.1f} MB)")
    
    return output_path


def create_entity_summary_stats(entity_tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Create summary statistics for entity tables.
    
    Args:
        entity_tables: Dictionary of entity type -> long-format DataFrame
    
    Returns:
        Summary DataFrame with statistics per entity type
    """
    summary_data = []
    
    for entity_type, df in entity_tables.items():
        if entity_type == '_combined':
            continue
        
        summary_data.append({
            'entity_type': entity_type,
            'total_mentions': len(df),
            'unique_entities': df['entity_id'].nunique(),
            'unique_resolutions': df['resolution_id'].nunique(),
            'avg_per_resolution': len(df) / df['resolution_id'].nunique() if len(df) > 0 else 0
        })
    
    return pd.DataFrame(summary_data).sort_values('total_mentions', ascending=False)
