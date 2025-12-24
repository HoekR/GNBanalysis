"""
Entity Analysis Utilities for Republic Data
Provides functions for analyzing institutions, places, and persons with RPP scores.
"""

import pandas as pd
import numpy as np
import ast
from typing import Dict, List, Optional, Tuple, Set
import os


def ensure_list(x):
    """Convert various types to list format."""
    if x is None:
        return []
    if isinstance(x, list):
        return x
    if isinstance(x, (np.ndarray, pd.Series)):
        if x.size == 0:
            return []
        return list(x)
    if isinstance(x, str):
        try:
            val = ast.literal_eval(x)
            return val if isinstance(val, list) else []
        except Exception:
            return []
    if pd.isna(x) if not isinstance(x, (list, np.ndarray)) else False:
        return []
    return []


def get_province_map(
    delegates_path: str = 'delegates.csv',
    persoon_functie_df: Optional[pd.DataFrame] = None,
    persoon_functie_path: str = './data/source/persoon_functie.json'
) -> pd.DataFrame:
    """
    Build a mapping from person_id to province.
    
    Sources:
    1. delegates.csv
    2. Extract from persoon_functie based on function keywords
    
    Returns:
        DataFrame with columns: person_id, province
    """
    province_map = pd.DataFrame(columns=['person_id', 'province'])
    
    # A. Delegates CSV
    if os.path.exists(delegates_path):
        try:
            delegates = pd.read_csv(delegates_path, sep='\t')
            if 'province' in delegates.columns and 'id' in delegates.columns:
                delegates['person_id'] = delegates['id'].astype(str)
                province_map = pd.concat([province_map, delegates[['person_id', 'province']]])
        except Exception as e:
            print(f"Warning: Could not load delegates: {e}")
    
    # B. Extract from Person Functions
    if persoon_functie_df is None and os.path.exists(persoon_functie_path):
        persoon_functie_df = pd.read_json(persoon_functie_path)
    
    if persoon_functie_df is not None and 'functienaam' in persoon_functie_df.columns:
        provinces = {
            'Holland': ['Holland', 'Hollands'],
            'Zeeland': ['Zeeland', 'Zeeuws'],
            'Utrecht': ['Utrecht', 'Utrechts'],
            'Friesland': ['Friesland', 'Fries'],
            'Overijssel': ['Overijssel', 'Overijssels'],
            'Gelderland': ['Gelderland', 'Gelders', 'Gelre'],
            'Groningen': ['Groningen', 'Gronings', 'Stad en Lande'],
            'Drenthe': ['Drenthe']
        }
        
        def extract_province(text):
            if not isinstance(text, str):
                return None
            text = text.lower()
            for prov, keywords in provinces.items():
                for kw in keywords:
                    if kw.lower() in text:
                        return prov
            return None
        
        persoon_functie_df = persoon_functie_df.copy()
        persoon_functie_df['Id_persoon'] = persoon_functie_df['Id_persoon'].astype(str)
        extracted = persoon_functie_df[['Id_persoon', 'functienaam']].copy()
        extracted['province'] = extracted['functienaam'].apply(extract_province)
        extracted = extracted.dropna(subset=['province']).rename(columns={'Id_persoon': 'person_id'})
        province_map = pd.concat([province_map, extracted[['person_id', 'province']]])
    
    # Deduplicate
    province_map = province_map.drop_duplicates(subset='person_id')
    return province_map


def get_name_map(
    deputies_info: Optional[pd.DataFrame] = None,
    deputies_info_path: str = './data/source/deputies_info.json'
) -> Dict[str, str]:
    """
    Create a mapping from person_id to person_name using deputies_info.
    
    Returns:
        Dictionary mapping person_id (str) to name (str)
    """
    if deputies_info is None and os.path.exists(deputies_info_path):
        deputies_info = pd.read_json(deputies_info_path)
    
    name_map = {}
    if deputies_info is not None and not deputies_info.empty:
        try:
            cols = {c.lower(): c for c in deputies_info.columns}
            id_col = cols.get('id', 'id')
            name_col = cols.get('name', 'name')
            
            if id_col in deputies_info.columns and name_col in deputies_info.columns:
                name_map = deputies_info.set_index(id_col)[name_col].to_dict()
                name_map = {str(k): v for k, v in name_map.items()}
        except Exception as e:
            print(f"Warning: Could not create name map: {e}")
    
    return name_map


def apply_name_mapping(df: pd.DataFrame, name_map: Dict[str, str], person_id_col: str = 'person_id') -> pd.DataFrame:
    """
    Apply name mapping to a dataframe, stripping deputy_/president_ prefixes.
    
    Args:
        df: DataFrame with person_id column
        name_map: Dictionary mapping clean IDs to names
        person_id_col: Name of the person ID column
    
    Returns:
        DataFrame with added person_name column
    """
    def get_name(pid):
        pid_str = str(pid)
        clean_id = pid_str.replace('deputy_', '').replace('president_', '')
        return name_map.get(clean_id, pid_str)
    
    df = df.copy()
    df['person_name'] = df[person_id_col].apply(get_name)
    return df


def filter_institutions_by_keyword(
    instituten_lookup: pd.DataFrame,
    keyword: str,
    case_sensitive: bool = False
) -> Set[int]:
    """
    Filter institution IDs by keyword in name.
    
    Args:
        instituten_lookup: DataFrame with ID_instelling and naam columns
        keyword: Keyword to search for (e.g., 'Admiraliteit', 'leger', 'army')
        case_sensitive: Whether search should be case-sensitive
    
    Returns:
        Set of institution IDs matching the keyword
    """
    if 'ID_instelling' not in instituten_lookup.columns:
        instituten_lookup = instituten_lookup.copy()
        instituten_lookup['ID_instelling'] = pd.to_numeric(instituten_lookup['ID_instelling'], errors='coerce')
    
    mask = instituten_lookup['naam'].str.contains(keyword, case=case_sensitive, na=False)
    return set(instituten_lookup[mask]['ID_instelling'].dropna().astype(int).tolist())


def extract_entity_person_links(
    df_enhanced: pd.DataFrame,
    entity_ids: Set[int],
    entity_column: str = 'institutions',
    instituten_lookup: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    """
    Extract links between entities (institutions/places) and persons from resolutions.
    
    Args:
        df_enhanced: Enhanced dataframe with entity and person columns
        entity_ids: Set of entity IDs to filter for
        entity_column: Column name containing entity IDs (default: 'institutions')
        instituten_lookup: Optional lookup table for entity names
    
    Returns:
        DataFrame with entity-person links and entity names (if lookup provided)
    """
    def parse_list(x):
        if isinstance(x, list):
            return x
        if isinstance(x, str):
            try:
                return ast.literal_eval(x)
            except:
                return []
        return []
    
    df_work = df_enhanced[[entity_column, 'persons']].copy()
    df_work[entity_column] = df_work[entity_column].apply(parse_list)
    df_work['persons'] = df_work['persons'].apply(parse_list)
    
    # Explode entities
    df_exploded = df_work.explode(entity_column)
    df_exploded[entity_column] = pd.to_numeric(df_exploded[entity_column], errors='coerce')
    df_filtered = df_exploded[df_exploded[entity_column].isin(entity_ids)].copy()
    
    # Explode persons
    df_links = df_filtered.explode('persons')
    df_links = df_links.dropna(subset=['persons'])
    df_links['person_id'] = df_links['persons'].astype(str)
    
    # Add entity names if lookup provided
    if instituten_lookup is not None and 'naam' in instituten_lookup.columns:
        df_links = df_links.merge(
            instituten_lookup[['ID_instelling', 'naam']], 
            left_on=entity_column, 
            right_on='ID_instelling', 
            how='left'
        )
    
    return df_links


def merge_rpp_scores(
    df: pd.DataFrame,
    rpp_matrix: Optional[pd.DataFrame] = None,
    composite_rpp: Optional[pd.DataFrame] = None,
    person_id_col: str = 'person_id'
) -> Tuple[pd.DataFrame, str]:
    """
    Merge RPP scores into a dataframe.
    
    Args:
        df: DataFrame with person_id column
        rpp_matrix: Full RPP matrix (will compute mean if used)
        composite_rpp: Pre-computed composite scores
        person_id_col: Name of the person ID column
    
    Returns:
        Tuple of (merged DataFrame, score_column_name)
    """
    # Check if composite_rpp is valid (not empty)
    if composite_rpp is not None and len(composite_rpp.columns) > 0:
        rpp_source = composite_rpp.copy()
        score_col = rpp_source.columns[0]
        rpp_source.rename(columns={score_col: 'rpp_score'}, inplace=True)
        score_col = 'rpp_score'
    elif rpp_matrix is not None and len(rpp_matrix.columns) > 0:
        rpp_source = rpp_matrix.mean(axis=1).to_frame(name='rpp_score')
        score_col = 'rpp_score'
    else:
        # Fallback: create dummy scores
        print("Warning: No valid RPP scores found, using zeros")
        rpp_source = pd.DataFrame({'rpp_score': 0}, index=df[person_id_col].unique())
        score_col = 'rpp_score'
    
    rpp_source.index = rpp_source.index.astype(str)
    df_merged = df.merge(rpp_source, left_on=person_id_col, right_index=True, how='inner')
    
    return df_merged, score_col


def analyze_entity_by_province(
    df_enhanced: pd.DataFrame,
    entity_keyword: str,
    instituten_lookup: pd.DataFrame,
    rpp_matrix: Optional[pd.DataFrame] = None,
    composite_rpp: Optional[pd.DataFrame] = None,
    province_map: Optional[pd.DataFrame] = None,
    name_map: Optional[Dict[str, str]] = None,
    entity_column: str = 'institutions'
) -> Tuple[pd.DataFrame, str]:
    """
    Complete analysis pipeline: extract entities, link to persons, add provinces and RPP.
    
    Args:
        df_enhanced: Enhanced resolutions dataframe
        entity_keyword: Keyword to filter entities (e.g., 'Admiraliteit')
        instituten_lookup: Lookup table for entity names
        rpp_matrix: RPP matrix for score calculation
        composite_rpp: Pre-computed composite RPP scores
        province_map: Person-to-province mapping
        name_map: Person ID to name mapping
        entity_column: Column containing entity IDs
    
    Returns:
        Tuple of (analysis DataFrame, score_column_name)
    """
    # 1. Get entity IDs
    entity_ids = filter_institutions_by_keyword(instituten_lookup, entity_keyword)
    print(f"Found {len(entity_ids)} {entity_keyword} entities")
    
    # 2. Extract entity-person links
    df_links = extract_entity_person_links(df_enhanced, entity_ids, entity_column, instituten_lookup)
    print(f"Extracted {len(df_links)} entity-person links")
    
    # 3. Add province information
    if province_map is None:
        province_map = get_province_map()
    df_full = df_links.merge(province_map, on='person_id', how='inner')
    print(f"Linked {len(df_full)} records to province info")
    
    # 4. Merge RPP scores
    df_final, score_col = merge_rpp_scores(df_full, rpp_matrix, composite_rpp)
    
    # 5. Add names
    if name_map is None:
        name_map = get_name_map()
    if name_map:
        df_final = apply_name_mapping(df_final, name_map)
    
    return df_final, score_col


def compare_specific_deputies(
    person_ids: List[str],
    df_enhanced: pd.DataFrame,
    instituten_lookup: pd.DataFrame,
    rpp_matrix: Optional[pd.DataFrame] = None,
    composite_rpp: Optional[pd.DataFrame] = None,
    name_map: Optional[Dict[str, str]] = None,
    entity_column: str = 'institutions'
) -> pd.DataFrame:
    """
    Compare specific deputies across different entities/contexts.
    
    Args:
        person_ids: List of person IDs to compare
        df_enhanced: Enhanced resolutions dataframe
        instituten_lookup: Lookup table for entity names
        rpp_matrix: RPP matrix for score calculation
        composite_rpp: Pre-computed composite RPP scores
        name_map: Person ID to name mapping
        entity_column: Column containing entity IDs
    
    Returns:
        DataFrame with deputy comparisons across entities
    """
    # Filter resolutions mentioning these persons
    def parse_list(x):
        if isinstance(x, list):
            return x
        if isinstance(x, str):
            try:
                return ast.literal_eval(x)
            except:
                return []
        return []
    
    # Normalize person IDs for matching
    person_ids_clean = [str(p).replace('deputy_', '').replace('president_', '') for p in person_ids]
    
    df_work = df_enhanced[[entity_column, 'persons']].copy()
    df_work['persons'] = df_work['persons'].apply(parse_list)
    
    # Filter for resolutions mentioning our deputies
    def mentions_target(persons_list):
        persons_clean = [str(p).replace('deputy_', '').replace('president_', '') for p in persons_list]
        return any(p in person_ids_clean for p in persons_clean)
    
    df_filtered = df_work[df_work['persons'].apply(mentions_target)].copy()
    
    # Explode entities and persons
    df_filtered[entity_column] = df_filtered[entity_column].apply(parse_list)
    df_exploded = df_filtered.explode(entity_column)
    df_exploded[entity_column] = pd.to_numeric(df_exploded[entity_column], errors='coerce')
    
    df_links = df_exploded.explode('persons')
    df_links = df_links.dropna(subset=['persons'])
    df_links['person_id'] = df_links['persons'].astype(str)
    
    # Keep only our target deputies
    df_links = df_links[df_links['person_id'].isin(person_ids)].copy()
    
    # Add entity names
    df_links = df_links.merge(
        instituten_lookup[['ID_instelling', 'naam']], 
        left_on=entity_column, 
        right_on='ID_instelling', 
        how='left'
    )
    
    # Merge RPP scores
    df_final, score_col = merge_rpp_scores(df_links, rpp_matrix, composite_rpp)
    
    # Add names
    if name_map is None:
        name_map = get_name_map()
    if name_map:
        df_final = apply_name_mapping(df_final, name_map)
    
    return df_final
