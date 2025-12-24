import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import networkx as nx
from typing import List, Dict, Optional, Union, Tuple

# --- Group Definitions ---

GROUPS_CONFIG = {
    'French': (['frank', 'fran'], []),
    'German': (['duits', 'duit', 'rooms', 'palts', 'keulen', 'bohemen', 'bruchem', 'kreis'], ['prins van', 'hertog van']),
    'Danish': (['dene', 'deens'], []),
    'English': (['engels', 'brit'], []),
    'Ambassadors': (['ambassadeur', 'gezant', 'resident', 'agent', 'secretaris'], [])
}

def get_group_ids(df: pd.DataFrame, search_terms: List[str], exclude_terms: Optional[List[str]] = None) -> List[str]:
    """
    Return list of person IDs matching search terms in karakteristiek or functienaam.
    
    Args:
        df: DataFrame containing 'karakteristiek' and 'functienaam' columns.
        search_terms: List of terms to search for (OR logic).
        exclude_terms: List of terms to exclude (AND NOT logic).
        
    Returns:
        List of unique person IDs (as strings).
    """
    mask = pd.Series(False, index=df.index)
    # Combine columns for easier searching
    combined_text = (df['karakteristiek'].fillna('') + ' ' + df['functienaam'].fillna('')).str.lower()
    
    for term in search_terms:
        mask |= combined_text.str.contains(term.lower(), case=False, regex=False)
    
    if exclude_terms:
        exclude_mask = pd.Series(False, index=df.index)
        for term in exclude_terms:
            exclude_mask |= combined_text.str.contains(term.lower(), case=False, regex=False)
        mask &= ~exclude_mask
        
    return df[mask]['Id_persoon'].unique().tolist()

def build_name_map(df: pd.DataFrame) -> Dict[str, str]:
    """
    Build a mapping from person ID to readable name from persons_info DataFrame.
    
    Args:
        df: DataFrame containing person info (Id_persoon, Voornaam, Achternaam, etc.)
        
    Returns:
        Dictionary mapping ID string to Name string.
    """
    name_map = {}
    # try common name fields in order of likelihood
    for _, row in df.iterrows():
        pid = str(row.get('Id_persoon', row.get('Id_person', None)))
        if pid is None or pid == 'None':
            continue
        # try several possible name fields
        if 'fullname' in df.columns:
             name = str(row.get('fullname')).strip()
        elif 'short_name' in df.columns:
             name = str(row.get('short_name')).strip()
        elif 'Voornaam' in df.columns and 'Achternaam' in df.columns:
            name = f"{row.get('Voornaam','').strip()} {row.get('Achternaam','').strip()}".strip()
        elif 'Voornamen' in df.columns and 'Achternaam' in df.columns:
            name = f"{row.get('Voornamen','').strip()} {row.get('Achternaam','').strip()}".strip()
        elif 'voornaam' in df.columns and 'achternaam' in df.columns:
            name = f"{row.get('voornaam','').strip()} {row.get('achternaam','').strip()}".strip()
        elif 'Naam' in df.columns:
            name = str(row.get('Naam')).strip()
        elif 'naam' in df.columns:
            name = str(row.get('naam')).strip()
        elif 'naam_persoon' in df.columns:
            name = str(row.get('naam_persoon')).strip()
        else:
            # fallback: try concatenating any two string columns
            candidates = [str(row[c]).strip() for c in df.columns if isinstance(row.get(c), str) and c.lower() not in ('id_persoon','id_person')][:2]
            name = ' '.join(candidates).strip() if candidates else pid
        if name == '':
            name = pid
        name_map[pid] = name
    return name_map

def search_names(query: str, name_map: Dict[str, str], limit: int = 20) -> List[Tuple[str, str]]:
    """
    Search for names in the name_map matching the query.
    
    Args:
        query: Search string (case-insensitive).
        name_map: Dictionary mapping IDs to names.
        limit: Maximum number of results to return.
        
    Returns:
        List of tuples (ID, Name) matching the query.
    """
    results = []
    query_parts = query.lower().split()
    for pid, name in name_map.items():
        name_lower = name.lower()
        if all(part in name_lower for part in query_parts):
            results.append((pid, name))
            if len(results) >= limit:
                break
    return results

def get_person_country(person_id: str, persoon_functie: pd.DataFrame) -> Optional[str]:
    """
    Extract country affiliation from karakteristiek or functienaam.
    
    Args:
        person_id: ID of the person.
        persoon_functie: DataFrame with person function details.
        
    Returns:
        Country name string or 'Dutch'/'Other' if not found.
    """
    person_rows = persoon_functie[persoon_functie['Id_persoon'] == str(person_id)]
    if person_rows.empty:
        return None
    
    # Check for country keywords in karakteristiek and functienaam
    country_keywords = {
        'French': ['frank', 'fran', 'frankrijk'],
        'German': ['duits', 'germ', 'duitsland', 'rooms', 'palts', 'keulen', 'bohemen', 'bruchem', 'kreis'],
        'Danish': ['dene', 'deens', 'denemarken'],
        'English': ['engels', 'brit', 'engeland'],
        'Spanish': ['spaan', 'spanje'],
        'Swedish': ['zweed', 'zweden']
    }
    
    # Terms that explicitly exclude a person from being categorized as a standard country national
    # (e.g. high nobility might be treated as 'Other' or 'International')
    exclusions = ['prins van', 'hertog van']
    
    for _, row in person_rows.iterrows():
        text = str(row.get('karakteristiek', '')) + ' ' + str(row.get('functienaam', ''))
        text = text.lower()
        
        # Check exclusions first
        if any(ex in text for ex in exclusions):
            return 'Other'
            
        for country, keywords in country_keywords.items():
            if any(kw in text for kw in keywords):
                return country
    return 'Dutch'  # Default to Dutch if no foreign country found

# --- Analysis Functions ---

def analyze_group_by_role_with_names(group_name: str, ids: List[str], rpp_matrix: pd.DataFrame, name_map: Dict[str, str]) -> Dict:
    """
    Analyze RPP statistics for a group, split by role (president/deputy).
    
    Returns:
        Dictionary with 'president' and 'deputy' keys containing stats.
    """
    results = {}
    for role in ['president', 'deputy']:
        cols = [f'{role}_' + pid for pid in ids if f'{role}_' + pid in rpp_matrix.columns]
        if not cols:
            results[role] = None
            continue
        # mean/std per column (person-role) -> series indexed by col name
        mean_per_col = rpp_matrix[cols].mean(axis=0)
        std_per_col = rpp_matrix[cols].std(axis=0)
        # strip role prefix and map to readable name when possible
        idx_clean = [c.split('_',1)[1] for c in mean_per_col.index]
        mean_per_col.index = idx_clean
        std_per_col.index = idx_clean
        mean_named = mean_per_col.rename(index=lambda pid: name_map.get(pid, pid))
        std_named = std_per_col.rename(index=lambda pid: name_map.get(pid, pid))
        results[role] = {'mean': mean_named, 'std': std_named, 'n_present': len(cols), 'n_missing': len(ids) - len(cols)}
    return results

def compute_advocacy_features(person_id: str, mentions_df: pd.DataFrame, pres_df: pd.DataFrame, dep_df: pd.DataFrame) -> Optional[Dict]:
    """
    Compute separate president and deputy advocacy metrics for a person.
    
    Args:
        person_id: ID of the person mentioned.
        mentions_df: DataFrame of mentions (dates x persons).
        pres_df: President presence DataFrame.
        dep_df: Deputy presence DataFrame.
        
    Returns:
        Dictionary of features or None if insufficient data.
    """
    # Find dates where person was mentioned
    if person_id not in mentions_df.columns:
        return None
        
    # Get boolean mask of dates
    mention_dates = mentions_df[person_id] > 0
    if not mention_dates.any():
        return None
        
    # Filter presence matrices to these dates
    # Ensure we only look at dates that exist in both mentions and presence data
    valid_dates = mention_dates.index[mention_dates].intersection(pres_df.index).intersection(dep_df.index)
    
    if len(valid_dates) == 0:
        return None

    pres_on_dates = pres_df.loc[valid_dates]
    dep_on_dates = dep_df.loc[valid_dates]
    
    features = {}
    
    # President advocacy (Average number of presidents present)
    # We calculate the mean number of presidents present per meeting where person is mentioned
    pres_counts = pres_on_dates.sum(axis=1)
    features['pres_mean'] = pres_counts.mean()
    features['pres_std'] = pres_counts.std() if len(pres_counts) > 1 else 0
    features['pres_max'] = pres_counts.max() if len(pres_counts) > 0 else 0
    # Fraction of meetings with AT LEAST one president (usually always true?)
    features['pres_nonzero_frac'] = (pres_counts > 0).mean()
    
    # Deputy advocacy
    dep_counts = dep_on_dates.sum(axis=1)
    features['dep_mean'] = dep_counts.mean()
    features['dep_std'] = dep_counts.std() if len(dep_counts) > 1 else 0
    features['dep_max'] = dep_counts.max() if len(dep_counts) > 0 else 0
    features['dep_nonzero_frac'] = (dep_counts > 0).mean()
    
    # Combined metrics
    features['total_mean'] = features['pres_mean'] + features['dep_mean']
    features['pres_deputy_ratio'] = (features['pres_mean'] / features['dep_mean'] 
                                     if features['dep_mean'] > 0 else 
                                     (features['pres_mean'] if features['pres_mean'] > 0 else 0))
    
    return features

def find_specialist_connections(
    rpp_matrix: pd.DataFrame, 
    deputy_presence: pd.DataFrame, 
    mentions_by_date: pd.DataFrame,
    name_map: Optional[Dict[str, str]] = None,
    min_score: int = 2,
    min_attendance_rate: float = 0.5
) -> pd.DataFrame:
    """
    Identify 'Rare but Loyal' deputy-person connections.
    
    Args:
        rpp_matrix: RPP scores.
        deputy_presence: Deputy presence matrix.
        mentions_by_date: Mentions matrix.
        name_map: Optional mapping for names.
        min_score: Minimum RPP score to consider.
        min_attendance_rate: Minimum attendance rate to qualify as specialist.
        
    Returns:
        DataFrame of connections.
    """
    # 1. Calculate Totals
    # Handle potential duplicates in deputy_presence
    dep_pres_unique = deputy_presence.loc[:, ~deputy_presence.columns.duplicated()]
    deputy_totals = dep_pres_unique.sum(axis=0)
    deputy_totals.index = 'deputy_' + deputy_totals.index.astype(str)
    
    # Handle potential duplicates in mentions_by_date
    mentions_unique = mentions_by_date.loc[:, ~mentions_by_date.columns.duplicated()]
    person_totals = mentions_unique.sum(axis=0)
    
    # 2. Find Connections
    # Handle potential duplicates in rpp_matrix columns
    rpp_unique = rpp_matrix.loc[:, ~rpp_matrix.columns.duplicated()]
    dep_cols = [c for c in rpp_unique.columns if c.startswith('deputy_')]
    
    special_connections = []
    
    for dep_col in dep_cols:
        if dep_col not in deputy_totals.index:
            continue
            
        n_dep_total = deputy_totals[dep_col]
        if n_dep_total == 0:
            continue
        
        # Get persons this deputy supported (non-zero RPP)
        dep_series = rpp_unique[dep_col]
        supported_persons = dep_series[dep_series > 0]
        
        for person_id, score in supported_persons.items():
            if person_id not in person_totals.index:
                continue
                
            n_person_total = person_totals[person_id]
            if n_person_total == 0:
                continue
            
            # Metrics
            attendance_rate = score / n_person_total
            specificity = score / n_dep_total
            
            special_connections.append({
                'Deputy_ID': dep_col,
                'Person_ID': person_id,
                'Score': score,
                'Dep_Total_Sessions': n_dep_total,
                'Person_Total_Mentions': n_person_total,
                'Attendance_Rate': attendance_rate,
                'Specificity': specificity
            })
            
    connections_df = pd.DataFrame(special_connections)
    
    if connections_df.empty:
        return pd.DataFrame()
        
    # 3. Filter for "Rare but Loyal"
    median_attendance = connections_df['Dep_Total_Sessions'].median()
    
    rare_loyal = connections_df[
        (connections_df['Dep_Total_Sessions'] <= median_attendance) & 
        (connections_df['Score'] >= min_score) &
        (connections_df['Attendance_Rate'] >= min_attendance_rate)
    ].copy()
    
    if not rare_loyal.empty and name_map:
        rare_loyal['Person_Name'] = rare_loyal['Person_ID'].map(lambda x: name_map.get(str(x), str(x)))
        # Strip 'deputy_' prefix for lookup
        rare_loyal['Deputy_Name'] = rare_loyal['Deputy_ID'].astype(str).str.replace('deputy_', '').map(lambda x: name_map.get(str(x), str(x)))
    elif not rare_loyal.empty:
        rare_loyal['Person_Name'] = rare_loyal['Person_ID']
        rare_loyal['Deputy_Name'] = rare_loyal['Deputy_ID']
        
    return rare_loyal

# --- Plotting Functions ---

def plot_specialist_network(
    connections_df: pd.DataFrame, 
    president_ids: set, 
    persons_info: Optional[pd.DataFrame] = None,
    top_n: int = 50
):
    """
    Visualize the specialist network using Plotly.
    """
    if connections_df.empty:
        print("No connections to plot.")
        return

    G = nx.Graph()
    
    # Add edges (limit to top N)
    top_connections = connections_df.head(top_n)
    
    for _, row in top_connections.iterrows():
        # Use IDs for nodes to ensure uniqueness
        dep_node = str(row['Deputy_ID'])
        pers_node = str(row['Person_ID'])
        
        G.add_node(dep_node, type='Deputy', name=str(row['Deputy_Name']), size=row['Dep_Total_Sessions'])
        G.add_node(pers_node, type='Person', name=str(row['Person_Name']), size=row['Person_Total_Mentions'])
        G.add_edge(dep_node, pers_node, weight=row['Attendance_Rate'])
        
    # Layout
    pos = nx.spring_layout(G, seed=42, k=0.5) # k controls spacing
    
    # Prepare Short Name Map
    short_name_map = {}
    if persons_info is not None and 'short_name' in persons_info.columns:
        # Create map from Id_persoon to short_name
        short_name_map = persons_info.set_index('Id_persoon')['short_name'].dropna().to_dict()

    # Draw Edges
    edge_x = []
    edge_y = []
    for edge in G.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        line=dict(width=0.5, color='#888'),
        hoverinfo='none',
        mode='lines',
        showlegend=False)

    # Buckets for nodes to allow different colors/legend entries
    nodes_person = {'x': [], 'y': [], 'text': [], 'hover': [], 'color': '#636EFA', 'name': 'Person'}
    nodes_deputy = {'x': [], 'y': [], 'text': [], 'hover': [], 'color': '#EF553B', 'name': 'Deputy'}
    nodes_dual = {'x': [], 'y': [], 'text': [], 'hover': [], 'color': '#AB63FA', 'name': 'Deputy & President'}
    
    for node in G.nodes():
        x, y = pos[node]
        node_type = G.nodes[node]['type']
        full_name = G.nodes[node]['name']
        clean_id = str(node).replace('deputy_', '')
        
        # Label Logic: Short Name or Truncate
        label = short_name_map.get(clean_id, full_name)
        if len(label) > 15:
            label = label[:12] + "..."
        
        hover = f"{node_type}: {full_name}<br>Total Activity: {G.nodes[node]['size']}"
        
        if node_type == 'Person':
            bucket = nodes_person
        else:
            # Check if also president
            if clean_id in president_ids:
                bucket = nodes_dual
                hover = f"Deputy & President: {full_name}<br>Total Activity: {G.nodes[node]['size']}"
            else:
                bucket = nodes_deputy
        
        bucket['x'].append(x)
        bucket['y'].append(y)
        bucket['text'].append(label)
        bucket['hover'].append(hover)

    data_traces = [edge_trace]
    
    for bucket in [nodes_person, nodes_deputy, nodes_dual]:
        if bucket['x']:
            trace = go.Scatter(
                x=bucket['x'], y=bucket['y'],
                mode='markers+text',
                text=bucket['text'],
                textposition="top center",
                textfont=dict(size=10),
                hovertext=bucket['hover'],
                hoverinfo='text',
                name=bucket['name'], # For legend
                marker=dict(
                    showscale=False,
                    color=bucket['color'],
                    size=12 if 'Deputy' in bucket['name'] else 8,
                    line_width=1
                )
            )
            data_traces.append(trace)

    fig_net = go.Figure(data=data_traces,
                 layout=go.Layout(
                    title=dict(text='Network of "Rare but Loyal" Deputies', font=dict(size=16)),
                    showlegend=True,
                    hovermode='closest',
                    margin=dict(b=20,l=5,r=5,t=40),
                    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    template='plotly_white'
                    )
                    )
    fig_net.show()

def visualize_associations(
    target_names_or_ids: List[str], 
    rpp_matrix: pd.DataFrame,
    name_map: Dict[str, str],
    mentions_data: Optional[pd.DataFrame] = None,
    mode: str = 'person', 
    threshold: float = 0.5,
    include_all_matches: bool = False
):
    """
    Visualize associations for a specific list of people or deputies.
    
    Args:
        target_names_or_ids: List of strings (names or IDs)
        rpp_matrix: RPP scores matrix.
        name_map: Dictionary mapping IDs to names.
        mentions_data: DataFrame with mentions counts (columns=IDs). Used for node sizing.
        mode: 'person' (to see which deputies supported these persons) 
              or 'deputy' (to see which persons this deputy supported)
        threshold: Minimum RPP score to include in visualization
        include_all_matches: If True, include ALL partial matches for a name query.
    """
    
    # 1. Resolve IDs
    target_ids = []
    resolved_names = {}
    
    for item in target_names_or_ids:
        # Check if it's an ID
        if item in name_map:
            target_ids.append(item)
            resolved_names[item] = name_map[item]
        else:
            # Search by name
            matches = [pid for pid, name in name_map.items() if item.lower() in name.lower()]
            if matches:
                if include_all_matches:
                    # Include ALL matches
                    print(f"Query '{item}' matched {len(matches)} persons. Including all.")
                    for m_id in matches:
                        target_ids.append(m_id)
                        resolved_names[m_id] = name_map[m_id]
                else:
                    # Take exact match if exists, else first partial
                    exact = [pid for pid in matches if name_map[pid].lower() == item.lower()]
                    
                    if len(matches) > 1 and not exact:
                        print(f"Ambiguous: '{item}' matches {len(matches)} names. First 3: {[name_map[m] for m in matches[:3]]}")
                        print("  (Use include_all_matches=True to include all, or search() to find specific IDs)")
                    
                    chosen = exact[0] if exact else matches[0]
                    target_ids.append(chosen)
                    resolved_names[chosen] = name_map[chosen]
                    print(f"Resolved '{item}' to {name_map[chosen]} ({chosen})")
            else:
                print(f"Warning: Could not find '{item}'")

    if not target_ids:
        print("No valid targets found.")
        return

    # 2. Extract Data
    edges = []
    
    # RPP Matrix Structure:
    # Rows (Index) = Persons (Beneficiaries)
    # Columns = Deputies (prefixed with deputy_ or president_)
    
    if mode == 'person':
        # We want to see deputies for these persons
        # Look up person in Index (Rows)
        
        for pid in target_ids:
            if pid not in rpp_matrix.index:
                print(f"Person {resolved_names.get(pid, pid)} not found in RPP matrix rows.")
                continue
                
            # Get row (Series of deputies)
            row_data = rpp_matrix.loc[pid]
            # Filter for non-zero
            active = row_data[row_data >= threshold]
            
            for dep_key, score in active.items():
                # dep_key is like 'deputy_123' or 'president_456'
                if '_' in dep_key:
                    role, dep_id = dep_key.split('_', 1)
                else:
                    role, dep_id = 'unknown', dep_key
                    
                dep_name = name_map.get(dep_id, dep_id)
                
                edges.append({
                    'Source': resolved_names[pid],
                    'Source_ID': pid,
                    'Target': dep_name,
                    'Target_ID': dep_id,
                    'Role': role,
                    'Weight': score
                })
                
    elif mode == 'deputy':
        # We want to see persons supported by these deputies
        # Look up deputy in Columns
        
        for did in target_ids:
            # Try deputy_ prefix
            key = f'deputy_{did}'
            if key not in rpp_matrix.columns:
                # Try president_
                key = f'president_{did}'
                if key not in rpp_matrix.columns:
                    print(f"Deputy {resolved_names.get(did, did)} not found in RPP matrix columns.")
                    continue
            
            # Get column (Series of persons)
            col_data = rpp_matrix[key]
            active = col_data[col_data >= threshold]
            
            if active.empty:
                print(f"No associations found for {resolved_names.get(did, did)} above threshold {threshold}")

            role = key.split('_')[0]
            dep_name = resolved_names[did]
            
            for pid, score in active.items():
                person_name = name_map.get(pid, pid)
                edges.append({
                    'Source': dep_name,
                    'Source_ID': did,
                    'Target': person_name,
                    'Target_ID': pid,
                    'Role': role,
                    'Weight': score
                })

    df_edges = pd.DataFrame(edges)
    
    if df_edges.empty:
        print("No associations found above threshold.")
        return

    print(f"Found {len(df_edges)} associations.")
    try:
        from IPython.display import display
        display(df_edges.sort_values('Weight', ascending=False).head(10))
    except ImportError:
        print(df_edges.sort_values('Weight', ascending=False).head(10))
    
    # 3. Visualize (Network)
    G = nx.Graph()

    # Ensure all targets are added (even if unconnected)
    for tid in target_ids:
        tname = resolved_names[tid]
        ttype = 'Focus' if mode == 'person' else 'Deputy'
        G.add_node(tname, type=ttype, id=tid)
    
    for _, row in df_edges.iterrows():
        src = row['Source']
        tgt = row['Target']
        w = row['Weight']
        
        # Add nodes with types and IDs
        G.add_node(src, type='Focus' if mode=='person' else 'Deputy', id=row['Source_ID'])
        G.add_node(tgt, type='Deputy' if mode=='person' else 'Person', id=row['Target_ID'])
        G.add_edge(src, tgt, weight=w)
        
    pos = nx.spring_layout(G, seed=42, k=0.3)
    
    # Edge Traces (Binned by width)
    edge_traces = []
    edge_bins = {} # width -> {x:[], y:[]}
    
    for edge in G.edges(data=True):
        u, v, d = edge
        w = d['weight']
        # Scale width: e.g. w * 1.5, clamped to [0.5, 8]
        width = max(0.5, min(8, w * 1.5))
        width_bucket = round(width * 2) / 2 # Round to nearest 0.5
        
        if width_bucket not in edge_bins:
            edge_bins[width_bucket] = {'x': [], 'y': []}
            
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_bins[width_bucket]['x'].extend([x0, x1, None])
        edge_bins[width_bucket]['y'].extend([y0, y1, None])
        
    for w, coords in edge_bins.items():
        edge_traces.append(go.Scatter(
            x=coords['x'], y=coords['y'],
            line=dict(width=w, color='#888'),
            hoverinfo='none',
            mode='lines',
            opacity=0.6
        ))

    # Node Trace
    node_x = []
    node_y = []
    node_text = []
    node_color = []
    node_size = []
    
    # Pre-calculate mentions sums if data provided
    mentions_sums = {}
    if mentions_data is not None:
        # mentions_data columns are person IDs (strings)
        # Sum each column
        mentions_sums = mentions_data.sum().to_dict()
    
    for node in G.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        
        ntype = G.nodes[node]['type']
        nid = G.nodes[node].get('id')
        
        # Text
        info = f"{node}"
        
        # Size
        size = 15 # Default
        if mentions_data is not None and nid in mentions_sums:
            count = mentions_sums[nid]
            # Log scale: 10 + log(count+1)*5
            size = 10 + np.log1p(count) * 5
            info += f"<br>Mentions: {count}"
        
        node_size.append(size)
        node_text.append(info)
        
        # Color
        if ntype == 'Focus': color = 'gold'
        elif ntype == 'Deputy': color = '#EF553B'
        else: color = '#636EFA'
        node_color.append(color)

    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode='markers+text',
        text=[n for n in G.nodes()], # Label on graph
        textposition="top center",
        hovertext=node_text, # Hover info
        marker=dict(
            showscale=False,
            color=node_color,
            size=node_size,
            line_width=2),
        hoverinfo='text')

    fig = go.Figure(data=edge_traces + [node_trace],
                 layout=go.Layout(
                    title=dict(text=f'Association Network ({mode} mode)', font=dict(size=16)),
                    showlegend=False,
                    hovermode='closest',
                    margin=dict(b=20,l=5,r=5,t=40),
                    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    template='plotly_white'
                    )
                )
    fig.show()
