"""
Visualization Utilities for Entity Analysis
Provides consistent plotting functions for institutional and geographical analysis.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from typing import Optional, Dict, List


# Standard province colors for consistency
PROVINCE_COLORS = {
    'Gelderland': 'Red',
    'Holland': 'Blue',
    'Zeeland': 'Green',
    'Utrecht': 'Purple',
    'Friesland': 'Orange',
    'Overijssel': 'Black',
    'Groningen': 'Yellow'
}

SPECIFIED_PROVINCES = [
    'Gelderland', 'Holland', 'Zeeland', 'Utrecht', 
    'Friesland', 'Overijssel', 'Groningen'
]


def plot_entity_boxplot(
    df: pd.DataFrame,
    entity_col: str,
    score_col: str,
    group_col: str = 'province',
    title: Optional[str] = None,
    figsize: tuple = (16, 10)
):
    """
    Create a static boxplot showing score distribution by entity and group.
    
    Args:
        df: DataFrame with entity, score, and grouping data
        entity_col: Column name for entities (x-axis)
        score_col: Column name for scores (y-axis)
        group_col: Column name for grouping (hue)
        title: Plot title
        figsize: Figure size tuple
    """
    plt.figure(figsize=figsize)
    sns.boxplot(data=df, x=entity_col, y=score_col, hue=group_col)
    plt.xticks(rotation=45, ha='right')
    if title:
        plt.title(title)
    plt.tight_layout()
    plt.show()


def plot_entity_heatmap(
    df: pd.DataFrame,
    entity_col: str,
    score_col: str,
    group_col: str = 'province',
    title: Optional[str] = None,
    figsize: tuple = (14, 8),
    show_counts: bool = True
):
    """
    Create a heatmap showing mean scores by entity and group.
    
    Args:
        df: DataFrame with entity, score, and grouping data
        entity_col: Column name for entities (rows)
        score_col: Column name for scores (values)
        group_col: Column name for grouping (columns)
        title: Plot title
        figsize: Figure size tuple
        show_counts: Whether to display count table
    """
    heatmap_data = df.pivot_table(
        index=entity_col, 
        columns=group_col, 
        values=score_col, 
        aggfunc='mean'
    )
    
    plt.figure(figsize=figsize)
    sns.heatmap(heatmap_data, annot=True, cmap='RdBu_r', center=0, fmt='.3f', linewidths=.5)
    if title:
        plt.title(title)
    else:
        plt.title(f'Mean {score_col} by {entity_col} and {group_col}')
    plt.ylabel(entity_col)
    plt.xlabel(group_col)
    plt.tight_layout()
    plt.show()
    
    if show_counts:
        print("\nCounts per cell:")
        count_data = df.pivot_table(
            index=entity_col, 
            columns=group_col, 
            values=score_col, 
            aggfunc='count'
        ).fillna(0).astype(int)
        display(count_data)


def plot_interactive_boxplot(
    df: pd.DataFrame,
    entity_col: str,
    score_col: str,
    group_col: str = 'province',
    color_map: Optional[Dict[str, str]] = None,
    title: Optional[str] = None,
    hover_cols: Optional[List[str]] = None,
    height: int = 800
):
    """
    Create an interactive Plotly boxplot with individual points.
    
    Args:
        df: DataFrame with entity, score, and grouping data
        entity_col: Column name for entities (x-axis)
        score_col: Column name for scores (y-axis)
        group_col: Column name for grouping (color)
        color_map: Dictionary mapping group values to colors
        title: Plot title
        hover_cols: Additional columns to show in hover tooltip
        height: Plot height in pixels
    """
    if color_map is None:
        color_map = PROVINCE_COLORS if group_col == 'province' else None
    
    if hover_cols is None:
        hover_cols = ['person_name', 'person_id'] if 'person_name' in df.columns else ['person_id']
    
    # Filter for specified provinces if using default
    plot_df = df.copy()
    if group_col == 'province' and color_map == PROVINCE_COLORS:
        plot_df = plot_df[plot_df[group_col].isin(SPECIFIED_PROVINCES)].copy()
        plot_df[group_col] = pd.Categorical(plot_df[group_col], categories=SPECIFIED_PROVINCES, ordered=True)
    
    plot_df = plot_df.sort_values(group_col)
    
    fig = px.box(
        plot_df,
        x=entity_col,
        y=score_col,
        color=group_col,
        hover_data=hover_cols,
        points='all',
        color_discrete_map=color_map,
        title=title or f"{score_col} by {entity_col} and {group_col}"
    )
    
    fig.update_layout(
        xaxis_title=entity_col.replace('_', ' ').title(),
        yaxis_title=score_col.replace('_', ' ').title(),
        legend_title=group_col.replace('_', ' ').title(),
        height=height
    )
    
    fig.show()


def plot_zscore_comparison(
    df: pd.DataFrame,
    entity_col: str,
    score_col: str,
    group_col: str = 'province',
    color_map: Optional[Dict[str, str]] = None,
    title: Optional[str] = None,
    hover_cols: Optional[List[str]] = None,
    height: int = 800
) -> pd.DataFrame:
    """
    Create Z-score normalized comparison plot.
    
    Normalizes scores relative to the group mean, making it easier to compare
    relative standing within the analyzed population.
    
    Args:
        df: DataFrame with entity, score, and grouping data
        entity_col: Column name for entities (x-axis)
        score_col: Column name for scores (to normalize)
        group_col: Column name for grouping (color)
        color_map: Dictionary mapping group values to colors
        title: Plot title
        hover_cols: Additional columns to show in hover tooltip
        height: Plot height in pixels
    
    Returns:
        DataFrame with added z-score column
    """
    df = df.copy()
    
    # Calculate Z-score
    mean_score = df[score_col].mean()
    std_score = df[score_col].std()
    df['rpp_zscore'] = (df[score_col] - mean_score) / std_score
    
    print(f"Global Mean: {mean_score:.4f}")
    print(f"Global Std Dev: {std_score:.4f}")
    
    if color_map is None:
        color_map = PROVINCE_COLORS if group_col == 'province' else None
    
    if hover_cols is None:
        hover_cols = ['person_name', 'person_id', score_col] if 'person_name' in df.columns else ['person_id', score_col]
    elif score_col not in hover_cols:
        hover_cols = hover_cols + [score_col]
    
    # Filter for specified provinces if using default
    plot_df = df.copy()
    if group_col == 'province' and color_map == PROVINCE_COLORS:
        plot_df = plot_df[plot_df[group_col].isin(SPECIFIED_PROVINCES)].copy()
        plot_df[group_col] = pd.Categorical(plot_df[group_col], categories=SPECIFIED_PROVINCES, ordered=True)
    
    plot_df = plot_df.sort_values(group_col)
    
    fig = px.box(
        plot_df,
        x=entity_col,
        y='rpp_zscore',
        color=group_col,
        hover_data=hover_cols,
        points='all',
        color_discrete_map=color_map,
        title=title or f"Relative Standing (Z-Score) within {entity_col.title()}"
    )
    
    fig.update_layout(
        xaxis_title=entity_col.replace('_', ' ').title(),
        yaxis_title="Z-Score (0 = Group Average)",
        legend_title=group_col.replace('_', ' ').title(),
        height=height
    )
    
    # Add reference line at 0
    fig.add_hline(y=0, line_dash="dash", line_color="gray", annotation_text="Group Average")
    
    fig.show()
    
    return df


def plot_deputy_comparison(
    df: pd.DataFrame,
    entity_col: str,
    score_col: str,
    name_col: str = 'person_name',
    title: Optional[str] = None,
    figsize: tuple = (14, 8)
):
    """
    Create a comparison plot for specific deputies across entities.
    
    Args:
        df: DataFrame with deputy data across entities
        entity_col: Column name for entities (x-axis)
        score_col: Column name for scores (y-axis)
        name_col: Column name for deputy names (hue)
        title: Plot title
        figsize: Figure size tuple
    """
    plt.figure(figsize=figsize)
    
    # Use strip plot to show individual associations
    sns.stripplot(
        data=df,
        x=entity_col,
        y=score_col,
        hue=name_col,
        s=10,
        alpha=0.7,
        jitter=True
    )
    
    plt.xticks(rotation=45, ha='right')
    if title:
        plt.title(title)
    else:
        plt.title(f"Deputy Comparison: {score_col} across {entity_col}")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.show()


def create_summary_table(
    df: pd.DataFrame,
    entity_col: str,
    score_col: str,
    group_col: Optional[str] = None,
    min_count: int = 5
) -> pd.DataFrame:
    """
    Create a summary statistics table.
    
    Args:
        df: DataFrame with analysis data
        entity_col: Column name for entities
        score_col: Column name for scores
        group_col: Optional grouping column
        min_count: Minimum count threshold for inclusion
    
    Returns:
        Summary DataFrame with statistics
    """
    group_cols = [entity_col] if group_col is None else [entity_col, group_col]
    
    summary = df.groupby(group_cols)[score_col].agg(['mean', 'median', 'std', 'count']).reset_index()
    summary = summary[summary['count'] >= min_count]
    
    return summary.sort_values(group_cols + ['mean'], ascending=[True]*(len(group_cols)) + [False])
