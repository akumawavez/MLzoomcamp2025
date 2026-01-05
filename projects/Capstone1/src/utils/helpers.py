"""Utility helper functions."""

import pandas as pd
import numpy as np
from typing import List, Dict, Any
from pathlib import Path


def ensure_dir(path: str) -> Path:
    """
    Ensure directory exists, create if it doesn't.
    
    Args:
        path: Directory path
    
    Returns:
        Path object
    """
    path_obj = Path(path)
    path_obj.mkdir(parents=True, exist_ok=True)
    return path_obj


def print_summary_stats(df: pd.DataFrame, column: str) -> None:
    """
    Print summary statistics for a column.
    
    Args:
        df: Dataframe
        column: Column name
    """
    print(f"Summary statistics for {column}:")
    print(f"  Mean: {df[column].mean():.2f}")
    print(f"  Median: {df[column].median():.2f}")
    print(f"  Std: {df[column].std():.2f}")
    print(f"  Min: {df[column].min():.2f}")
    print(f"  Max: {df[column].max():.2f}")


def format_number(num: float, decimals: int = 2) -> str:
    """
    Format number with commas and decimals.
    
    Args:
        num: Number to format
        decimals: Number of decimal places
    
    Returns:
        Formatted string
    """
    return f"{num:,.{decimals}f}"

