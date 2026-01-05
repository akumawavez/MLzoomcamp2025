"""Data preprocessing utilities."""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, List, Optional
from darts import TimeSeries
from darts.utils.callbacks import TFMProgressBar


def filter_top_items_stores(train_df: pd.DataFrame,
                            stores_df: pd.DataFrame,
                            top_n_items: int = 20,
                            top_n_stores: int = 5) -> Tuple[pd.DataFrame, List[int], List[int]]:
    """
    Filter dataset to top N items and top M stores by total sales.
    
    Args:
        train_df: Training dataframe with columns: date, store_nbr, family, sales
        stores_df: Stores metadata dataframe
        top_n_items: Number of top items to keep
        top_n_stores: Number of top stores to keep
    
    Returns:
        Tuple of (filtered dataframe, list of selected store numbers, list of selected item families)
    """
    # Calculate total sales per item family
    item_sales = train_df.groupby('family')['sales'].sum().sort_values(ascending=False)
    top_items = item_sales.head(top_n_items).index.tolist()
    
    # Calculate total sales per store
    store_sales = train_df.groupby('store_nbr')['sales'].sum().sort_values(ascending=False)
    top_stores = store_sales.head(top_n_stores).index.tolist()
    
    # Filter dataframe
    filtered_df = train_df[
        (train_df['family'].isin(top_items)) & 
        (train_df['store_nbr'].isin(top_stores))
    ].copy()
    
    print(f"Selected top {top_n_items} items: {top_items}")
    print(f"Selected top {top_n_stores} stores: {top_stores}")
    print(f"Filtered data shape: {filtered_df.shape}")
    print(f"Original data shape: {train_df.shape}")
    
    return filtered_df, top_stores, top_items


def handle_missing_values(df: pd.DataFrame, 
                         method: str = 'forward_fill') -> pd.DataFrame:
    """
    Handle missing values in the dataframe.
    
    Args:
        df: Input dataframe
        method: Method to handle missing values ('forward_fill', 'backward_fill', 'zero', 'interpolate')
    
    Returns:
        Dataframe with missing values handled
    """
    df = df.copy()
    
    if method == 'forward_fill':
        df = df.fillna(method='ffill').fillna(0)
    elif method == 'backward_fill':
        df = df.fillna(method='bfill').fillna(0)
    elif method == 'zero':
        df = df.fillna(0)
    elif method == 'interpolate':
        df = df.interpolate(method='linear').fillna(0)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    return df


def remove_outliers(df: pd.DataFrame,
                   column: str = 'sales',
                   method: str = 'iqr',
                   factor: float = 1.5) -> pd.DataFrame:
    """
    Remove outliers from the dataframe.
    
    Args:
        df: Input dataframe
        column: Column to check for outliers
        method: Method to detect outliers ('iqr', 'zscore')
        factor: Factor for IQR method (default 1.5)
    
    Returns:
        Dataframe with outliers removed
    """
    df = df.copy()
    
    if method == 'iqr':
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - factor * IQR
        upper_bound = Q3 + factor * IQR
        mask = (df[column] >= lower_bound) & (df[column] <= upper_bound)
    elif method == 'zscore':
        z_scores = np.abs((df[column] - df[column].mean()) / df[column].std())
        mask = z_scores < 3  # 3 standard deviations
    else:
        raise ValueError(f"Unknown method: {method}")
    
    removed_count = (~mask).sum()
    print(f"Removed {removed_count} outliers ({removed_count/len(df)*100:.2f}%)")
    
    return df[mask].reset_index(drop=True)


def create_time_series_structure(df: pd.DataFrame,
                                date_col: str = 'date',
                                value_col: str = 'sales',
                                group_cols: List[str] = ['store_nbr', 'family']) -> pd.DataFrame:
    """
    Create time series structure with one row per date per group.
    
    Args:
        df: Input dataframe
        date_col: Name of date column
        value_col: Name of value column
        group_cols: Columns to group by (creates separate series for each combination)
    
    Returns:
        Pivoted dataframe with dates as index and groups as columns
    """
    # Ensure date is datetime
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    
    # Create group identifier
    df['series_id'] = df[group_cols].apply(
        lambda x: '_'.join(x.astype(str)), axis=1
    )
    
    # Pivot to wide format: dates as index, series as columns
    pivoted = df.pivot_table(
        index=date_col,
        columns='series_id',
        values=value_col,
        aggfunc='sum'
    )
    
    # Fill missing dates (if any)
    date_range = pd.date_range(
        start=pivoted.index.min(),
        end=pivoted.index.max(),
        freq='D'
    )
    pivoted = pivoted.reindex(date_range, fill_value=0)
    
    return pivoted


def prepare_darts_timeseries(df: pd.DataFrame,
                            series_id: str,
                            date_col: str = 'date',
                            value_col: str = 'sales') -> TimeSeries:
    """
    Convert a pandas dataframe to Darts TimeSeries object.
    
    Args:
        df: Input dataframe with date and value columns
        series_id: Identifier for the series (for filtering)
        date_col: Name of date column
        value_col: Name of value column
    
    Returns:
        Darts TimeSeries object
    """
    # Filter for specific series if series_id contains store and family info
    if '_' in series_id:
        store_nbr, family = series_id.split('_', 1)
        series_df = df[
            (df['store_nbr'].astype(str) == store_nbr) &
            (df['family'] == family)
        ].copy()
    else:
        series_df = df.copy()
    
    # Sort by date
    series_df = series_df.sort_values(date_col)
    
    # Create TimeSeries
    ts = TimeSeries.from_dataframe(
        series_df,
        time_col=date_col,
        value_cols=value_col,
        freq='D'
    )
    
    return ts


def split_time_series_data(df: pd.DataFrame,
                          date_col: str = 'date',
                          train_end: Optional[str] = None,
                          val_end: Optional[str] = None,
                          train_ratio: float = 0.7,
                          val_ratio: float = 0.15) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split time series data into train, validation, and test sets.
    
    Args:
        df: Input dataframe
        date_col: Name of date column
        train_end: End date for training set (YYYY-MM-DD format)
        val_end: End date for validation set (YYYY-MM-DD format)
        train_ratio: Ratio of data for training (if dates not provided)
        val_ratio: Ratio of data for validation (if dates not provided)
    
    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col)
    
    if train_end and val_end:
        train_end = pd.to_datetime(train_end)
        val_end = pd.to_datetime(val_end)
        
        train_df = df[df[date_col] <= train_end]
        val_df = df[(df[date_col] > train_end) & (df[date_col] <= val_end)]
        test_df = df[df[date_col] > val_end]
    else:
        # Use ratios
        total_days = (df[date_col].max() - df[date_col].min()).days
        train_days = int(total_days * train_ratio)
        val_days = int(total_days * val_ratio)
        
        train_end = df[date_col].min() + pd.Timedelta(days=train_days)
        val_end = train_end + pd.Timedelta(days=val_days)
        
        train_df = df[df[date_col] <= train_end]
        val_df = df[(df[date_col] > train_end) & (df[date_col] <= val_end)]
        test_df = df[df[date_col] > val_end]
    
    print(f"Train period: {train_df[date_col].min()} to {train_df[date_col].max()}")
    print(f"Validation period: {val_df[date_col].min()} to {val_df[date_col].max()}")
    print(f"Test period: {test_df[date_col].min()} to {test_df[date_col].max()}")
    
    return train_df, val_df, test_df

