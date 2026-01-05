"""Feature engineering for time series covariates."""

import pandas as pd
import numpy as np
from typing import List, Optional, Tuple
from darts import TimeSeries
from darts.utils.callbacks import TFMProgressBar


def create_temporal_features(df: pd.DataFrame, date_col: str = 'date') -> pd.DataFrame:
    """
    Create temporal features from date column.
    
    Args:
        df: Input dataframe with date column
        date_col: Name of date column
    
    Returns:
        Dataframe with temporal features added
    """
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    
    # Basic temporal features
    df['year'] = df[date_col].dt.year
    df['month'] = df[date_col].dt.month
    df['day'] = df[date_col].dt.day
    df['day_of_week'] = df[date_col].dt.dayofweek
    df['day_of_year'] = df[date_col].dt.dayofyear
    df['week_of_year'] = df[date_col].dt.isocalendar().week
    df['quarter'] = df[date_col].dt.quarter
    
    # Cyclical encoding (sine/cosine)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    df['day_of_week_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_of_week_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    df['day_of_year_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365.25)
    df['day_of_year_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365.25)
    
    # Is weekend
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    
    # Is month end/start
    df['is_month_start'] = df[date_col].dt.is_month_start.astype(int)
    df['is_month_end'] = df[date_col].dt.is_month_end.astype(int)
    
    return df


def create_lag_features(df: pd.DataFrame,
                       group_cols: List[str],
                       value_col: str = 'sales',
                       date_col: str = 'date',
                       lags: List[int] = [1, 7, 14, 30]) -> pd.DataFrame:
    """
    Create lagged features for time series.
    
    Args:
        df: Input dataframe
        group_cols: Columns to group by (e.g., ['store_nbr', 'family'])
        value_col: Column to create lags for
        date_col: Date column
        lags: List of lag periods (in days)
    
    Returns:
        Dataframe with lag features added
    """
    df = df.copy()
    df = df.sort_values(group_cols + [date_col])
    
    for lag in lags:
        df[f'{value_col}_lag_{lag}'] = df.groupby(group_cols)[value_col].shift(lag)
    
    return df


def create_rolling_features(df: pd.DataFrame,
                           group_cols: List[str],
                           value_col: str = 'sales',
                           date_col: str = 'date',
                           windows: List[int] = [7, 14, 30],
                           functions: List[str] = ['mean', 'std']) -> pd.DataFrame:
    """
    Create rolling window features.
    
    Args:
        df: Input dataframe
        group_cols: Columns to group by
        value_col: Column to create rolling features for
        date_col: Date column
        windows: List of window sizes (in days)
        functions: List of aggregation functions
    
    Returns:
        Dataframe with rolling features added
    """
    df = df.copy()
    df = df.sort_values(group_cols + [date_col])
    
    for window in windows:
        for func in functions:
            if func == 'mean':
                df[f'{value_col}_rolling_mean_{window}'] = df.groupby(group_cols)[value_col].transform(
                    lambda x: x.rolling(window=window, min_periods=1).mean()
                )
            elif func == 'std':
                df[f'{value_col}_rolling_std_{window}'] = df.groupby(group_cols)[value_col].transform(
                    lambda x: x.rolling(window=window, min_periods=1).std().fillna(0)
                )
            elif func == 'min':
                df[f'{value_col}_rolling_min_{window}'] = df.groupby(group_cols)[value_col].transform(
                    lambda x: x.rolling(window=window, min_periods=1).min()
                )
            elif func == 'max':
                df[f'{value_col}_rolling_max_{window}'] = df.groupby(group_cols)[value_col].transform(
                    lambda x: x.rolling(window=window, min_periods=1).max()
                )
    
    return df


def create_holiday_features(df: pd.DataFrame,
                           holidays_df: pd.DataFrame,
                           date_col: str = 'date') -> pd.DataFrame:
    """
    Create holiday-related features.
    
    Args:
        df: Input dataframe
        holidays_df: Holidays dataframe with date and type columns
        date_col: Name of date column
    
    Returns:
        Dataframe with holiday features added
    """
    df = df.copy()
    holidays_df = holidays_df.copy()
    
    # Ensure dates are datetime
    df[date_col] = pd.to_datetime(df[date_col])
    holidays_df[date_col] = pd.to_datetime(holidays_df[date_col])
    
    # Basic holiday flag
    df['is_holiday'] = df[date_col].isin(holidays_df[date_col]).astype(int)
    
    # Holiday type (one-hot encoded)
    if 'type' in holidays_df.columns:
        holiday_types = holidays_df.groupby(date_col)['type'].first().reset_index()
        df = df.merge(holiday_types, on=date_col, how='left', suffixes=('', '_holiday'))
        df['holiday_type'] = df['type_holiday'].fillna('None')
        
        # One-hot encode holiday types
        holiday_dummies = pd.get_dummies(df['holiday_type'], prefix='holiday')
        df = pd.concat([df, holiday_dummies], axis=1)
    
    # Is transferred holiday
    if 'transferred' in holidays_df.columns:
        transferred = holidays_df.groupby(date_col)['transferred'].any().reset_index()
        df = df.merge(transferred, on=date_col, how='left', suffixes=('', '_transferred'))
        df['is_transferred_holiday'] = df['transferred'].fillna(False).astype(int)
    
    # Days until/since holiday
    unique_holidays = holidays_df[date_col].unique()
    df['days_since_holiday'] = df[date_col].apply(
        lambda x: (x - unique_holidays[unique_holidays <= x]).max().days 
        if len(unique_holidays[unique_holidays <= x]) > 0 else np.nan
    )
    df['days_until_holiday'] = df[date_col].apply(
        lambda x: (unique_holidays[unique_holidays > x] - x).min().days 
        if len(unique_holidays[unique_holidays > x]) > 0 else np.nan
    )
    df['days_since_holiday'] = df['days_since_holiday'].fillna(365)
    df['days_until_holiday'] = df['days_until_holiday'].fillna(365)
    
    return df


def create_promotion_features(df: pd.DataFrame,
                             promo_col: str = 'onpromotion') -> pd.DataFrame:
    """
    Create promotion-related features.
    
    Args:
        df: Input dataframe
        promo_col: Name of promotion column
    
    Returns:
        Dataframe with promotion features added
    """
    df = df.copy()
    
    # Basic promotion flag (already exists, but ensure it's int)
    df[promo_col] = df[promo_col].astype(int)
    
    # Promotion streak (consecutive days with promotion)
    # This would need to be done per store-item combination
    # For now, just use the basic flag
    
    return df


def prepare_past_covariates(df: pd.DataFrame,
                           group_cols: List[str],
                           date_col: str = 'date',
                           covariate_cols: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Prepare past covariates (known only up to prediction time).
    
    Past covariates include:
    - Lagged sales features
    - Rolling statistics
    - Historical promotions (already happened)
    
    Args:
        df: Input dataframe
        group_cols: Columns to group by
        date_col: Date column
        covariate_cols: Specific columns to include (if None, auto-select)
    
    Returns:
        Dataframe with past covariates
    """
    df = df.copy()
    
    # Create lag features
    df = create_lag_features(df, group_cols, value_col='sales', date_col=date_col)
    
    # Create rolling features
    df = create_rolling_features(df, group_cols, value_col='sales', date_col=date_col)
    
    # Historical promotions (already happened, so can be used as past covariate)
    if 'onpromotion' in df.columns:
        df['promo_lag_1'] = df.groupby(group_cols)['onpromotion'].shift(1).fillna(0)
        df['promo_lag_7'] = df.groupby(group_cols)['onpromotion'].shift(7).fillna(0)
    
    return df


def prepare_future_covariates(df: pd.DataFrame,
                              date_col: str = 'date',
                              holidays_df: Optional[pd.DataFrame] = None,
                              covariate_cols: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Prepare future covariates (known in advance).
    
    Future covariates include:
    - Calendar features (temporal)
    - Known future promotions
    - Holiday calendar
    
    Args:
        df: Input dataframe
        date_col: Date column
        holidays_df: Holidays dataframe
        covariate_cols: Specific columns to include (if None, auto-select)
    
    Returns:
        Dataframe with future covariates
    """
    df = df.copy()
    
    # Create temporal features
    df = create_temporal_features(df, date_col=date_col)
    
    # Add holiday features
    if holidays_df is not None:
        df = create_holiday_features(df, holidays_df, date_col=date_col)
    
    # Future promotions (if known in advance)
    # In this dataset, promotions might be known in advance
    if 'onpromotion' in df.columns:
        # Keep promotion as future covariate if it's known in advance
        pass
    
    return df


def create_darts_covariates(train_df: pd.DataFrame,
                           test_df: Optional[pd.DataFrame],
                           holidays_df: pd.DataFrame,
                           group_cols: List[str] = ['store_nbr', 'family'],
                           date_col: str = 'date',
                           value_col: str = 'sales') -> Tuple[dict, dict]:
    """
    Create past and future covariates in Darts TimeSeries format.
    
    Args:
        train_df: Training dataframe
        test_df: Test dataframe (optional, for future covariates)
        holidays_df: Holidays dataframe
        group_cols: Columns to group by
        date_col: Date column
        value_col: Value column (sales)
    
    Returns:
        Tuple of (past_covariates_dict, future_covariates_dict)
        Each dict has series_id as key and TimeSeries as value
    """
    # Prepare past covariates
    train_past = prepare_past_covariates(train_df, group_cols, date_col)
    
    # Prepare future covariates
    train_future = prepare_future_covariates(train_df, date_col, holidays_df)
    
    # Combine train and test for future covariates (to have full calendar)
    if test_df is not None:
        test_future = prepare_future_covariates(test_df, date_col, holidays_df)
        # Combine for full calendar
        all_dates = pd.concat([train_df[[date_col]], test_df[[date_col]]]).drop_duplicates().sort_values(date_col)
        # Create full calendar features
        full_calendar = create_temporal_features(pd.DataFrame({date_col: all_dates[date_col]}), date_col)
        if holidays_df is not None:
            full_calendar = create_holiday_features(full_calendar, holidays_df, date_col)
    else:
        full_calendar = train_future
    
    # Get unique series IDs
    train_df['series_id'] = train_df[group_cols].apply(
        lambda x: '_'.join(x.astype(str)), axis=1
    )
    series_ids = train_df['series_id'].unique()
    
    past_covariates_dict = {}
    future_covariates_dict = {}
    
    # Past covariate columns (excluding target and grouping columns)
    past_cols = [col for col in train_past.columns 
                 if col not in [date_col, value_col, 'series_id'] + group_cols
                 and ('lag' in col or 'rolling' in col or 'promo_lag' in col)]
    
    # Future covariate columns
    future_cols = [col for col in full_calendar.columns 
                   if col not in [date_col] and col not in past_cols]
    
    for series_id in series_ids:
        # Filter data for this series
        series_train = train_past[train_past['series_id'] == series_id].copy()
        series_train = series_train.sort_values(date_col)
        
        # Past covariates
        if past_cols:
            past_cov = TimeSeries.from_dataframe(
                series_train,
                time_col=date_col,
                value_cols=past_cols,
                freq='D'
            )
            past_covariates_dict[series_id] = past_cov
        
        # Future covariates (use full calendar)
        if future_cols:
            future_cov = TimeSeries.from_dataframe(
                full_calendar,
                time_col=date_col,
                value_cols=future_cols,
                freq='D'
            )
            future_covariates_dict[series_id] = future_cov
    
    return past_covariates_dict, future_covariates_dict

