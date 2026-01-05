"""Evaluation utilities for time series models."""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from darts import TimeSeries
from darts.metrics import mape, smape, mae, mse, rmse
from darts.utils.backtesting import backtest_forecasting


def calculate_metrics(actual: TimeSeries, forecast: TimeSeries) -> Dict[str, float]:
    """
    Calculate multiple evaluation metrics.
    
    Args:
        actual: Actual time series
        forecast: Forecasted time series
    
    Returns:
        Dictionary of metrics
    """
    metrics = {
        'mape': mape(actual, forecast),
        'smape': smape(actual, forecast),
        'mae': mae(actual, forecast),
        'mse': mse(actual, forecast),
        'rmse': rmse(actual, forecast)
    }
    
    return metrics


def rolling_origin_backtest(model,
                           train_series: TimeSeries,
                           test_series: TimeSeries,
                           forecast_horizon: int = 7,
                           stride: int = 7,
                           start: Optional[float] = None,
                           past_covariates: Optional[TimeSeries] = None,
                           future_covariates: Optional[TimeSeries] = None) -> Tuple[List[TimeSeries], List[TimeSeries]]:
    """
    Perform rolling-origin backtesting.
    
    Args:
        model: Trained model
        train_series: Training time series
        test_series: Test time series
        forecast_horizon: Forecast horizon
        stride: Stride between backtests
        start: Start point (as fraction of test series, 0-1)
        past_covariates: Past covariates
        future_covariates: Future covariates
    
    Returns:
        Tuple of (forecasts list, actuals list)
    """
    forecasts = []
    actuals = []
    
    # Use Darts backtesting utility
    backtest_forecasts = backtest_forecasting(
        model=model,
        series=train_series.concatenate(test_series),
        past_covariates=past_covariates,
        future_covariates=future_covariates,
        start=start if start else len(train_series) / (len(train_series) + len(test_series)),
        forecast_horizon=forecast_horizon,
        stride=stride,
        retrain=True,
        verbose=True
    )
    
    # Extract forecasts and corresponding actuals
    for i, forecast in enumerate(backtest_forecasts):
        if forecast is not None:
            # Get corresponding actual values
            forecast_start = forecast.start_time()
            forecast_end = forecast.end_time()
            
            actual = test_series.slice(forecast_start, forecast_end)
            
            if len(actual) > 0 and len(forecast) > 0:
                forecasts.append(forecast)
                actuals.append(actual)
    
    return forecasts, actuals


def evaluate_multiple_series(model,
                            train_series_dict: Dict[str, TimeSeries],
                            test_series_dict: Dict[str, TimeSeries],
                            past_covariates_dict: Optional[Dict[str, TimeSeries]] = None,
                            future_covariates_dict: Optional[Dict[str, TimeSeries]] = None,
                            forecast_horizon: int = 7) -> pd.DataFrame:
    """
    Evaluate model on multiple time series.
    
    Args:
        model: Trained model (or model class to train per series)
        train_series_dict: Dictionary of training series
        test_series_dict: Dictionary of test series
        past_covariates_dict: Dictionary of past covariates
        future_covariates_dict: Dictionary of future covariates
        forecast_horizon: Forecast horizon
    
    Returns:
        DataFrame with metrics per series
    """
    results = []
    
    for series_id in train_series_dict.keys():
        if series_id not in test_series_dict:
            continue
        
        train_ts = train_series_dict[series_id]
        test_ts = test_series_dict[series_id]
        
        past_cov = past_covariates_dict.get(series_id) if past_covariates_dict else None
        future_cov = future_covariates_dict.get(series_id) if future_covariates_dict else None
        
        # If model is a class, train it for this series
        if hasattr(model, '__call__'):
            # Model is a class, need to instantiate and train
            model_instance = model()
            model_instance.fit(
                train_ts,
                past_covariates=past_cov,
                future_covariates=future_cov
            )
        else:
            # Model is already trained
            model_instance = model
        
        # Generate forecast
        try:
            forecast = model_instance.predict(
                n=min(forecast_horizon, len(test_ts)),
                past_covariates=past_cov,
                future_covariates=future_cov
            )
            
            # Align forecast with test series
            if len(forecast) > len(test_ts):
                forecast = forecast[:len(test_ts)]
            elif len(forecast) < len(test_ts):
                test_ts = test_ts[:len(forecast)]
            
            # Calculate metrics
            metrics = calculate_metrics(test_ts, forecast)
            metrics['series_id'] = series_id
            results.append(metrics)
            
        except Exception as e:
            print(f"Error forecasting {series_id}: {e}")
            continue
    
    results_df = pd.DataFrame(results)
    return results_df


def aggregate_metrics(results_df: pd.DataFrame) -> Dict[str, float]:
    """
    Aggregate metrics across multiple series.
    
    Args:
        results_df: DataFrame with metrics per series
    
    Returns:
        Dictionary of aggregated metrics
    """
    metric_cols = ['mape', 'smape', 'mae', 'mse', 'rmse']
    available_cols = [col for col in metric_cols if col in results_df.columns]
    
    aggregated = {}
    for col in available_cols:
        aggregated[f'{col}_mean'] = results_df[col].mean()
        aggregated[f'{col}_median'] = results_df[col].median()
        aggregated[f'{col}_std'] = results_df[col].std()
        aggregated[f'{col}_min'] = results_df[col].min()
        aggregated[f'{col}_max'] = results_df[col].max()
    
    return aggregated

