"""Model training utilities for Darts models."""

import pickle
from pathlib import Path
from typing import Dict, Optional, List
from darts import TimeSeries
from darts.models import (
    NBEATSModel,
    TFTModel,
    LightGBMModel,
    Prophet,
    ExponentialSmoothing
)
from darts.utils.callbacks import TFMProgressBar


def train_nbeats_model(train_series: TimeSeries,
                      val_series: Optional[TimeSeries] = None,
                      past_covariates: Optional[TimeSeries] = None,
                      future_covariates: Optional[TimeSeries] = None,
                      epochs: int = 10,
                      **kwargs) -> NBEATSModel:
    """
    Train N-BEATS model.
    
    Args:
        train_series: Training time series
        val_series: Validation time series (optional)
        past_covariates: Past covariates
        future_covariates: Future covariates
        epochs: Number of training epochs
        **kwargs: Additional model parameters
    
    Returns:
        Trained N-BEATS model
    """
    model = NBEATSModel(
        input_chunk_length=30,
        output_chunk_length=7,
        n_epochs=epochs,
        random_state=42,
        **kwargs
    )
    
    model.fit(
        train_series,
        past_covariates=past_covariates,
        future_covariates=future_covariates,
        val_series=val_series,
        val_past_covariates=past_covariates if val_series else None,
        val_future_covariates=future_covariates if val_series else None,
        verbose=True
    )
    
    return model


def train_tft_model(train_series: TimeSeries,
                   val_series: Optional[TimeSeries] = None,
                   past_covariates: Optional[TimeSeries] = None,
                   future_covariates: Optional[TimeSeries] = None,
                   epochs: int = 10,
                   **kwargs) -> TFTModel:
    """
    Train TFT (Temporal Fusion Transformer) model.
    
    Args:
        train_series: Training time series
        val_series: Validation time series (optional)
        past_covariates: Past covariates
        future_covariates: Future covariates
        epochs: Number of training epochs
        **kwargs: Additional model parameters
    
    Returns:
        Trained TFT model
    """
    model = TFTModel(
        input_chunk_length=30,
        output_chunk_length=7,
        n_epochs=epochs,
        random_state=42,
        **kwargs
    )
    
    model.fit(
        train_series,
        past_covariates=past_covariates,
        future_covariates=future_covariates,
        val_series=val_series,
        val_past_covariates=past_covariates if val_series else None,
        val_future_covariates=future_covariates if val_series else None,
        verbose=True
    )
    
    return model


def train_lightgbm_model(train_series: TimeSeries,
                        val_series: Optional[TimeSeries] = None,
                        past_covariates: Optional[TimeSeries] = None,
                        future_covariates: Optional[TimeSeries] = None,
                        lags: int = 30,
                        **kwargs) -> LightGBMModel:
    """
    Train LightGBM model.
    
    Args:
        train_series: Training time series
        val_series: Validation time series (optional)
        past_covariates: Past covariates
        future_covariates: Future covariates
        lags: Number of lags to use
        **kwargs: Additional model parameters
    
    Returns:
        Trained LightGBM model
    """
    model = LightGBMModel(
        lags=lags,
        lags_past_covariates=list(range(1, 8)) if past_covariates else None,
        lags_future_covariates=[0] if future_covariates else None,
        random_state=42,
        **kwargs
    )
    
    model.fit(
        train_series,
        past_covariates=past_covariates,
        future_covariates=future_covariates,
        val_series=val_series,
        val_past_covariates=past_covariates if val_series else None,
        val_future_covariates=future_covariates if val_series else None,
        verbose=True
    )
    
    return model


def train_prophet_model(train_series: TimeSeries,
                       future_covariates: Optional[TimeSeries] = None,
                       **kwargs) -> Prophet:
    """
    Train Prophet model.
    
    Args:
        train_series: Training time series
        future_covariates: Future covariates (Prophet supports future regressors)
        **kwargs: Additional model parameters
    
    Returns:
        Trained Prophet model
    """
    model = Prophet(
        add_seasonalities={
            'yearly': True,
            'weekly': True,
            'daily': False
        },
        **kwargs
    )
    
    model.fit(
        train_series,
        future_covariates=future_covariates
    )
    
    return model


def save_model(model, model_name: str, model_dir: str = 'models') -> Path:
    """
    Save trained model to disk.
    
    Args:
        model: Trained model
        model_name: Name for the model file
        model_dir: Directory to save the model
    
    Returns:
        Path to saved model file
    """
    model_path = Path(model_dir)
    model_path.mkdir(parents=True, exist_ok=True)
    
    file_path = model_path / f"{model_name}.pkl"
    
    with open(file_path, 'wb') as f:
        pickle.dump(model, f)
    
    print(f"Model saved to {file_path}")
    return file_path


def load_model(model_name: str, model_dir: str = 'models'):
    """
    Load trained model from disk.
    
    Args:
        model_name: Name of the model file
        model_dir: Directory containing the model
    
    Returns:
        Loaded model
    """
    file_path = Path(model_dir) / f"{model_name}.pkl"
    
    if not file_path.exists():
        raise FileNotFoundError(f"Model file not found: {file_path}")
    
    with open(file_path, 'rb') as f:
        model = pickle.load(f)
    
    return model

