"""FastAPI application for serving forecasts."""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import pickle
from typing import Dict, Optional
from datetime import date, timedelta
import sys

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from darts import TimeSeries
from api.schemas import (
    ForecastRequest,
    ForecastResponse,
    BatchForecastRequest,
    BatchForecastResponse,
    ForecastPoint,
    HealthResponse
)
from src.models.train import load_model

app = FastAPI(
    title="Retail Demand Forecasting API",
    description="API for forecasting retail sales with covariates",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for loaded models
models: Dict[str, Dict] = {}
train_series: Dict = {}
past_covariates: Dict = {}
future_covariates: Dict = {}


@app.on_event("startup")
async def load_models():
    """Load models and data on startup."""
    global models, train_series, past_covariates, future_covariates
    
    models_dir = project_root / 'models'
    processed_dir = project_root / 'data' / 'processed'
    
    # Load processed data
    try:
        with open(processed_dir / 'train_series.pkl', 'rb') as f:
            train_series = pickle.load(f)
        
        with open(processed_dir / 'past_covariates.pkl', 'rb') as f:
            past_covariates = pickle.load(f)
        
        with open(processed_dir / 'future_covariates.pkl', 'rb') as f:
            future_covariates = pickle.load(f)
        
        # Load models (example: load TFT models)
        model_files = list(models_dir.glob('tft_*.pkl'))
        for model_file in model_files:
            series_id = model_file.stem.replace('tft_', '')
            models[series_id] = {
                'model': load_model(model_file.stem, model_dir=str(models_dir)),
                'type': 'tft'
            }
        
        print(f"Loaded {len(models)} models")
    except Exception as e:
        print(f"Warning: Could not load models: {e}")
        print("API will start but forecasts may not work until models are trained.")


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        models_loaded=len(models),
        message="API is running" if models else "API is running but no models loaded"
    )


@app.post("/predict", response_model=ForecastResponse)
async def predict(request: ForecastRequest):
    """
    Generate forecast for a single store-item combination.
    
    Args:
        request: Forecast request with store, item, and forecast horizon
    
    Returns:
        Forecast response with predictions
    """
    series_id = f"{request.store_nbr}_{request.family}"
    
    if series_id not in models:
        raise HTTPException(
            status_code=404,
            detail=f"Model not found for store {request.store_nbr} and family {request.family}"
        )
    
    model_info = models[series_id]
    model = model_info['model']
    
    # Get training series and covariates
    train_ts = train_series.get(series_id)
    if train_ts is None:
        raise HTTPException(
            status_code=404,
            detail=f"Training data not found for series {series_id}"
        )
    
    past_cov = past_covariates.get(series_id)
    future_cov = future_covariates.get(series_id)
    
    # Generate forecast
    try:
        forecast = model.predict(
            n=request.forecast_horizon,
            past_covariates=past_cov,
            future_covariates=future_cov,
            num_samples=100 if request.include_intervals else 1
        )
        
        # Extract forecast points
        forecast_points = []
        forecast_df = forecast.pd_dataframe()
        
        for idx, row in forecast_df.iterrows():
            point = ForecastPoint(
                date=idx.date(),
                value=float(row.iloc[0])
            )
            
            if request.include_intervals and len(forecast_df.columns) > 1:
                # Extract quantiles if available
                if 'quantile_0.05' in forecast_df.columns:
                    point.lower_bound = float(row['quantile_0.05'])
                if 'quantile_0.95' in forecast_df.columns:
                    point.upper_bound = float(row['quantile_0.95'])
            
            forecast_points.append(point)
        
        return ForecastResponse(
            store_nbr=request.store_nbr,
            family=request.family,
            forecast_horizon=request.forecast_horizon,
            forecasts=forecast_points,
            model_name=model_info['type']
        )
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error generating forecast: {str(e)}"
        )


@app.post("/predict/batch", response_model=BatchForecastResponse)
async def predict_batch(request: BatchForecastRequest):
    """
    Generate forecasts for multiple store-item combinations.
    
    Args:
        request: Batch forecast request with list of forecast requests
    
    Returns:
        Batch forecast response
    """
    forecasts = []
    
    for forecast_request in request.requests:
        try:
            forecast = await predict(forecast_request)
            forecasts.append(forecast)
        except HTTPException:
            # Skip failed forecasts
            continue
    
    return BatchForecastResponse(
        forecasts=forecasts,
        total_forecasts=len(forecasts)
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

