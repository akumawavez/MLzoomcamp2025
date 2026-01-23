"""
FastAPI application for container dwell-time prediction.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import List
import os
import sys
import joblib
from pathlib import Path
from datetime import datetime

# Add project root to path for imports
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from api.schemas import (
    PredictionRequest, PredictionResponse,
    BatchPredictionRequest, BatchPredictionResponse,
    ModelInfo, HealthResponse
)
from api.predict import get_predictor

# Initialize FastAPI app
app = FastAPI(
    title="Container Dwell-Time Prediction API",
    description="API for predicting container dwelling time at terminal",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify allowed origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize predictor on startup
predictor = None


@app.on_event("startup")
async def startup_event():
    """Load model on startup."""
    global predictor
    try:
        predictor = get_predictor()
        print("API started successfully with model loaded")
    except Exception as e:
        print(f"Warning: Could not load model on startup: {e}")
        print("Model will be loaded on first prediction request")


@app.get("/", tags=["General"])
async def root():
    """Root endpoint."""
    return {
        "message": "Container Dwell-Time Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "model_info": "/model/info",
            "predict": "/predict",
            "predict_batch": "/predict/batch",
            "docs": "/docs"
        }
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health_check():
    """Health check endpoint."""
    global predictor
    
    model_loaded = predictor is not None
    if predictor is None:
        try:
            predictor = get_predictor()
            model_loaded = True
        except:
            model_loaded = False
    
    return HealthResponse(
        status="healthy" if model_loaded else "degraded",
        model_loaded=model_loaded,
        version="1.0.0"
    )


@app.get("/model/info", response_model=ModelInfo, tags=["Model"])
async def get_model_info():
    """Get model information."""
    global predictor
    
    if predictor is None:
        try:
            predictor = get_predictor()
        except Exception as e:
            raise HTTPException(status_code=503, detail=f"Model not available: {str(e)}")
    
    # Get model type
    model_type = type(predictor.model).__name__
    
    # Try to load metrics
    metrics_path = Path("models/model_metrics.joblib")
    performance_metrics = {}
    
    if metrics_path.exists():
        try:
            all_metrics = joblib.load(metrics_path)
            # Find best model metrics
            for model_name, results in all_metrics.items():
                if 'metrics' in results:
                    performance_metrics = results['metrics']
                    break
        except:
            pass
    
    # Get feature count
    feature_count = len(predictor.feature_names) if predictor.feature_names else 0
    
    return ModelInfo(
        model_name="Container Dwell-Time Predictor",
        model_type=model_type,
        training_date=None,  # Could be extracted from model file metadata
        performance_metrics=performance_metrics,
        feature_count=feature_count,
        long_stay_threshold=predictor.long_stay_threshold
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict_dwell_time(request: PredictionRequest):
    """
    Predict dwell time for a single container.
    
    Args:
        request: Prediction request with case_id and events
    
    Returns:
        Prediction response with dwell time and risk flags
    """
    global predictor
    
    if predictor is None:
        try:
            predictor = get_predictor()
        except Exception as e:
            raise HTTPException(status_code=503, detail=f"Model not available: {str(e)}")
    
    try:
        # Convert events to list of dicts
        events_list = [
            {
                'activity': event.activity,
                'timestamp': event.timestamp,
                'position': event.position
            }
            for event in request.events
        ]
        
        # Make prediction
        result = predictor.predict(request.case_id, events_list)
        
        return PredictionResponse(**result)
    
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
async def predict_batch(request: BatchPredictionRequest):
    """
    Predict dwell time for multiple containers in batch.
    
    Args:
        request: Batch prediction request with list of containers
    
    Returns:
        Batch prediction response with all predictions
    """
    global predictor
    
    if predictor is None:
        try:
            predictor = get_predictor()
        except Exception as e:
            raise HTTPException(status_code=503, detail=f"Model not available: {str(e)}")
    
    predictions = []
    
    for container in request.containers:
        try:
            # Convert events to list of dicts
            events_list = [
                {
                    'activity': event.activity,
                    'timestamp': event.timestamp,
                    'position': event.position
                }
                for event in container.events
            ]
            
            # Make prediction
            result = predictor.predict(container.case_id, events_list)
            predictions.append(PredictionResponse(**result))
        
        except Exception as e:
            # Continue with other predictions even if one fails
            # Could also collect errors and return them
            print(f"Error predicting for {container.case_id}: {e}")
            continue
    
    if len(predictions) == 0:
        raise HTTPException(status_code=400, detail="No successful predictions")
    
    return BatchPredictionResponse(
        predictions=predictions,
        total_containers=len(predictions)
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
