"""
Pydantic schemas for FastAPI request/response models.
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime


class ContainerEvent(BaseModel):
    """Single container event."""
    activity: str = Field(..., description="Activity type (e.g., BAPLIE, VESSEL_ATB)")
    timestamp: str = Field(..., description="Timestamp in ISO format or original format")
    position: Optional[str] = Field(None, description="Position/role")


class PredictionRequest(BaseModel):
    """Request schema for single prediction."""
    case_id: str = Field(..., description="Container Case ID")
    events: List[ContainerEvent] = Field(..., description="List of container events", min_items=1)
    
    class Config:
        json_schema_extra = {
            "example": {
                "case_id": "AAAU9001220-2021-06-28",
                "events": [
                    {
                        "activity": "BAPLIE",
                        "timestamp": "2021-06-27T11:09:00",
                        "position": "EDI BAPLIE"
                    },
                    {
                        "activity": "VESSEL_ATB",
                        "timestamp": "2021-06-28T20:00:00",
                        "position": "Dock spv"
                    }
                ]
            }
        }


class BatchPredictionRequest(BaseModel):
    """Request schema for batch predictions."""
    containers: List[PredictionRequest] = Field(..., description="List of container predictions", min_items=1)


class PredictionResponse(BaseModel):
    """Response schema for prediction."""
    case_id: str = Field(..., description="Container Case ID")
    dwell_time_prediction: float = Field(..., description="Predicted dwell time in days")
    dwell_time_hours: float = Field(..., description="Predicted dwell time in hours")
    risk_of_long_stay: bool = Field(..., description="Risk flag for long-stay container")
    risk_probability: float = Field(..., ge=0.0, le=1.0, description="Probability of long-stay (0-1)")
    confidence: str = Field(..., description="Confidence level: low, medium, high")
    
    class Config:
        json_schema_extra = {
            "example": {
                "case_id": "AAAU9001220-2021-06-28",
                "dwell_time_prediction": 5.2,
                "dwell_time_hours": 124.8,
                "risk_of_long_stay": True,
                "risk_probability": 0.85,
                "confidence": "high"
            }
        }


class BatchPredictionResponse(BaseModel):
    """Response schema for batch predictions."""
    predictions: List[PredictionResponse] = Field(..., description="List of predictions")
    total_containers: int = Field(..., description="Total number of containers processed")


class ModelInfo(BaseModel):
    """Model information response."""
    model_name: str = Field(..., description="Name of the model")
    model_type: str = Field(..., description="Type of model (e.g., GradientBoostingRegressor)")
    training_date: Optional[str] = Field(None, description="Date model was trained")
    performance_metrics: Dict[str, Any] = Field(..., description="Model performance metrics")
    feature_count: int = Field(..., description="Number of features")
    long_stay_threshold: float = Field(..., description="Threshold for long-stay classification (days)")


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = Field(..., description="Service status")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    version: str = Field(default="1.0.0", description="API version")
