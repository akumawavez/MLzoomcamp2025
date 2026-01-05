"""Pydantic schemas for API requests and responses."""

from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import date


class ForecastRequest(BaseModel):
    """Request schema for single forecast."""
    store_nbr: int = Field(..., description="Store number")
    family: str = Field(..., description="Item family")
    forecast_horizon: int = Field(7, ge=1, le=30, description="Number of days to forecast")
    onpromotion: Optional[bool] = Field(None, description="Whether item is on promotion")
    include_intervals: bool = Field(True, description="Include prediction intervals")


class BatchForecastRequest(BaseModel):
    """Request schema for batch forecasts."""
    requests: List[ForecastRequest] = Field(..., description="List of forecast requests")
    max_forecast_horizon: int = Field(30, ge=1, le=90, description="Maximum forecast horizon")


class ForecastPoint(BaseModel):
    """Single forecast point."""
    date: date
    value: float
    lower_bound: Optional[float] = None
    upper_bound: Optional[float] = None


class ForecastResponse(BaseModel):
    """Response schema for forecast."""
    store_nbr: int
    family: str
    forecast_horizon: int
    forecasts: List[ForecastPoint]
    model_name: str


class BatchForecastResponse(BaseModel):
    """Response schema for batch forecasts."""
    forecasts: List[ForecastResponse]
    total_forecasts: int


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    models_loaded: int
    message: str

