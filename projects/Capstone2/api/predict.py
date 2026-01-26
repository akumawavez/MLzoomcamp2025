"""
Prediction logic for container dwell-time prediction.
This module wraps the standalone predictor for FastAPI use.
"""

import os
from typing import Optional
from pathlib import Path
import sys

# Import the standalone predictor from src
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from predictor import DwellTimePredictor


# Global predictor instance
_predictor: Optional[DwellTimePredictor] = None


def get_predictor() -> DwellTimePredictor:
    """Get or create the global predictor instance."""
    global _predictor
    if _predictor is None:
        model_path = os.getenv('MODEL_PATH', 'models/best_model.joblib')
        feature_names_path = os.getenv('FEATURE_NAMES_PATH', 'models/feature_names.joblib')
        long_stay_threshold = float(os.getenv('LONG_STAY_THRESHOLD', '91.93'))
        
        _predictor = DwellTimePredictor(
            model_path=model_path,
            feature_names_path=feature_names_path,
            long_stay_threshold=long_stay_threshold
        )
    return _predictor
