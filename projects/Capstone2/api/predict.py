"""
Prediction logic for container dwell-time prediction.
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

# Import preprocessing and feature engineering
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from data_preprocessing import parse_timestamp, clean_data
from feature_engineering import engineer_features


class DwellTimePredictor:
    """Container dwell-time prediction model."""
    
    def __init__(self, model_path: str = "models/best_model.joblib", 
                 feature_names_path: str = "models/feature_names.joblib",
                 long_stay_threshold: float = 91.93):
        """
        Initialize the predictor.
        
        Args:
            model_path: Path to saved model
            feature_names_path: Path to feature names
            long_stay_threshold: Threshold for long-stay classification (days)
        """
        self.model_path = model_path
        self.feature_names_path = feature_names_path
        self.long_stay_threshold = long_stay_threshold
        self.model = None
        self.feature_names = None
        self.load_model()
    
    def load_model(self):
        """Load the trained model and feature names."""
        try:
            model_file = Path(self.model_path)
            if not model_file.exists():
                raise FileNotFoundError(f"Model file not found: {self.model_path}")
            
            self.model = joblib.load(model_file)
            
            # Load feature names
            feature_file = Path(self.feature_names_path)
            if feature_file.exists():
                self.feature_names = joblib.load(feature_file)
            else:
                print(f"Warning: Feature names file not found: {self.feature_names_path}")
            
            print(f"Model loaded successfully from {self.model_path}")
            print(f"Model type: {type(self.model).__name__}")
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
    
    def preprocess_events(self, case_id: str, events: list) -> pd.DataFrame:
        """
        Preprocess events into event log format.
        
        Args:
            case_id: Container Case ID
            events: List of event dictionaries with activity, timestamp, position
        
        Returns:
            DataFrame with event log
        """
        event_data = []
        for event in events:
            event_data.append({
                'Case_ID': case_id,
                'Activity': event.get('activity', ''),
                'Timestamp': event.get('timestamp', ''),
                'Position': event.get('position', '')
            })
        
        df = pd.DataFrame(event_data)
        
        # Parse timestamps
        df['Timestamp'] = df['Timestamp'].apply(parse_timestamp)
        
        # Remove invalid timestamps
        df = df[df['Timestamp'].notna()].copy()
        
        if len(df) == 0:
            raise ValueError("No valid events after timestamp parsing")
        
        return df
    
    def calculate_container_stats(self, event_log: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate container-level statistics from event log.
        
        Args:
            event_log: Event log DataFrame
        
        Returns:
            DataFrame with container statistics
        """
        container_stats = []
        
        for case_id, group in event_log.groupby('Case_ID'):
            group = group.sort_values('Timestamp')
            
            first_event = group.iloc[0]
            first_timestamp = first_event['Timestamp']
            
            # Find TRUCK_OUT event
            truck_out = group[group['Activity'] == 'TRUCK_OUT']
            
            if not truck_out.empty:
                last_timestamp = truck_out.iloc[0]['Timestamp']
            else:
                last_timestamp = group.iloc[-1]['Timestamp']
            
            # Calculate dwell time
            dwell_time_hours = (last_timestamp - first_timestamp).total_seconds() / 3600
            dwell_time_days = dwell_time_hours / 24
            
            container_info = {
                'Case_ID': case_id,
                'first_event': first_event['Activity'],
                'first_timestamp': first_timestamp,
                'last_event': group.iloc[-1]['Activity'],
                'last_timestamp': last_timestamp,
                'dwell_time_hours': dwell_time_hours,
                'dwell_time_days': dwell_time_days,
                'num_events': len(group),
                'has_quarantine': (group['Activity'] == 'HAS_QUARANTINE_FLAG').any(),
                'has_customs_del': (group['Activity'] == 'CUSTOMS_DEL').any(),
                'has_truck_out': (group['Activity'] == 'TRUCK_OUT').any(),
            }
            
            container_stats.append(container_info)
        
        return pd.DataFrame(container_stats)
    
    def predict(self, case_id: str, events: list) -> Dict[str, Any]:
        """
        Predict dwell time for a container.
        
        Args:
            case_id: Container Case ID
            events: List of event dictionaries
        
        Returns:
            Dictionary with prediction results
        """
        if self.model is None:
            raise RuntimeError("Model not loaded")
        
        # Preprocess events
        event_log = self.preprocess_events(case_id, events)
        
        # Calculate container stats
        container_stats = self.calculate_container_stats(event_log)
        
        if len(container_stats) == 0:
            raise ValueError("Could not calculate container statistics")
        
        # Engineer features
        features = engineer_features(event_log, container_stats)
        
        # Prepare for modeling
        from feature_engineering import prepare_features_for_modeling
        X, _ = prepare_features_for_modeling(features, target_col='dwell_time_days')
        
        # Remove dwell_time_hours if present
        if 'dwell_time_hours' in X.columns:
            X = X.drop(columns=['dwell_time_hours'])
        
        # Ensure feature order matches training
        if self.feature_names is not None:
            # Align features with training feature names
            missing_features = set(self.feature_names) - set(X.columns)
            extra_features = set(X.columns) - set(self.feature_names)
            
            if missing_features:
                print(f"  Adding {len(missing_features)} missing features with zeros")
            if extra_features:
                print(f"  Removing {len(extra_features)} extra features")
            
            # Add missing features with zeros
            for feat in missing_features:
                X[feat] = 0
            
            # Reorder and select only training features
            X = X.reindex(columns=self.feature_names, fill_value=0)
        
        # Make prediction
        prediction_days = self.model.predict(X)[0]
        prediction_hours = prediction_days * 24
        
        # Determine risk of long-stay
        risk_of_long_stay = prediction_days > self.long_stay_threshold
        
        # Calculate risk probability (distance from threshold)
        distance_from_threshold = abs(prediction_days - self.long_stay_threshold)
        max_distance = max(prediction_days, self.long_stay_threshold) * 0.5
        risk_probability = min(1.0, max(0.0, 0.5 + (distance_from_threshold / max_distance) * 0.5))
        
        # Determine confidence (based on prediction magnitude)
        if prediction_days < 1:
            confidence = "low"
        elif prediction_days < 7:
            confidence = "medium"
        else:
            confidence = "high"
        
        return {
            'case_id': case_id,
            'dwell_time_prediction': float(prediction_days),
            'dwell_time_hours': float(prediction_hours),
            'risk_of_long_stay': bool(risk_of_long_stay),
            'risk_probability': float(risk_probability),
            'confidence': confidence
        }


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
