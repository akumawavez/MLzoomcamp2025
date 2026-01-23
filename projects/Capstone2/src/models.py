"""
Model definitions and utilities for container dwell-time prediction.
"""

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import lightgbm as lgb
import numpy as np
import pandas as pd
from typing import Dict, Tuple, Any, Optional
import warnings
warnings.filterwarnings('ignore')


def get_models() -> Dict[str, Any]:
    """
    Get dictionary of models to train.
    
    Returns:
        Dictionary of model name -> model instance
    """
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge': Ridge(random_state=42),
        'Lasso': Lasso(random_state=42),
        'Random Forest': RandomForestRegressor(random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingRegressor(random_state=42),
        'XGBoost': xgb.XGBRegressor(random_state=42, n_jobs=-1, verbosity=0),
        'LightGBM': lgb.LGBMRegressor(random_state=42, n_jobs=-1, verbosity=-1),
    }
    return models


def get_hyperparameter_grids() -> Dict[str, Dict[str, list]]:
    """
    Get hyperparameter grids for each model.
    
    Returns:
        Dictionary of model name -> parameter grid
    """
    param_grids = {
        'Linear Regression': {},  # No hyperparameters to tune
        
        'Ridge': {
            'alpha': [0.1, 1.0, 10.0, 100.0, 1000.0]
        },
        
        'Lasso': {
            'alpha': [0.1, 1.0, 10.0, 100.0, 1000.0]
        },
        
        'Random Forest': {
            'n_estimators': [50, 100, 200],
            'max_depth': [5, 10, 15, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        },
        
        'Gradient Boosting': {
            'n_estimators': [50, 100, 200],
            'learning_rate': [0.01, 0.1, 0.2],
            'max_depth': [3, 5, 7],
            'subsample': [0.8, 0.9, 1.0]
        },
        
        'XGBoost': {
            'n_estimators': [50, 100, 200],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.1, 0.2],
            'subsample': [0.8, 0.9, 1.0],
            'colsample_bytree': [0.8, 0.9, 1.0]
        },
        
        'LightGBM': {
            'n_estimators': [50, 100, 200],
            'max_depth': [3, 5, 7, -1],
            'learning_rate': [0.01, 0.1, 0.2],
            'num_leaves': [31, 50, 100],
            'subsample': [0.8, 0.9, 1.0]
        },
    }
    return param_grids


def train_model(model, X_train, y_train, X_val=None, y_val=None, 
                param_grid=None, cv=5, scoring='neg_mean_squared_error',
                use_random_search=False, n_iter=50) -> Tuple[Any, Dict[str, float]]:
    """
    Train a model with optional hyperparameter tuning.
    
    Args:
        model: Model instance
        X_train: Training features
        y_train: Training target
        X_val: Validation features (optional)
        y_val: Validation target (optional)
        param_grid: Parameter grid for tuning
        cv: Number of cross-validation folds
        scoring: Scoring metric
        use_random_search: Whether to use RandomizedSearchCV
        n_iter: Number of iterations for random search
    
    Returns:
        Tuple of (trained_model, metrics_dict)
    """
    if param_grid and len(param_grid) > 0:
        # Hyperparameter tuning
        if use_random_search:
            search = RandomizedSearchCV(
                model, param_grid, n_iter=n_iter, cv=cv, 
                scoring=scoring, n_jobs=-1, random_state=42, verbose=0
            )
        else:
            search = GridSearchCV(
                model, param_grid, cv=cv, 
                scoring=scoring, n_jobs=-1, verbose=0
            )
        
        search.fit(X_train, y_train)
        best_model = search.best_estimator_
        best_params = search.best_params_
        
        print(f"  Best parameters: {best_params}")
        print(f"  Best CV score: {search.best_score_:.4f}")
    else:
        # No hyperparameter tuning
        best_model = model
        best_model.fit(X_train, y_train)
        best_params = {}
    
    # Calculate metrics
    metrics = {}
    
    # Training metrics
    y_train_pred = best_model.predict(X_train)
    metrics['train_rmse'] = np.sqrt(mean_squared_error(y_train, y_train_pred))
    metrics['train_mae'] = mean_absolute_error(y_train, y_train_pred)
    metrics['train_r2'] = r2_score(y_train, y_train_pred)
    
    # Validation metrics (if provided)
    if X_val is not None and y_val is not None:
        y_val_pred = best_model.predict(X_val)
        metrics['val_rmse'] = np.sqrt(mean_squared_error(y_val, y_val_pred))
        metrics['val_mae'] = mean_absolute_error(y_val, y_val_pred)
        metrics['val_r2'] = r2_score(y_val, y_val_pred)
    
    # Cross-validation score
    cv_scores = cross_val_score(best_model, X_train, y_train, cv=cv, 
                                scoring='neg_mean_squared_error', n_jobs=-1)
    metrics['cv_rmse_mean'] = np.sqrt(-cv_scores.mean())
    metrics['cv_rmse_std'] = np.sqrt(cv_scores.std())
    
    return best_model, metrics


def evaluate_model(model, X_test, y_test) -> Dict[str, float]:
    """
    Evaluate a trained model on test data.
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test target
    
    Returns:
        Dictionary of evaluation metrics
    """
    y_pred = model.predict(X_test)
    
    metrics = {
        'test_rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
        'test_mae': mean_absolute_error(y_test, y_pred),
        'test_r2': r2_score(y_test, y_pred),
    }
    
    return metrics


def compare_models(model_results: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """
    Compare multiple models and create a comparison DataFrame.
    
    Args:
        model_results: Dictionary of model_name -> {model, metrics, params}
    
    Returns:
        DataFrame with model comparison
    """
    comparison_data = []
    
    for model_name, results in model_results.items():
        metrics = results.get('metrics', {})
        comparison_data.append({
            'Model': model_name,
            'CV_RMSE_Mean': metrics.get('cv_rmse_mean', np.nan),
            'CV_RMSE_Std': metrics.get('cv_rmse_std', np.nan),
            'Train_RMSE': metrics.get('train_rmse', np.nan),
            'Train_MAE': metrics.get('train_mae', np.nan),
            'Train_R2': metrics.get('train_r2', np.nan),
            'Val_RMSE': metrics.get('val_rmse', np.nan),
            'Val_MAE': metrics.get('val_mae', np.nan),
            'Val_R2': metrics.get('val_r2', np.nan),
            'Test_RMSE': metrics.get('test_rmse', np.nan),
            'Test_MAE': metrics.get('test_mae', np.nan),
            'Test_R2': metrics.get('test_r2', np.nan),
        })
    
    comparison_df = pd.DataFrame(comparison_data)
    
    # Sort by test RMSE (best metric for final comparison)
    if 'Test_RMSE' in comparison_df.columns and not comparison_df['Test_RMSE'].isna().all():
        comparison_df = comparison_df.sort_values('Test_RMSE')
    elif 'Val_RMSE' in comparison_df.columns and not comparison_df['Val_RMSE'].isna().all():
        comparison_df = comparison_df.sort_values('Val_RMSE')
    elif 'CV_RMSE_Mean' in comparison_df.columns and not comparison_df['CV_RMSE_Mean'].isna().all():
        comparison_df = comparison_df.sort_values('CV_RMSE_Mean')
    
    return comparison_df


def get_feature_importance(model, feature_names: list, top_n: int = 20) -> pd.DataFrame:
    """
    Get feature importance from a model.
    
    Args:
        model: Trained model
        feature_names: List of feature names
        top_n: Number of top features to return
    
    Returns:
        DataFrame with feature importance
    """
    importance_data = []
    
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        # For linear models, use absolute coefficients
        importances = np.abs(model.coef_)
    else:
        return pd.DataFrame()  # No feature importance available
    
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    return importance_df.head(top_n)
