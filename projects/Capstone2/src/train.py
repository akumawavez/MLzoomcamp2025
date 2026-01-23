"""
Training script for container dwell-time prediction models.
Exported from notebook for reproducibility.
"""

import sys
import os
import argparse
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# Add src to path
sys.path.insert(0, os.path.dirname(__file__))

from data_preprocessing import preprocess_pipeline
from feature_engineering import engineer_features, prepare_features_for_modeling
from models import get_models, get_hyperparameter_grids, train_model, evaluate_model, compare_models
from sklearn.model_selection import train_test_split

def main():
    parser = argparse.ArgumentParser(description='Train container dwell-time prediction models')
    parser.add_argument('--data', type=str, default='data/sample_data.csv',
                       help='Path to data file (default: data/sample_data.csv)')
    parser.add_argument('--output-dir', type=str, default='models',
                       help='Output directory for models (default: models)')
    parser.add_argument('--test-size', type=float, default=0.2,
                       help='Test set size (default: 0.2)')
    parser.add_argument('--random-state', type=int, default=42,
                       help='Random state for reproducibility (default: 42)')
    parser.add_argument('--tune-hyperparams', action='store_true',
                       help='Enable hyperparameter tuning (slower but better results)')
    parser.add_argument('--use-random-search', action='store_true',
                       help='Use RandomizedSearchCV instead of GridSearchCV (faster)')
    parser.add_argument('--n-iter', type=int, default=50,
                       help='Number of iterations for random search (default: 50)')
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("CONTAINER DWELL-TIME PREDICTION - MODEL TRAINING")
    print("=" * 70)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Step 1: Load and preprocess data
    print("\n[Step 1] Loading and preprocessing data...")
    event_log, container_stats = preprocess_pipeline(args.data)
    print(f"  Loaded {len(container_stats)} containers")
    
    # Step 2: Feature engineering
    print("\n[Step 2] Engineering features...")
    features = engineer_features(event_log, container_stats)
    print(f"  Created {len(features.columns)} features")
    
    # Step 3: Prepare features for modeling
    print("\n[Step 3] Preparing features for modeling...")
    X, y = prepare_features_for_modeling(features, target_col='dwell_time_days')
    
    # Remove dwell_time_hours if present (perfect correlation with target)
    if 'dwell_time_hours' in X.columns:
        print("  Removing 'dwell_time_hours' (perfect correlation with target)")
        X = X.drop(columns=['dwell_time_hours'])
    
    print(f"  Feature matrix shape: {X.shape}")
    print(f"  Target shape: {y.shape}")
    
    # Step 4: Split data
    print("\n[Step 4] Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state
    )
    
    # Further split training into train and validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=args.random_state
    )
    
    print(f"  Train set: {X_train.shape[0]} samples")
    print(f"  Validation set: {X_val.shape[0]} samples")
    print(f"  Test set: {X_test.shape[0]} samples")
    
    # Step 5: Get models and parameter grids
    print("\n[Step 5] Initializing models...")
    models = get_models()
    param_grids = get_hyperparameter_grids()
    
    print(f"  Models to train: {list(models.keys())}")
    
    # Step 6: Train models
    print("\n[Step 6] Training models...")
    print("=" * 70)
    
    model_results = {}
    
    for model_name, model in models.items():
        print(f"\nTraining {model_name}...")
        
        param_grid = param_grids.get(model_name, {}) if args.tune_hyperparams else {}
        
        try:
            trained_model, metrics = train_model(
                model, X_train, y_train, X_val, y_val,
                param_grid=param_grid,
                use_random_search=args.use_random_search,
                n_iter=args.n_iter
            )
            
            # Evaluate on test set
            test_metrics = evaluate_model(trained_model, X_test, y_test)
            metrics.update(test_metrics)
            
            model_results[model_name] = {
                'model': trained_model,
                'metrics': metrics,
                'params': trained_model.get_params() if hasattr(trained_model, 'get_params') else {}
            }
            
            print(f"  Test RMSE: {test_metrics['test_rmse']:.2f} days")
            print(f"  Test MAE: {test_metrics['test_mae']:.2f} days")
            print(f"  Test R²: {test_metrics['test_r2']:.3f}")
            
        except Exception as e:
            print(f"  ERROR: Failed to train {model_name}: {e}")
            continue
    
    # Step 7: Compare models
    print("\n[Step 7] Model comparison...")
    print("=" * 70)
    comparison_df = compare_models(model_results)
    print(comparison_df.to_string(index=False))
    
    # Save comparison
    comparison_df.to_csv(output_dir / 'model_comparison.csv', index=False)
    print(f"\n  Saved model comparison to {output_dir / 'model_comparison.csv'}")
    
    # Step 8: Select best model
    print("\n[Step 8] Selecting best model...")
    best_model_name = comparison_df.iloc[0]['Model']
    best_model = model_results[best_model_name]['model']
    best_metrics = model_results[best_model_name]['metrics']
    
    print(f"  Best model: {best_model_name}")
    print(f"  Test RMSE: {best_metrics['test_rmse']:.2f} days")
    print(f"  Test MAE: {best_metrics['test_mae']:.2f} days")
    print(f"  Test R²: {best_metrics['test_r2']:.3f}")
    
    # Step 9: Save models
    print("\n[Step 9] Saving models...")
    for model_name, results in model_results.items():
        model_file = output_dir / f"{model_name.lower().replace(' ', '_')}.joblib"
        joblib.dump(results['model'], model_file)
        print(f"  Saved {model_name} to {model_file}")
    
    # Save best model separately
    best_model_file = output_dir / 'best_model.joblib'
    joblib.dump(best_model, best_model_file)
    print(f"  Saved best model to {best_model_file}")
    
    # Save feature names for later use
    feature_names_file = output_dir / 'feature_names.joblib'
    joblib.dump(list(X.columns), feature_names_file)
    print(f"  Saved feature names to {feature_names_file}")
    
    # Step 10: Save metrics
    print("\n[Step 10] Saving metrics...")
    metrics_file = output_dir / 'model_metrics.joblib'
    joblib.dump(model_results, metrics_file)
    print(f"  Saved all metrics to {metrics_file}")
    
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    print(f"\nBest model: {best_model_name}")
    print(f"Models saved to: {output_dir}")
    print(f"\nTo use the best model:")
    print(f"  import joblib")
    print(f"  model = joblib.load('{best_model_file}')")
    print(f"  predictions = model.predict(X_new)")


if __name__ == "__main__":
    main()
