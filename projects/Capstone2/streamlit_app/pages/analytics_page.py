"""
Streamlit KPIs & Analytics page.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import joblib
from pathlib import Path
import sys
import os

# Add src to path - get project root
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root / 'src'))
sys.path.insert(0, str(project_root / 'api'))

from predict import get_predictor
from models import get_feature_importance


def show_analytics_page():
    """Display the KPIs & Analytics page."""
    st.title("📈 KPIs & Analytics")
    st.markdown("---")
    
    # Load model and data
    if 'predictor' not in st.session_state:
        try:
            with st.spinner("Loading model..."):
                st.session_state['predictor'] = get_predictor()
        except Exception as e:
            st.error(f"Error loading model: {e}")
            return
    
    predictor = st.session_state['predictor']
    
    # Try to load data
    if 'container_stats' not in st.session_state:
        try:
            from data_preprocessing import preprocess_pipeline
            data_path = project_root / 'data' / 'sample_data.csv'
            _, container_stats = preprocess_pipeline(str(data_path))
            st.session_state['container_stats'] = container_stats
        except Exception as e:
            st.warning(f"Data not loaded. Load data in EDA page first. Error: {e}")
            container_stats = None
    else:
        container_stats = st.session_state['container_stats']
    
    # Model Performance Metrics
    st.header("1. Model Performance Metrics")
    
    metrics_file = project_root / "models" / "model_metrics.joblib"
    if metrics_file.exists():
        try:
            all_metrics = joblib.load(metrics_file)
            
            # Find best model metrics
            best_metrics = None
            best_model_name = None
            for model_name, results in all_metrics.items():
                if 'metrics' in results and 'test_rmse' in results['metrics']:
                    if best_metrics is None or results['metrics']['test_rmse'] < best_metrics.get('test_rmse', float('inf')):
                        best_metrics = results['metrics']
                        best_model_name = model_name
            
            if best_metrics:
                st.subheader(f"Best Model: {best_model_name}")
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric(
                        "Test RMSE",
                        f"{best_metrics.get('test_rmse', 0):.2f} days"
                    )
                
                with col2:
                    st.metric(
                        "Test MAE",
                        f"{best_metrics.get('test_mae', 0):.2f} days"
                    )
                
                with col3:
                    st.metric(
                        "Test R²",
                        f"{best_metrics.get('test_r2', 0):.3f}"
                    )
                
                with col4:
                    st.metric(
                        "CV RMSE",
                        f"{best_metrics.get('cv_rmse_mean', 0):.2f} days"
                    )
                
                # Model comparison chart
                st.subheader("Model Comparison")
                
                comparison_file = project_root / "models" / "model_comparison.csv"
                if comparison_file.exists():
                    comparison_df = pd.read_csv(comparison_file)
                    
                    # Filter to models with test metrics
                    if 'Test_RMSE' in comparison_df.columns:
                        comparison_df = comparison_df[comparison_df['Test_RMSE'].notna()]
                        
                        fig, ax = plt.subplots(figsize=(12, 6))
                        comparison_df.plot(x='Model', y='Test_RMSE', kind='barh', ax=ax, color='steelblue', alpha=0.7)
                        ax.set_xlabel('Test RMSE (days)')
                        ax.set_title('Model Comparison - Test RMSE')
                        ax.grid(True, alpha=0.3, axis='x')
                        st.pyplot(fig)
        except Exception as e:
            st.warning(f"Could not load model metrics: {e}")
    
    # Feature Importance
    st.header("2. Feature Importance")
    
    try:
        feature_importance = get_feature_importance(
            predictor.model,
            predictor.feature_names if predictor.feature_names else [],
            top_n=20
        )
        
        if len(feature_importance) > 0:
            fig, ax = plt.subplots(figsize=(12, 8))
            top_features = feature_importance.head(20)
            ax.barh(range(len(top_features)), top_features['importance'], color='steelblue', alpha=0.7)
            ax.set_yticks(range(len(top_features)))
            ax.set_yticklabels(top_features['feature'])
            ax.set_xlabel('Feature Importance')
            ax.set_title('Top 20 Feature Importances')
            ax.grid(True, alpha=0.3, axis='x')
            st.pyplot(fig)
            
            st.subheader("Top Features Table")
            st.dataframe(feature_importance.head(20), use_container_width=True)
        else:
            st.info("Feature importance not available for this model type")
    except Exception as e:
        st.warning(f"Could not calculate feature importance: {e}")
    
    # Business KPIs
    if container_stats is not None:
        st.header("3. Business KPIs")
        
        # Calculate KPIs
        long_stay_threshold = predictor.long_stay_threshold
        container_stats['is_long_stay'] = (container_stats['dwell_time_days'] > long_stay_threshold).astype(int)
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            avg_dwell = container_stats['dwell_time_days'].mean()
            st.metric("Average Dwell Time", f"{avg_dwell:.2f} days")
        
        with col2:
            median_dwell = container_stats['dwell_time_days'].median()
            st.metric("Median Dwell Time", f"{median_dwell:.2f} days")
        
        with col3:
            long_stay_rate = container_stats['is_long_stay'].mean() * 100
            st.metric("Long-Stay Rate", f"{long_stay_rate:.1f}%")
        
        with col4:
            long_stay_count = container_stats['is_long_stay'].sum()
            st.metric("Long-Stay Containers", f"{long_stay_count}")
        
        # Trends over time
        st.subheader("Dwell Time Trends")
        
        container_stats['first_timestamp'] = pd.to_datetime(container_stats['first_timestamp'])
        container_stats_sorted = container_stats.sort_values('first_timestamp')
        
        # Rolling average
        window_size = min(20, len(container_stats_sorted) // 5)
        container_stats_sorted['rolling_avg'] = container_stats_sorted['dwell_time_days'].rolling(
            window=window_size, center=True
        ).mean()
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=container_stats_sorted['first_timestamp'],
            y=container_stats_sorted['dwell_time_days'],
            mode='markers',
            name='Individual',
            marker=dict(size=4, opacity=0.3)
        ))
        
        fig.add_trace(go.Scatter(
            x=container_stats_sorted['first_timestamp'],
            y=container_stats_sorted['rolling_avg'],
            mode='lines',
            name=f'{window_size}-container rolling average',
            line=dict(width=2, color='red')
        ))
        
        fig.add_hline(
            y=long_stay_threshold,
            line_dash="dash",
            line_color="orange",
            annotation_text=f"Long-stay threshold ({long_stay_threshold:.1f} days)"
        )
        
        fig.update_layout(
            title="Dwell Time Over Time",
            xaxis_title="Date",
            yaxis_title="Dwell Time (days)",
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Risk distribution
        st.subheader("Risk Distribution")
        
        risk_counts = container_stats['is_long_stay'].value_counts()
        
        fig, ax = plt.subplots(figsize=(8, 6))
        risk_counts.plot(kind='pie', ax=ax, autopct='%1.1f%%', labels=['Normal', 'Long-Stay'])
        ax.set_title('Distribution of Long-Stay Risk')
        ax.set_ylabel('')
        st.pyplot(fig)
    
    # Prediction Statistics (if history exists)
    if 'prediction_history' in st.session_state and len(st.session_state['prediction_history']) > 0:
        st.header("4. Prediction Statistics")
        
        history = st.session_state['prediction_history']
        predictions_df = pd.DataFrame([h['result'] for h in history])
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Total Predictions", len(predictions_df))
        
        with col2:
            st.metric("Avg Predicted Days", f"{predictions_df['dwell_time_prediction'].mean():.2f}")
        
        with col3:
            st.metric("High-Risk Predictions", f"{predictions_df['risk_of_long_stay'].sum()}")
