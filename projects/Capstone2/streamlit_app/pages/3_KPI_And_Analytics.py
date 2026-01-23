"""
Streamlit KPIs & Analytics page.
"""

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import os

# Optional imports with fallback
try:
    import plotly.express as px
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    st.warning("Plotly not available. Some visualizations may be limited.")

try:
    import joblib
    JOBLIB_AVAILABLE = True
except ImportError:
    JOBLIB_AVAILABLE = False
    st.warning("Joblib not available. Model loading may not work.")

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False

st.set_page_config(
    page_title="KPIs & Analytics - Container Dwell-Time", 
    page_icon="📈", 
    layout="wide",
    menu_items=None
)

# Add src to path - get project root
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root / 'src'))

st.title("📈 KPIs & Analytics")

# Load model metrics
@st.cache_data
def load_model_metrics():
    """Load model metrics and comparison."""
    metrics_path = Path("models/model_metrics.joblib")
    comparison_path = Path("models/model_comparison.csv")
    
    metrics = None
    comparison_df = None
    
    if metrics_path.exists():
        try:
            metrics = joblib.load(metrics_path)
        except:
            pass
    
    if comparison_path.exists():
        try:
            comparison_df = pd.read_csv(comparison_path)
        except:
            pass
    
    return metrics, comparison_df

metrics, comparison_df = load_model_metrics()

# Model Performance Section
st.header("🎯 Model Performance")

if comparison_df is not None and len(comparison_df) > 0:
    # Model comparison chart
    col1, col2 = st.columns(2)
    
    with col1:
        # RMSE comparison
        fig = px.bar(
            comparison_df,
            x='Model',
            y='Test_RMSE' if 'Test_RMSE' in comparison_df.columns else 'Val_RMSE',
            title='Model Comparison - RMSE',
            labels={'Test_RMSE': 'Test RMSE (days)', 'Val_RMSE': 'Val RMSE (days)'}
        )
        fig.update_xaxes(tickangle=45)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # R² comparison
        r2_col = 'Test_R2' if 'Test_R2' in comparison_df.columns else 'Val_R2'
        if r2_col in comparison_df.columns:
            fig = px.bar(
                comparison_df,
                x='Model',
                y=r2_col,
                title='Model Comparison - R²',
                labels={r2_col: 'R² Score'}
            )
            fig.update_xaxes(tickangle=45)
            st.plotly_chart(fig, use_container_width=True)
    
    # Best model highlight
    best_model = comparison_df.iloc[0]
    st.success(f"🏆 **Best Model**: {best_model['Model']}")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        rmse_col = 'Test_RMSE' if 'Test_RMSE' in comparison_df.columns else 'Val_RMSE'
        st.metric("RMSE", f"{best_model[rmse_col]:.2f} days")
    
    with col2:
        mae_col = 'Test_MAE' if 'Test_MAE' in comparison_df.columns else 'Val_MAE'
        if mae_col in comparison_df.columns:
            st.metric("MAE", f"{best_model[mae_col]:.2f} days")
    
    with col3:
        r2_col = 'Test_R2' if 'Test_R2' in comparison_df.columns else 'Val_R2'
        if r2_col in comparison_df.columns:
            st.metric("R²", f"{best_model[r2_col]:.3f}")
    
    with col4:
        st.metric("Model Type", best_model['Model'])
    
    # Comparison table
    st.subheader("Model Comparison Table")
    st.dataframe(comparison_df, use_container_width=True)
else:
    st.warning("Model comparison data not found. Run model training first.")

# Feature Importance Section
st.header("🔍 Feature Importance")

try:
    # Load best model
    model_path = Path("models/best_model.joblib")
    feature_names_path = Path("models/feature_names.joblib")
    
    if model_path.exists() and feature_names_path.exists():
        model = joblib.load(model_path)
        feature_names = joblib.load(feature_names_path)
        
        # Get feature importance
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importances = np.abs(model.coef_)
        else:
            importances = None
        
        if importances is not None:
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': importances
            }).sort_values('importance', ascending=False).head(20)
            
            # Feature importance chart
            fig = px.bar(
                importance_df,
                x='importance',
                y='feature',
                orientation='h',
                title='Top 20 Feature Importances',
                labels={'importance': 'Importance', 'feature': 'Feature'}
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Feature importance table
            st.dataframe(importance_df, use_container_width=True)
        else:
            st.info("Feature importance not available for this model type.")
    else:
        st.warning("Model files not found. Run model training first.")
except Exception as e:
    st.error(f"Error loading feature importance: {e}")

# Business KPIs Section
st.header("💼 Business KPIs")

try:
    # Load data for KPI calculation
    from data_preprocessing import preprocess_pipeline
    from feature_engineering import engineer_features
    
    data_file = 'data/sample_data.csv'
    if not os.path.exists(data_file):
        data_file = '../data/sample_data.csv'
    
    if os.path.exists(data_file):
        event_log, container_stats = preprocess_pipeline(data_file)
        features = engineer_features(event_log, container_stats)
        
        # Calculate KPIs
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            avg_dwell = container_stats['dwell_time_days'].mean()
            st.metric("Average Dwell Time", f"{avg_dwell:.2f} days")
        
        with col2:
            median_dwell = container_stats['dwell_time_days'].median()
            st.metric("Median Dwell Time", f"{median_dwell:.2f} days")
        
        with col3:
            if 'has_quarantine' in container_stats.columns:
                quarantine_rate = container_stats['has_quarantine'].mean() * 100
                st.metric("Quarantine Rate", f"{quarantine_rate:.1f}%")
        
        with col4:
            if 'has_customs_del' in container_stats.columns:
                customs_del_rate = container_stats['has_customs_del'].mean() * 100
                st.metric("Customs Delay Rate", f"{customs_del_rate:.1f}%")
        
        # Long-stay analysis
        long_stay_threshold = container_stats['dwell_time_days'].quantile(0.90)
        long_stay_count = (container_stats['dwell_time_days'] > long_stay_threshold).sum()
        long_stay_rate = (long_stay_count / len(container_stats)) * 100
        
        st.subheader("Long-Stay Analysis")
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Long-Stay Threshold (90th percentile)", f"{long_stay_threshold:.2f} days")
            st.metric("Containers at Risk", f"{long_stay_count} ({long_stay_rate:.1f}%)")
        
        with col2:
            # Long-stay distribution
            container_stats['is_long_stay'] = container_stats['dwell_time_days'] > long_stay_threshold
            long_stay_dist = container_stats['is_long_stay'].value_counts()
            
            fig = px.pie(
                values=long_stay_dist.values,
                names=['Normal Stay', 'Long Stay'],
                title='Long-Stay Distribution'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Trend analysis
        if 'first_timestamp' in container_stats.columns:
            container_stats['first_timestamp'] = pd.to_datetime(container_stats['first_timestamp'])
            container_stats_sorted = container_stats.sort_values('first_timestamp')
            
            st.subheader("Trend Analysis")
            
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
                opacity=0.3
            ))
            fig.add_trace(go.Scatter(
                x=container_stats_sorted['first_timestamp'],
                y=container_stats_sorted['rolling_avg'],
                mode='lines',
                name=f'{window_size}-container rolling average',
                line=dict(width=2, color='red')
            ))
            fig.update_layout(
                title='Dwell Time Trend Over Time',
                xaxis_title='Date',
                yaxis_title='Dwell Time (days)'
            )
            st.plotly_chart(fig, use_container_width=True)
    
    else:
        st.warning("Data file not found for KPI calculation.")

except Exception as e:
    st.error(f"Error calculating KPIs: {e}")
    import traceback
    st.code(traceback.format_exc())

# Model Information
st.header("ℹ️ Model Information")

try:
    import requests
    API_URL = st.sidebar.text_input("API URL", value="http://localhost:8000", key="api_url_kpi")
    
    response = requests.get(f"{API_URL}/model/info", timeout=5)
    if response.status_code == 200:
        model_info = response.json()
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Model Type", model_info.get('model_type', 'N/A'))
            st.metric("Feature Count", model_info.get('feature_count', 0))
        
        with col2:
            st.metric("Long-Stay Threshold", f"{model_info.get('long_stay_threshold', 0):.2f} days")
            
            if model_info.get('performance_metrics'):
                metrics_dict = model_info['performance_metrics']
                if 'test_rmse' in metrics_dict:
                    st.metric("Test RMSE", f"{metrics_dict['test_rmse']:.2f} days")
                elif 'val_rmse' in metrics_dict:
                    st.metric("Val RMSE", f"{metrics_dict['val_rmse']:.2f} days")
        
        # Performance metrics table
        if model_info.get('performance_metrics'):
            st.subheader("Performance Metrics")
            metrics_df = pd.DataFrame([model_info['performance_metrics']]).T
            metrics_df.columns = ['Value']
            st.dataframe(metrics_df, use_container_width=True)
    else:
        st.info("API not available. Model information from API unavailable.")
except:
    st.info("Could not fetch model information from API.")
