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

st.set_page_config(
    page_title="KPIs & Analytics - Container Dwell-Time", 
    page_icon="📈", 
    layout="wide",
    menu_items=None
)

# Add src to path - get project root
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root / 'src'))

def find_file_in_paths(filename, base_dirs=['models', 'data']):
    """Find file using multiple path strategies for Streamlit Cloud compatibility."""
    possible_paths = []
    
    for base_dir in base_dirs:
        possible_paths.extend([
            project_root / base_dir / filename,
            Path(base_dir) / filename,
            Path(f'../{base_dir}') / filename,
            Path(f'../../{base_dir}') / filename,
            Path.cwd() / base_dir / filename,
            Path.cwd().parent / base_dir / filename,
        ])
    
    # Also try relative to current file
    current_file_dir = Path(__file__).parent
    for base_dir in base_dirs:
        possible_paths.extend([
            current_file_dir.parent.parent / base_dir / filename,
            current_file_dir / base_dir / filename,
        ])
    
    for path in possible_paths:
        try:
            if path.exists() and path.is_file():
                return path
        except (OSError, ValueError):
            continue
    
    return None

st.title("📈 KPIs & Analytics")

@st.cache_data
def load_model_metrics():
    """Load model metrics and comparison."""
    # Try multiple paths for cloud deployment
    metrics_path = find_file_in_paths('model_metrics.joblib', ['models'])
    comparison_path = find_file_in_paths('model_comparison.csv', ['models'])
    
    metrics = None
    comparison_df = None
    
    if metrics_path:
        try:
            metrics = joblib.load(metrics_path)
        except Exception:
            pass
    
    if comparison_path:
        try:
            comparison_df = pd.read_csv(comparison_path)
        except Exception:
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
        if PLOTLY_AVAILABLE:
            fig = px.bar(
                comparison_df,
                x='Model',
                y='Test_RMSE' if 'Test_RMSE' in comparison_df.columns else 'Val_RMSE',
                title='Model Comparison - RMSE',
                labels={'Test_RMSE': 'Test RMSE (days)', 'Val_RMSE': 'Val RMSE (days)'}
            )
            fig.update_xaxes(tickangle=45)
            st.plotly_chart(fig, use_container_width=True)
        else:
            rmse_col = 'Test_RMSE' if 'Test_RMSE' in comparison_df.columns else 'Val_RMSE'
            st.bar_chart(comparison_df.set_index('Model')[rmse_col])
    
    with col2:
        # R² comparison
        r2_col = 'Test_R2' if 'Test_R2' in comparison_df.columns else 'Val_R2'
        if r2_col in comparison_df.columns:
            if PLOTLY_AVAILABLE:
                fig = px.bar(
                    comparison_df,
                    x='Model',
                    y=r2_col,
                    title='Model Comparison - R²',
                    labels={r2_col: 'R² Score'}
                )
                fig.update_xaxes(tickangle=45)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.bar_chart(comparison_df.set_index('Model')[r2_col])
    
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
    # Load best model - try multiple paths
    model_path = find_file_in_paths('best_model.joblib', ['models'])
    feature_path = find_file_in_paths('feature_names.joblib', ['models'])
    
    if model_path and model_path.exists():
        model = joblib.load(model_path)
        feature_names = None
        
        if feature_path and feature_path.exists():
            feature_names = joblib.load(feature_path)
        
        # Get feature importance
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importances = np.abs(model.coef_)
        else:
            importances = None
        
        if importances is not None and feature_names is not None:
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': importances
            }).sort_values('importance', ascending=False).head(20)
            
            # Feature importance chart
            if PLOTLY_AVAILABLE:
                fig = px.bar(
                    importance_df,
                    x='importance',
                    y='feature',
                    orientation='h',
                    title='Top 20 Feature Importances',
                    labels={'importance': 'Importance', 'feature': 'Feature'}
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.bar_chart(importance_df.set_index('feature')['importance'])
            
            # Feature importance table
            st.dataframe(importance_df, use_container_width=True)
        elif importances is not None:
            st.info("Feature importance available but feature names file not found.")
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
    
    # Find data file using robust path resolution
    data_file = find_file_in_paths('sample_data.csv', ['data'])
    
    if data_file and data_file.exists():
        event_log, container_stats = preprocess_pipeline(str(data_file))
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
            
            if PLOTLY_AVAILABLE:
                fig = px.pie(
                    values=long_stay_dist.values,
                    names=['Normal Stay', 'Long Stay'],
                    title='Long-Stay Distribution'
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.bar_chart(long_stay_dist)
        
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
            
            if PLOTLY_AVAILABLE:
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
                st.line_chart(container_stats_sorted.set_index('first_timestamp')[['dwell_time_days', 'rolling_avg']])
    
    else:
        st.warning("""
        **Data file not found for KPI calculation.**
        
        Please ensure `data/sample_data.csv` exists and is committed to your repository.
        
        **For Streamlit Cloud deployment:**
        1. Check that `data/sample_data.csv` is in your Git repository
        2. Verify `.gitignore` doesn't exclude data files
        3. Ensure the file is pushed to your GitHub repository
        """)

except Exception as e:
    st.error(f"Error calculating KPIs: {e}")
    import traceback
    with st.expander("Error Details"):
        st.code(traceback.format_exc())

# Model Information
st.header("ℹ️ Model Information")

try:
    # Try to load model info directly
    model_path = find_file_in_paths('best_model.joblib', ['models'])
    feature_path = find_file_in_paths('feature_names.joblib', ['models'])
    
    if model_path and model_path.exists():
        import joblib
        model = joblib.load(model_path)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Model Type", type(model).__name__)
            if feature_path and feature_path.exists():
                feature_names = joblib.load(feature_path)
                st.metric("Feature Count", len(feature_names))
            else:
                st.metric("Feature Count", "N/A")
        
        with col2:
            st.metric("Long-Stay Threshold", "91.93 days")
            
            # Try to load performance metrics
            metrics_path = find_file_in_paths('model_metrics.joblib', ['models'])
            
            if metrics_path and metrics_path.exists():
                try:
                    all_metrics = joblib.load(metrics_path)
                    # Find best model metrics
                    for model_name, results in all_metrics.items():
                        if 'metrics' in results:
                            metrics_dict = results['metrics']
                            if 'test_rmse' in metrics_dict:
                                st.metric("Test RMSE", f"{metrics_dict['test_rmse']:.2f} days")
                            elif 'val_rmse' in metrics_dict:
                                st.metric("Val RMSE", f"{metrics_dict['val_rmse']:.2f} days")
                            break
                except:
                    pass
    else:
        st.info("Model file not found. Model information unavailable.")
except Exception as e:
    st.info(f"Could not load model information: {e}")
