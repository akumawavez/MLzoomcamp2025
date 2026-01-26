"""
Streamlit EDA page with interactive visualizations.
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
    import matplotlib.pyplot as plt
    import seaborn as sns
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

# Add src to path - get project root
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root / 'src'))

def find_data_file(filename='sample_data.csv'):
    """Find data file using multiple path strategies for Streamlit Cloud compatibility."""
    possible_paths = [
        project_root / 'data' / filename,
        Path('data') / filename,
        Path('../data') / filename,
        Path('../../data') / filename,
        Path.cwd() / 'data' / filename,
        Path.cwd().parent / 'data' / filename,
    ]
    
    # Also try relative to current file
    current_file_dir = Path(__file__).parent
    possible_paths.extend([
        current_file_dir.parent.parent / 'data' / filename,
        current_file_dir / 'data' / filename,
    ])
    
    for path in possible_paths:
        try:
            if path.exists() and path.is_file():
                return path
        except (OSError, ValueError):
            continue
    
    # Return the first expected path for error message
    return possible_paths[0]

st.set_page_config(
    page_title="Exploratory Data Analysis - Container Dwell-Time", 
    page_icon="📊", 
    layout="wide",
    menu_items=None
)

st.title("📊 Exploratory Data Analysis")

@st.cache_data
def load_data():
    """Load and preprocess data."""
    from data_preprocessing import preprocess_pipeline
    from feature_engineering import engineer_features
    
    # Find data file using robust path resolution
    data_file = find_data_file('sample_data.csv')
    
    if not data_file.exists():
        checked_paths = [
            str(project_root / 'data' / 'sample_data.csv'),
            str(Path('data/sample_data.csv')),
            str(Path('../data/sample_data.csv')),
            str(Path.cwd() / 'data' / 'sample_data.csv'),
        ]
        raise FileNotFoundError(
            f"Data file 'sample_data.csv' not found.\n"
            f"Checked paths:\n" + "\n".join(f"  - {p}" for p in checked_paths) + "\n"
            f"Current working directory: {Path.cwd()}\n"
            f"Project root: {project_root}\n"
            f"File location: {Path(__file__).resolve()}\n\n"
            f"For Streamlit Cloud: Ensure data/sample_data.csv is committed to your repository."
        )
    
    event_log, container_stats = preprocess_pipeline(str(data_file))
    
    # Ensure no duplicate columns
    if container_stats.columns.duplicated().any():
        container_stats = container_stats.loc[:, ~container_stats.columns.duplicated()]
    
    features = engineer_features(event_log, container_stats)
    
    # Ensure features also has no duplicate columns
    if features.columns.duplicated().any():
        features = features.loc[:, ~features.columns.duplicated()]
    
    return event_log, container_stats, features

try:
    event_log, container_stats, features = load_data()
    
    # Sidebar filters
    st.sidebar.header("Filters")
    
    # Date range filter
    if 'first_timestamp' in container_stats.columns:
        container_stats['first_timestamp'] = pd.to_datetime(container_stats['first_timestamp'])
        min_date = container_stats['first_timestamp'].min().date()
        max_date = container_stats['first_timestamp'].max().date()
        
        date_range = st.sidebar.date_input(
            "Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date
        )
        
        if len(date_range) == 2:
            mask = (container_stats['first_timestamp'].dt.date >= date_range[0]) & \
                   (container_stats['first_timestamp'].dt.date <= date_range[1])
            container_stats = container_stats[mask]
            event_log = event_log[event_log['Case_ID'].isin(container_stats['Case_ID'])]
    
    # Dwell time filter
    max_dwell = container_stats['dwell_time_days'].max()
    dwell_range = st.sidebar.slider(
        "Dwell Time Range (days)",
        0.0,
        float(max_dwell),
        (0.0, float(max_dwell))
    )
    container_stats = container_stats[
        (container_stats['dwell_time_days'] >= dwell_range[0]) &
        (container_stats['dwell_time_days'] <= dwell_range[1])
    ]
    
    # Overview metrics
    st.header("📈 Overview Metrics")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Containers", len(container_stats))
    with col2:
        st.metric("Average Dwell Time", f"{container_stats['dwell_time_days'].mean():.2f} days")
    with col3:
        st.metric("Median Dwell Time", f"{container_stats['dwell_time_days'].median():.2f} days")
    with col4:
        st.metric("Total Events", len(event_log))
    
    # Tabs for different analyses
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Distributions", "⏰ Temporal Patterns", "🔍 Activity Analysis", "📈 Correlations"])
    
    with tab1:
        st.subheader("Dwell Time Distribution")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Histogram
            if PLOTLY_AVAILABLE:
                fig = px.histogram(
                container_stats,
                x='dwell_time_days',
                nbins=50,
                title='Distribution of Dwell Time',
                labels={'dwell_time_days': 'Dwell Time (days)', 'count': 'Frequency'}
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Box plot
            if PLOTLY_AVAILABLE:
                fig = go.Figure()
                fig.add_trace(go.Box(y=container_stats['dwell_time_days'], name='Dwell Time'))
                fig.update_layout(title='Box Plot of Dwell Time', yaxis_title='Dwell Time (days)')
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Box plot visualization requires Plotly. Please install plotly package.")
        
        # Statistics table
        st.subheader("Statistical Summary")
        stats_df = container_stats['dwell_time_days'].describe().reset_index()
        stats_df.columns = ['Statistic', 'Value (days)']
        st.dataframe(stats_df, use_container_width=True)
    
    with tab2:
        st.subheader("Temporal Patterns")
        
        # Extract temporal features if not present
        if 'hour' not in container_stats.columns:
            container_stats['first_timestamp'] = pd.to_datetime(container_stats['first_timestamp'])
            container_stats['hour'] = container_stats['first_timestamp'].dt.hour
            container_stats['day_of_week'] = container_stats['first_timestamp'].dt.dayofweek
            container_stats['month'] = container_stats['first_timestamp'].dt.month
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Dwell time by hour
            dwell_by_hour = container_stats.groupby('hour')['dwell_time_days'].mean().reset_index()
            if PLOTLY_AVAILABLE:
                fig = px.line(dwell_by_hour, x='hour', y='dwell_time_days', 
                             title='Average Dwell Time by Hour of Day',
                             labels={'hour': 'Hour', 'dwell_time_days': 'Avg Dwell Time (days)'})
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.line_chart(dwell_by_hour.set_index('hour')['dwell_time_days'])
        
        with col2:
            # Dwell time by day of week
            day_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
            dwell_by_dow = container_stats.groupby('day_of_week')['dwell_time_days'].mean().reset_index()
            dwell_by_dow['day_name'] = dwell_by_dow['day_of_week'].apply(lambda x: day_names[x])
            if PLOTLY_AVAILABLE:
                fig = px.bar(dwell_by_dow, x='day_name', y='dwell_time_days',
                             title='Average Dwell Time by Day of Week',
                             labels={'day_name': 'Day of Week', 'dwell_time_days': 'Avg Dwell Time (days)'})
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.bar_chart(dwell_by_dow.set_index('day_name')['dwell_time_days'])
        
        # Dwell time by month
        dwell_by_month = container_stats.groupby('month')['dwell_time_days'].mean().reset_index()
        if PLOTLY_AVAILABLE:
            fig = px.bar(dwell_by_month, x='month', y='dwell_time_days',
                         title='Average Dwell Time by Month',
                         labels={'month': 'Month', 'dwell_time_days': 'Avg Dwell Time (days)'})
            st.plotly_chart(fig, use_container_width=True)
        else:
            try:
                st.bar_chart(dwell_by_month.set_index('month')['dwell_time_days'])
            except Exception:
                st.info("Chart visualization not available.")
    
    with tab3:
        st.subheader("Activity Analysis")
        
        # Activity frequencies
        activity_counts = event_log['Activity'].value_counts().reset_index()
        activity_counts.columns = ['Activity', 'Count']
        
        if PLOTLY_AVAILABLE:
            fig = px.bar(activity_counts.head(15), x='Activity', y='Count',
                         title='Top 15 Most Frequent Activities',
                         labels={'Activity': 'Activity Type', 'Count': 'Frequency'})
            fig.update_xaxes(tickangle=45)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.bar_chart(activity_counts.head(15).set_index('Activity')['Count'])
        
        # Dwell time by flags
        col1, col2 = st.columns(2)
        
        with col1:
            if 'has_quarantine' in container_stats.columns:
                quarantine_stats = container_stats.groupby('has_quarantine')['dwell_time_days'].agg(['mean', 'count']).reset_index()
                quarantine_stats['has_quarantine'] = quarantine_stats['has_quarantine'].map({True: 'Yes', False: 'No'})
                if PLOTLY_AVAILABLE:
                    fig = px.bar(quarantine_stats, x='has_quarantine', y='mean',
                               title='Dwell Time by Quarantine Flag',
                               labels={'has_quarantine': 'Has Quarantine', 'mean': 'Avg Dwell Time (days)'})
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.bar_chart(quarantine_stats.set_index('has_quarantine')['mean'])
        
        with col2:
            if 'has_customs_del' in container_stats.columns:
                customs_stats = container_stats.groupby('has_customs_del')['dwell_time_days'].agg(['mean', 'count']).reset_index()
                customs_stats['has_customs_del'] = customs_stats['has_customs_del'].map({True: 'Yes', False: 'No'})
                if PLOTLY_AVAILABLE:
                    fig = px.bar(customs_stats, x='has_customs_del', y='mean',
                               title='Dwell Time by Customs Delivery Flag',
                               labels={'has_customs_del': 'Has Customs DEL', 'mean': 'Avg Dwell Time (days)'})
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.bar_chart(customs_stats.set_index('has_customs_del')['mean'])
    
    with tab4:
        st.subheader("Feature Correlations")
        
        # Select numerical features
        numerical_features = container_stats.select_dtypes(include=[np.number]).columns.tolist()
        numerical_features = [f for f in numerical_features if f not in ['dwell_time_hours']]
        
        # Ensure dwell_time_days is included but not duplicated
        if 'dwell_time_days' not in numerical_features:
            numerical_features.append('dwell_time_days')
        
        if len(numerical_features) > 1:
            corr_matrix = container_stats[numerical_features].corr()
            
            # Correlation heatmap
            if PLOTLY_AVAILABLE:
                fig = px.imshow(
                    corr_matrix,
                    labels=dict(x="Feature", y="Feature", color="Correlation"),
                    x=corr_matrix.columns,
                    y=corr_matrix.columns,
                    color_continuous_scale='RdBu',
                    aspect="auto",
                    title="Correlation Heatmap"
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.dataframe(corr_matrix)
            
            # Top correlations with dwell time
            dwell_corr = corr_matrix['dwell_time_days'].abs().sort_values(ascending=False).head(10)
            dwell_corr = dwell_corr.drop('dwell_time_days')
            
            if PLOTLY_AVAILABLE:
                fig = px.bar(
                    x=dwell_corr.values,
                    y=dwell_corr.index,
                    orientation='h',
                    title='Top 10 Features Correlated with Dwell Time',
                    labels={'x': 'Absolute Correlation', 'y': 'Feature'}
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.bar_chart(dwell_corr)
    
    # Data table
    st.header("📋 Data Table")
    st.dataframe(container_stats.head(100), use_container_width=True)

except FileNotFoundError as e:
    st.error(f"❌ **Data file not found**: {str(e)}")
    st.warning("""
    **For Streamlit Cloud deployment:**
    1. Ensure `data/sample_data.csv` is committed to your Git repository
    2. Check that `.gitignore` doesn't exclude data files
    3. Verify the file exists in the `data/` directory
    """)
    import traceback
    with st.expander("Error Details"):
        st.code(traceback.format_exc())
except Exception as e:
    st.error(f"❌ **Error loading data**: {str(e)}")
    st.info("Make sure data files are available in the data/ directory")
    import traceback
    with st.expander("Error Details"):
        st.code(traceback.format_exc())
