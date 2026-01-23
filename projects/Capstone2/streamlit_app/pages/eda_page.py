"""
Streamlit EDA page for data exploration.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys
import os

# Add src to path - get project root
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root / 'src'))

from data_preprocessing import preprocess_pipeline
from feature_engineering import engineer_features


def show_eda_page():
    """Display the EDA page."""
    st.title("📊 Exploratory Data Analysis")
    st.markdown("---")
    
    # Data loading section
    st.header("1. Data Loading")
    
    use_sample = st.checkbox("Use sample data (faster)", value=True)
    
    # Get project root for file paths
    project_root = Path(__file__).parent.parent.parent
    
    if use_sample:
        file_path = str(project_root / 'data' / 'sample_data.csv')
    else:
        file_path = str(project_root / 'data' / 'container_terminal_dwelling_time.csv')
    
    if st.button("Load Data", type="primary"):
        with st.spinner("Loading and preprocessing data..."):
            try:
                event_log, container_stats = preprocess_pipeline(file_path)
                features = engineer_features(event_log, container_stats)
                
                st.session_state['event_log'] = event_log
                st.session_state['container_stats'] = container_stats
                st.session_state['features'] = features
                
                st.success("Data loaded successfully!")
                st.info(f"Loaded {len(container_stats)} containers with {len(event_log)} events")
            except Exception as e:
                st.error(f"Error loading data: {e}")
    
    if 'container_stats' not in st.session_state:
        st.info("Click 'Load Data' to start exploring")
        return
    
    event_log = st.session_state['event_log']
    container_stats = st.session_state['container_stats']
    features = st.session_state['features']
    
    # Data overview
    st.header("2. Data Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Containers", len(container_stats))
    with col2:
        st.metric("Total Events", len(event_log))
    with col3:
        st.metric("Avg Dwell Time", f"{container_stats['dwell_time_days'].mean():.2f} days")
    with col4:
        st.metric("Median Dwell Time", f"{container_stats['dwell_time_days'].median():.2f} days")
    
    # Dwell time distribution
    st.header("3. Dwell Time Distribution")
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Histogram
    axes[0].hist(container_stats['dwell_time_days'], bins=30, edgecolor='black', alpha=0.7)
    axes[0].set_xlabel('Dwell Time (days)')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Distribution of Dwell Time')
    axes[0].grid(True, alpha=0.3)
    
    # Box plot
    axes[1].boxplot(container_stats['dwell_time_days'], vert=True)
    axes[1].set_ylabel('Dwell Time (days)')
    axes[1].set_title('Box Plot of Dwell Time')
    axes[1].grid(True, alpha=0.3)
    
    st.pyplot(fig)
    
    # Statistical summary
    st.subheader("Statistical Summary")
    st.dataframe(container_stats['dwell_time_days'].describe())
    
    # Activity analysis
    st.header("4. Activity Analysis")
    
    activity_counts = event_log['Activity'].value_counts()
    
    fig, ax = plt.subplots(figsize=(12, 6))
    activity_counts.plot(kind='bar', ax=ax)
    ax.set_title('Frequency of Each Activity Type')
    ax.set_xlabel('Activity')
    ax.set_ylabel('Count')
    ax.tick_params(axis='x', rotation=45)
    ax.grid(True, alpha=0.3, axis='y')
    st.pyplot(fig)
    
    # Temporal patterns
    st.header("5. Temporal Patterns")
    
    container_stats['first_timestamp'] = pd.to_datetime(container_stats['first_timestamp'])
    container_stats['month'] = container_stats['first_timestamp'].dt.month
    container_stats['day_of_week'] = container_stats['first_timestamp'].dt.dayofweek
    
    # Dwell time by month
    dwell_by_month = container_stats.groupby('month')['dwell_time_days'].mean()
    
    fig, ax = plt.subplots(figsize=(12, 5))
    dwell_by_month.plot(kind='bar', ax=ax, color='steelblue', alpha=0.7)
    ax.set_xlabel('Month')
    ax.set_ylabel('Average Dwell Time (days)')
    ax.set_title('Average Dwell Time by Month')
    ax.grid(True, alpha=0.3, axis='y')
    st.pyplot(fig)
    
    # Flag analysis
    st.header("6. Flag Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Quarantine Flag Impact")
        quarantine_stats = container_stats.groupby('has_quarantine')['dwell_time_days'].agg(['mean', 'count'])
        st.dataframe(quarantine_stats)
    
    with col2:
        st.subheader("Customs Delay Impact")
        customs_stats = container_stats.groupby('has_customs_del')['dwell_time_days'].agg(['mean', 'count'])
        st.dataframe(customs_stats)
    
    # Correlation analysis
    st.header("7. Correlation Analysis")
    
    numeric_features = features.select_dtypes(include=[np.number]).columns.tolist()
    numeric_features = [f for f in numeric_features if f not in ['dwell_time_hours', 'is_long_stay']]
    
    if 'dwell_time_days' in numeric_features:
        corr_features = numeric_features[:20] + ['dwell_time_days']  # Limit for performance
        corr_matrix = features[corr_features].corr()
        
        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(corr_matrix, annot=False, fmt='.2f', cmap='coolwarm', center=0, ax=ax)
        ax.set_title('Correlation Heatmap')
        st.pyplot(fig)
        
        # Top correlations
        dwell_corr = corr_matrix['dwell_time_days'].abs().sort_values(ascending=False)
        st.subheader("Top Features Correlated with Dwell Time")
        st.dataframe(dwell_corr.head(10))
