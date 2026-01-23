"""
Streamlit Model Inference page.
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
import sys
import os
import json

# Add paths - get project root
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root / 'src'))
sys.path.insert(0, str(project_root / 'api'))

from predict import get_predictor


def show_inference_page():
    """Display the Model Inference page."""
    st.title("🔮 Model Inference")
    st.markdown("---")
    
    # Load model
    if 'predictor' not in st.session_state:
        try:
            with st.spinner("Loading model..."):
                st.session_state['predictor'] = get_predictor()
            st.success("Model loaded successfully!")
        except Exception as e:
            st.error(f"Error loading model: {e}")
            st.info("Make sure model files are in the models/ directory")
            return
    
    predictor = st.session_state['predictor']
    
    # Model info
    st.sidebar.subheader("Model Information")
    st.sidebar.write(f"Model Type: {type(predictor.model).__name__}")
    st.sidebar.write(f"Features: {len(predictor.feature_names) if predictor.feature_names else 'N/A'}")
    st.sidebar.write(f"Long-stay Threshold: {predictor.long_stay_threshold:.2f} days")
    
    # Prediction mode selection
    st.header("Prediction Mode")
    prediction_mode = st.radio(
        "Select prediction mode",
        ["Single Container", "Batch Upload (CSV)"],
        horizontal=True
    )
    
    if prediction_mode == "Single Container":
        show_single_prediction(predictor)
    else:
        show_batch_prediction(predictor)


def show_single_prediction(predictor):
    """Show single container prediction interface."""
    st.subheader("Single Container Prediction")
    
    # Input form
    with st.form("prediction_form"):
        case_id = st.text_input("Case ID", value="TEST-001", help="Container Case ID")
        
        st.subheader("Container Events")
        
        # Dynamic event input
        num_events = st.number_input("Number of Events", min_value=1, max_value=20, value=3)
        
        events = []
        for i in range(num_events):
            st.markdown(f"**Event {i+1}**")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                activity = st.selectbox(
                    f"Activity {i+1}",
                    ["BAPLIE", "VESSEL_ATB", "DISCHARGE", "STACK", "HAS_QUARANTINE_FLAG",
                     "QUARANTINE_RELEASE", "CUSTOMS_DEL", "JOB_DEL", "TRUCK_IN",
                     "UNSTACK_TO_TRUCK", "TRUCK_OUT"],
                    key=f"activity_{i}"
                )
            
            with col2:
                timestamp = st.text_input(
                    f"Timestamp {i+1}",
                    value="2021-06-27T11:09:00",
                    help="Format: YYYY-MM-DDTHH:MM:SS",
                    key=f"timestamp_{i}"
                )
            
            with col3:
                position = st.text_input(
                    f"Position {i+1}",
                    value="CT Staff",
                    key=f"position_{i}"
                )
            
            events.append({
                'activity': activity,
                'timestamp': timestamp,
                'position': position
            })
        
        submitted = st.form_submit_button("Predict", type="primary")
    
    if submitted:
        try:
            with st.spinner("Making prediction..."):
                result = predictor.predict(case_id, events)
            
            st.success("Prediction completed!")
            
            # Display results
            st.subheader("Prediction Results")
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric(
                    "Predicted Dwell Time",
                    f"{result['dwell_time_prediction']:.2f} days",
                    help="Predicted time container will stay in terminal"
                )
            
            with col2:
                st.metric(
                    "Dwell Time (Hours)",
                    f"{result['dwell_time_hours']:.1f} hours"
                )
            
            with col3:
                risk_color = "🔴" if result['risk_of_long_stay'] else "🟢"
                st.metric(
                    "Risk of Long-Stay",
                    f"{risk_color} {'Yes' if result['risk_of_long_stay'] else 'No'}"
                )
            
            with col4:
                st.metric(
                    "Confidence",
                    result['confidence'].upper(),
                    help="Prediction confidence level"
                )
            
            # Risk probability gauge
            st.subheader("Risk Assessment")
            risk_prob = result['risk_probability']
            
            # Create gauge chart
            fig = go.Figure(go.Indicator(
                mode = "gauge+number+delta",
                value = risk_prob * 100,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Long-Stay Risk Probability (%)"},
                delta = {'reference': 50},
                gauge = {
                    'axis': {'range': [None, 100]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, 50], 'color': "lightgray"},
                        {'range': [50, 100], 'color': "gray"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 90
                    }
                }
            ))
            
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
            
            # Detailed information
            with st.expander("Detailed Prediction Information"):
                st.json(result)
            
            # Save to session state for history
            if 'prediction_history' not in st.session_state:
                st.session_state['prediction_history'] = []
            
            st.session_state['prediction_history'].append({
                'timestamp': datetime.now().isoformat(),
                'case_id': case_id,
                'result': result
            })
        
        except Exception as e:
            st.error(f"Prediction error: {e}")
            st.exception(e)
    
    # Prediction history
    if 'prediction_history' in st.session_state and len(st.session_state['prediction_history']) > 0:
        st.subheader("Prediction History")
        
        history_df = pd.DataFrame([
            {
                'Timestamp': h['timestamp'],
                'Case ID': h['case_id'],
                'Predicted Days': h['result']['dwell_time_prediction'],
                'Risk': 'Yes' if h['result']['risk_of_long_stay'] else 'No',
                'Confidence': h['result']['confidence']
            }
            for h in st.session_state['prediction_history']
        ])
        
        st.dataframe(history_df, use_container_width=True)
        
        if st.button("Clear History"):
            st.session_state['prediction_history'] = []
            st.rerun()


def show_batch_prediction(predictor):
    """Show batch prediction interface."""
    st.subheader("Batch Prediction (CSV Upload)")
    
    st.info("""
    Upload a CSV file with container events. The CSV should have columns:
    - Case_ID: Container identifier
    - Activity: Activity type
    - Timestamp: Event timestamp
    - Position: Position/role (optional)
    """)
    
    uploaded_file = st.file_uploader("Choose CSV file", type=['csv'])
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file, sep=';')
            st.success(f"File loaded: {len(df)} rows")
            
            st.subheader("Data Preview")
            st.dataframe(df.head(10))
            
            if st.button("Process and Predict", type="primary"):
                with st.spinner("Processing containers and making predictions..."):
                    # Group by Case_ID
                    predictions = []
                    errors = []
                    
                    for case_id, group in df.groupby('Case_ID'):
                        try:
                            # Convert to events format
                            events = []
                            for _, row in group.iterrows():
                                events.append({
                                    'activity': str(row.get('Activity', '')),
                                    'timestamp': str(row.get('Timestamp', '')),
                                    'position': str(row.get('Position', row.get('Posision', '')))
                                })
                            
                            if len(events) > 0:
                                result = predictor.predict(str(case_id), events)
                                predictions.append(result)
                        except Exception as e:
                            errors.append({'case_id': str(case_id), 'error': str(e)})
                    
                    if predictions:
                        st.success(f"Successfully predicted {len(predictions)} containers")
                        
                        # Display results
                        results_df = pd.DataFrame(predictions)
                        st.subheader("Prediction Results")
                        st.dataframe(results_df, use_container_width=True)
                        
                        # Download results
                        csv = results_df.to_csv(index=False)
                        st.download_button(
                            label="Download Results CSV",
                            data=csv,
                            file_name="predictions.csv",
                            mime="text/csv"
                        )
                        
                        # Summary statistics
                        st.subheader("Summary Statistics")
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Avg Predicted Days", f"{results_df['dwell_time_prediction'].mean():.2f}")
                        with col2:
                            st.metric("Long-Stay Containers", f"{results_df['risk_of_long_stay'].sum()}")
                        with col3:
                            st.metric("Long-Stay Rate", f"{results_df['risk_of_long_stay'].mean()*100:.1f}%")
                    
                    if errors:
                        st.warning(f"{len(errors)} containers had errors")
                        with st.expander("View Errors"):
                            st.dataframe(pd.DataFrame(errors))
        
        except Exception as e:
            st.error(f"Error processing file: {e}")
            st.exception(e)
