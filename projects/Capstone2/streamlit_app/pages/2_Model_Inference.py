"""
Streamlit Model Inference page for making predictions.
"""

import streamlit as st
import pandas as pd
from datetime import datetime
import sys
import os

# Optional imports with fallback
try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False
    st.warning("Requests library not available. API calls will not work.")

try:
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

try:
    import json
except ImportError:
    pass

st.set_page_config(
    page_title="Model Inference - Container Dwell-Time", 
    page_icon="🔮", 
    layout="wide",
    menu_items=None
)

st.title("🔮 Model Inference")

# API configuration
API_URL = st.sidebar.text_input("API URL", value="http://localhost:8000")
st.sidebar.markdown("---")
st.sidebar.markdown("### Instructions")
st.sidebar.markdown("""
1. Enter container Case ID
2. Add events with timestamps
3. Click 'Predict' to get dwell time prediction
4. Or upload a CSV file for batch prediction
""")

# Check API health
@st.cache_data(ttl=60)
def check_api_health(api_url):
    """Check if API is available."""
    if not REQUESTS_AVAILABLE:
        return False, None
    try:
        response = requests.get(f"{api_url}/health", timeout=5)
        return response.status_code == 200, response.json() if response.status_code == 200 else None
    except:
        return False, None

api_available, health_data = check_api_health(API_URL)

if not api_available:
    st.warning("⚠️ API server is not available. Please start it with: `uvicorn api.main:app --reload`")
    st.info("The API should be running at http://localhost:8000")
else:
    st.success("✅ API server is running")
    if health_data:
        st.info(f"Model loaded: {health_data.get('model_loaded', False)}")

st.markdown("---")

# Tabs for single and batch prediction
tab1, tab2 = st.tabs(["🔮 Single Prediction", "📦 Batch Prediction"])

with tab1:
    st.subheader("Single Container Prediction")
    
    # Input form
    case_id = st.text_input("Case ID", value="TEST-001", help="Container Case ID")
    
    st.markdown("### Events")
    
    # Initialize session state for events
    if 'events' not in st.session_state:
        st.session_state.events = [
            {"activity": "BAPLIE", "timestamp": "2021-06-27T11:09:00", "position": "EDI BAPLIE"},
            {"activity": "VESSEL_ATB", "timestamp": "2021-06-28T20:00:00", "position": "Dock spv"}
        ]
    
    # Event input
    events = []
    num_events = st.number_input("Number of Events", min_value=1, max_value=20, value=len(st.session_state.events))
    
    for i in range(num_events):
        with st.expander(f"Event {i+1}", expanded=(i < 2)):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                activity = st.selectbox(
                    f"Activity {i+1}",
                    ["BAPLIE", "VESSEL_ATB", "DISCHARGE", "STACK", "HAS_QUARANTINE_FLAG",
                     "QUARANTINE_RELEASE", "CUSTOMS_DEL", "JOB_DEL", "TRUCK_IN", 
                     "UNSTACK_TO_TRUCK", "TRUCK_OUT", "FIRST_STACK_QUARANTINE_BLK"],
                    key=f"activity_{i}"
                )
            
            with col2:
                timestamp = st.text_input(
                    f"Timestamp {i+1}",
                    value=st.session_state.events[i]['timestamp'] if i < len(st.session_state.events) else "2021-06-27T11:09:00",
                    help="Format: YYYY-MM-DDTHH:MM:SS",
                    key=f"timestamp_{i}"
                )
            
            with col3:
                position = st.text_input(
                    f"Position {i+1}",
                    value=st.session_state.events[i]['position'] if i < len(st.session_state.events) else "",
                    key=f"position_{i}"
                )
            
            events.append({
                "activity": activity,
                "timestamp": timestamp,
                "position": position
            })
    
    # Predict button
    if st.button("🔮 Predict Dwell Time", type="primary", use_container_width=True):
        if api_available:
            try:
                with st.spinner("Making prediction..."):
                    request_data = {
                        "case_id": case_id,
                        "events": events
                    }
                    
                    if not REQUESTS_AVAILABLE:
                        st.error("Requests library not available. Cannot make API calls.")
                    else:
                        response = requests.post(
                            f"{API_URL}/predict",
                            json=request_data,
                            timeout=30
                        )
                        
                        if response.status_code == 200:
                            result = response.json()
                            
                            # Display results
                            st.success("✅ Prediction Successful!")
                            
                            col1, col2, col3, col4 = st.columns(4)
                            
                            with col1:
                                st.metric("Predicted Dwell Time", f"{result['dwell_time_prediction']:.2f} days")
                            
                            with col2:
                                st.metric("Dwell Time (Hours)", f"{result['dwell_time_hours']:.1f} hrs")
                            
                            with col3:
                                risk_color = "🔴" if result['risk_of_long_stay'] else "🟢"
                                st.metric("Risk of Long-Stay", f"{risk_color} {result['risk_of_long_stay']}")
                            
                            with col4:
                                st.metric("Confidence", result['confidence'].upper())
                            
                            # Risk probability gauge
                            st.subheader("Risk Assessment")
                            risk_prob = result['risk_probability']
                            
                            # Gauge chart
                            if PLOTLY_AVAILABLE:
                                fig = go.Figure(go.Indicator(
                                    mode="gauge+number+delta",
                                    value=risk_prob * 100,
                                    domain={'x': [0, 1], 'y': [0, 1]},
                                    title={'text': "Risk Probability (%)"},
                                    delta={'reference': 50},
                                    gauge={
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
                                st.plotly_chart(fig, use_container_width=True)
                            else:
                                st.progress(risk_prob)
                                st.info(f"Risk Probability: {risk_prob*100:.1f}%")
                            
                            # Detailed results
                            with st.expander("📋 Detailed Results"):
                                st.json(result)
                        else:
                            st.error(f"❌ Prediction failed: {response.text}")
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
        else:
            st.error("API server is not available. Please start it first.")

with tab2:
    st.subheader("Batch Prediction")
    
    st.markdown("Upload a CSV file with container events for batch prediction.")
    
    # CSV template
    st.markdown("### CSV Format")
    st.code("""
Case_ID,Activity,Timestamp,Position
AAAU9001220-2021-06-28,BAPLIE,2021-06-27T11:09:00,EDI BAPLIE
AAAU9001220-2021-06-28,VESSEL_ATB,2021-06-28T20:00:00,Dock spv
AAAU9001220-2021-06-28,TRUCK_OUT,2021-07-06T06:51:00,CT Staff
""", language="csv")
    
    uploaded_file = st.file_uploader("Upload CSV file", type=['csv'])
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.dataframe(df.head(10), use_container_width=True)
            
            if st.button("🔮 Predict Batch", type="primary"):
                if api_available:
                    # Convert CSV to batch request format
                    containers = {}
                    for _, row in df.iterrows():
                        case_id = row.get('Case_ID', row.get('Case_ID', 'UNKNOWN'))
                        if case_id not in containers:
                            containers[case_id] = []
                        
                        containers[case_id].append({
                            "activity": row.get('Activity', ''),
                            "timestamp": row.get('Timestamp', ''),
                            "position": row.get('Position', row.get('Posision', ''))
                        })
                    
                    # Prepare batch request
                    batch_request = {
                        "containers": [
                            {
                                "case_id": case_id,
                                "events": events
                            }
                            for case_id, events in containers.items()
                        ]
                    }
                    
                    if not REQUESTS_AVAILABLE:
                        st.error("Requests library not available. Cannot make API calls.")
                    else:
                        with st.spinner(f"Predicting {len(containers)} containers..."):
                            response = requests.post(
                                f"{API_URL}/predict/batch",
                                json=batch_request,
                                timeout=60
                            )
                        
                        if response.status_code == 200:
                            result = response.json()
                            
                            st.success(f"✅ Batch prediction complete! Processed {result['total_containers']} containers")
                            
                            # Display results table
                            predictions_df = pd.DataFrame(result['predictions'])
                            st.dataframe(predictions_df, use_container_width=True)
                            
                            # Summary statistics
                            st.subheader("Summary Statistics")
                            col1, col2, col3 = st.columns(3)
                            
                            with col1:
                                st.metric("Avg Predicted Dwell Time", 
                                         f"{predictions_df['dwell_time_prediction'].mean():.2f} days")
                            
                            with col2:
                                st.metric("Containers at Risk", 
                                         f"{predictions_df['risk_of_long_stay'].sum()} ({predictions_df['risk_of_long_stay'].mean()*100:.1f}%)")
                            
                            with col3:
                                st.metric("High Confidence Predictions", 
                                         f"{(predictions_df['confidence'] == 'high').sum()}")
                            
                            # Download results
                            csv = predictions_df.to_csv(index=False)
                            st.download_button(
                                label="📥 Download Results CSV",
                                data=csv,
                                file_name=f"predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                                mime="text/csv"
                            )
                        elif REQUESTS_AVAILABLE:
                            st.error(f"❌ Batch prediction failed: {response.text}")
                else:
                    st.error("API server is not available. Please start it first.")
        
        except Exception as e:
            st.error(f"❌ Error processing file: {str(e)}")
