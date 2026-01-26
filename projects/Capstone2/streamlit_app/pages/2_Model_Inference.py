"""
Streamlit Model Inference page for making predictions.
Uses direct model inference without requiring FastAPI.
"""

import streamlit as st
import pandas as pd
from datetime import datetime
import sys
import os
from pathlib import Path

# Optional imports with fallback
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

# Add paths for imports
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root / 'src'))

st.title("🔮 Model Inference")

# Load predictor function
@st.cache_resource
def load_predictor():
    """Load the prediction model."""
    try:
        from predictor import DwellTimePredictor
        
        # Use module-level project_root, but also check current working directory
        # In Streamlit Cloud, the working directory might be different
        model_paths = [
            project_root / 'models' / 'best_model.joblib',
            Path.cwd() / 'models' / 'best_model.joblib',
        ]
        
        # Also try resolving relative paths
        try:
            rel_path = Path('models/best_model.joblib').resolve()
            if rel_path not in model_paths:
                model_paths.append(rel_path)
        except:
            pass
        
        feature_paths = [
            project_root / 'models' / 'feature_names.joblib',
            Path.cwd() / 'models' / 'feature_names.joblib',
        ]
        
        try:
            rel_feat_path = Path('models/feature_names.joblib').resolve()
            if rel_feat_path not in feature_paths:
                feature_paths.append(rel_feat_path)
        except:
            pass
        
        model_path = None
        feature_path = None
        
        # Try each path
        for path in model_paths:
            try:
                if path.exists():
                    model_path = str(path)
                    break
            except (OSError, ValueError):
                continue
        
        for path in feature_paths:
            try:
                if path.exists():
                    feature_path = str(path)
                    break
            except (OSError, ValueError):
                continue
        
        if model_path is None:
            raise FileNotFoundError(
                f"Model file not found. Checked:\n"
                f"- {project_root / 'models' / 'best_model.joblib'} (exists: {(project_root / 'models' / 'best_model.joblib').exists()})\n"
                f"- {Path.cwd() / 'models' / 'best_model.joblib'} (exists: {(Path.cwd() / 'models' / 'best_model.joblib').exists()})\n"
                f"Current working directory: {Path.cwd()}\n"
                f"Project root (from __file__): {project_root}\n"
                f"File location: {Path(__file__).resolve()}"
            )
        
        predictor = DwellTimePredictor(
            model_path=model_path,
            feature_names_path=feature_path if feature_path else None,
            long_stay_threshold=91.93
        )
        
        return predictor, None
    except Exception as e:
        import traceback
        return None, f"{str(e)}\n\nTraceback:\n{traceback.format_exc()}"

# Load predictor
predictor, error = load_predictor()

# Sidebar
with st.sidebar:
    st.markdown("### Instructions")
    st.markdown("""
    1. Enter container Case ID
    2. Add events with timestamps
    3. Click 'Predict' to get dwell time prediction
    4. Or upload a CSV file for batch prediction
    """)
    
    st.markdown("---")
    st.markdown("### Model Status")
    if predictor is not None:
        st.success("✅ Model Loaded")
        if predictor.model is not None:
            st.info(f"Model Type: {type(predictor.model).__name__}")
        if predictor.feature_names is not None:
            st.info(f"Features: {len(predictor.feature_names)}")
    else:
        st.error("❌ Model Not Available")
        if error:
            with st.expander("Error Details", expanded=True):
                st.code(error)
        st.info("""
        **Note**: Model files are required:
        - `models/best_model.joblib` (required)
        - `models/feature_names.joblib` (optional but recommended)
        
        **For Streamlit Cloud deployment:**
        - Ensure model files are committed to your Git repository
        - Check that `.gitignore` allows `!models/*.joblib`
        - Verify files exist in the `models/` directory
        """)

# Show error if model not loaded
if predictor is None:
    st.error("⚠️ **Model Not Available**")
    st.warning("""
    The prediction model could not be loaded. Please ensure:
    1. Model files are available in the `models/` directory
    2. Files are committed to your repository (for Streamlit Cloud)
    3. Model files are accessible in the deployment environment
    """)
    st.stop()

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
                    help="Format: YYYY-MM-DDTHH:MM:SS or YYYY-MM-DD HH:MM:SS",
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
        try:
            with st.spinner("Making prediction..."):
                # Use predictor directly
                result = predictor.predict(case_id, events)
                
                # Display results
                st.success("✅ Prediction Successful!")
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Predicted Dwell Time", f"{result['dwell_time_prediction']:.2f} days")
                
                with col2:
                    st.metric("Dwell Time (Hours)", f"{result['dwell_time_hours']:.1f} hrs")
                
                with col3:
                    risk_color = "🔴" if result['risk_of_long_stay'] else "🟢"
                    risk_text = "Yes" if result['risk_of_long_stay'] else "No"
                    st.metric("Risk of Long-Stay", f"{risk_color} {risk_text}")
                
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
                
                # Layman Explanation Section
                st.markdown("---")
                st.subheader("📝 What This Means (In Simple Terms)")
                
                # Generate explanation based on prediction
                dwell_days = result['dwell_time_prediction']
                risk_long_stay = result['risk_of_long_stay']
                confidence = result['confidence']
                risk_prob_pct = risk_prob * 100
                
                # Explanation container with styling
                explanation_html = f"""
                <div style="background-color: #f0f2f6; padding: 1.5rem; border-radius: 10px; border-left: 4px solid #1f77b4; margin: 1rem 0;">
                    <h4 style="color: #1f77b4; margin-top: 0;">Prediction Summary</h4>
                    <p style="font-size: 1.1em; line-height: 1.6;">
                        Based on the container's journey history, our model predicts that <strong>Container {case_id}</strong> will stay at the terminal for approximately <strong>{dwell_days:.1f} days</strong> ({result['dwell_time_hours']:.0f} hours) from the first recorded event until it leaves the terminal.
                    </p>
                </div>
                """
                st.markdown(explanation_html, unsafe_allow_html=True)
                
                # Risk explanation
                if risk_long_stay:
                    risk_explanation = f"""
                    <div style="background-color: #fff3cd; padding: 1.5rem; border-radius: 10px; border-left: 4px solid #ffc107; margin: 1rem 0;">
                        <h4 style="color: #856404; margin-top: 0;">⚠️ Risk of Extended Stay</h4>
                        <p style="font-size: 1.1em; line-height: 1.6;">
                            This container has a <strong>high risk</strong> of staying longer than the typical threshold (over 92 days). 
                            With a risk probability of <strong>{risk_prob_pct:.0f}%</strong>, this suggests that:
                        </p>
                        <ul style="font-size: 1em; line-height: 1.8;">
                            <li>The container may experience delays in customs clearance, quarantine, or other terminal processes</li>
                            <li>Additional monitoring and proactive intervention may be needed</li>
                            <li>Terminal operations teams should prioritize this container to prevent extended storage</li>
                        </ul>
                    </div>
                    """
                else:
                    risk_explanation = f"""
                    <div style="background-color: #d4edda; padding: 1.5rem; border-radius: 10px; border-left: 4px solid #28a745; margin: 1rem 0;">
                        <h4 style="color: #155724; margin-top: 0;">✅ Normal Processing Expected</h4>
                        <p style="font-size: 1.1em; line-height: 1.6;">
                            This container is predicted to stay within normal timeframes (under 92 days). 
                            With a risk probability of <strong>{risk_prob_pct:.0f}%</strong>, this indicates:
                        </p>
                        <ul style="font-size: 1em; line-height: 1.8;">
                            <li>The container should process through the terminal smoothly</li>
                            <li>No immediate intervention is required</li>
                            <li>Standard terminal operations should handle this container efficiently</li>
                        </ul>
                    </div>
                    """
                st.markdown(risk_explanation, unsafe_allow_html=True)
                
                # Confidence explanation
                if confidence == "high":
                    conf_text = "high confidence"
                    conf_color = "#28a745"
                    conf_bg = "#d4edda"
                    conf_message = "The model is very confident in this prediction based on the container's event patterns."
                elif confidence == "medium":
                    conf_text = "medium confidence"
                    conf_color = "#ffc107"
                    conf_bg = "#fff3cd"
                    conf_message = "The model has moderate confidence in this prediction. Some uncertainty exists due to limited or unusual event patterns."
                else:
                    conf_text = "low confidence"
                    conf_color = "#dc3545"
                    conf_bg = "#f8d7da"
                    conf_message = "The model has low confidence in this prediction. The prediction may be less reliable due to insufficient or atypical event data."
                
                confidence_html = f"""
                <div style="background-color: {conf_bg}; padding: 1.5rem; border-radius: 10px; border-left: 4px solid {conf_color}; margin: 1rem 0;">
                    <h4 style="color: {conf_color}; margin-top: 0;">🎯 Prediction Confidence: {conf_text.upper()}</h4>
                    <p style="font-size: 1em; line-height: 1.6;">
                        {conf_message}
                    </p>
                </div>
                """
                st.markdown(confidence_html, unsafe_allow_html=True)
                
                # Actionable conclusion
                st.markdown("### 💡 Conclusion & Recommendations")
                
                if risk_long_stay and confidence == "high":
                    conclusion = """
                    **Immediate Action Recommended:** This container shows strong indicators of an extended stay. 
                    Terminal operations should:
                    - **Prioritize** this container for customs clearance and documentation review
                    - **Monitor** closely for any delays or issues
                    - **Communicate** proactively with stakeholders about potential delays
                    - **Allocate** resources to expedite processing if possible
                    """
                    conclusion_color = "#dc3545"
                elif risk_long_stay and confidence in ["medium", "low"]:
                    conclusion = """
                    **Caution Advised:** While there's a risk of extended stay, the prediction confidence is moderate. 
                    Recommended actions:
                    - **Monitor** this container's progress regularly
                    - **Prepare** contingency plans in case delays occur
                    - **Track** key milestones to ensure timely processing
                    """
                    conclusion_color = "#ffc107"
                elif not risk_long_stay and confidence == "high":
                    conclusion = """
                    **Normal Processing:** This container is expected to process smoothly within standard timeframes. 
                    No special action required - continue with standard terminal operations.
                    """
                    conclusion_color = "#28a745"
                else:
                    conclusion = """
                    **Standard Monitoring:** This container should process normally, but keep standard monitoring in place 
                    to ensure smooth operations and catch any unexpected issues early.
                    """
                    conclusion_color = "#17a2b8"
                
                conclusion_html = f"""
                <div style="background-color: #e7f3ff; padding: 1.5rem; border-radius: 10px; border-left: 4px solid {conclusion_color}; margin: 1rem 0;">
                    <p style="font-size: 1.1em; line-height: 1.8; margin: 0;">
                        {conclusion}
                    </p>
                </div>
                """
                st.markdown(conclusion_html, unsafe_allow_html=True)
                
                # Detailed results
                with st.expander("📋 Detailed Results"):
                    st.json(result)
        except ValueError as e:
            st.error(f"❌ Validation Error: {str(e)}")
            st.info("Please check that all events have valid timestamps and activities.")
        except Exception as e:
            st.error(f"❌ Prediction Error: {str(e)}")
            import traceback
            with st.expander("Error Details"):
                st.code(traceback.format_exc())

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
                # Convert CSV to batch format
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
                
                # Make predictions
                predictions = []
                errors = []
                
                with st.spinner(f"Predicting {len(containers)} containers..."):
                    progress_bar = st.progress(0)
                    
                    for idx, (case_id, events) in enumerate(containers.items()):
                        try:
                            result = predictor.predict(case_id, events)
                            predictions.append(result)
                        except Exception as e:
                            errors.append({
                                'case_id': case_id,
                                'error': str(e)
                            })
                        
                        progress_bar.progress((idx + 1) / len(containers))
                    
                    progress_bar.empty()
                
                if len(predictions) > 0:
                    st.success(f"✅ Batch prediction complete! Processed {len(predictions)} containers successfully")
                    
                    if errors:
                        st.warning(f"⚠️ {len(errors)} containers had errors")
                        with st.expander("View Errors"):
                            for err in errors:
                                st.error(f"{err['case_id']}: {err['error']}")
                    
                    # Display results table
                    predictions_df = pd.DataFrame(predictions)
                    st.dataframe(predictions_df, use_container_width=True)
                    
                    # Summary statistics
                    st.subheader("Summary Statistics")
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("Avg Predicted Dwell Time", 
                                 f"{predictions_df['dwell_time_prediction'].mean():.2f} days")
                    
                    with col2:
                        risk_count = predictions_df['risk_of_long_stay'].sum()
                        risk_pct = (risk_count / len(predictions_df)) * 100
                        st.metric("Containers at Risk", 
                                 f"{risk_count} ({risk_pct:.1f}%)")
                    
                    with col3:
                        high_conf = (predictions_df['confidence'] == 'high').sum()
                        st.metric("High Confidence Predictions", f"{high_conf}")
                    
                    # Download results
                    csv = predictions_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Results CSV",
                        data=csv,
                        file_name=f"predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv"
                    )
                else:
                    st.error("❌ No successful predictions. Please check your data format.")
                    if errors:
                        with st.expander("View Errors"):
                            for err in errors:
                                st.error(f"{err['case_id']}: {err['error']}")
        
        except Exception as e:
            st.error(f"❌ Error processing file: {str(e)}")
            import traceback
            with st.expander("Error Details"):
                st.code(traceback.format_exc())
