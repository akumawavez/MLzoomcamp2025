"""
Streamlit Overview page for Container Dwell-Time Prediction.
"""

import streamlit as st

st.set_page_config(
    page_title="Overview - Container Dwell-Time Predictor",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items=None
)

# Custom CSS for professional sidebar and UI
st.markdown("""
    <style>
    /* Main header styling */
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem 0;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        padding-bottom: 2rem;
    }
    
    /* Dashboard card styling */
    .dashboard-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 30px rgba(0,0,0,0.2);
    }
    
    .dashboard-card h2 {
        color: white;
        margin-top: 0;
        font-size: 1.8rem;
        margin-bottom: 1rem;
    }
    
    .dashboard-card h3 {
        color: #f0f0f0;
        font-size: 1.3rem;
        margin-top: 1.5rem;
        margin-bottom: 0.8rem;
    }
    
    .dashboard-card p, .dashboard-card li {
        font-size: 1.05rem;
        line-height: 1.8;
        color: #f5f5f5;
    }
    
    .info-box {
        background: #e3f2fd;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin: 1rem 0;
    }
    
    .info-box p {
        color: #1565c0;
        margin: 0;
        font-weight: 500;
    }
    
    .info-box strong {
        color: #0d47a1;
    }
    
    .value-box {
        background: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        margin: 0.5rem 0;
        border: 1px solid #e0e0e0;
    }
    
    .value-box h4 {
        color: #1f77b4;
        margin-top: 0;
        font-size: 1.2rem;
        font-weight: 600;
    }
    
    .value-box p, .value-box li {
        color: #333;
        line-height: 1.8;
    }
    
    .value-box ul {
        margin: 0.5rem 0;
        padding-left: 1.5rem;
    }
    
    .value-box strong {
        color: #1f77b4;
        font-weight: 600;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background-color: #0E1117;
    }
    
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
        color: #FAFAFA;
    }
    
    /* Sidebar navigation items */
    [data-testid="stSidebar"] [data-testid="stSidebarNav"] {
        background-color: #0E1117;
    }
    
    [data-testid="stSidebar"] [data-testid="stSidebarNav"] a {
        color: #FAFAFA;
        font-weight: 500;
        padding: 0.5rem 1rem;
        border-radius: 0.5rem;
        transition: all 0.3s ease;
    }
    
    [data-testid="stSidebar"] [data-testid="stSidebarNav"] a:hover {
        background-color: #262730;
        color: #FFFFFF;
    }
    
    [data-testid="stSidebar"] [data-testid="stSidebarNav"] a[aria-current="page"] {
        background-color: #383940;
        color: #FFFFFF;
        font-weight: 600;
    }
    
    /* Sidebar text styling */
    [data-testid="stSidebar"] .stMarkdown {
        color: #FAFAFA;
    }
    
    [data-testid="stSidebar"] h3 {
        color: #FFFFFF;
        font-weight: 600;
        margin-top: 1rem;
    }
    
    /* Hide Streamlit menu and footer */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Improve overall spacing */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    </style>
""", unsafe_allow_html=True)

# Main title
st.markdown('<h1 class="main-header">📦 Container Dwell-Time Predictor</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Predict container dwelling time at terminal and analyze patterns</p>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.image("https://via.placeholder.com/200x100/1f77b4/ffffff?text=Container+Terminal", use_container_width=True)
    st.markdown("---")
    st.markdown("### Navigation")
    st.markdown("""
    Use the pages in the sidebar to:
    - **📊 EDA**: Explore data and visualizations
    - **🔮 Model Inference**: Make predictions
    - **📈 KPIs & Analytics**: View metrics and trends
    """)
    st.markdown("---")
    st.markdown("### About")
    st.markdown("""
    This application predicts container dwelling time
    at terminal based on event logs and provides
    comprehensive analytics.
    """)

# Dashboard Section - Use Case, Data, Input Relevance, Business Value
st.markdown("""
<div class="dashboard-card">
    <h2>🎯 Use Case</h2>
    <p>
        Container terminals face significant challenges in managing container dwell time - the duration containers spend 
        at the terminal from arrival to departure. Extended dwell times lead to:
    </p>
    <ul>
        <li><strong>Operational Inefficiencies:</strong> Congested yards, reduced throughput, and delayed operations</li>
        <li><strong>Increased Costs:</strong> Higher storage fees, resource allocation, and opportunity costs</li>
        <li><strong>Customer Dissatisfaction:</strong> Delayed deliveries and poor service quality</li>
        <li><strong>Resource Planning Issues:</strong> Difficulty in forecasting space and equipment needs</li>
    </ul>
    <p>
        This predictive analytics system helps terminal operators proactively identify containers at risk of extended 
        dwell times, enabling better resource allocation, improved planning, and enhanced operational efficiency.
    </p>
</div>
""", unsafe_allow_html=True)

# Data Description
col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    <div class="value-box">
        <h4>📊 About the Data</h4>
        <p><strong>Event Log Data:</strong> Comprehensive container terminal event logs capturing the complete lifecycle 
        of containers from arrival to departure.</p>
        <ul>
            <li><strong>Case_ID:</strong> Unique container identifier</li>
            <li><strong>Activity:</strong> Terminal events (BAPLIE, VESSEL_ATB, DISCHARGE, STACK, etc.)</li>
            <li><strong>Timestamp:</strong> Precise event occurrence times</li>
            <li><strong>Position:</strong> Terminal location/role information</li>
        </ul>
        <p><strong>Data Characteristics:</strong></p>
        <ul>
            <li>Multiple containers with varying dwell times</li>
            <li>Rich event sequences showing container journey</li>
            <li>Temporal patterns across different time periods</li>
            <li>Operational flags (quarantine, customs delays, etc.)</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="value-box">
        <h4>🔍 Input Data Relevance</h4>
        <p><strong>Why These Inputs Matter:</strong></p>
        <ul>
            <li><strong>Event Sequences:</strong> The order and timing of activities reveal operational bottlenecks 
            and process inefficiencies</li>
            <li><strong>Temporal Features:</strong> Day of week, hour, and seasonality affect terminal operations 
            and resource availability</li>
            <li><strong>Activity Types:</strong> Specific events like quarantine flags, customs delays, and 
            truck operations directly impact dwell time</li>
            <li><strong>Position Information:</strong> Terminal locations indicate workflow patterns and potential 
            congestion points</li>
        </ul>
        <p><strong>Feature Engineering:</strong></p>
        <ul>
            <li>97 engineered features capturing temporal, activity, and operational patterns</li>
            <li>Aggregated metrics showing container journey characteristics</li>
            <li>Sequence-based features identifying critical path dependencies</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

# Business Value
st.markdown("""
<div class="dashboard-card">
    <h2>💼 Business Value of Results</h2>
    
    <h3>📈 Operational Benefits</h3>
    <ul>
        <li><strong>Proactive Planning:</strong> Early identification of containers at risk of extended dwell times 
        enables better resource allocation and space management</li>
        <li><strong>Reduced Congestion:</strong> Predictions help optimize yard operations, reducing bottlenecks and 
        improving throughput</li>
        <li><strong>Resource Optimization:</strong> Better forecasting of equipment and labor needs based on predicted 
        dwell times</li>
    </ul>
    
    <h3>💰 Financial Impact</h3>
    <ul>
        <li><strong>Cost Reduction:</strong> Minimize storage costs and operational inefficiencies by addressing 
        long-stay containers early</li>
        <li><strong>Revenue Optimization:</strong> Improve terminal capacity utilization and reduce opportunity costs</li>
        <li><strong>Risk Mitigation:</strong> Identify and address problematic containers before they become costly issues</li>
    </ul>
    
    <h3>🎯 Strategic Advantages</h3>
    <ul>
        <li><strong>Customer Satisfaction:</strong> Improved service quality through better planning and reduced delays</li>
        <li><strong>Competitive Edge:</strong> Data-driven decision making enhances operational excellence</li>
        <li><strong>Scalability:</strong> Automated predictions enable handling larger volumes without proportional 
        increase in planning resources</li>
        <li><strong>Continuous Improvement:</strong> Analytics provide insights for process optimization and 
        operational enhancements</li>
    </ul>
    
    <div class="info-box">
        <p><strong>Model Performance:</strong> With an R² score of 0.955 and RMSE of 11.74 days, the model provides 
        highly accurate predictions that enable confident decision-making for terminal operations.</p>
    </div>
</div>
""", unsafe_allow_html=True)

# Main content - Application Features
st.markdown("""
## Welcome to Container Dwell-Time Predictor

This application provides:

### 📊 **Exploratory Data Analysis**
- Interactive data visualizations
- Distribution analysis
- Temporal pattern analysis
- Feature correlation analysis

### 🔮 **Model Inference**
- Real-time predictions for single containers
- Batch prediction support
- Risk assessment for long-stay containers

### 📈 **KPIs & Analytics**
- Model performance metrics
- Feature importance visualization
- Trend analysis
- Business insights

---

### Quick Start

1. **Explore Data**: Navigate to the EDA page to understand the data
2. **Make Predictions**: Use the Model Inference page to predict dwell time
3. **View Analytics**: Check KPIs & Analytics for insights

---

### Model Information

- **Best Model**: Gradient Boosting Regressor
- **Test R²**: 0.955
- **Test RMSE**: 11.74 days
- **Test MAE**: 6.43 days

The model uses 97 engineered features including:
- Temporal features (hour, day, month, season)
- Activity sequences and timing
- Position/role information
- Aggregated metrics

---

**Note**: Make sure the API server is running for inference functionality.
Start it with: `uvicorn api.main:app --reload`
""")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    Container Dwell-Time Prediction System | Version 1.0.0
</div>
""", unsafe_allow_html=True)
