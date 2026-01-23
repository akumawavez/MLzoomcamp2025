"""
Streamlit main application for Container Dwell-Time Prediction.
"""

import streamlit as st

st.set_page_config(
    page_title="Container Dwell-Time Predictor",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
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

# Main content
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
