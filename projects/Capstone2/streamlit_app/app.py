"""
Streamlit main application entry point for Container Dwell-Time Prediction.
"""

import streamlit as st

st.set_page_config(
    page_title="Container Dwell-Time Predictor",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items=None
)

# Global CSS for sidebar visibility - applied to all pages
st.markdown("""
    <style>
    /* CRITICAL: Force sidebar navigation text to be white */
    section[data-testid="stSidebar"] nav[data-testid="stSidebarNav"] a,
    section[data-testid="stSidebar"] nav[data-testid="stSidebarNav"] span,
    section[data-testid="stSidebar"] nav[data-testid="stSidebarNav"] div {
        color: #FFFFFF !important;
        opacity: 1 !important;
        -webkit-text-fill-color: #FFFFFF !important;
    }
    
    /* Target with highest specificity */
    html body div#root div[data-testid="stApp"] section[data-testid="stSidebar"] nav[data-testid="stSidebarNav"] a {
        color: #FFFFFF !important;
        opacity: 1 !important;
    }
    </style>
    <script>
    setTimeout(function() {
        const sidebarNav = document.querySelector('[data-testid="stSidebarNav"]');
        if (sidebarNav) {
            const links = sidebarNav.querySelectorAll('a, span, div, li, p');
            links.forEach(function(el) {
                el.style.setProperty('color', '#FFFFFF', 'important');
                el.style.setProperty('opacity', '1', 'important');
            });
        }
    }, 100);
    </script>
""", unsafe_allow_html=True)

# This file serves as the entry point for Streamlit
# The actual content is in the pages directory
