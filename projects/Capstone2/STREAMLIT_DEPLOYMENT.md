# Streamlit Cloud Deployment Guide

This guide will help you deploy your Container Dwell-Time Predictor app to Streamlit Cloud for public access.

## Prerequisites

1. **GitHub Account**: You need a GitHub account (free)
2. **Streamlit Cloud Account**: Sign up at [share.streamlit.io](https://share.streamlit.io) (free)
3. **Git Repository**: Your code should be in a GitHub repository

## Step 1: Prepare Your Repository

### 1.1 Ensure Required Files Are Present

Make sure your repository has:
- ✅ `streamlit_app/app.py` - Main entry point
- ✅ `streamlit_app/pages/` - All your page files
- ✅ `requirements.txt` - Python dependencies
- ✅ `data/sample_data.csv` - Sample data (if needed)
- ✅ `src/` - Source code modules
- ✅ `api/` - API code (if using API features)

### 1.2 Create Streamlit Requirements File

Create a `requirements.txt` file in the **root** of your repository with all dependencies:

```txt
streamlit>=1.25.0
pandas>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
seaborn>=0.12.0
plotly>=5.14.0
scikit-learn>=1.3.0
xgboost>=2.0.0
lightgbm>=4.0.0
joblib>=1.3.0
requests>=2.31.0
```

### 1.3 Update File Paths for Cloud

Your app needs to work with relative paths. The current setup should work, but ensure:
- Data files are accessible (consider uploading to GitHub or using external storage)
- Model files are accessible (upload to GitHub or use cloud storage)

### 1.4 Create `.streamlit/config.toml` (Optional)

Create `.streamlit/config.toml` in your repository root for custom configuration:

```toml
[theme]
primaryColor = "#1f77b4"
backgroundColor = "#FFFFFF"
secondaryBackgroundColor = "#F0F2F6"
textColor = "#262730"
font = "sans serif"

[server]
headless = true
port = 8501
enableCORS = false
enableXsrfProtection = true
```

## Step 2: Push to GitHub

1. **Initialize Git** (if not already done):
   ```bash
   git init
   git add .
   git commit -m "Initial commit - Streamlit app ready for deployment"
   ```

2. **Create GitHub Repository**:
   - Go to [github.com](https://github.com)
   - Click "New repository"
   - Name it (e.g., `container-dwell-time-predictor`)
   - Make it **Public** (required for free Streamlit Cloud)
   - Don't initialize with README (if you already have one)

3. **Push to GitHub**:
   ```bash
   git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
   git branch -M main
   git push -u origin main
   ```

## Step 3: Deploy to Streamlit Cloud

### 3.1 Sign Up / Log In

1. Go to [share.streamlit.io](https://share.streamlit.io)
2. Sign in with your GitHub account
3. Authorize Streamlit Cloud to access your repositories

### 3.2 Deploy Your App

1. Click **"New app"** button
2. Fill in the deployment form:
   - **Repository**: Select your repository
   - **Branch**: `main` (or your default branch)
   - **Main file path**: `streamlit_app/app.py`
   - **App URL**: Choose a custom subdomain (e.g., `container-dwell-time-predictor`)
3. Click **"Deploy"**

### 3.3 Wait for Deployment

- Streamlit Cloud will:
  - Install dependencies from `requirements.txt`
  - Run your app
  - Provide a public URL (e.g., `https://container-dwell-time-predictor.streamlit.app`)

## Step 4: Handle Data and Model Files

### Option A: Include in Repository (Small Files)

For small data/model files (< 100MB):
1. Commit them to GitHub
2. They'll be available in the deployed app

**Note**: Update `.gitignore` to allow model files if needed:
```gitignore
# Allow model files for deployment
!models/*.joblib
!models/*.pkl
```

### Option B: Use External Storage (Large Files)

For large files, use cloud storage:

1. **Upload to cloud storage** (AWS S3, Google Cloud Storage, etc.)
2. **Update your code** to download files on startup:
   ```python
   import os
   import requests
   from pathlib import Path
   
   @st.cache_data
   def download_model():
       model_url = "https://your-storage.com/models/best_model.joblib"
       model_path = Path("models/best_model.joblib")
       if not model_path.exists():
           os.makedirs("models", exist_ok=True)
           response = requests.get(model_url)
           model_path.write_bytes(response.content)
       return model_path
   ```

### Option C: Use Streamlit Secrets (API Keys, URLs)

For sensitive data or API endpoints:

1. In Streamlit Cloud, go to **Settings** → **Secrets**
2. Add secrets:
   ```toml
   [api]
   url = "https://your-api-url.com"
   
   [storage]
   model_url = "https://your-storage.com/models/best_model.joblib"
   ```
3. Access in your code:
   ```python
   import streamlit as st
   
   api_url = st.secrets["api"]["url"]
   model_url = st.secrets["storage"]["model_url"]
   ```

## Step 5: Update App for Cloud Deployment

### 5.1 Fix File Paths

Update paths in your pages to work in cloud environment:

```python
from pathlib import Path

# Get project root (works in both local and cloud)
project_root = Path(__file__).parent.parent.parent
data_path = project_root / 'data' / 'sample_data.csv'
```

### 5.2 Handle API Dependencies

If your app uses the FastAPI backend:

**Option 1**: Deploy API separately (Heroku, Railway, Render, etc.) and update API URL
**Option 2**: Use Streamlit Secrets to configure API URL
**Option 3**: Make API calls optional with graceful fallbacks

## Step 6: Continuous Deployment

Streamlit Cloud automatically redeploys when you push to your repository:
- Push changes to GitHub
- Streamlit Cloud detects changes
- Automatically redeploys your app

## Alternative Hosting Options

### 1. **Heroku** (Paid)
- More control, can run both Streamlit and FastAPI
- Requires `Procfile` and `setup.sh`
- Free tier discontinued, paid plans available

### 2. **Railway** (Free tier available)
- Easy deployment
- Supports both Streamlit and FastAPI
- Good for full-stack apps

### 3. **Render** (Free tier available)
- Similar to Heroku
- Easy deployment
- Free tier with limitations

### 4. **AWS/GCP/Azure**
- More complex setup
- Full control and scalability
- Requires cloud knowledge

## Troubleshooting

### Common Issues

1. **ModuleNotFoundError**:
   - Check `requirements.txt` includes all dependencies
   - Ensure imports use correct paths

2. **FileNotFoundError**:
   - Verify file paths are relative to repository root
   - Check files are committed to GitHub

3. **API Connection Errors**:
   - Use Streamlit Secrets for API URLs
   - Ensure API is publicly accessible
   - Add CORS headers to API

4. **Memory Issues**:
   - Optimize data loading (use `@st.cache_data`)
   - Reduce data size or use sampling
   - Consider upgrading Streamlit Cloud plan

## Quick Checklist

- [ ] Code pushed to GitHub (public repository)
- [ ] `requirements.txt` in repository root
- [ ] `streamlit_app/app.py` exists
- [ ] All page files in `streamlit_app/pages/`
- [ ] Data/model files accessible (in repo or cloud storage)
- [ ] File paths use relative paths
- [ ] API URLs configurable (via secrets or environment)
- [ ] Tested locally before deploying

## Next Steps

1. **Push your code to GitHub**
2. **Sign up for Streamlit Cloud**
3. **Deploy your app**
4. **Share your public URL!**

Your app will be available at: `https://YOUR-APP-NAME.streamlit.app`
