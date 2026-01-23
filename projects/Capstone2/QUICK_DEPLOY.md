# Quick Start: Deploy to Streamlit Cloud

## 🚀 Fastest Way to Deploy (5 minutes)

### Step 1: Prepare Requirements File

Your `requirements.txt` should be in the **root** of your repository. For Streamlit Cloud, you can use a streamlined version without Jupyter notebooks:

**Option A**: Use the existing `requirements.txt` (it will work, but includes unnecessary Jupyter dependencies)

**Option B**: Create a streamlined `requirements.txt` for deployment (recommended):

```txt
streamlit>=1.25.0
pandas>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
seaborn>=0.12.0
plotly>=5.14.0
scikit-learn>=1.3.0
joblib>=1.3.0
xgboost>=2.0.0
lightgbm>=4.0.0
requests>=2.31.0
python-dotenv>=1.0.0
```

### Step 2: Push to GitHub

```bash
# If not already a git repository
git init
git add .
git commit -m "Ready for Streamlit Cloud deployment"

# Create repository on GitHub, then:
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git branch -M main
git push -u origin main
```

**Important**: Repository must be **Public** for free Streamlit Cloud tier.

### Step 3: Deploy on Streamlit Cloud

1. Go to **[share.streamlit.io](https://share.streamlit.io)**
2. Sign in with GitHub
3. Click **"New app"**
4. Fill in:
   - **Repository**: Your repository name
   - **Branch**: `main`
   - **Main file path**: `streamlit_app/app.py` ⚠️ **Important!**
   - **App URL**: Choose a name (e.g., `container-dwell-time`)
5. Click **"Deploy"**

### Step 4: Handle Data Files

**For small files** (< 100MB):
- Commit `data/sample_data.csv` to GitHub
- It will be available in the deployed app

**For model files**:
- If models exist, commit them to GitHub (update `.gitignore` if needed)
- Or use Streamlit Secrets to point to cloud storage

### Step 5: Configure API (if needed)

If your app uses the FastAPI backend:

1. Deploy API separately (Railway, Render, etc.)
2. In Streamlit Cloud → Settings → Secrets, add:
   ```toml
   [api]
   url = "https://your-api-url.com"
   ```
3. Update your code to use: `st.secrets.get("api", {}).get("url", "http://localhost:8000")`

## ✅ Your App Will Be Live At:

`https://YOUR-APP-NAME.streamlit.app`

## 🔄 Auto-Deployment

Every time you push to GitHub, Streamlit Cloud automatically redeploys your app!

## 📝 Important Notes

1. **File Paths**: Your current code uses `Path(__file__).parent.parent.parent` which works in cloud
2. **Data Files**: Make sure `data/sample_data.csv` is committed to GitHub
3. **Model Files**: If you have models, either commit them or use cloud storage
4. **API**: The FastAPI backend needs separate deployment (not included in Streamlit Cloud)

## 🆘 Need Help?

See `STREAMLIT_DEPLOYMENT.md` for detailed troubleshooting and advanced options.
