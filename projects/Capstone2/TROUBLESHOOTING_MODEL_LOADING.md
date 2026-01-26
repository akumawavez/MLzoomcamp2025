# Troubleshooting Model Loading in Streamlit

## Issue: "Model Not Available" Error

If you see the error "Model Not Available" in the Model Inference page, follow these steps:

### 1. Verify Model Files Exist Locally

Check that the model files are in your repository:
```bash
ls models/best_model.joblib
ls models/feature_names.joblib
```

### 2. Verify Files are Committed to Git

Model files must be committed to Git for Streamlit Cloud:
```bash
git ls-files models/*.joblib
```

You should see:
- `models/best_model.joblib`
- `models/feature_names.joblib`

If files are missing, add them:
```bash
git add models/*.joblib
git commit -m "Add model files for deployment"
git push
```

### 3. Check .gitignore Configuration

Ensure `.gitignore` allows model files:
```
# Allow specific model files for deployment
!models/*.joblib
!models/*.pkl
```

### 4. Verify Streamlit Cloud Deployment

After pushing to GitHub:
1. Go to your Streamlit Cloud dashboard
2. Check the deployment logs for any errors
3. Verify the repository structure matches your local setup

### 5. Check Error Details

Click "Error Details" in the Streamlit app to see:
- Which paths were checked
- Current working directory
- Project root path
- Full traceback

### 6. Common Issues

**Issue**: Files exist locally but not in Streamlit Cloud
- **Solution**: Ensure files are committed and pushed to GitHub

**Issue**: Path resolution fails
- **Solution**: The app checks multiple paths automatically. Check error details for which paths were tried.

**Issue**: Model files too large
- **Solution**: Streamlit Cloud has size limits. Consider using Git LFS for large files or hosting models externally.

### 7. Testing Locally

Test the app locally before deploying:
```bash
streamlit run streamlit_app/app.py
```

If it works locally but not in Streamlit Cloud, the issue is likely:
- Files not committed to Git
- Different working directory in Streamlit Cloud
- Path resolution differences

### 8. Alternative: External Model Storage

If model files are too large for Git, consider:
- Hosting models on S3/Google Cloud Storage
- Using Streamlit Secrets for model URLs
- Loading models from external URLs at runtime

## Quick Checklist

- [ ] Model files exist in `models/` directory
- [ ] Files are tracked in Git (`git ls-files models/*.joblib`)
- [ ] `.gitignore` allows `!models/*.joblib`
- [ ] Files are committed and pushed to GitHub
- [ ] Streamlit Cloud deployment is up to date
- [ ] Check error details for specific path issues
