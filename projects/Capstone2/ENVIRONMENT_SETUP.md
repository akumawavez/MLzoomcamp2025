# Virtual Environment Setup

## Virtual Environment: `marine`

Created using `uv` package manager.

## Setup Instructions

### 1. Create Virtual Environment
```bash
uv venv marine
```

### 2. Activate Virtual Environment

**Windows (PowerShell):**
```powershell
.\marine\Scripts\activate
```

**Windows (Command Prompt):**
```cmd
marine\Scripts\activate.bat
```

**Linux/Mac:**
```bash
source marine/bin/activate
```

### 3. Install Dependencies

**Using uv (recommended):**
```bash
# Set link mode for OneDrive compatibility
$env:UV_LINK_MODE='copy'  # PowerShell
export UV_LINK_MODE=copy   # Linux/Mac

# Install all packages
uv pip install --python .\marine\Scripts\python.exe -r requirements.txt
```

**Note:** If you encounter issues with `pydeck` (streamlit's optional map dependency) due to OneDrive hardlink limitations, streamlit will work without it. Maps functionality will be unavailable, but all other streamlit features work fine.

### 4. Verify Installation

```bash
python -c "import pandas, numpy, matplotlib, seaborn, scipy, sklearn, xgboost, lightgbm, fastapi, streamlit, jupyter; print('All packages installed!')"
```

## Installed Packages

### Core Dependencies
- **pandas** >= 2.0.0 - Data manipulation
- **numpy** >= 1.24.0 - Numerical computing
- **matplotlib** >= 3.7.0 - Plotting
- **seaborn** >= 0.12.0 - Statistical visualization
- **plotly** >= 5.14.0 - Interactive visualizations
- **scipy** >= 1.10.0 - Scientific computing

### Machine Learning
- **scikit-learn** >= 1.3.0 - ML algorithms
- **xgboost** >= 2.0.0 - Gradient boosting
- **lightgbm** >= 4.0.0 - Lightweight gradient boosting

### API & Web
- **fastapi** >= 0.100.0 - API framework
- **uvicorn** >= 0.23.0 - ASGI server
- **pydantic** >= 2.0.0 - Data validation
- **streamlit** >= 1.25.0 - Dashboard framework

### Development
- **jupyter** >= 1.0.0 - Notebook environment
- **ipykernel** >= 6.25.0 - Jupyter kernel
- **notebook** >= 7.0.0 - Jupyter notebook server

### Utilities
- **python-dotenv** >= 1.0.0 - Environment variables

## Troubleshooting

### OneDrive Hardlink Issues
If you see errors about hardlinks when installing packages in OneDrive-synced folders:
1. Set `UV_LINK_MODE=copy` environment variable
2. Or use `--link-mode=copy` flag with uv commands

### Missing pydeck
If `pydeck` fails to install (OneDrive issue), streamlit will still work. Only map visualizations will be unavailable. To install pydeck later:
```bash
# Try with regular pip (may work better with OneDrive)
pip install pydeck
```

### No pip module
The `uv`-created virtual environment doesn't include pip by default. Use `uv pip` commands instead:
```bash
uv pip install <package>
uv pip list
uv pip freeze
```

## Using the Environment

### Run Jupyter Notebooks
```bash
# Activate environment first
.\marine\Scripts\activate

# Start Jupyter
jupyter notebook
```

### Run Python Scripts
```bash
# Activate environment first
.\marine\Scripts\activate

# Run script
python src/data_preprocessing.py
```

### Run Streamlit App
```bash
# Activate environment first
.\marine\Scripts\activate

# Run streamlit app
streamlit run streamlit_app/app.py
```

### Run FastAPI
```bash
# Activate environment first
.\marine\Scripts\activate

# Run FastAPI
uvicorn api.main:app --reload
```

## Deactivate Environment

```bash
deactivate
```
