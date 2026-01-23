---
name: Container Dwell-Time Predictor
overview: "Build an end-to-end ML system to predict container dwelling time from terminal event logs, meeting all ML Zoomcamp evaluation criteria: comprehensive EDA, multiple models with hyperparameter tuning, training scripts, FastAPI deployment, containerization, and cloud deployment."
todos:
  - id: data_preprocessing
    content: Create data preprocessing module to load, clean, and calculate dwelling time from event logs
    status: pending
  - id: eda_notebook
    content: Build comprehensive EDA notebook analyzing data distribution, activity patterns, and temporal trends
    status: pending
    dependencies:
      - data_preprocessing
  - id: feature_engineering
    content: ""
    status: pending
    dependencies:
      - data_preprocessing
  - id: model_training
    content: Train multiple models (linear + tree-based) with hyperparameter tuning, compare performance, and save best models
    status: pending
    dependencies:
      - feature_engineering
  - id: export_training_script
    content: Export model training logic from notebook to standalone train.py script with command-line arguments
    status: pending
    dependencies:
      - model_training
  - id: fastapi_service
    content: Build FastAPI service with /predict endpoints, request/response schemas, and model loading logic
    status: pending
    dependencies:
      - export_training_script
  - id: streamlit_eda
    content: Create Streamlit EDA page with interactive visualizations, statistics, and data exploration tools
    status: pending
    dependencies:
      - eda_notebook
  - id: streamlit_inference
    content: Build Streamlit inference page with input forms, real-time predictions, and batch upload capability
    status: pending
    dependencies:
      - fastapi_service
  - id: streamlit_analytics
    content: Develop Streamlit KPIs & Analytics page with model performance metrics, trends, and feature importance
    status: pending
    dependencies:
      - model_training
  - id: containerization
    content: Create Dockerfile for FastAPI service, test build and run locally, document Docker commands in README
    status: pending
    dependencies:
      - fastapi_service
  - id: cloud_deployment
    content: Deploy to cloud (AWS Lambda/Azure Functions/Cloud Run) with deployment code, test endpoints, and document live URL
    status: pending
    dependencies:
      - containerization
  - id: readme_documentation
    content: Create comprehensive README with problem description (2pts), reproducibility instructions (1pt), virtual env setup (2pts), Docker instructions (2pts), and cloud deployment guide (2pts)
    status: pending
    dependencies:
      - cloud_deployment
---

# Container Dwell-Time Predictor - Complete ML Pipeline

## Project Overview

Build a production-ready ML system to predict container dwelling time from terminal event logs, with both regression (dwell time) and classification (long-stay risk) outputs. This project meets all ML Zoomcamp evaluation criteria (16/16 points).

## Architecture

```mermaid
flowchart TD
    A[Raw Event Logs CSV] --> B[Data Preprocessing]
    B --> C[Feature Engineering]
    C --> D[Model Training]
    D --> E[Model Artifacts]
    E --> F[FastAPI Service]
    E --> G[Streamlit App]
    F --> H[Cloud Deployment]
    G --> J[EDA Dashboard]
    G --> K[Inference Interface]
    G --> L[KPIs & Analytics]
```

## Implementation Plan

### Phase 1: Data Exploration & Preprocessing

**Files to create:**

- `notebooks/01_eda.ipynb` - Exploratory data analysis
- `src/data_preprocessing.py` - Data cleaning and transformation utilities
- `src/feature_engineering.py` - Feature creation functions

**Tasks (Extensive EDA - 2 points):**

1. Load and explore the event log data structure
2. Calculate dwelling time per container (from first event to TRUCK_OUT or last event)
3. **Data quality analysis:**

   - Missing values analysis and handling
   - Outlier detection and treatment
   - Data type validation

4. **Target variable analysis:**

   - Distribution of dwell time (histograms, box plots)
   - Statistical summary (min, max, mean, median, percentiles)
   - Identify long-stay threshold from distribution

5. **Feature analysis:**

   - Activity type frequencies and patterns
   - Temporal patterns (day of week, hour, month effects)
   - Activity sequence analysis
   - Position/role analysis

6. **Advanced visualizations:**

   - Correlation heatmaps
   - Time series plots
   - Activity flow diagrams
   - Feature importance from initial models

### Phase 2: Advanced Feature Engineering

**File:** `src/feature_engineering.py`

**Features to create:**

- **Temporal features:** Day of week, hour, month, season, time since first event
- **Activity sequence features:** 
  - Count of each activity type
  - Time between key activities (BAPLIE→VESSEL_ATB, DISCHARGE→STACK, etc.)
  - Presence/absence of flags (QUARANTINE_FLAG, CUSTOMS_DEL, etc.)
- **Aggregated features:**
  - Total number of activities
  - Duration of quarantine (if applicable)
  - Time in customs clearance
- **Position-based features:** One-hot encoding of position types
- **Container metadata:** Extract container type, date from Case_ID if possible

### Phase 3: Model Development

**Files to create:**

- `notebooks/02_modeling.ipynb` - Model experimentation and comparison
- `src/train.py` - **Training script (exported from notebook - 1 point)**
  - Standalone script that can be run independently
  - Loads data, applies preprocessing, trains models, saves artifacts
  - Command-line arguments for configuration
- `src/models.py` - Model definitions and utilities
- `src/evaluate.py` - Model evaluation utilities

**Approach (Multiple Models with Parameter Tuning - 3 points):**

1. **Train Multiple Model Types:**

   - **Linear models:** Linear Regression, Ridge, Lasso
   - **Tree-based models:** Random Forest, XGBoost, LightGBM, Gradient Boosting
   - **Neural Networks (optional):** MLP with different architectures

2. **Hyperparameter Tuning:**

   - Use GridSearchCV or RandomizedSearchCV
   - Tune key parameters:
     - Tree models: n_estimators, max_depth, learning_rate, subsample
     - Linear models: alpha, regularization strength
     - Neural networks: learning_rate, dropout_rate, hidden_layer_sizes

3. **Model Evaluation:**

   - **Regression:** RMSE, MAE, R², cross-validation scores
   - **Classification:** Precision, Recall, F1, ROC-AUC, confusion matrix
   - Compare all models and select best performers

4. **Feature Importance Analysis:**

   - SHAP values or permutation importance
   - Visualize top contributing features

5. **Model Persistence:**

   - Save best models using joblib/pickle
   - Save preprocessing pipelines (StandardScaler, encoders, etc.)
   - Version model artifacts

### Phase 4: FastAPI Deployment

**Files to create:**

- `api/main.py` - FastAPI application
- `api/schemas.py` - Pydantic models for request/response
- `api/predict.py` - Prediction logic
- `api/Dockerfile` - Container image
- `requirements.txt` - Python dependencies

**API Endpoints:**

- `POST /predict` - Single prediction
- `POST /predict/batch` - Batch predictions
- `GET /health` - Health check
- `GET /model/info` - Model metadata

**Response format:**

```json
{
  "dwell_time_prediction": 5.2,
  "dwell_time_unit": "days",
  "risk_of_long_stay": true,
  "risk_probability": 0.85,
  "confidence": "high"
}
```

### Phase 5: Streamlit Application

**Files to create:**

- `streamlit_app/app.py` - Main Streamlit application
- `streamlit_app/pages/1_EDA.py` - EDA dashboard
- `streamlit_app/pages/2_Model_Inference.py` - Inference interface
- `streamlit_app/pages/3_KPIs_Analytics.py` - Analytics dashboard

**Features:**

1. **EDA Page:**

   - Data overview and statistics
   - Distribution plots (dwell time, activities)
   - Temporal analysis (dwell time by day/month)
   - Activity sequence visualization
   - Correlation heatmaps

2. **Inference Page:**

   - Input form for container event data
   - Real-time predictions
   - Batch upload (CSV)
   - Prediction history

3. **KPIs & Analytics Page:**

   - Average dwell time trends
   - Long-stay risk rate
   - Model performance metrics
   - Feature importance visualization

### Phase 6: Containerization (2 points)

**Files to create:**

- `api/Dockerfile` - Production Docker image for FastAPI service
  - Multi-stage build for optimization
  - Install dependencies from requirements.txt
  - Copy model artifacts and application code
  - Expose port 8000
  - Health check endpoint

**Docker Commands:**

- Build: `docker build -t container-dwell-predictor:latest -f api/Dockerfile .`
- Run: `docker run -p 8000:8000 container-dwell-predictor:latest`
- Test: `curl http://localhost:8000/health`

### Phase 7: Cloud Deployment (2 points)

**Serverless Deployment (AWS Lambda/Azure Functions):**

- `deployment/serverless/lambda_handler.py` - Lambda function wrapper
- `deployment/serverless/serverless.yml` - Serverless framework configuration
- `deployment/serverless/Dockerfile` - Lambda-compatible container
- Model artifacts stored in S3/Azure Blob Storage
- **Deployment documentation with code examples**
- **Deployed URL for testing** (or screenshot/video of deployment)

**Alternative: Cloud Run / App Service:**

- Deploy Docker container to cloud platform
- Provide deployment scripts and configuration
- Document the live endpoint URL

### Phase 8: Documentation & Reproducibility (5 points)

**README.md Requirements:**

1. **Problem Description (2 points):**

   - Clear explanation of the container dwell-time prediction problem
   - Business context and use cases
   - How the solution will be used in practice

2. **Reproducibility (1 point):**

   - Data is committed in repository (or clear download instructions)
   - Step-by-step instructions to run notebooks
   - Instructions to execute training script
   - Ensure all scripts run without errors

3. **Dependency Management (2 points):**

   - `requirements.txt` with all dependencies and versions
   - Instructions for creating virtual environment:
     ```bash
     python -m venv venv
     source venv/bin/activate  # or venv\Scripts\activate on Windows
     pip install -r requirements.txt
     ```

   - Clear installation steps in README

4. **Containerization Instructions (2 points):**

   - How to build the Docker image
   - How to run the containerized application
   - Example commands and expected outputs

5. **Cloud Deployment Documentation (2 points):**

   - Code examples for deployment
   - Step-by-step deployment guide
   - Live URL or screenshot/video of deployed service

**Additional files:**

- `docker-compose.yml` - Local development setup (optional)
- `.env.example` - Environment variables template
- `.gitignore` - Exclude models/, venv/, **pycache**, etc.

## Project Structure

```
Capstone2/
├── data/
│   ├── container_terminal_dwelling_time.csv
│   └── sample_data.csv
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_modeling.ipynb
├── src/
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── train.py
│   ├── models.py
│   └── evaluate.py
├── api/
│   ├── main.py
│   ├── schemas.py
│   ├── predict.py
│   └── Dockerfile
├── streamlit_app/
│   ├── app.py
│   └── pages/
│       ├── 1_EDA.py
│       ├── 2_Model_Inference.py
│       └── 3_KPIs_Analytics.py
├── deployment/
│   └── serverless/
│       ├── lambda_handler.py
│       ├── serverless.yml
│       └── Dockerfile
├── models/  # Model artifacts (gitignored)
├── requirements.txt
├── docker-compose.yml
├── .env.example
└── README.md
```

## Key Dependencies

- **Data Processing:** pandas, numpy
- **ML Models:** scikit-learn, xgboost, lightgbm
- **API:** fastapi, uvicorn, pydantic
- **Dashboard:** streamlit, plotly, matplotlib, seaborn
- **Deployment:** docker, serverless framework
- **Model Tuning:** scikit-learn (GridSearchCV, RandomizedSearchCV)

## Evaluation Criteria Checklist (16/16 points)

- [x] **Problem description (2 points):** README with clear problem context
- [x] **EDA (2 points):** Extensive EDA with target analysis, feature importance
- [x] **Model training (3 points):** Multiple models (linear + tree-based) with hyperparameter tuning
- [x] **Export to script (1 point):** `src/train.py` exported from notebook
- [x] **Reproducibility (1 point):** Data in repo, runnable notebooks and scripts
- [x] **Model deployment (1 point):** FastAPI service deployed
- [x] **Dependency management (2 points):** requirements.txt + virtual env instructions
- [x] **Containerization (2 points):** Dockerfile + build/run instructions in README
- [x] **Cloud deployment (2 points):** Deployment code + live URL/screenshot