# Retail Demand Forecasting with Covariates

End-to-end time series forecasting project for retail demand using the Kaggle Store Sales dataset (Corporación Favorita). This project demonstrates advanced time series techniques using the Darts library, including past/future covariates, rolling-origin backtesting, probabilistic forecasting, and covariate ablation studies.

## Project Overview

This project forecasts daily sales per store-item combination using:
- Historical sales data
- Promotions (past and future covariates)
- Holiday calendar (future covariates)
- Engineered features (lagged values, rolling statistics)

### Key Features

- **Multiple Models**: N-BEATS, TFT (Temporal Fusion Transformer), LightGBM
- **Covariate Support**: Past covariates (historical promotions, lagged features) and future covariates (holidays, known promotions)
- **Rolling-Origin Backtesting**: Robust evaluation across multiple time splits
- **Probabilistic Forecasts**: Prediction intervals (P10, P50, P90) with calibration analysis
- **Covariate Ablation**: Quantify the value of different covariate types
- **Optional Causal Impact**: Analyze promo campaign interventions

## Dataset

**Source**: [Kaggle Store Sales – Time Series Forecasting](https://www.kaggle.com/c/store-sales-time-series-forecasting)

The dataset contains:
- Daily sales data for multiple stores and item families
- Promotion flags
- Holiday calendar
- Store metadata

**Subset Used**: Top 20 items × Top 5 stores = 100 time series (for manageable scope)

## Project Structure

```
Capstone1/
├── data/
│   ├── raw/              # Original Kaggle dataset files
│   ├── processed/        # Cleaned and preprocessed data
│   └── external/         # External data (if needed)
├── notebooks/
│   ├── 01_eda.ipynb      # Exploratory data analysis
│   ├── 02_data_preparation.ipynb  # Data cleaning and feature engineering
│   ├── 03_baseline_models.ipynb   # Simple baseline models
│   ├── 04_darts_models.ipynb      # Darts models with covariates
│   ├── 05_backtesting.ipynb       # Rolling-origin evaluation
│   ├── 06_covariate_ablation.ipynb # With/without covariates comparison
│   ├── 07_probabilistic_forecasts.ipynb  # Prediction intervals
│   └── 08_causal_impact.ipynb     # Optional: Causal analysis
├── src/
│   ├── data/
│   │   ├── load_data.py      # Data loading utilities
│   │   └── preprocess.py      # Data preprocessing
│   ├── features/
│   │   └── engineering.py    # Feature engineering for covariates
│   ├── models/
│   │   ├── train.py          # Model training pipeline
│   │   └── evaluate.py       # Evaluation metrics and backtesting
│   └── utils/
│       └── helpers.py         # Utility functions
├── models/               # Saved trained models
├── api/
│   ├── main.py          # FastAPI application
│   └── schemas.py       # Pydantic schemas for API
├── tests/               # Unit tests
├── requirements.txt    # Python dependencies
├── Dockerfile          # Containerization
└── README.md           # This file
```

## Installation

### Prerequisites

- Python 3.10+
- Kaggle API credentials (for downloading dataset)

### Setup

1. Clone the repository and navigate to the project directory:
```bash
cd projects/Capstone1
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Set up Kaggle API (optional, for automatic dataset download):
   - Create a Kaggle account and download API credentials
   - Place `kaggle.json` in `~/.kaggle/` directory
   - Or manually download the dataset from [Kaggle](https://www.kaggle.com/c/store-sales-time-series-forecasting/data)

5. Download the dataset:
   - Option 1: Use the Kaggle API (if configured):
   ```python
   from src.data.load_data import download_kaggle_dataset
   download_kaggle_dataset()
   ```
   - Option 2: Manually download from Kaggle and place files in `data/raw/`

## Usage

### 1. Exploratory Data Analysis

Run the EDA notebook to explore the dataset:
```bash
jupyter notebook notebooks/01_eda.ipynb
```

This notebook:
- Loads and explores the dataset
- Identifies top items and stores
- Analyzes sales patterns, promotions, and holidays
- Creates visualizations

### 2. Data Preparation

Run the data preparation notebook:
```bash
jupyter notebook notebooks/02_data_preparation.ipynb
```

This notebook:
- Filters to selected subset (top items × stores)
- Handles missing values and outliers
- Creates time series structure
- Engineers covariates (past and future)
- Splits into train/validation/test sets
- Converts to Darts TimeSeries format

### 3. Baseline Models

Establish baseline performance:
```bash
jupyter notebook notebooks/03_baseline_models.ipynb
```

### 4. Train Darts Models

Train multiple forecasting models:
```bash
jupyter notebook notebooks/04_darts_models.ipynb
```

Models trained:
- **TFT (Temporal Fusion Transformer)**: Best for handling covariates
- **LightGBM**: Fast tree-based model
- **N-BEATS**: Neural baseline (optional)

### 5. Backtesting

Evaluate models with rolling-origin cross-validation:
```bash
jupyter notebook notebooks/05_backtesting.ipynb
```

### 6. Covariate Ablation

Compare models with/without different covariate types:
```bash
jupyter notebook notebooks/06_covariate_ablation.ipynb
```

### 7. Probabilistic Forecasts

Generate prediction intervals and evaluate calibration:
```bash
jupyter notebook notebooks/07_probabilistic_forecasts.ipynb
```

### 8. Causal Impact (Optional)

Analyze promo campaign interventions:
```bash
jupyter notebook notebooks/08_causal_impact.ipynb
```

## API Deployment

### Local Development

Start the FastAPI server:
```bash
uvicorn api.main:app --reload
```

The API will be available at `http://localhost:8000`

### Docker Deployment

Build the Docker image:
```bash
docker build -t retail-forecast-api .
```

Run the container:
```bash
docker run -p 8000:8000 retail-forecast-api
```

### API Endpoints

- `GET /health`: Health check
- `POST /predict`: Single forecast
- `POST /predict/batch`: Batch forecasts

See `http://localhost:8000/docs` for interactive API documentation.

### Example API Request

```python
import requests

# Single forecast
response = requests.post(
    "http://localhost:8000/predict",
    json={
        "store_nbr": 1,
        "family": "GROCERY I",
        "forecast_horizon": 7,
        "include_intervals": True
    }
)

print(response.json())
```

## Key Results

### Model Performance

- **TFT with Full Covariates**: Best overall performance
- **LightGBM**: Fast and competitive, good baseline
- **Baseline Models**: Naive and seasonal naive for comparison

### Covariate Value

- Promotions: ~10-15% MAPE improvement
- Holidays: ~5-10% MAPE improvement
- Combined: ~15-25% MAPE improvement vs no covariates

### Probabilistic Forecasts

- Well-calibrated prediction intervals
- Coverage close to expected (e.g., 90% interval contains ~90% of actuals)

## Technical Details

### Past Covariates

- Lagged sales (1, 7, 14, 30 days)
- Rolling statistics (mean, std, min, max)
- Historical promotion flags

### Future Covariates

- Calendar features (temporal encoding)
- Holiday calendar
- Known future promotions

### Evaluation Metrics

- **MAPE**: Mean Absolute Percentage Error
- **sMAPE**: Symmetric Mean Absolute Percentage Error
- **MAE**: Mean Absolute Error
- **RMSE**: Root Mean Squared Error

## Future Improvements

- Scale to all stores and items (not just subset)
- Hyperparameter tuning for best models
- Ensemble methods
- Real-time model retraining
- Additional external data (weather, economic indicators)

## References

- [Darts Documentation](https://unit8co.github.io/darts/)
- [Kaggle Competition](https://www.kaggle.com/c/store-sales-time-series-forecasting)
- [TFT Paper](https://arxiv.org/abs/1912.09363)

## License

This project is part of the ML Zoomcamp 2025 course.

## Author

Capstone Project - Retail Demand Forecasting with Covariates

