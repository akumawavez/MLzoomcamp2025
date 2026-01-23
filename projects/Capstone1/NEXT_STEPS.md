# Next Steps - Retail Demand Forecasting Project

## ✅ Completed
- Project structure created
- Data files extracted and placed in `data/raw/`
- Data loading functions updated to handle column mapping (unit_sales → sales, item_nbr → family)
- All notebooks created and ready

## 🚀 What to Do Next

### Step 1: Run Exploratory Data Analysis
Start with the EDA notebook to understand your data:

```bash
jupyter notebook notebooks/01_eda.ipynb
```

**What it does:**
- Loads and explores the dataset structure
- Analyzes sales patterns, promotions, and holidays
- Identifies top 20 items and top 5 stores for modeling
- Creates visualizations

**Expected output:**
- Data quality report
- Selected subset: Top 20 items × Top 5 stores = 100 time series

### Step 2: Data Preparation
After EDA, prepare the data for modeling:

```bash
jupyter notebook notebooks/02_data_preparation.ipynb
```

**What it does:**
- Filters to selected subset (top items × stores)
- Handles missing values and outliers
- Creates time series structure
- Engineers covariates (past and future)
- Splits into train/validation/test sets
- Converts to Darts TimeSeries format
- Saves processed data to `data/processed/`

**Note:** This notebook was deleted earlier. You may need to recreate it or run the preprocessing steps manually.

### Step 3: Baseline Models
Establish performance benchmarks:

```bash
jupyter notebook notebooks/03_baseline_models.ipynb
```

**What it does:**
- Implements naive forecasting methods
- Evaluates on validation set
- Establishes baseline metrics (MAPE, sMAPE, MAE)

### Step 4: Train Darts Models
Train advanced forecasting models:

```bash
jupyter notebook notebooks/04_darts_models.ipynb
```

**What it does:**
- Trains TFT (Temporal Fusion Transformer) models
- Trains LightGBM models
- Evaluates model performance
- Saves trained models to `models/`

**Note:** Start with a small subset (5-10 series) for testing, then scale up.

### Step 5: Backtesting
Evaluate models with rolling-origin cross-validation:

```bash
jupyter notebook notebooks/05_backtesting.ipynb
```

**What it does:**
- Implements rolling-origin backtesting
- Evaluates across multiple time splits
- Aggregates metrics across all series

### Step 6: Covariate Ablation Study
Compare models with/without covariates:

```bash
jupyter notebook notebooks/06_covariate_ablation.ipynb
```

**What it does:**
- Trains models with different covariate configurations
- Quantifies value of promotions, holidays, and engineered features
- Creates comparison visualizations

### Step 7: Probabilistic Forecasts
Generate prediction intervals:

```bash
jupyter notebook notebooks/07_probabilistic_forecasts.ipynb
```

**What it does:**
- Generates probabilistic forecasts (P10, P50, P90)
- Evaluates calibration
- Visualizes prediction intervals

### Step 8: Causal Impact Analysis (Optional)
Analyze promo campaign interventions:

```bash
jupyter notebook notebooks/08_causal_impact.ipynb
```

**What it does:**
- Identifies promo campaign interventions
- Estimates incremental sales vs counterfactual
- Calculates cumulative uplift

### Step 9: Deploy API (Optional)
If you want to serve forecasts via API:

```bash
# Install dependencies
pip install -r requirements.txt

# Start API server
uvicorn api.main:app --reload
```

Visit `http://localhost:8000/docs` for interactive API documentation.

## 📝 Important Notes

### Data Structure
The dataset uses:
- `unit_sales` → automatically renamed to `sales` in load functions
- `item_nbr` → joined with items.csv to get `family` column

### Memory Considerations
- The train.csv file is ~5GB, so loading it fully may require significant RAM
- Consider working with a subset initially
- Use `low_memory=False` for better performance (default)

### Performance Tips
1. **Start small**: Test with 5-10 series first
2. **Use GPU**: If available, TFT models can use GPU acceleration
3. **Reduce epochs**: Start with 5-10 epochs for faster iteration
4. **Parallel processing**: Darts supports parallel training for multiple series

## 🔧 Troubleshooting

### If notebooks fail to load data:
- Check that files are in `data/raw/`
- Verify column names match expected structure
- Try loading a small sample first: `df.head(1000)`

### If models take too long to train:
- Reduce number of series
- Reduce epochs
- Use simpler models (LightGBM) first
- Consider using a smaller date range

### If memory errors occur:
- Work with a smaller subset of data
- Use chunking for large files
- Close other applications

## 📚 Resources

- [Darts Documentation](https://unit8co.github.io/darts/)
- [Kaggle Competition](https://www.kaggle.com/c/store-sales-time-series-forecasting)
- Project README: See `README.md` for detailed documentation

## 🎯 Success Criteria

Your project should demonstrate:
1. ✅ Rolling-origin backtesting across multiple series
2. ✅ Clear improvement when using covariates (10-20% MAPE reduction)
3. ✅ Well-calibrated probabilistic forecasts
4. ✅ Comparison of at least 3-4 different models
5. ✅ Working API (if deploying)

Good luck with your capstone project! 🚀

