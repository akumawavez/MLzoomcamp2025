"""Data loading utilities for Kaggle Store Sales dataset."""

import os
import pandas as pd
from pathlib import Path
from typing import Dict, Optional

# Don't import kaggle at module level - it tries to authenticate on import
# We'll import it lazily only when needed
HAS_KAGGLE = None  # Will be checked when needed


def setup_kaggle_api(kaggle_username: Optional[str] = None, 
                     kaggle_key: Optional[str] = None):
    """
    Setup Kaggle API credentials.
    
    Args:
        kaggle_username: Kaggle username (optional, can use environment variable)
        kaggle_key: Kaggle API key (optional, can use environment variable)
    
    Returns:
        Configured KaggleApi instance
    """
    # Lazy import - only import when this function is called
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        raise ImportError("kaggle package not installed. Install with: pip install kaggle")
    
    api = KaggleApi()
    
    # Check if credentials exist in environment or home directory
    kaggle_dir = Path.home() / '.kaggle'
    if not kaggle_dir.exists() or not (kaggle_dir / 'kaggle.json').exists():
        if kaggle_username and kaggle_key:
            os.makedirs(kaggle_dir, exist_ok=True)
            with open(kaggle_dir / 'kaggle.json', 'w') as f:
                import json
                json.dump({
                    'username': kaggle_username,
                    'key': kaggle_key
                }, f)
            os.chmod(kaggle_dir / 'kaggle.json', 0o600)
    
    try:
        api.authenticate()
    except Exception as e:
        raise RuntimeError(f"Failed to authenticate with Kaggle API: {e}. "
                          f"Please set up your Kaggle credentials. "
                          f"See: https://github.com/Kaggle/kaggle-api#api-credentials")
    
    return api


def download_kaggle_dataset(dataset_name: str = 'favorita/store-sales-time-series-forecasting',
                           data_dir: str = 'data/raw',
                           force: bool = False) -> None:
    """
    Download Kaggle dataset to specified directory.
    
    Args:
        dataset_name: Kaggle dataset identifier (username/dataset-name)
        data_dir: Directory to save the dataset
        force: Whether to force re-download if files exist
    
    Note: This function requires Kaggle API credentials to be set up.
    See: https://github.com/Kaggle/kaggle-api#api-credentials
    """
    api = setup_kaggle_api()
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)
    
    # Check if files already exist
    if not force and any(data_path.glob('*.csv')):
        print(f"Dataset files already exist in {data_dir}. Use force=True to re-download.")
        return
    
    print(f"Downloading dataset {dataset_name} to {data_dir}...")
    api.dataset_download_files(dataset_name, path=data_dir, unzip=True)
    print("Download complete!")


def load_train_data(data_dir: str = 'data/raw', low_memory: bool = False, 
                   join_items: bool = True) -> pd.DataFrame:
    """
    Load training data from CSV.
    
    Args:
        data_dir: Directory containing the dataset files
        low_memory: Use low_memory mode for large files (slower but uses less memory)
        join_items: Whether to join with items.csv to get 'family' column
    
    Returns:
        Training dataframe with columns: id, date, store_nbr, family, sales, onpromotion
    """
    file_path = Path(data_dir) / 'train.csv'
    if not file_path.exists():
        raise FileNotFoundError(f"train.csv not found in {data_dir}. Please download the dataset first.")
    
    # For large files, use low_memory=False to avoid dtype warnings and memory issues
    df = pd.read_csv(file_path, low_memory=low_memory)
    df['date'] = pd.to_datetime(df['date'])
    
    # Rename unit_sales to sales
    if 'unit_sales' in df.columns:
        df = df.rename(columns={'unit_sales': 'sales'})
    
    # Join with items to get family column
    if join_items and 'item_nbr' in df.columns:
        items_df = load_items_data(data_dir)
        if not items_df.empty and 'item_nbr' in items_df.columns:
            df = df.merge(items_df[['item_nbr', 'family']], on='item_nbr', how='left')
            # Drop item_nbr if family was successfully joined
            if 'family' in df.columns:
                df = df.drop(columns=['item_nbr'], errors='ignore')
    
    return df


def load_test_data(data_dir: str = 'data/raw', low_memory: bool = False,
                  join_items: bool = True) -> pd.DataFrame:
    """
    Load test data from CSV.
    
    Args:
        data_dir: Directory containing the dataset files
        low_memory: Use low_memory mode for large files (slower but uses less memory)
        join_items: Whether to join with items.csv to get 'family' column
    
    Returns:
        Test dataframe with family column if join_items=True
    """
    file_path = Path(data_dir) / 'test.csv'
    if not file_path.exists():
        raise FileNotFoundError(f"test.csv not found in {data_dir}. Please download the dataset first.")
    
    df = pd.read_csv(file_path, low_memory=low_memory)
    df['date'] = pd.to_datetime(df['date'])
    
    # Join with items to get family column
    if join_items and 'item_nbr' in df.columns:
        items_df = load_items_data(data_dir)
        if not items_df.empty and 'item_nbr' in items_df.columns:
            df = df.merge(items_df[['item_nbr', 'family']], on='item_nbr', how='left')
    
    return df


def load_stores_data(data_dir: str = 'data/raw') -> pd.DataFrame:
    """
    Load stores metadata from CSV.
    
    Args:
        data_dir: Directory containing the dataset files
    
    Returns:
        Stores dataframe
    """
    file_path = Path(data_dir) / 'stores.csv'
    if not file_path.exists():
        raise FileNotFoundError(f"stores.csv not found in {data_dir}. Please download the dataset first.")
    
    return pd.read_csv(file_path)


def load_oil_data(data_dir: str = 'data/raw') -> pd.DataFrame:
    """
    Load oil price data from CSV.
    
    Args:
        data_dir: Directory containing the dataset files
    
    Returns:
        Oil price dataframe
    """
    file_path = Path(data_dir) / 'oil.csv'
    if not file_path.exists():
        print(f"Warning: oil.csv not found in {data_dir}. Returning empty dataframe.")
        return pd.DataFrame()
    
    df = pd.read_csv(file_path)
    df['date'] = pd.to_datetime(df['date'])
    return df


def load_transactions_data(data_dir: str = 'data/raw') -> pd.DataFrame:
    """
    Load transactions data from CSV.
    
    Args:
        data_dir: Directory containing the dataset files
    
    Returns:
        Transactions dataframe
    """
    file_path = Path(data_dir) / 'transactions.csv'
    if not file_path.exists():
        print(f"Warning: transactions.csv not found in {data_dir}. Returning empty dataframe.")
        return pd.DataFrame()
    
    df = pd.read_csv(file_path)
    df['date'] = pd.to_datetime(df['date'])
    return df


def load_holidays_data(data_dir: str = 'data/raw') -> pd.DataFrame:
    """
    Load holidays and events data from CSV.
    
    Args:
        data_dir: Directory containing the dataset files
    
    Returns:
        Holidays dataframe
    """
    file_path = Path(data_dir) / 'holidays_events.csv'
    if not file_path.exists():
        raise FileNotFoundError(f"holidays_events.csv not found in {data_dir}. Please download the dataset first.")
    
    df = pd.read_csv(file_path)
    df['date'] = pd.to_datetime(df['date'])
    return df


def load_items_data(data_dir: str = 'data/raw') -> pd.DataFrame:
    """
    Load items metadata from CSV.
    
    Args:
        data_dir: Directory containing the dataset files
    
    Returns:
        Items dataframe
    """
    file_path = Path(data_dir) / 'items.csv'
    if not file_path.exists():
        print(f"Warning: items.csv not found in {data_dir}. Returning empty dataframe.")
        return pd.DataFrame()
    
    return pd.read_csv(file_path)


def load_all_data(data_dir: str = 'data/raw') -> Dict[str, pd.DataFrame]:
    """
    Load all dataset files into a dictionary.
    
    Args:
        data_dir: Directory containing the dataset files
    
    Returns:
        Dictionary with keys: 'train', 'test', 'stores', 'items', 'oil', 'transactions', 'holidays'
    """
    data = {
        'train': load_train_data(data_dir),
        'test': load_test_data(data_dir),
        'stores': load_stores_data(data_dir),
        'items': load_items_data(data_dir),
        'oil': load_oil_data(data_dir),
        'transactions': load_transactions_data(data_dir),
        'holidays': load_holidays_data(data_dir)
    }
    
    return data


if __name__ == '__main__':
    # Example usage
    # download_kaggle_dataset()
    # data = load_all_data()
    # print("Data loaded successfully!")
    # print(f"Train shape: {data['train'].shape}")
    # print(f"Test shape: {data['test'].shape}")
    pass

