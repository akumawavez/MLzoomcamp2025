"""
Data preprocessing utilities for container terminal event logs.
Handles data loading, cleaning, and dwelling time calculation.
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Optional, Tuple
import warnings

warnings.filterwarnings('ignore')


def load_data(file_path: str, sample_size: Optional[int] = None) -> pd.DataFrame:
    """
    Load container terminal event log data.
    
    Args:
        file_path: Path to the CSV file
        sample_size: If provided, load only first N rows (for testing)
    
    Returns:
        DataFrame with event log data
    """
    print(f"Loading data from {file_path}...")
    
    if sample_size:
        df = pd.read_csv(file_path, sep=';', nrows=sample_size)
        print(f"Loaded {len(df)} rows (sample)")
    else:
        df = pd.read_csv(file_path, sep=';')
        print(f"Loaded {len(df)} rows")
    
    # Fix column name typo
    if 'Posision' in df.columns:
        df.rename(columns={'Posision': 'Position'}, inplace=True)
    
    return df


def parse_timestamp(timestamp_str: str) -> Optional[datetime]:
    """
    Parse timestamp string with multiple possible formats.
    
    Formats handled:
    - '6/27/21 11.09' -> MM/DD/YY HH.MM
    - '07.02.2021 09:06' -> DD.MM.YYYY HH:MM
    - '07.06.2021 19:09' -> DD.MM.YYYY HH:MM
    
    Args:
        timestamp_str: Timestamp string in various formats
    
    Returns:
        Parsed datetime object or None if parsing fails
    """
    if pd.isna(timestamp_str):
        return None
    
    timestamp_str = str(timestamp_str).strip()
    
    # Try different formats
    formats = [
        '%m/%d/%y %H.%M',      # 6/27/21 11.09
        '%d.%m.%Y %H:%M',      # 07.02.2021 09:06
        '%m/%d/%y %H:%M',      # 6/27/21 11:09
        '%d.%m.%Y %H.%M',      # 07.02.2021 09.06
        '%Y-%m-%d %H:%M:%S',   # ISO format
        '%Y-%m-%d %H:%M',      # ISO format without seconds
    ]
    
    for fmt in formats:
        try:
            return datetime.strptime(timestamp_str, fmt)
        except ValueError:
            continue
    
    # If all formats fail, try pandas parser as fallback
    try:
        return pd.to_datetime(timestamp_str)
    except:
        print(f"Warning: Could not parse timestamp: {timestamp_str}")
        return None


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the event log data.
    
    Args:
        df: Raw event log DataFrame
    
    Returns:
        Cleaned DataFrame
    """
    df = df.copy()
    
    print("Cleaning data...")
    print(f"Initial shape: {df.shape}")
    
    # Parse timestamps
    print("Parsing timestamps...")
    df['Timestamp'] = df['Timestamp'].apply(parse_timestamp)
    
    # Remove rows with invalid timestamps
    initial_count = len(df)
    df = df[df['Timestamp'].notna()].copy()
    removed = initial_count - len(df)
    if removed > 0:
        print(f"Removed {removed} rows with invalid timestamps")
    
    # Sort by Case_ID and Timestamp
    df = df.sort_values(['Case_ID', 'Timestamp']).reset_index(drop=True)
    
    # Check for duplicate events (same Case_ID, Activity, Timestamp)
    duplicates = df.duplicated(subset=['Case_ID', 'Activity', 'Timestamp'], keep=False)
    if duplicates.any():
        print(f"Warning: Found {duplicates.sum()} duplicate events")
    
    print(f"Final shape: {df.shape}")
    
    return df


def calculate_dwell_time(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate dwelling time for each container.
    
    Dwelling time is calculated from first event to TRUCK_OUT (or last event if TRUCK_OUT not present).
    
    Args:
        df: Cleaned event log DataFrame
    
    Returns:
        DataFrame with one row per container and calculated dwell_time
    """
    print("Calculating dwelling time...")
    
    container_stats = []
    
    for case_id, group in df.groupby('Case_ID'):
        # Sort by timestamp
        group = group.sort_values('Timestamp')
        
        first_event = group.iloc[0]
        first_timestamp = first_event['Timestamp']
        
        # Find TRUCK_OUT event (preferred end point)
        truck_out = group[group['Activity'] == 'TRUCK_OUT']
        
        if not truck_out.empty:
            last_timestamp = truck_out.iloc[0]['Timestamp']
        else:
            # Use last event if TRUCK_OUT not found
            last_timestamp = group.iloc[-1]['Timestamp']
            print(f"Warning: Case_ID {case_id} has no TRUCK_OUT event, using last event")
        
        # Calculate dwell time in hours
        dwell_time_hours = (last_timestamp - first_timestamp).total_seconds() / 3600
        dwell_time_days = dwell_time_hours / 24
        
        # Collect container-level statistics
        container_info = {
            'Case_ID': case_id,
            'first_event': first_event['Activity'],
            'first_timestamp': first_timestamp,
            'last_event': group.iloc[-1]['Activity'],
            'last_timestamp': last_timestamp,
            'dwell_time_hours': dwell_time_hours,
            'dwell_time_days': dwell_time_days,
            'num_events': len(group),
            'has_quarantine': (group['Activity'] == 'HAS_QUARANTINE_FLAG').any(),
            'has_customs_del': (group['Activity'] == 'CUSTOMS_DEL').any(),
            'has_truck_out': (group['Activity'] == 'TRUCK_OUT').any(),
        }
        
        container_stats.append(container_info)
    
    result_df = pd.DataFrame(container_stats)
    
    print(f"Calculated dwelling time for {len(result_df)} containers")
    print(f"Average dwell time: {result_df['dwell_time_days'].mean():.2f} days")
    print(f"Median dwell time: {result_df['dwell_time_days'].median():.2f} days")
    
    return result_df


def get_data_summary(df: pd.DataFrame) -> dict:
    """
    Get summary statistics of the data.
    
    Args:
        df: Event log DataFrame
    
    Returns:
        Dictionary with summary statistics
    """
    summary = {
        'total_rows': len(df),
        'unique_containers': df['Case_ID'].nunique(),
        'unique_activities': df['Activity'].nunique(),
        'date_range': {
            'start': df['Timestamp'].min(),
            'end': df['Timestamp'].max(),
        },
        'missing_values': df.isnull().sum().to_dict(),
        'activity_counts': df['Activity'].value_counts().to_dict(),
    }
    
    return summary


def preprocess_pipeline(file_path: str, sample_size: Optional[int] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Complete preprocessing pipeline.
    
    Args:
        file_path: Path to the CSV file
        sample_size: If provided, load only first N rows (for testing)
    
    Returns:
        Tuple of (event_log_df, container_stats_df)
    """
    # Load data
    df = load_data(file_path, sample_size)
    
    # Clean data
    df_clean = clean_data(df)
    
    # Calculate dwelling time
    container_stats = calculate_dwell_time(df_clean)
    
    return df_clean, container_stats


if __name__ == "__main__":
    # Test the preprocessing pipeline
    import sys
    
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
    else:
        file_path = "../data/sample_data.csv"
    
    print("=" * 60)
    print("Data Preprocessing Pipeline Test")
    print("=" * 60)
    
    event_log, container_stats = preprocess_pipeline(file_path)
    
    print("\n" + "=" * 60)
    print("Event Log Summary:")
    print("=" * 60)
    print(f"Total events: {len(event_log)}")
    print(f"Unique containers: {event_log['Case_ID'].nunique()}")
    print(f"Date range: {event_log['Timestamp'].min()} to {event_log['Timestamp'].max()}")
    
    print("\n" + "=" * 60)
    print("Container Statistics Summary:")
    print("=" * 60)
    print(container_stats.describe())
    
    print("\n" + "=" * 60)
    print("First few containers:")
    print("=" * 60)
    print(container_stats.head(10))
