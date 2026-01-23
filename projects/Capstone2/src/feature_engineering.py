"""
Advanced feature engineering for container terminal event logs.
Creates temporal, activity sequence, aggregated, and position-based features.
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import warnings

warnings.filterwarnings('ignore')


def extract_temporal_features(event_log: pd.DataFrame, container_stats: pd.DataFrame) -> pd.DataFrame:
    """
    Extract temporal features from event timestamps.
    
    Features:
    - Hour, day of week, month, year, week of year
    - Season, is_weekend, is_holiday (basic)
    - Time since first event (for each container)
    
    Args:
        event_log: Event log DataFrame with Timestamp column
        container_stats: Container statistics DataFrame
    
    Returns:
        DataFrame with temporal features added to container_stats
    """
    print("Extracting temporal features...")
    
    result = container_stats.copy()
    
    # Extract from first event timestamp
    if 'first_timestamp' in result.columns:
        first_timestamps = pd.to_datetime(result['first_timestamp'])
    else:
        # Get first event for each container
        first_events = event_log.groupby('Case_ID')['Timestamp'].min().reset_index()
        first_events.columns = ['Case_ID', 'first_timestamp']
        result = result.merge(first_events, on='Case_ID', how='left')
        first_timestamps = pd.to_datetime(result['first_timestamp'])
    
    # Basic temporal features
    result['hour'] = first_timestamps.dt.hour
    result['day_of_week'] = first_timestamps.dt.dayofweek  # 0=Monday, 6=Sunday
    result['day_name'] = first_timestamps.dt.day_name()
    result['month'] = first_timestamps.dt.month
    result['year'] = first_timestamps.dt.year
    result['week_of_year'] = first_timestamps.dt.isocalendar().week
    result['day_of_month'] = first_timestamps.dt.day
    result['quarter'] = first_timestamps.dt.quarter
    
    # Derived temporal features
    result['is_weekend'] = (result['day_of_week'] >= 5).astype(int)
    result['is_morning'] = ((result['hour'] >= 6) & (result['hour'] < 12)).astype(int)
    result['is_afternoon'] = ((result['hour'] >= 12) & (result['hour'] < 18)).astype(int)
    result['is_evening'] = ((result['hour'] >= 18) & (result['hour'] < 22)).astype(int)
    result['is_night'] = ((result['hour'] >= 22) | (result['hour'] < 6)).astype(int)
    
    # Season (Northern Hemisphere)
    result['season'] = result['month'].apply(lambda x: 
        'Spring' if x in [3, 4, 5] else
        'Summer' if x in [6, 7, 8] else
        'Fall' if x in [9, 10, 11] else 'Winter'
    )
    
    print(f"  Added {len([c for c in result.columns if c not in container_stats.columns])} temporal features")
    
    return result


def extract_activity_features(event_log: pd.DataFrame, container_stats: pd.DataFrame) -> pd.DataFrame:
    """
    Extract activity-based features.
    
    Features:
    - Count of each activity type
    - Presence/absence of key activities
    - Activity sequence features
    
    Args:
        event_log: Event log DataFrame
        container_stats: Container statistics DataFrame
    
    Returns:
        DataFrame with activity features added
    """
    print("Extracting activity features...")
    
    result = container_stats.copy()
    
    # Get all unique activities
    all_activities = event_log['Activity'].unique()
    
    # Count of each activity per container
    activity_counts = event_log.groupby(['Case_ID', 'Activity']).size().unstack(fill_value=0)
    
    # Add count features
    for activity in all_activities:
        col_name = f'count_{activity.lower().replace(" ", "_").replace("-", "_")}'
        if activity in activity_counts.columns:
            result = result.merge(
                activity_counts[[activity]].rename(columns={activity: col_name}),
                left_on='Case_ID',
                right_index=True,
                how='left'
            )
            result[col_name] = result[col_name].fillna(0).astype(int)
    
    # Key activity flags (already have some, but ensure all are present)
    key_activities = {
        'has_baplie': 'BAPLIE',
        'has_vessel_atb': 'VESSEL_ATB',
        'has_discharge': 'DISCHARGE',
        'has_stack': 'STACK',
        'has_quarantine_flag': 'HAS_QUARANTINE_FLAG',
        'has_quarantine_release': 'QUARANTINE_RELEASE',
        'has_customs_del': 'CUSTOMS_DEL',
        'has_job_del': 'JOB_DEL',
        'has_truck_in': 'TRUCK_IN',
        'has_truck_out': 'TRUCK_OUT',
        'has_unstack_to_truck': 'UNSTACK_TO_TRUCK',
    }
    
    for feature_name, activity in key_activities.items():
        if feature_name not in result.columns:
            result[feature_name] = event_log.groupby('Case_ID')['Activity'].apply(
                lambda x: (x == activity).any()
            ).reset_index(name=feature_name)[feature_name]
            result[feature_name] = result[feature_name].fillna(False).astype(int)
    
    # Total unique activities
    result['num_unique_activities'] = event_log.groupby('Case_ID')['Activity'].nunique().reset_index(
        name='num_unique_activities'
    )['num_unique_activities']
    result['num_unique_activities'] = result['num_unique_activities'].fillna(0).astype(int)
    
    print(f"  Added activity count features for {len(all_activities)} activities")
    
    return result


def extract_activity_timing_features(event_log: pd.DataFrame, container_stats: pd.DataFrame) -> pd.DataFrame:
    """
    Extract timing features between key activities.
    
    Features:
    - Time between key activity pairs (BAPLIE->VESSEL_ATB, DISCHARGE->STACK, etc.)
    - Duration of quarantine (if applicable)
    - Time in customs clearance
    
    Args:
        event_log: Event log DataFrame
        container_stats: Container statistics DataFrame
    
    Returns:
        DataFrame with activity timing features added
    """
    print("Extracting activity timing features...")
    
    result = container_stats.copy()
    
    # Key activity pairs to measure time between
    key_pairs = [
        ('BAPLIE', 'VESSEL_ATB', 'time_bap_to_vessel'),
        ('VESSEL_ATB', 'DISCHARGE', 'time_vessel_to_discharge'),
        ('DISCHARGE', 'STACK', 'time_discharge_to_stack'),
        ('STACK', 'CUSTOMS_DEL', 'time_stack_to_customs'),
        ('CUSTOMS_DEL', 'JOB_DEL', 'time_customs_to_job'),
        ('JOB_DEL', 'TRUCK_IN', 'time_job_to_truck_in'),
        ('TRUCK_IN', 'UNSTACK_TO_TRUCK', 'time_truck_in_to_unstack'),
        ('UNSTACK_TO_TRUCK', 'TRUCK_OUT', 'time_unstack_to_truck_out'),
    ]
    
    timing_features = {}
    
    for case_id, group in event_log.groupby('Case_ID'):
        group = group.sort_values('Timestamp')
        group_dict = {}
        
        # Get first occurrence of each activity
        for activity in ['BAPLIE', 'VESSEL_ATB', 'DISCHARGE', 'STACK', 'CUSTOMS_DEL', 
                         'JOB_DEL', 'TRUCK_IN', 'UNSTACK_TO_TRUCK', 'TRUCK_OUT',
                         'HAS_QUARANTINE_FLAG', 'QUARANTINE_RELEASE']:
            activity_events = group[group['Activity'] == activity]
            if not activity_events.empty:
                group_dict[activity] = activity_events.iloc[0]['Timestamp']
        
        # Calculate time differences
        for act1, act2, feature_name in key_pairs:
            if act1 in group_dict and act2 in group_dict:
                diff_hours = (group_dict[act2] - group_dict[act1]).total_seconds() / 3600
                if diff_hours >= 0:  # Only positive differences
                    if feature_name not in timing_features:
                        timing_features[feature_name] = {}
                    timing_features[feature_name][case_id] = diff_hours
        
        # Quarantine duration
        if 'HAS_QUARANTINE_FLAG' in group_dict and 'QUARANTINE_RELEASE' in group_dict:
            quarantine_duration = (group_dict['QUARANTINE_RELEASE'] - 
                                 group_dict['HAS_QUARANTINE_FLAG']).total_seconds() / 3600
            if 'quarantine_duration_hours' not in timing_features:
                timing_features['quarantine_duration_hours'] = {}
            timing_features['quarantine_duration_hours'][case_id] = quarantine_duration
    
    # Convert to DataFrame and merge
    for feature_name, values in timing_features.items():
        feature_df = pd.DataFrame(list(values.items()), columns=['Case_ID', feature_name])
        result = result.merge(feature_df, on='Case_ID', how='left')
        result[feature_name] = result[feature_name].fillna(0)  # Fill missing with 0
    
    print(f"  Added {len(timing_features)} timing features")
    
    return result


def extract_position_features(event_log: pd.DataFrame, container_stats: pd.DataFrame) -> pd.DataFrame:
    """
    Extract position/role-based features.
    
    Features:
    - One-hot encoding of positions
    - Count of events by position
    
    Args:
        event_log: Event log DataFrame
        container_stats: Container statistics DataFrame
    
    Returns:
        DataFrame with position features added
    """
    print("Extracting position features...")
    
    result = container_stats.copy()
    
    # Get unique positions
    all_positions = event_log['Position'].unique()
    
    # Count of events by position per container
    position_counts = event_log.groupby(['Case_ID', 'Position']).size().unstack(fill_value=0)
    
    # Add count features
    for position in all_positions:
        col_name = f'count_pos_{position.lower().replace(" ", "_").replace(",", "").replace("-", "_")}'
        if position in position_counts.columns:
            result = result.merge(
                position_counts[[position]].rename(columns={position: col_name}),
                left_on='Case_ID',
                right_index=True,
                how='left'
            )
            result[col_name] = result[col_name].fillna(0).astype(int)
    
    # Most common position for container
    most_common_pos = event_log.groupby('Case_ID')['Position'].apply(
        lambda x: x.mode()[0] if len(x.mode()) > 0 else None
    ).reset_index(name='most_common_position')
    result = result.merge(most_common_pos, on='Case_ID', how='left')
    
    print(f"  Added position features for {len(all_positions)} positions")
    
    return result


def extract_container_metadata(container_stats: pd.DataFrame) -> pd.DataFrame:
    """
    Extract metadata from Case_ID if possible.
    
    Case_ID format appears to be: CONTAINER_ID-DATE
    Example: AAAU9001220-2021-06-28
    
    Features:
    - Container prefix (first 4 chars)
    - Date from Case_ID
    - Container type (if extractable)
    
    Args:
        container_stats: Container statistics DataFrame
    
    Returns:
        DataFrame with metadata features added
    """
    print("Extracting container metadata...")
    
    result = container_stats.copy()
    
    # Extract container prefix (first 4 characters)
    result['container_prefix'] = result['Case_ID'].str[:4]
    
    # Try to extract date from Case_ID
    def extract_date_from_case_id(case_id):
        try:
            # Format: CONTAINER_ID-YYYY-MM-DD
            parts = case_id.split('-')
            if len(parts) >= 4:
                date_str = '-'.join(parts[-3:])  # Last 3 parts
                return pd.to_datetime(date_str)
        except:
            pass
        return None
    
    result['case_id_date'] = result['Case_ID'].apply(extract_date_from_case_id)
    
    # Container prefix frequency (how common is this prefix)
    prefix_counts = result['container_prefix'].value_counts().to_dict()
    result['container_prefix_frequency'] = result['container_prefix'].map(prefix_counts)
    
    print(f"  Added container metadata features")
    
    return result


def create_aggregated_features(container_stats: pd.DataFrame) -> pd.DataFrame:
    """
    Create aggregated and derived features.
    
    Features:
    - Event density (events per day)
    - Average time between events
    - Ratio features
    - Interaction features
    
    Args:
        container_stats: Container statistics DataFrame
    
    Returns:
        DataFrame with aggregated features added
    """
    print("Creating aggregated features...")
    
    result = container_stats.copy()
    
    # Event density
    if 'dwell_time_days' in result.columns and 'num_events' in result.columns:
        result['events_per_day'] = result['num_events'] / (result['dwell_time_days'] + 0.001)  # Avoid division by zero
        result['avg_hours_between_events'] = (result['dwell_time_hours'] / 
                                             (result['num_events'] + 0.001))
    
    # Ratio features
    if 'has_quarantine' in result.columns and 'num_events' in result.columns:
        result['quarantine_events_ratio'] = (
            result.get('count_has_quarantine_flag', pd.Series(0, index=result.index)) / 
            (result['num_events'] + 0.001)
        )
    
    # Interaction features
    if 'has_quarantine' in result.columns and 'has_customs_del' in result.columns:
        result['has_quarantine_and_customs'] = (
            (result['has_quarantine'] == 1) & (result['has_customs_del'] == 1)
        ).astype(int)
    
    # Time-based ratios
    if 'quarantine_duration_hours' in result.columns and 'dwell_time_hours' in result.columns:
        result['quarantine_ratio'] = (
            result['quarantine_duration_hours'] / (result['dwell_time_hours'] + 0.001)
        )
    
    print(f"  Added aggregated features")
    
    return result


def engineer_features(event_log: pd.DataFrame, container_stats: pd.DataFrame) -> pd.DataFrame:
    """
    Complete feature engineering pipeline.
    
    Args:
        event_log: Event log DataFrame
        container_stats: Container statistics DataFrame
    
    Returns:
        DataFrame with all engineered features
    """
    print("=" * 60)
    print("FEATURE ENGINEERING PIPELINE")
    print("=" * 60)
    
    # Step 1: Temporal features
    features = extract_temporal_features(event_log, container_stats)
    
    # Step 2: Activity features
    features = extract_activity_features(event_log, features)
    
    # Step 3: Activity timing features
    features = extract_activity_timing_features(event_log, features)
    
    # Step 4: Position features
    features = extract_position_features(event_log, features)
    
    # Step 5: Container metadata
    features = extract_container_metadata(features)
    
    # Step 6: Aggregated features
    features = create_aggregated_features(features)
    
    # Remove any duplicate columns that may have been created during merges
    if features.columns.duplicated().any():
        print(f"  Warning: Found duplicate columns, removing duplicates")
        features = features.loc[:, ~features.columns.duplicated()]
    
    print("\n" + "=" * 60)
    print(f"Feature engineering complete!")
    print(f"  Original features: {len(container_stats.columns)}")
    print(f"  Total features: {len(features.columns)}")
    print(f"  New features added: {len(features.columns) - len(container_stats.columns)}")
    print("=" * 60)
    
    return features


def prepare_features_for_modeling(features_df: pd.DataFrame, target_col: str = 'dwell_time_days') -> Tuple[pd.DataFrame, pd.Series]:
    """
    Prepare features for modeling by handling categorical variables and selecting features.
    
    Args:
        features_df: DataFrame with all engineered features
        target_col: Name of target column
    
    Returns:
        Tuple of (X, y) for modeling
    """
    print("Preparing features for modeling...")
    
    # Separate target
    if target_col not in features_df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame")
    
    y = features_df[target_col].copy()
    X = features_df.drop(columns=[target_col, 'Case_ID'], errors='ignore')
    
    # Remove datetime columns (convert to numeric or drop)
    datetime_cols = X.select_dtypes(include=['datetime64', 'datetime']).columns
    if len(datetime_cols) > 0:
        print(f"  Removing {len(datetime_cols)} datetime columns: {list(datetime_cols)}")
        X = X.drop(columns=datetime_cols)
    
    # Handle categorical variables
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns
    
    if len(categorical_cols) > 0:
        print(f"  Found {len(categorical_cols)} categorical columns: {list(categorical_cols)}")
        # One-hot encode categorical variables
        X = pd.get_dummies(X, columns=categorical_cols, prefix=categorical_cols, drop_first=True)
    
    # Fill any remaining NaN values
    X = X.fillna(0)
    
    # Convert to numeric types (ensure no datetime or object types remain)
    for col in X.columns:
        if X[col].dtype == 'object':
            # Try to convert to numeric
            try:
                X[col] = pd.to_numeric(X[col], errors='coerce')
            except:
                pass
    
    # Fill NaN created by conversion
    X = X.fillna(0)
    
    print(f"  Final feature matrix shape: {X.shape}")
    print(f"  Features: {list(X.columns)}")
    
    return X, y


if __name__ == "__main__":
    # Test feature engineering
    import sys
    from data_preprocessing import preprocess_pipeline
    
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
    else:
        file_path = "../data/sample_data.csv"
    
    print("=" * 60)
    print("Feature Engineering Test")
    print("=" * 60)
    
    # Load and preprocess
    event_log, container_stats = preprocess_pipeline(file_path)
    
    # Engineer features
    features = engineer_features(event_log, container_stats)
    
    print("\n" + "=" * 60)
    print("Feature Engineering Results:")
    print("=" * 60)
    print(f"\nTotal features: {len(features.columns)}")
    print(f"\nFeature categories:")
    print(f"  - Temporal: {len([c for c in features.columns if c in ['hour', 'day_of_week', 'month', 'season', 'is_weekend']])}")
    print(f"  - Activity counts: {len([c for c in features.columns if c.startswith('count_')])}")
    print(f"  - Activity timing: {len([c for c in features.columns if c.startswith('time_') or 'duration' in c])}")
    print(f"  - Position: {len([c for c in features.columns if c.startswith('count_pos_')])}")
    
    print("\nSample features:")
    print(features[['Case_ID', 'dwell_time_days', 'hour', 'day_of_week', 'num_events', 
                    'has_quarantine', 'has_customs_del']].head(10))
