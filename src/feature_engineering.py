# src/feature_engineering.py

import pandas as pd
import numpy as np
import logging
from typing import List
from functools import reduce

def create_features(df: pd.DataFrame, days_to_consider: int, event_names: List[str]) -> pd.DataFrame:
    """
    Engineers a rich feature set from raw event data for LTV prediction.

    This function processes event data within a specified time window (e.g., first 15 days)
    to create features related to:
    - Event counts (e.g., number of subscriptions, paywalls seen).
    - Engagement metrics (e.g., distinct days active, total events).
    - Monetization behavior (e.g., initial revenue, time to first purchase).
    - Behavioral ratios and power-user metrics.
    - Categorical information like country and operating system.
    """
    logging.info("Starting feature engineering...")

    # --- 1. Pre-processing ---
    df['event_date'] = pd.to_datetime(df['event_date'])
    df['first_event_date'] = pd.to_datetime(df['first_event_date'])

    logging.info(f"Filtering events to the first {days_to_consider} days for each user.")
    df_filtered = df[
        (df['event_date'] - df['first_event_date']).dt.days < days_to_consider
    ].copy()

    # --- 2. Base User Features ---
    logging.info("Aggregating base user features...")
    user_base_features = df.groupby('user_id').agg(
        country=('country', 'first'),
        operating_system=('operating_system', 'first'),
        first_event_date=('first_event_date', 'first'),
        first_year_revenue=('first_year_revenue', 'first')
    ).reset_index()

    # --- 3. Event Count Features ---
    logging.info("Calculating event counts...")
    event_counts = pd.pivot_table(
        df_filtered, index='user_id', columns='event_name',
        values='event_time', aggfunc='count', fill_value=0
    )
    event_counts.columns = [f'event_count_{col}' for col in event_counts.columns]
    for event in event_names:
        if f'event_count_{event}' not in event_counts.columns:
            event_counts[f'event_count_{event}'] = 0
    event_counts.reset_index(inplace=True)

    # --- 4. Engagement and Monetization Aggregations ---
    logging.info("Calculating engagement and monetization features...")
    user_agg_features = df_filtered.groupby('user_id').agg(
        total_events=('event_name', 'count'),
        distinct_days_active=('event_date', 'nunique'),
        initial_revenue=('revenue', 'sum'),
        last_event_day=('event_date', 'max')
    ).reset_index()

    # --- 5. Temporal Features ---
    logging.info("Calculating time-to-first-purchase...")
    purchase_events = df_filtered[df_filtered['event_name'].isin(['subscribe', 'renewal'])]
    first_purchase_dates = purchase_events.groupby('user_id')['event_date'].min().reset_index()
    first_purchase_dates.rename(columns={'event_date': 'first_purchase_date'}, inplace=True)

    # --- 6. Combine All Feature Components ---
    logging.info("Merging all feature components...")
    dfs_to_merge = [user_base_features, event_counts, user_agg_features, first_purchase_dates]
    feature_df = reduce(lambda left, right: pd.merge(left, right, on='user_id', how='left'), dfs_to_merge)

    # --- 7. Post-Merge Calculations & Cleanup ---
    logging.info("Performing final calculations and cleanup...")
    epsilon = 1e-6 # To prevent division by zero

    # Robust Ratio Calculations
    feature_df['paywall_to_subscribe_ratio'] = (
        feature_df['event_count_subscribe'] / (feature_df['event_count_paywall'] + epsilon)
    ).fillna(0)
    feature_df['revenue_per_active_day'] = (
        feature_df['initial_revenue'] / (feature_df['distinct_days_active'] + epsilon)
    ).fillna(0)

    # Time to first purchase in days. -1 indicates no purchase.
    feature_df['time_to_first_purchase'] = (
        feature_df['first_purchase_date'] - feature_df['first_event_date']
    ).dt.days.fillna(-1).astype(int)
    
    # Recency: Days from end of window to user's last event
    feature_df['days_since_last_event'] = (
        (feature_df['first_event_date'] + pd.Timedelta(days=days_to_consider - 1)) - feature_df['last_event_day']
    ).dt.days.fillna(days_to_consider)
    
    # Density: Proportion of days the user was active in the window
    feature_df['activity_density'] = (
        feature_df['distinct_days_active'] / days_to_consider
    ).fillna(0)
    
    # Power-User & Behavioral Ratio Features
    logging.info("Calculating power-user and behavioral ratio features...")
    # Ratio of positive monetization events to all monetization-related events
    positive_events = feature_df['event_count_subscribe'] + feature_df['event_count_renewal']
    negative_events = feature_df['event_count_auto_renew_off'] + feature_df['event_count_refund']
    feature_df['monetization_event_ratio'] = (
        positive_events / (positive_events + negative_events + epsilon)
    ).fillna(0)
    
    # Renewal frequency per active day
    feature_df['renewal_frequency'] = (
        feature_df['event_count_renewal'] / (feature_df['distinct_days_active'] + epsilon)
    ).fillna(0)

    # Fill NaNs for users with no activity in the first N days.
    numeric_cols = feature_df.select_dtypes(include=[np.number]).columns.tolist()
    feature_df[numeric_cols] = feature_df[numeric_cols].fillna(0)
    
    # Specifically handle known columns that should be filled with 0
    feature_df.fillna({'initial_revenue': 0, 'distinct_days_active': 0}, inplace=True)
    feature_df.drop(columns=['first_purchase_date', 'last_event_day'], inplace=True, errors='ignore')

    # --- 8. Categorical Encoding ---
    logging.info("Encoding categorical features...")
    feature_df = pd.get_dummies(feature_df, columns=['country', 'operating_system'], dummy_na=False)
    
    logging.info("Feature engineering complete.")
    return feature_df