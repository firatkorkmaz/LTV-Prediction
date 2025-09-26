import pandas as pd
import numpy as np
import pytest
from src.feature_engineering import create_features

@pytest.fixture
def sample_raw_data():
    """Creates a small, controlled DataFrame to test feature engineering logic."""
    data = {
        'user_id': ['A', 'A', 'A', 'B', 'C', 'C', 'D'],
        'event_date': pd.to_datetime(['2023-01-01', '2023-01-02', '2023-01-05', '2023-01-10', '2023-01-15', '2023-01-20', '2023-02-01']),
        'first_event_date': pd.to_datetime(['2023-01-01', '2023-01-01', '2023-01-01', '2023-01-10', '2023-01-15', '2023-01-15', '2023-02-01']),
        'event_name': ['app_launch', 'subscribe', 'paywall', 'app_launch', 'paywall', 'refund', 'subscribe'],
        'event_time': [1, 2, 3, 4, 5, 6, 7],
        'revenue': [0, 5, 0, 0, 0, 0, 10],
        'first_year_revenue': [5, 5, 5, 0, 0, 0, 10],
        'country': ['US', 'US', 'US', 'CA', 'GB', 'GB', 'US'],
        'operating_system': ['iOS', 'iOS', 'iOS', 'Android', 'iOS', 'iOS', 'Android'],
    }
    return pd.DataFrame(data)

def test_feature_creation_output_shape(sample_raw_data):
    """Tests if the feature engineering output has one row per unique user."""
    # Note: User C's refund event is outside the 15-day window and will be filtered out
    event_list = ['subscribe', 'refund', 'paywall', 'app_launch', 'renewal', 'auto_renew_off']
    features_df = create_features(sample_raw_data, 15, event_list)
    assert features_df.shape[0] == 4  # 4 unique users (A, B, C, D)
    assert 'user_id' in features_df.columns

def test_time_to_first_purchase_logic(sample_raw_data):
    """Tests the calculation of time_to_first_purchase."""
    event_list = ['subscribe', 'refund', 'paywall', 'app_launch', 'renewal', 'auto_renew_off']
    features_df = create_features(sample_raw_data, 15, event_list)
    
    # User A subscribed 1 day after the first event
    assert features_df.loc[features_df['user_id'] == 'A', 'time_to_first_purchase'].iloc[0] == 1
    # User D subscribed on the same day as the first event
    assert features_df.loc[features_df['user_id'] == 'D', 'time_to_first_purchase'].iloc[0] == 0
    # Users B and C did not purchase within the window
    assert features_df.loc[features_df['user_id'] == 'B', 'time_to_first_purchase'].iloc[0] == -1
    assert features_df.loc[features_df['user_id'] == 'C', 'time_to_first_purchase'].iloc[0] == -1

def test_advanced_feature_creation(sample_raw_data):
    """Tests the newly added recency and density features."""
    event_list = ['subscribe', 'refund', 'paywall', 'app_launch', 'renewal', 'auto_renew_off']
    features_df = create_features(sample_raw_data, 15, event_list)
    
    # For User A, last event was on day 5 (index 4), so 15 - 1 - 4 = 10 days since last event
    assert features_df.loc[features_df['user_id'] == 'A', 'days_since_last_event'].iloc[0] == 10
    # User B only had one event on day 1
    assert features_df.loc[features_df['user_id'] == 'B', 'distinct_days_active'].iloc[0] == 1
    # User A was active on 3 distinct days within the 15-day window
    assert features_df.loc[features_df['user_id'] == 'A', 'activity_density'].iloc[0] == 3 / 15.0