"""
LTV Prediction Dataset Generator

A memory-efficient generator for synthetic LTV prediction datasets that produces
realistic user behavior patterns while being scalable to millions of rows.

Key Features:
- Memory-efficient streaming generation
- Realistic user behavior patterns
- Proper event sequencing and timing
- Configurable dataset size
- Exact schema compliance
- Comprehensive data quality validation
- Guaranteed unique user identification
- Integrated logging with main pipeline
"""

import os
import sys
import io
import pandas as pd
import numpy as np
import random
import uuid
from datetime import datetime, timedelta
import pyarrow as pa
import pyarrow.parquet as pq
import argparse
import logging
from typing import Generator, Dict, Any, List, Tuple
import gc
from collections import Counter
from pathlib import Path

# Add the parent directory to sys.path to import utils
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

try:
    from src.utils import load_config, setup_logging
    PIPELINE_INTEGRATION = True
except ImportError:
    # Fallback if running standalone
    PIPELINE_INTEGRATION = False
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

logger = logging.getLogger(__name__)


class LTVSyntheticGenerator:
    """Memory-efficient LTV dataset generator with realistic user behavior patterns."""
    
    def __init__(self, seed: int = None, use_pipeline_logging: bool = True):
        """
        Initialize the synthetic data generator.
        
        Args:
            seed: Optional random seed for reproducible results. If None, generates unique datasets.
            use_pipeline_logging: Whether to use the main pipeline's logging configuration
        """
        # Setup logging integration if requested and available
        if use_pipeline_logging and PIPELINE_INTEGRATION:
            try:
                config = load_config()
                # Get the main log file path from the config
                main_log_path = config['paths']['logs']
                # Create a generator-specific logger that writes to the same file
                self._setup_integrated_logging(main_log_path, config)
                logger.info("LTV Data Generator: Integrated logging setup complete")
            except Exception as e:
                logger.warning(f"Failed to setup integrated logging, using fallback: {e}")
                self._setup_fallback_logging()
        else:
            self._setup_fallback_logging()
        
        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)
            logger.info(f"Using seed: {seed} for reproducible results")
        else:
            random_seed = random.randint(1, 2**31 - 1)
            logger.info(f"No seed provided, using random seed: {random_seed}")

        # Event types and realistic probabilities based on mobile app behavior
        self.EVENT_TYPES = [
            'app_launch', 'paywall', 'free_trial', 'subscribe', 
            'renewal', 'auto_renew_off', 'refund'
        ]
        
        # Realistic event distribution
        self.EVENT_WEIGHTS = {
            'app_launch': 0.42,
            'paywall': 0.28,
            'free_trial': 0.12,
            'subscribe': 0.07,
            'renewal': 0.05,
            'auto_renew_off': 0.04,
            'refund': 0.02
        }
        
        # Operating systems with market-representative distribution
        self.OS_OPTIONS = ['iOS', 'Android', 'ios']
        self.OS_WEIGHTS = [0.58, 0.37, 0.05]
        
        # Global market distribution for mobile app users
        self.COUNTRIES = [
            'US', 'GB', 'DE', 'FR', 'CA', 'AU', 'BR', 'IN', 'MX', 'ES',
            'IT', 'NL', 'SE', 'NO', 'DK', 'BE', 'AT', 'CH', 'RU', 'TR',
            'PL', 'JP', 'KR', 'MY', 'TH', 'VN', 'PH', 'ID', 'SG', 'HK',
            'ZA', 'NG', 'EG', 'MA', 'KE', 'AR', 'CL', 'CO', 'PE', 'VE',
            'UA', 'SA', 'AE', 'QA', 'KW', 'OM', 'JO', 'LB', 'BH', 'IL'
        ]
        
        # Market-weighted distribution
        major_weights = [0.22, 0.08, 0.06, 0.05, 0.04, 0.03, 0.03, 0.03]
        medium_weights = [0.015] * 15
        small_weights = [0.005] * (len(self.COUNTRIES) - 23)
        self.COUNTRY_WEIGHTS = np.array(major_weights + medium_weights + small_weights)
        self.COUNTRY_WEIGHTS = self.COUNTRY_WEIGHTS / self.COUNTRY_WEIGHTS.sum()
        
        # Temporal boundaries for realistic data generation
        self.START_DATE = datetime(2022, 8, 19)
        self.END_DATE = datetime(2022, 12, 18)
        
        # Revenue tier classification with realistic subscription economics
        self.REVENUE_TIERS = {
            'free': {'weight': 0.75, 'ltv_range': (0, 0)},
            'low': {'weight': 0.18, 'ltv_range': (2.99, 50)},
            'medium': {'weight': 0.06, 'ltv_range': (50, 200)},
            'high': {'weight': 0.01, 'ltv_range': (200, 500)}
        }
        
        # Common subscription price points observed in mobile apps
        self.SUBSCRIPTION_PRICES = [
            2.3005, 4.0382, 4.61745, 5.775950, 9.2349, 11.551900,
            17.32785, 23.08725, 23.103800, 30.104450, 34.73845,
            46.20760, 57.759500, 69.31140, 127.07090, 132.84685,
            161.5279999, 190.6063499, 240.10740, 254.1418, 283.0215500,
            300.3494000, 325.9853500
        ]
        
        # Maintain user ID uniqueness across generation session
        self._generated_user_ids = set()

    def _setup_integrated_logging(self, main_log_path: str, config: Dict[str, Any]):
        """Setup logging that integrates with the main pipeline."""
        log_path = Path(main_log_path)
        
        # Get logging configuration
        logging_config = config.get('logging', {})
        log_level = getattr(logging, logging_config.get('level', 'INFO').upper())
        log_format = logging_config.get('format', '%(asctime)s - %(levelname)s - %(message)s')
        
        # Create a file handler that writes to the main log file
        file_handler = logging.FileHandler(log_path, mode='a', encoding='utf-8')
        file_handler.setLevel(log_level)
        file_handler.setFormatter(logging.Formatter(log_format))
        
        # Configure the generator's logger
        generator_logger = logging.getLogger(__name__)
        generator_logger.setLevel(log_level)
        generator_logger.addHandler(file_handler)
        
        # Also keep console output for immediate feedback
        if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) 
                  for h in generator_logger.handlers):
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(log_level)
            console_handler.setFormatter(logging.Formatter(log_format))
            generator_logger.addHandler(console_handler)

    def _setup_fallback_logging(self):
        """Setup basic logging when pipeline integration is not available."""
        logging.basicConfig(
            level=logging.INFO, 
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.StreamHandler(sys.stdout)
            ]
        )
    
    def _generate_user_id(self) -> str:
        """
        Generate globally unique user identifier matching original data format.
        
        Returns:
            Unique user ID in format: XXXXXXXXXXXX-X
        """
        max_attempts = 100
        attempts = 0
        
        while attempts < max_attempts:
            # Use UUID4 for cryptographic uniqueness, format to match schema
            unique_id = str(uuid.uuid4()).replace('-', '').upper()[:12]
            hex_chars = '0123456789ABCDEF'
            suffix = random.choice(hex_chars)
            user_id = f"{unique_id}-{suffix}"
            
            # Ensure uniqueness within generation session
            if user_id not in self._generated_user_ids:
                self._generated_user_ids.add(user_id)
                return user_id
            
            attempts += 1
        
        # Fallback mechanism for absolute uniqueness guarantee
        import time
        timestamp_hex = hex(int(time.time() * 1000000))[-8:].upper()
        random_part = ''.join(random.choices('0123456789ABCDEF', k=4))
        suffix = random.choice('0123456789ABCDEF')
        return f"{timestamp_hex}{random_part}-{suffix}"
    
    def _generate_user_ltv(self, tier: str) -> float:
        """
        Generate realistic lifetime value based on user tier classification.
        
        Args:
            tier: Revenue tier classification ('free', 'low', 'medium', 'high')
            
        Returns:
            Lifetime value in USD
        """
        if tier == 'free':
            return 0.0
        
        min_val, max_val = self.REVENUE_TIERS[tier]['ltv_range']
        
        if tier == 'low':
            # Exponential distribution for typical low-value users
            ltv = np.random.exponential(15) + min_val
        elif tier == 'medium':
            # Gamma distribution for consistent medium-value users
            ltv = np.random.gamma(2, 25) + min_val
        else:  # high tier
            # Log-normal distribution for high-value users with long tail
            ltv = np.random.lognormal(5, 0.5) + min_val
        
        return min(max(ltv, min_val), max_val)
    
    def _generate_event_timestamp(self, base_date: datetime, day_offset: int) -> int:
        """
        Generate realistic event timestamp with natural usage patterns.
        
        Args:
            base_date: User's first event date
            day_offset: Days after first event
            
        Returns:
            Unix timestamp in milliseconds
        """
        event_date = base_date + timedelta(days=day_offset)
        
        # Realistic hourly usage distribution (higher activity during day)
        hour_weights = np.array([0.02, 0.01, 0.01, 0.01, 0.02, 0.03, 0.04, 0.05, 
                                0.06, 0.07, 0.08, 0.08, 0.07, 0.06, 0.06, 0.07,
                                0.08, 0.09, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03])
        
        # Ensure probability distribution sums to 1.0
        hour_weights = hour_weights / hour_weights.sum()
        
        hour = np.random.choice(24, p=hour_weights)
        minute = random.randint(0, 59)
        second = random.randint(0, 59)
        microsecond = random.randint(0, 999) * 1000
        
        event_datetime = event_date.replace(
            hour=hour, minute=minute, second=second, microsecond=microsecond
        )
        
        return int(event_datetime.timestamp() * 1000)
    
    def _generate_revenue_for_event(self, event_name: str, user_tier: str) -> float:
        """
        Generate appropriate revenue value based on event type and user tier.
        
        Args:
            event_name: Type of event occurring
            user_tier: User's revenue tier classification
            
        Returns:
            Revenue amount (can be NaN, 0, positive, or negative for refunds)
        """
        if event_name == 'refund':
            # Negative revenue representing refunded subscription
            return -random.choice([4.0382, 5.775950, 9.2349, 11.551900])
        
        if event_name not in ['subscribe', 'renewal']:
            return np.nan
        
        if user_tier == 'free':
            # Free trial users occasionally show zero revenue transactions
            return 0.0 if random.random() < 0.8 else np.nan
        
        # Select appropriate subscription price based on user tier
        if user_tier == 'low':
            prices = self.SUBSCRIPTION_PRICES[:6]
        elif user_tier == 'medium':
            prices = self.SUBSCRIPTION_PRICES[4:12]
        else:  # high tier
            prices = self.SUBSCRIPTION_PRICES[8:]
        
        base_price = random.choice(prices)
        # Apply regional pricing variance
        variance = 1 + np.random.normal(0, 0.02)
        return round(base_price * variance, 6)
    
    def _generate_user_events(self, user_id: str, first_event_date: datetime, 
                            ltv: float, os: str, country: str) -> Generator[Dict, None, None]:
        """
        Generate realistic event sequence for individual user based on behavior patterns.
        
        Args:
            user_id: Unique user identifier
            first_event_date: User's initial app interaction date
            ltv: User's lifetime value
            os: User's operating system
            country: User's country code
            
        Yields:
            Event records as dictionaries
        """
        # Classify user based on lifetime value
        if ltv == 0:
            tier = 'free'
        elif ltv < 50:
            tier = 'low'
        elif ltv < 200:
            tier = 'medium'
        else:
            tier = 'high'
        
        # Adjust event probabilities based on user monetization tier
        if tier == 'free':
            # Free users encounter more paywalls, fewer conversions
            event_probs = self.EVENT_WEIGHTS.copy()
            event_probs['paywall'] = 0.45
            event_probs['app_launch'] = 0.40
            event_probs['subscribe'] = 0.01
            event_probs['renewal'] = 0.01
            event_probs['auto_renew_off'] = 0.02
            event_probs['free_trial'] = 0.10
            event_probs['refund'] = 0.01
        else:
            # Monetized users have balanced interaction patterns
            event_probs = self.EVENT_WEIGHTS.copy()
            event_probs['subscribe'] += 0.03
            event_probs['renewal'] += 0.02
            event_probs['paywall'] -= 0.05
        
        # Normalize probabilities to ensure valid distribution
        total_prob = sum(event_probs.values())
        event_probs = {k: v/total_prob for k, v in event_probs.items()}
        
        # Generate realistic event count based on user engagement tier
        if tier == 'free':
            num_events = max(1, int(np.random.exponential(2.5)))
        else:
            num_events = max(2, int(np.random.exponential(4.5)))
        
        num_events = min(num_events, 25)  # Cap at reasonable maximum
        
        # Generate events with realistic temporal spacing
        event_days = sorted([min(int(np.random.exponential(3)), 14) for _ in range(num_events)])
        
        for day_offset in event_days:
            event_date = first_event_date + timedelta(days=day_offset)
            
            # Select event type based on user-specific probabilities
            event_name = np.random.choice(
                list(event_probs.keys()), 
                p=list(event_probs.values())
            )
            
            # Generate precise event timestamp
            event_time = self._generate_event_timestamp(first_event_date, day_offset)
            
            # Calculate appropriate revenue for event
            revenue = self._generate_revenue_for_event(event_name, tier)
            
            yield {
                'user_id': user_id,
                'first_event_date': first_event_date.strftime('%Y-%m-%d'),
                'operating_system': os,
                'country': country,
                'event_name': event_name,
                'event_time': event_time,
                'event_date': event_date.strftime('%Y-%m-%d'),
                'revenue': revenue,
                'first_year_revenue': ltv
            }
    
    def validate_generated_data(self, df_sample: pd.DataFrame) -> List[str]:
        """
        Perform comprehensive data quality validation on generated sample.
        
        Args:
            df_sample: Sample of generated data for validation
            
        Returns:
            List of validation issues found (empty if all checks pass)
        """
        issues = []
        
        try:
            # Schema validation
            required_fields = ['user_id', 'first_event_date', 'operating_system', 
                             'country', 'event_name', 'event_time', 'event_date', 
                             'revenue', 'first_year_revenue']
            
            missing_fields = [field for field in required_fields if field not in df_sample.columns]
            if missing_fields:
                issues.append(f"Missing required fields: {missing_fields}")
            
            # Critical data integrity checks
            if df_sample['user_id'].isnull().any():
                null_count = df_sample['user_id'].isnull().sum()
                issues.append(f"Found {null_count} null user IDs")
            
            # User diversity validation
            total_rows = len(df_sample)
            unique_users = df_sample['user_id'].nunique()
            if unique_users == 1 and total_rows > 50:
                issues.append(f"CRITICAL: Only 1 unique user ID found across {total_rows} events - user ID generation failure")
            elif unique_users < total_rows * 0.1:
                issues.append(f"WARNING: Low user diversity - {unique_users} unique users across {total_rows} events")
            
            # Temporal consistency validation
            try:
                event_dates = pd.to_datetime(df_sample['event_date'])
                first_event_dates = pd.to_datetime(df_sample['first_event_date'])
                
                if event_dates.min() < self.START_DATE:
                    issues.append(f"Event dates before expected range: {event_dates.min()}")
                if event_dates.max() > self.END_DATE + timedelta(days=15):
                    issues.append(f"Event dates beyond expected range: {event_dates.max()}")
                
                # Logical date consistency
                invalid_dates = (first_event_dates > event_dates).sum()
                if invalid_dates > 0:
                    issues.append(f"Found {invalid_dates} events occurring before user's first event")
                    
            except Exception as e:
                issues.append(f"Date validation error: {str(e)}")
            
            # Business logic validation
            invalid_events = df_sample[~df_sample['event_name'].isin(self.EVENT_TYPES)]
            if not invalid_events.empty:
                invalid_types = invalid_events['event_name'].unique()
                issues.append(f"Invalid event types found: {invalid_types}")
            
            invalid_os = df_sample[~df_sample['operating_system'].isin(self.OS_OPTIONS)]
            if not invalid_os.empty:
                invalid_os_types = invalid_os['operating_system'].unique()
                issues.append(f"Invalid operating systems found: {invalid_os_types}")
            
            invalid_countries = df_sample[~df_sample['country'].isin(self.COUNTRIES)]
            if not invalid_countries.empty:
                invalid_country_codes = invalid_countries['country'].unique()
                issues.append(f"Invalid country codes found: {invalid_country_codes[:10]}")
            
            # Revenue pattern validation
            revenue_events = df_sample[df_sample['event_name'].isin(['subscribe', 'renewal'])]
            if not revenue_events.empty:
                zero_revenue_subs = revenue_events[revenue_events['revenue'] == 0].shape[0]
                null_revenue_subs = revenue_events[revenue_events['revenue'].isnull()].shape[0]
                total_subs = len(revenue_events)
                
                if total_subs > 0 and (zero_revenue_subs + null_revenue_subs) / total_subs > 0.9:
                    issues.append(f"Excessive subscription events without revenue: {(zero_revenue_subs + null_revenue_subs)/total_subs:.1%}")
            
            # Refund logic validation
            refund_events = df_sample[df_sample['event_name'] == 'refund']
            if not refund_events.empty:
                positive_refunds = refund_events[refund_events['revenue'] >= 0].shape[0]
                if positive_refunds > 0:
                    issues.append(f"Found {positive_refunds} refund events with non-negative revenue")
            
            # LTV consistency checks
            ltv_issues = df_sample[df_sample['first_year_revenue'] < 0].shape[0]
            if ltv_issues > 0:
                issues.append(f"Found {ltv_issues} records with negative LTV")
            
            # User behavior realism checks
            user_event_counts = df_sample['user_id'].value_counts()
            if user_event_counts.max() > 50:
                issues.append(f"Found users with excessive events (max: {user_event_counts.max()})")
            
            # Timestamp format validation
            try:
                timestamps = df_sample['event_time'].astype('int64')
                min_ts = int(datetime(2022, 1, 1).timestamp() * 1000)
                max_ts = int(datetime(2023, 12, 31).timestamp() * 1000)
                
                invalid_timestamps = ((timestamps < min_ts) | (timestamps > max_ts)).sum()
                if invalid_timestamps > 0:
                    issues.append(f"Found {invalid_timestamps} timestamps outside reasonable range")
                    
            except Exception as e:
                issues.append(f"Timestamp validation error: {str(e)}")
                
        except Exception as e:
            issues.append(f"General validation error: {str(e)}")
        
        return issues
    
    def generate_dataset_stream(self, target_rows: int, chunk_size: int = 50000) -> Generator[pd.DataFrame, None, None]:
        """
        Generate dataset in memory-efficient chunks.
        
        Args:
            target_rows: Total number of rows to generate
            chunk_size: Size of each chunk for streaming
            
        Yields:
            DataFrame chunks of generated data
        """
        logger.info(f"Starting generation of {target_rows:,} rows in chunks of {chunk_size:,}")
        
        generated_rows = 0
        chunk_data = []
        validation_done = False
        
        while generated_rows < target_rows:
            # Generate new user profile
            user_id = self._generate_user_id()
            first_event_date = self.START_DATE + timedelta(
                days=random.randint(0, (self.END_DATE - self.START_DATE).days)
            )
            
            # Select user characteristics
            os = np.random.choice(self.OS_OPTIONS, p=self.OS_WEIGHTS)
            country = np.random.choice(self.COUNTRIES, p=self.COUNTRY_WEIGHTS)
            
            # Determine user monetization tier and LTV
            tier = np.random.choice(
                list(self.REVENUE_TIERS.keys()), 
                p=[self.REVENUE_TIERS[k]['weight'] for k in self.REVENUE_TIERS.keys()]
            )
            ltv = self._generate_user_ltv(tier)
            
            # Generate user's event sequence
            user_events = list(self._generate_user_events(
                user_id, first_event_date, ltv, os, country
            ))
            
            # Add events to current chunk
            for event in user_events:
                if generated_rows >= target_rows:
                    break
                chunk_data.append(event)
                generated_rows += 1
                
                # Yield completed chunk
                if len(chunk_data) >= chunk_size:
                    df_chunk = pd.DataFrame(chunk_data)
                    df_chunk = self._finalize_chunk(df_chunk)
                    
                    # Validate first chunk only
                    if not validation_done:
                        validation_issues = self.validate_generated_data(df_chunk)
                        if validation_issues:
                            logger.warning("Data validation issues found:")
                            for issue in validation_issues:
                                logger.warning(f"  - {issue}")
                            if any("CRITICAL" in issue for issue in validation_issues):
                                raise RuntimeError("Critical data validation errors detected. Stopping generation.")
                        else:
                            logger.info("Data validation passed")
                        validation_done = True
                    
                    yield df_chunk
                    chunk_data = []
                    
                    # Progress reporting
                    if generated_rows % 100000 == 0:
                        logger.info(f"Generated {generated_rows:,} rows...")
            
            if generated_rows >= target_rows:
                break
        
        # Yield final chunk
        if chunk_data:
            df_chunk = pd.DataFrame(chunk_data)
            df_chunk = self._finalize_chunk(df_chunk)
            
            if not validation_done:
                validation_issues = self.validate_generated_data(df_chunk)
                if validation_issues:
                    logger.warning("Data validation issues found:")
                    for issue in validation_issues:
                        logger.warning(f"  - {issue}")
                    if any("CRITICAL" in issue for issue in validation_issues):
                        raise RuntimeError("Critical data validation errors detected.")
                else:
                    logger.info("Data validation passed")
            
            yield df_chunk
        
        logger.info(f"Generation complete: {generated_rows:,} rows")
    
    def _finalize_chunk(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply final data type conversions and ensure schema compliance.
        
        Args:
            df: Raw DataFrame chunk
            
        Returns:
            DataFrame with correct data types
        """
        df['event_time'] = df['event_time'].astype('int64')
        df['first_year_revenue'] = df['first_year_revenue'].astype('float64')
        df['revenue'] = pd.to_numeric(df['revenue'], errors='coerce').astype('float64')
        
        return df
    
    def generate_complete_dataset(self, num_rows: int) -> pd.DataFrame:
        """
        Generate complete dataset in memory (recommended for smaller datasets only).
        
        Args:
            num_rows: Number of rows to generate
            
        Returns:
            Complete DataFrame with all generated data
        """
        if num_rows > 1000000:
            logger.warning(f"Large dataset ({num_rows:,} rows) - consider using streaming generation")
        
        chunks = list(self.generate_dataset_stream(num_rows))
        df = pd.concat(chunks, ignore_index=True)
        
        if len(df) > num_rows:
            df = df.head(num_rows)
        
        return df
    
    def save_to_parquet(self, df: pd.DataFrame, filename: str):
        """
        Save DataFrame to optimized Parquet format.
        
        Args:
            df: DataFrame to save
            filename: Output file path
        """
        logger.info(f"Saving {len(df):,} rows to {filename}...")
        
        schema = pa.schema([
            ('user_id', pa.string()),
            ('first_event_date', pa.string()),
            ('operating_system', pa.string()),
            ('country', pa.string()),
            ('event_name', pa.string()),
            ('event_time', pa.int64()),
            ('event_date', pa.string()),
            ('revenue', pa.float64()),
            ('first_year_revenue', pa.float64())
        ])
        
        table = pa.Table.from_pandas(df, schema=schema)
        pq.write_table(table, filename, compression='snappy')
        
        logger.info(f"Successfully saved to {filename}")
        
        # Verification
        test_df = pd.read_parquet(filename, columns=['user_id'])
        logger.info(f"Verification: {len(test_df):,} rows, {test_df['user_id'].nunique():,} unique users")
    
    def save_stream_to_parquet(self, target_rows: int, filename: str, chunk_size: int = 50000):
        """
        Stream large dataset directly to Parquet without loading into memory.
        
        Args:
            target_rows: Total rows to generate
            filename: Output file path
            chunk_size: Size of each processing chunk
        """
        logger.info(f"Streaming {target_rows:,} rows directly to {filename}...")
        
        schema = pa.schema([
            ('user_id', pa.string()),
            ('first_event_date', pa.string()),
            ('operating_system', pa.string()),
            ('country', pa.string()),
            ('event_name', pa.string()),
            ('event_time', pa.int64()),
            ('event_date', pa.string()),
            ('revenue', pa.float64()),
            ('first_year_revenue', pa.float64())
        ])
        
        try:
            with pq.ParquetWriter(filename, schema, compression='snappy') as writer:
                for chunk_df in self.generate_dataset_stream(target_rows, chunk_size):
                    table = pa.Table.from_pandas(chunk_df, schema=schema)
                    writer.write_table(table)
                    gc.collect()
        except Exception as e:
            logger.error(f"Error during generation: {e}")
            raise
        
        # Final verification
        test_df = pd.read_parquet(filename, columns=['user_id', 'event_name'])
        logger.info(f"Stream save complete: {len(test_df):,} rows, {test_df['user_id'].nunique():,} unique users")
        
        self._log_final_stats(test_df)
    
    def _log_final_stats(self, df: pd.DataFrame):
        """Log comprehensive dataset statistics."""
        logger.info("=== DATASET STATISTICS ===")
        logger.info(f"Total events: {len(df):,}")
        logger.info(f"Unique users: {df['user_id'].nunique():,}")
        logger.info(f"Avg events per user: {len(df) / df['user_id'].nunique():.1f}")
        
        event_dist = df['event_name'].value_counts()
        logger.info("Event distribution:")
        for event, count in event_dist.items():
            pct = (count / len(df)) * 100
            logger.info(f"  {event}: {count:,} ({pct:.1f}%)")

    def generate_summary_file(self, parquet_filename: str):
        """
        Reads a generated Parquet file and creates a summary text file.
        
        Args:
            parquet_filename: Path to the input Parquet file.
        """
        txt_filename = os.path.splitext(parquet_filename)[0] + '_info.txt'
        logger.info(f"Generating summary file: {txt_filename}")
        
        try:
            df = pd.read_parquet(parquet_filename)
            
            # Use io.StringIO to capture pandas print outputs into a string
            buffer = io.StringIO()
            
            buffer.write("="*45 + "\n")
            buffer.write(" LTV Synthetic Dataset Summary Report\n")
            buffer.write("="*45 + "\n\n")
            
            buffer.write(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            buffer.write(f"Source file: {parquet_filename}\n\n")
            
            buffer.write("## 1. Basic Information\n")
            buffer.write("-"*(len("## 1. Basic Information")) + "\n")
            buffer.write(f"Total Rows (Events): {len(df):,}\n")
            buffer.write(f"Unique Users: {df['user_id'].nunique():,}\n")
            buffer.write(f"Average Events per User: {len(df) / df['user_id'].nunique():.2f}\n\n")
            
            buffer.write("## 2. DataFrame Info (Schema)\n")
            buffer.write("-"*(len("## 2. DataFrame Info (Schema)")) + "\n")
            df.info(buf=buffer)
            buffer.write("\n\n")
            
            buffer.write("## 3. Data Preview (First 5 Rows)\n")
            buffer.write("-"*(len("## 3. Data Preview (First 5 Rows)")) + "\n")
            buffer.write(df.head().to_string())
            buffer.write("\n\n")
            
            buffer.write("## 4. Numerical Data Summary\n")
            buffer.write("-"*(len("## 4. Numerical Data Summary")) + "\n")
            buffer.write(df.describe().to_string())
            buffer.write("\n\n")
            
            buffer.write("## 5. Categorical Data Summary\n")
            buffer.write("-"*(len("## 5. Categorical Data Summary")) + "\n")
            buffer.write(df.describe(include=['object', 'category']).to_string())
            buffer.write("\n\n")

            buffer.write("## 6. Key Column Distributions\n")
            buffer.write("-"*(len("## 6. Key Column Distributions")) + "\n")
            buffer.write("### Event Name Distribution:\n")
            buffer.write(df['event_name'].value_counts().to_string())
            buffer.write("\n\n")
            
            buffer.write("### Operating System Distribution:\n")
            buffer.write(df['operating_system'].value_counts().to_string())
            buffer.write("\n\n")

            buffer.write("### Top 10 Countries by Event Count:\n")
            buffer.write(df['country'].value_counts().head(10).to_string())
            buffer.write("\n\n")

            buffer.write("## 7. Recommended Way to Summarize This Data\n")
            buffer.write("-"*(len("## 7. Recommended Way to Summarize This Data")) + "\n")
            buffer.write("A great way to summarize this data is to group by 'user_id' and aggregate features.\n")
            buffer.write("This transforms the event-level data into a user-level dataset, which is ideal for LTV modeling.\n\n")
            buffer.write("Example pandas code:\n")
            buffer.write("```python\n")
            buffer.write("import pandas as pd\n\n")
            buffer.write(f"df = pd.read_parquet('{os.path.basename(parquet_filename)}')\n\n")
            buffer.write("user_summary = df.groupby('user_id').agg(\n")
            buffer.write("    first_event_date=('first_event_date', 'first'),\n")
            buffer.write("    last_event_date=('event_date', 'max'),\n")
            buffer.write("    country=('country', 'first'),\n")
            buffer.write("    os=('operating_system', 'first'),\n")
            buffer.write("    total_events=('event_name', 'count'),\n")
            buffer.write("    total_revenue=('revenue', 'sum'),\n")
            buffer.write("    ltv=('first_year_revenue', 'first'),\n")
            buffer.write("    # Add counts for specific events\n")
            buffer.write("    app_launches=('event_name', lambda x: (x == 'app_launch').sum()),\n")
            buffer.write("    subscriptions=('event_name', lambda x: (x == 'subscribe').sum())\n")
            buffer.write(")\n")
            buffer.write("print(user_summary.head())\n")
            buffer.write("```\n")

            summary_content = buffer.getvalue()
            
            with open(txt_filename, 'w', encoding='utf-8') as f:
                f.write(summary_content)
                
            logger.info(f"Successfully saved summary to {txt_filename}")

        except Exception as e:
            logger.error(f"Could not generate summary file: {e}")


def main():
    """Main entry point for command-line usage."""
    parser = argparse.ArgumentParser(
        description='Generate synthetic LTV prediction dataset',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--rows', type=int, default=7000000,
                       help='Number of rows to generate')
    parser.add_argument('--output', type=str, default='ltv_prediction_synthetic.parquet',
                       help='Output parquet filename')
    parser.add_argument('--seed', type=int, default=None,
                       help='Random seed for reproducibility (omit for unique datasets)')
    parser.add_argument('--stream', action='store_true',
                       help='Use streaming mode for large datasets (recommended for >1M rows)')
    parser.add_argument('--chunk-size', type=int, default=50000,
                       help='Chunk size for streaming mode')
    parser.add_argument('--pipeline-logging', action='store_true',
                       help='Use main pipeline logging configuration')
    
    args = parser.parse_args()
    
    # Input validation
    if args.rows > 10000000:
        logger.warning("Very large dataset requested. This may take significant time.")
    
    # Initialize generator
    generator = LTVSyntheticGenerator(seed=args.seed, use_pipeline_logging=args.pipeline_logging)
    
    # Generate and save dataset
    if args.stream or args.rows > 1000000:
        logger.info("Using streaming mode for memory efficiency")
        generator.save_stream_to_parquet(args.rows, args.output, args.chunk_size)
    else:
        logger.info("Using in-memory generation")
        df = generator.generate_complete_dataset(args.rows)
        generator.save_to_parquet(df, args.output)

        # Add final stats logging for small datasets
        generator._log_final_stats(df)
    
    # Generate the summary file after creating the dataset
    # For very large datasets, this might consume a lot of memory.
    if args.rows > 10000000:
        logger.warning(f"Dataset has over 10,000,000 rows. Skipping automatic summary file generation to conserve memory.")
        logger.warning(f"You can analyze the Parquet file '{args.output}' manually.")
    else:
        generator.generate_summary_file(args.output)
    
    logger.info("=== GENERATION COMPLETE ===")
    logger.info(f"Output file: {args.output}")
    logger.info(f"Requested rows: {args.rows:,}")


if __name__ == "__main__":
    main()