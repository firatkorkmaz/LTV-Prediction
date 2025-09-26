# main.py

import argparse
import logging
from pathlib import Path
import pandas as pd
from src.utils import (
    load_config, 
    setup_logging, 
    create_directory_structure, 
    save_config_snapshot, 
    log_system_info, 
    validate_data_quality,
    ensure_raw_data_exists
)
from src.data_loader import load_data
from src.feature_engineering import create_features
from src.train import train_pipeline
from src.predict import generate_predictions, batch_generate_predictions
from src.evaluate_predictions import evaluate_generated_predictions
from src.monitoring import run_monitoring_pipeline

def main(mode: str, additional_args: dict = None):
    """
    Main function to run the LTV prediction pipeline.

    Args:
        mode (str): The mode to run the pipeline in ('train', 'predict', 'evaluate', 'monitor', 'abtest').
        additional_args (dict): Additional arguments for specific modes.
    """
    config = load_config()
    setup_logging(config['paths']['logs'], mode, config)
    
    # --- Check for raw data if required by the current mode ---
    if mode in ['train', 'monitor']:
        ensure_raw_data_exists(config)
    
    # --- Initial setup calls for robustness and reproducibility ---
    create_directory_structure(config)
    log_system_info()
    if mode in ['train', 'predict', 'monitor', 'abtest']:
        output_dir = Path(config['paths']['config_snapshots'])
        save_config_snapshot(config, output_dir, mode)
    
    logging.info(f"--- Running pipeline in {mode.upper()} mode ---")

    # Handle model name validation after all standard setup is complete
    if additional_args and additional_args.get('model_name'):
        model_name = additional_args['model_name']
        predictions_dir = Path(config['paths']['predictions'])
        file_path = predictions_dir / f"predictions_{model_name}.parquet"
        
        if not file_path.exists():
            logging.error(f"Prediction file not found for model '{model_name}' at {file_path}")
            logging.info(f"Available prediction files in {predictions_dir}:")
            if predictions_dir.exists():
                available_models = []
                for pred_file in predictions_dir.glob("predictions_*.parquet"):
                    available_model = pred_file.stem.replace('predictions_', '')
                    available_models.append(available_model)
                    logging.info(f"  - {available_model}")
                if not available_models:
                    logging.error(f"  No prediction files found.")
            else:
                logging.error(f"  Directory does not exist. Please run 'python main.py predict' first.")
            return
        
        additional_args['file'] = str(file_path)
        # Remove the temporary model_name key
        del additional_args['model_name']

    features_path = Path(config['paths']['features'])
    metadata_path = Path(config['paths']['user_metadata'])

    # --- Step 1: Mode-specific data loading and preparation ---
    if mode == 'train':
        logging.info("Train mode: Loading and validating raw data for feature engineering.")
        raw_df = load_data(config['paths']['raw_data'])
        if raw_df is None or not validate_data_quality(raw_df, config):
            logging.error("Halting pipeline due to data loading or quality issues.")
            return

        logging.info("Generating features...")
        features_df = create_features(
            raw_df,
            config['feature_engineering']['days_to_consider'],
            config['feature_engineering']['event_names']
        )
        features_path.parent.mkdir(parents=True, exist_ok=True)
        features_df.to_parquet(features_path, index=False)
        logging.info(f"Processed features saved to {features_path}")

        # Extract and save user metadata for predict mode
        user_metadata = raw_df.groupby('user_id').agg(
            country=('country', 'first'),
            first_event_date=('first_event_date', 'first')
        ).reset_index()
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        user_metadata.to_parquet(metadata_path, index=False)
        logging.info(f"User metadata saved to {metadata_path}")
        
        train_pipeline(features_df, config)

    elif mode == 'monitor':
        logging.info("Monitor mode: Loading and validating raw data for drift analysis.")
        raw_df = load_data(config['paths']['raw_data'])
        if raw_df is None or not validate_data_quality(raw_df, config):
            logging.error("Halting pipeline due to data loading or quality issues.")
            return
        run_monitoring_pipeline(config, raw_df)

    else: # Handles predict, evaluate, abtest modes
        if not features_path.exists():
            logging.error(f"Features file not found at {features_path}. Please run 'train' mode first.")
            return
        logging.info(f"Loading pre-processed features from {features_path}.")
        features_df = pd.read_parquet(features_path)

        if mode == 'predict':
            if not metadata_path.exists():
                logging.error(f"User metadata not found at {metadata_path}. Please run 'train' mode first.")
                return
            logging.info(f"Loading user metadata from {metadata_path}.")
            user_metadata = pd.read_parquet(metadata_path)
            
            # Check if batch mode or specific models are requested
            if additional_args and (additional_args.get('batch') or additional_args.get('models')):
                # If batch is True, pass None for models to predict all available models
                # If specific models are provided, use those
                models_to_use = additional_args.get('models') if additional_args.get('models') else None
                batch_generate_predictions(features_df, user_metadata, config, models_to_use)
            else:
                # Default: use auto-selected best model
                generate_predictions(features_df, user_metadata, config)

        elif mode == 'evaluate':
            evaluate_generated_predictions(features_df, config, additional_args)

        elif mode == 'abtest':
            run_ab_test_evaluation(features_df, config, additional_args)
            
        else:
            logging.error(f"Invalid mode '{mode}'. Please choose 'train', 'predict', 'evaluate', 'monitor', or 'abtest'.")
        
    logging.info(f"--- Pipeline finished {mode.upper()} mode ---")

def run_ab_test_evaluation(features_df: pd.DataFrame, config: dict, additional_args: dict = None):
    """
    Runs A/B testing on existing model predictions.
    
    Args:
        features_df: The dataframe with all features and target.
        config: Configuration dictionary
        additional_args: Additional arguments including model list for comparison
    """
    import numpy as np
    from src.train import _get_features_target
    from src.evaluation import run_ab_test_pipeline, plot_ab_test_results
    
    logging.info("--- Starting A/B Test Evaluation ---")
    
    # Create test split
    sorted_dates = np.sort(features_df['first_event_date'].unique())
    split_index = int(len(sorted_dates) * (1 - config['training']['test_size']))
    split_date = sorted_dates[split_index]
    
    test_df = features_df[features_df['first_event_date'] >= split_date]
    _, y_test = _get_features_target(test_df, config)
    y_true = np.expm1(y_test) if config['training'].get('target_transformation') else y_test
    
    # Load predictions from different models
    predictions_dir = Path(config['paths']['predictions'])
    if not predictions_dir.exists() or not any(predictions_dir.iterdir()):
        logging.error(f"No predictions found in {predictions_dir}. Please run 'predict' mode first.")
        return
    
    # Get all available prediction files
    available_prediction_files = list(predictions_dir.glob("predictions_*.parquet"))
    available_models = [f.stem.replace('predictions_', '') for f in available_prediction_files]
    
    all_predictions = {}
    requested_models = additional_args.get('models', []) if additional_args else []
    missing_models = []
    found_models = []
    
    # Filter by requested models if specified
    if requested_models:
        logging.info(f"A/B testing requested models: {requested_models}")
        
        # Check each requested model
        for model_name in requested_models:
            file_path = predictions_dir / f"predictions_{model_name}.parquet"
            if not file_path.exists():
                missing_models.append(model_name)
                logging.error(f"Prediction file not found for model '{model_name}' at {file_path}")
            else:
                found_models.append(model_name)
        
        # Log available models if some are missing
        if missing_models:
            logging.info(f"Available prediction files in {predictions_dir}:")
            for available_model in available_models:
                logging.info(f"  - {available_model}")
        
        # Update the list to only include found models
        prediction_files = [predictions_dir / f"predictions_{model}.parquet" for model in found_models]
        
        # Update the log message to show only valid models
        logging.info(f"A/B testing valid models from request: {found_models}")
        
    else:
        logging.info("A/B testing all available prediction files")
        prediction_files = available_prediction_files
        found_models = available_models
    
    # Load prediction data for valid models
    for pred_file in prediction_files:
        model_name = pred_file.stem.replace('predictions_', '')
        pred_df = pd.read_parquet(pred_file)
        
        # Merge with test data to align users
        merged_df = pd.merge(test_df[['user_id']], pred_df[['user_id', 'predicted_ltv']], on='user_id', how='inner')
        
        if len(merged_df) > 0:
            all_predictions[model_name] = merged_df['predicted_ltv'].values
            logging.info(f"Loaded predictions for {model_name}: {len(merged_df)} users")
        else:
            logging.warning(f"No matching users found for {model_name} predictions")
    
    # Enhanced error messaging
    if len(all_predictions) < 2:
        if len(all_predictions) == 0:
            if requested_models and missing_models:
                logging.error(f"None of the requested models have valid prediction files: {missing_models}")
            else:
                logging.error("No valid prediction files found for A/B testing.")
        elif len(all_predictions) == 1:
            valid_model = list(all_predictions.keys())[0]
            if requested_models and missing_models:
                logging.error(f"Only 1 valid model found: '{valid_model}'. Missing models: {missing_models}")
            else:
                logging.error(f"Only 1 valid model found: '{valid_model}'.")
                
        logging.info("Need at least 2 sets of predictions for A/B testing.")
        
        # Suggest available alternatives
        if len(available_models) >= 2:
            logging.info(f"Available models for A/B testing: {available_models}")
            logging.info(f"Example usage: python main.py abtest --models {' '.join(available_models[:2])}")
        
        return
    
    # Ensure y_true matches the prediction length (align all to minimum length)
    min_length = min(len(preds) for preds in all_predictions.values())
    y_true_aligned = y_true[:min_length]
    
    for model_name in all_predictions:
        all_predictions[model_name] = all_predictions[model_name][:min_length]
    
    # Run A/B testing
    ab_results = run_ab_test_pipeline(all_predictions, y_true_aligned, config)
    
    # Generate A/B test plots
    plots_dir = Path(config['paths']['plots'])
    plot_ab_test_results(ab_results, plots_dir)
    
    logging.info("--- A/B Test Evaluation Complete ---")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="LTV Prediction Pipeline")
    parser.add_argument(
        'mode', 
        type=str, 
        choices=['train', 'predict', 'evaluate', 'monitor', 'abtest'],
        help="The mode to run the pipeline: 'train', 'predict', 'evaluate', 'monitor', or 'abtest'."
    )
    parser.add_argument(
        '--models',
        type=str,
        nargs='+',
        help="List of models to compare in A/B test mode or for batch prediction",
        default=None
    )
    parser.add_argument(
        '--file',
        type=str,
        help="Path to a specific prediction file to use in 'evaluate' mode (skips interactive prompt)",
        default=None
    )
    parser.add_argument(
        '--model',
        type=str,
        help="Model name for evaluation (e.g., 'quantile_lgbm', 'ensemble') - alternative to --file",
        default=None
    )
    parser.add_argument(
        '--batch',
        action='store_true',
        help="Generate predictions for all available models (predict mode only)",
        default=False
    )
    
    args = parser.parse_args()
    additional_args = {}
    
    if args.models:
        additional_args['models'] = args.models
    if args.file:
        additional_args['file'] = args.file
    if args.model:
        additional_args['model_name'] = args.model
    if args.batch:
        additional_args['batch'] = True
        
    main(args.mode, additional_args if additional_args else None)