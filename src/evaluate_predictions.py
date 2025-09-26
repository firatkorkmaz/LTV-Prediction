# src/evaluate_predictions.py

import json
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Optional

from src.utils import log_input
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.evaluation import (
    calculate_cohort_mape,
    format_analysis_table,
    analyze_customer_value_distribution,
    save_evaluation_report
)

def evaluate_generated_predictions(features_df: pd.DataFrame, config: Dict[str, Any], additional_args: Optional[Dict[str, Any]] = None):
    """
    Evaluates a pre-generated prediction file against the ground truth from the test set.
    """
    logging.info("--- Starting Prediction Evaluation ---")
    
    predictions_dir = Path(config['paths']['predictions'])
    reports_dir = Path(config['paths']['reports'])
    train_config = config['training']
    target_col = train_config['target_column']

    if not predictions_dir.exists() or not any(predictions_dir.iterdir()):
        logging.error(f"Predictions directory is empty or not found at: {predictions_dir}. Run 'predict' mode first.")
        return

    logging.info("Applying time-based split to identify the test set...")
    sorted_dates = np.sort(features_df['first_event_date'].unique())
    split_index = int(len(sorted_dates) * (1 - train_config['test_size']))
    split_date = sorted_dates[split_index]
    
    test_df = features_df[features_df['first_event_date'] >= split_date].copy()
    logging.info(f"Test set identified for evaluation (users acquired on or after {pd.to_datetime(split_date).strftime('%Y-%m-%d')}).")
    logging.info(f"Test set size: {len(test_df)} users.")

    selected_file = None
    if additional_args and additional_args.get('file'):
        file_path = Path(additional_args['file'])
        if file_path.exists():
            selected_file = file_path
            logging.info(f"Using prediction file specified via command line: {selected_file}")
        else:
            logging.error(f"Specified prediction file not found: {file_path}. Exiting.")
            return
    else:
        prediction_files = list(predictions_dir.glob("predictions_*.parquet"))
        if not prediction_files:
            logging.error(f"No prediction files found in {predictions_dir}.")
            return

        model_performance = []
        for pred_file in prediction_files:
            model_name = pred_file.stem.replace('predictions_', '')
            report_file = reports_dir / f"{model_name}_evaluation_report.json"
            
            # Default to a high value if report is missing or invalid
            cohort_mape = float('inf') 
            
            if report_file.exists():
                try:
                    with open(report_file, 'r') as f:
                        metrics = json.load(f)
                        # Get the metric, defaulting to infinity if not found
                        cohort_mape = metrics.get('cohort_mape', float('inf'))
                except (json.JSONDecodeError, KeyError) as e:
                    logging.warning(f"Could not read cohort_mape from report for {model_name}: {e}")

            model_performance.append({
                'model_name': model_name,
                'cohort_mape': cohort_mape,
                'file_path': pred_file
            })

        # Sort models by cohort_mape, from lowest (best) to highest (worst)
        sorted_models = sorted(model_performance, key=lambda x: x['cohort_mape'])

        logging.info("Please choose a prediction file to evaluate (sorted by Cohort MAPE):")
        for i, model_info in enumerate(sorted_models):
            mape_str = f"{model_info['cohort_mape']:.2f}%" if model_info['cohort_mape'] != float('inf') else "N/A"
            logging.info(f"  [{i+1}] {model_info['model_name']} (Cohort MAPE: {mape_str})")
        
        try:
            choice_str = log_input("Enter number: ", config=config)
            choice = int(choice_str) - 1
            if not 0 <= choice < len(sorted_models): raise ValueError
            selected_file = sorted_models[choice]['file_path']
        except (ValueError, IndexError):
            logging.error("Invalid selection. Exiting.")
            return

    logging.info(f"Loading predictions from {selected_file.name}...")
    preds_df = pd.read_parquet(selected_file, columns=['user_id', 'predicted_ltv'])
    
    eval_df = pd.merge(test_df, preds_df, on='user_id', how='inner')
    
    if len(eval_df) == 0:
        logging.error("Merge failed. No common 'user_id's between the test set and the prediction file.")
        return
        
    logging.info(f"Successfully merged {len(eval_df)} records for evaluation.")
    
    y_true = eval_df[target_col]
    y_pred = eval_df['predicted_ltv']
    
    # Calculate metrics
    logging.info("--- Evaluation Results ---")
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    cohort_mape_eval = calculate_cohort_mape(eval_df)
    
    # Create metrics summary string
    metrics_summary = (
        "==================================================\n"
        f"--- Evaluation for {selected_file.name} ---\n"
        "User-Level Metrics (on Test Set):\n"
        f"  - Mean Absolute Error (MAE): {mae:.4f}\n"
        f"  - Root Mean Squared Error (RMSE): {rmse:.4f}\n"
        f"  - R-squared (R²): {r2:.4f}\n"
        "Cohort-Level Metrics (on Test Set):\n"
        f"  - Mean Absolute Percentage Error (MAPE): {cohort_mape_eval:.2f}%\n"
        "=================================================="
    )
    logging.info(metrics_summary)
    
    # Perform customer value distribution analysis
    segmentation_table = analyze_customer_value_distribution(eval_df)
    
    # Save evaluation report using the imported function
    model_name = selected_file.stem.replace('predictions_', '')
    save_evaluation_report(model_name, metrics_summary, segmentation_table, config)
    
    logging.info("--- Prediction Evaluation Complete ---")