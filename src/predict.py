# src/predict.py

import pandas as pd
import numpy as np
import joblib
import logging
import json
from typing import Dict, Any, Optional
from pathlib import Path

def _select_best_model(config: Dict[str, Any]) -> Optional[str]:
    """Selects the best model by reading evaluation reports."""
    report_dir = Path(config['paths']['reports'])
    metric_to_optimize = config['prediction']['model_selection_metric']
    direction = config['prediction']['model_selection_direction']
    fallback_metrics = config['prediction'].get('fallback_metrics', ['user_mae', 'user_rmse'])
    
    if not report_dir.exists() or not any(report_dir.iterdir()):
        logging.error(f"Reports directory not found at {report_dir}. Cannot auto-select.")
        return None

    report_files = list(report_dir.glob("*_evaluation_report.json"))
    best_model_name, best_score = None, float('inf') if direction == 'minimize' else float('-inf')

    logging.info(f"Starting automatic model selection based on metric: '{metric_to_optimize}' (goal: {direction})")

    # Try primary metric first
    models_with_primary_metric = {}
    
    for report_file in report_files:
        try:
            with open(report_file, 'r') as f:
                metrics = json.load(f)
            model_name = report_file.stem.replace('_evaluation_report', '')
            
            if metric_to_optimize in metrics:
                score = metrics[metric_to_optimize]
                models_with_primary_metric[model_name] = score
                logging.info(f"Model: {model_name} | {metric_to_optimize}: {score:.4f}")
                
                if (direction == 'minimize' and score < best_score) or \
                   (direction == 'maximize' and score > best_score):
                    best_score, best_model_name = score, model_name
        except Exception as e:
            logging.error(f"Could not process report {report_file}: {e}")

    # If primary metric worked, return the best model
    if best_model_name and len(models_with_primary_metric) > 0:
        logging.info(f"Best model selected: '{best_model_name}' with {metric_to_optimize} = {best_score:.4f}")
        return best_model_name
    
    # Fallback to alternative metrics
    logging.warning(f"Primary metric '{metric_to_optimize}' not found in reports. Trying fallback metrics: {fallback_metrics}")
    
    for fallback_metric in fallback_metrics:
        logging.info(f"Trying fallback metric: {fallback_metric}")
        best_model_name, best_score = None, float('inf')  # Always minimize for fallback metrics
        
        for report_file in report_files:
            try:
                with open(report_file, 'r') as f:
                    metrics = json.load(f)
                model_name = report_file.stem.replace('_evaluation_report', '')
                
                if fallback_metric in metrics:
                    score = metrics[fallback_metric]
                    logging.info(f"Model: {model_name} | {fallback_metric}: {score:.4f}")
                    
                    if score < best_score:
                        best_score, best_model_name = score, model_name
            except Exception as e:
                logging.error(f"Could not process report {report_file}: {e}")
        
        if best_model_name:
            logging.info(f"Best model selected using fallback metric '{fallback_metric}': '{best_model_name}' with score {best_score:.4f}")
            return best_model_name
    
    logging.error("Auto-selection failed to find a suitable model with any configured metrics.")
    return None

def _load_model_and_features(model_name: str, model_dir: Path) -> Optional[tuple]:
    """Loads a model artifact and extracts its feature names."""
    try:
        model_path = model_dir / f"{model_name}.joblib"
        model_artifact = joblib.load(model_path)
        
        # Determine the primary model object to extract features from
        if model_name == 'hurdle_lgbm':
            primary_model = model_artifact['regressor']
        elif model_name == 'ensemble':
            # For ensemble, load the first candidate model to get the feature list
            first_candidate = model_artifact['models'][0]
            candidate_path = model_dir / f"{first_candidate}.joblib"
            if not candidate_path.exists():
                logging.error(f"Candidate model {first_candidate} not found for ensemble.")
                return None, None
            primary_model_artifact = joblib.load(candidate_path)
            primary_model = primary_model_artifact['regressor'] if first_candidate == 'hurdle_lgbm' else primary_model_artifact
        else:
            primary_model = model_artifact
        
        # Extract feature names using different methods
        model_features = None
        if hasattr(primary_model, 'booster_'):
            model_features = primary_model.booster_.feature_name()
        elif hasattr(primary_model, 'feature_name_'):
            model_features = primary_model.feature_name_
        elif hasattr(primary_model, 'feature_names_in_'):
            model_features = primary_model.feature_names_in_
        else:
            logging.error(f"Could not extract feature names from {model_name}")
            return None, None
            
        logging.info(f"Artifact for '{model_name}' loaded successfully with {len(model_features)} features.")
        return model_artifact, model_features
    except FileNotFoundError:
        logging.error(f"Model artifact for '{model_name}' not found at {model_path}.")
        return None, None
    except Exception as e:
        logging.error(f"Error loading model artifact for '{model_name}': {e}")
        return None, None

def _perform_quality_checks(predictions: np.ndarray, config: Dict[str, Any]) -> np.ndarray:
    """Performs quality checks and corrections on predictions."""
    quality_config = config['prediction'].get('quality_checks', {})
    
    if not quality_config.get('enabled', True):
        return predictions
    
    logging.info("Performing prediction quality checks...")
    original_count = len(predictions)
    
    # Check for invalid values (NaN, inf)
    invalid_mask = ~np.isfinite(predictions)
    if invalid_mask.any():
        invalid_count = invalid_mask.sum()
        logging.warning(f"Found {invalid_count} invalid predictions (NaN/inf). Setting to 0.")
        predictions[invalid_mask] = 0
    
    # Apply min/max bounds
    min_val = quality_config.get('min_prediction_value', 0)
    max_val = quality_config.get('max_prediction_value', float('inf'))
    
    # Count violations before correction
    min_violations = (predictions < min_val).sum()
    max_violations = (predictions > max_val).sum()
    
    if min_violations > 0:
        logging.warning(f"Found {min_violations} predictions below minimum ({min_val}). Clipping to minimum.")
    if max_violations > 0:
        logging.warning(f"Found {max_violations} predictions above maximum ({max_val}). Clipping to maximum.")
    
    predictions = np.clip(predictions, min_val, max_val)
    
    # Outlier detection and flagging
    outlier_percentiles = quality_config.get('outlier_percentiles', [1, 99])
    if len(outlier_percentiles) == 2:
        lower_bound = np.percentile(predictions, outlier_percentiles[0])
        upper_bound = np.percentile(predictions, outlier_percentiles[1])
        outlier_mask = (predictions < lower_bound) | (predictions > upper_bound)
        outlier_count = outlier_mask.sum()
        
        if outlier_count > 0:
            logging.info(f"Flagged {outlier_count} predictions as potential outliers "
                        f"(outside {outlier_percentiles[0]}th-{outlier_percentiles[1]}th percentile range: "
                        f"{lower_bound:.2f} - {upper_bound:.2f})")
    
    logging.info(f"Quality check complete. Processed {original_count} predictions.")
    return predictions

def generate_predictions(features_df: pd.DataFrame, user_metadata: pd.DataFrame, config: Dict[str, Any]):
    """Generates LTV predictions using a trained model and saves them."""
    logging.info("--- Starting Prediction Generation ---")
    
    pred_config = config['prediction']
    model_name = pred_config['production_model']
    
    # Model selection logic
    if pred_config.get('production_model_selection') == 'auto':
        best_model = _select_best_model(config)
        if best_model:
            model_name = best_model
            logging.info(f"Auto-selected model: '{model_name}'")
        else:
            logging.warning(f"Auto-selection failed. Falling back to manual model: '{model_name}'")
    else:
        logging.info(f"Using manually selected model: '{model_name}'")

    model_dir = Path(config['paths']['models'])
    model_artifact, model_features = _load_model_and_features(model_name, model_dir)
    
    if model_artifact is None: 
        logging.error("Failed to load model artifact. Aborting prediction generation.")
        return

    # Prepare features
    X_predict = features_df.reindex(columns=model_features, fill_value=0)[model_features]
    
    # Log feature alignment info
    missing_features = set(model_features) - set(features_df.columns)
    if missing_features:
        logging.warning(f"Missing features filled with 0: {list(missing_features)[:10]}")
    
    logging.info(f"Generating predictions for {len(X_predict)} users using '{model_name}'...")
    
    # Generate predictions based on model type
    try:
        if model_name == 'ensemble':
            ensemble_weights = model_artifact['weights']
            candidate_models = model_artifact['models']
            
            predictions_transformed = np.zeros(len(X_predict))
            logging.info(f"Ensemble prediction using {len(candidate_models)} models with weights: {ensemble_weights}")
            
            for model_cand_name, weight in ensemble_weights.items():
                cand_artifact, _ = _load_model_and_features(model_cand_name, model_dir)
                if cand_artifact is None:
                    logging.error(f"Failed to load candidate model {model_cand_name} for ensemble. Skipping.")
                    continue
                    
                if model_cand_name == 'hurdle_lgbm':
                    prob = cand_artifact['classifier'].predict_proba(X_predict)[:, 1]
                    rev = cand_artifact['regressor'].predict(X_predict)
                    base_preds = prob * rev
                else:
                    base_preds = cand_artifact.predict(X_predict)
                
                predictions_transformed += weight * base_preds
                logging.info(f"Added {model_cand_name} predictions with weight {weight:.4f}")
                
        elif model_name == 'hurdle_lgbm':
            prob = model_artifact['classifier'].predict_proba(X_predict)[:, 1]
            rev = model_artifact['regressor'].predict(X_predict)
            predictions_transformed = prob * rev
            
            # Log some statistics about the hurdle model predictions
            logging.info(f"Hurdle model - Average probability: {prob.mean():.4f}, "
                        f"Average revenue (for payers): {rev.mean():.4f}")
        else:
            predictions_transformed = model_artifact.predict(X_predict)
    
    except Exception as e:
        logging.error(f"Error during prediction generation: {e}")
        return
        
    # Apply inverse transformation if needed
    if config['training'].get('target_transformation'):
        predictions = np.expm1(predictions_transformed)
        logging.info("Applied inverse log transformation (expm1) to predictions.")
    else:
        predictions = predictions_transformed

    # Perform quality checks
    predictions = _perform_quality_checks(predictions, config)

    # Create output dataframe
    output_df = pd.DataFrame({'user_id': features_df['user_id'], 'predicted_ltv': predictions})
    output_df = pd.merge(user_metadata, output_df, on='user_id', how='inner')
    
    # Log prediction statistics
    logging.info(f"Prediction Statistics:")
    logging.info(f"  Mean LTV: ${predictions.mean():.2f}")
    logging.info(f"  Median LTV: ${np.median(predictions):.2f}")
    logging.info(f"  Std LTV: ${predictions.std():.2f}")
    logging.info(f"  Min LTV: ${predictions.min():.2f}")
    logging.info(f"  Max LTV: ${predictions.max():.2f}")
    logging.info(f"  % Zero predictions: {(predictions == 0).mean() * 100:.1f}%")
    logging.info(f"  % Positive predictions: {(predictions > 0).mean() * 100:.1f}%")
    
    # Save predictions
    pred_path = Path(config['paths']['predictions']) / f"predictions_{model_name}.parquet"
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    
    output_columns = pred_config['output_columns']
    final_df = output_df[output_columns]
    final_df.to_parquet(pred_path, index=False)
    
    logging.info(f"Predictions saved to {pred_path}")
    logging.info(f"Output shape: {final_df.shape}")
    logging.info("--- Prediction Generation Complete ---")

def batch_generate_predictions(features_df: pd.DataFrame, user_metadata: pd.DataFrame, 
                              config: Dict[str, Any], model_list: list = None):
    """
    Generates predictions for multiple models in batch.
    
    Args:
        features_df: Features dataframe
        user_metadata: User metadata dataframe  
        config: Configuration dictionary
        model_list: List of model names to generate predictions for
    """
    logging.info("--- Starting Batch Prediction Generation ---")
    
    model_dir = Path(config['paths']['models'])
    if not model_dir.exists():
        logging.error(f"Models directory not found at {model_dir}")
        return
    
    # Get list of available models
    available_models = [f.stem for f in model_dir.glob("*.joblib")]
    
    if model_list is None:
        models_to_predict = available_models
    else:
        models_to_predict = [m for m in model_list if m in available_models]
        missing_models = set(model_list) - set(available_models)
        if missing_models:
            logging.warning(f"Requested models not found: {missing_models}")
    
    logging.info(f"Generating predictions for models: {models_to_predict}")
    
    # Temporarily store original production model
    original_model = config['prediction']['production_model']
    original_selection = config['prediction']['production_model_selection']
    
    # Generate predictions for each model
    successful_models = []
    for model_name in models_to_predict:
        try:
            logging.info(f"Generating predictions for {model_name}")
            
            # Override config for this model
            config['prediction']['production_model'] = model_name
            config['prediction']['production_model_selection'] = 'manual'
            
            # Generate predictions
            generate_predictions(features_df, user_metadata, config)
            successful_models.append(model_name)
            
        except Exception as e:
            logging.error(f"Failed to generate predictions for {model_name}: {e}")
    
    # Restore original config
    config['prediction']['production_model'] = original_model
    config['prediction']['production_model_selection'] = original_selection
    
    logging.info(f"Batch prediction generation complete. Successful models: {successful_models}")
    logging.info("--- Batch Prediction Generation Complete ---")