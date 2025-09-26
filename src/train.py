# src/train.py

import pandas as pd
import numpy as np
import logging
import joblib
import optuna
import lightgbm as lgb
import xgboost as xgb
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from typing import Dict, Any, List, Tuple
from pathlib import Path
from .evaluation import evaluate_model, run_comprehensive_evaluation
import json

def _get_features_target(df: pd.DataFrame, config: Dict[str, Any]):
    """Separates features and target variable, applying transformation if configured."""
    train_config = config['training']
    target_col = train_config['target_column']
    
    X = df.drop(columns=[target_col], errors='ignore')
    y = df[target_col]
    
    if train_config.get('target_transformation', False):
        y = np.log1p(y.clip(lower=0)) 
        logging.info("Applied log1p transformation to the target variable after clipping at 0.")
        
    return X, y

def _save_model(model: Any, model_name: str, config: Dict[str, Any]):
    """Saves a trained model or an ensemble artifact to the specified path."""
    model_dir = Path(config['paths']['models'])
    model_dir.mkdir(parents=True, exist_ok=True)
    
    joblib.dump(model, model_dir / f"{model_name}.joblib")
    logging.info(f"Artifact for '{model_name}' saved successfully.")

def _save_cv_results(cv_results: Dict[str, Any], config: Dict[str, Any]):
    """Saves cross-validation results to a JSON file."""
    results_dir = Path(config['paths']['reports'])
    results_dir.mkdir(parents=True, exist_ok=True)
    
    results_path = results_dir / "cv_results.json"
    with open(results_path, 'w') as f:
        json.dump(cv_results, f, indent=4, default=str)
    logging.info(f"Cross-validation results saved to {results_path}")

def _objective_lgbm(trial, X_train, y_train, X_val, y_val, base_params, hpo_config, early_stopping_rounds):
    """Optuna objective function for LightGBM HPO."""
    params = {
        name: trial.suggest_int(name, int(p['low']), int(p['high'])) if p['type'] == 'int' else \
              trial.suggest_float(name, float(p['low']), float(p['high']), log=p.get('log', False))
        for name, p in hpo_config.items()
    }
    params.update(base_params)
    
    model = lgb.LGBMRegressor(**params)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)])
    return mean_absolute_error(y_val, model.predict(X_val))

def _objective_xgboost(trial, X_train, y_train, X_val, y_val, base_params, hpo_config, early_stopping_rounds):
    """Optuna objective function for XGBoost HPO."""
    params = {
        name: trial.suggest_int(name, int(p['low']), int(p['high'])) if p['type'] == 'int' else \
              trial.suggest_float(name, float(p['low']), float(p['high']), log=p.get('log', False))
        for name, p in hpo_config.items()
    }
    params.update(base_params)
    params['early_stopping_rounds'] = early_stopping_rounds
    
    model = xgb.XGBRegressor(**params)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    return mean_absolute_error(y_val, model.predict(X_val))

def _run_hpo(model_type: str, X_train, y_train, config) -> Dict[str, Any]:
    """Runs hyperparameter optimization for a given model type."""
    train_config = config['training']
    hpo_config = train_config['hpo']
    
    # Create validation split for HPO
    X_train_part, X_val, y_train_part, y_val = train_test_split(
        X_train, y_train, test_size=train_config['hpo_test_size'], random_state=train_config['random_state']
    )
    
    base_params = {**train_config['model_params']['base'], 'random_state': train_config['random_state']}
    
    if model_type == 'lgbm':
        base_params.update(train_config['model_params']['lgbm_base'])
        objective = lambda trial: _objective_lgbm(
            trial, X_train_part, y_train_part, X_val, y_val, 
            base_params, config['hpo_params']['lgbm'], train_config['early_stopping_rounds']
        )
    elif model_type == 'xgboost':
        base_params.pop('verbose', None) # XGBoost constructor does not accept 'verbose'.
        base_params.update(train_config['model_params']['xgboost_base'])
        objective = lambda trial: _objective_xgboost(
            trial, X_train_part, y_train_part, X_val, y_val, 
            base_params, config['hpo_params']['xgboost'], train_config['early_stopping_rounds']
        )
    else:
        raise ValueError(f"HPO not configured for model type: {model_type}")

    study = optuna.create_study(direction=hpo_config['direction'])
    study.optimize(objective, n_trials=hpo_config['n_trials'], timeout=hpo_config['timeout'])
    
    logging.info(f"HPO completed for {model_type}. Best MAE: {study.best_value:.4f}")
    logging.info(f"Best parameters: {study.best_params}")
    
    return study.best_params

def _create_time_series_splits(df: pd.DataFrame, config: Dict[str, Any]) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
    """Creates time-based splits for cross-validation using a dynamic expanding window."""
    cv_config = config['training']['cross_validation']
    n_splits = cv_config['n_splits']
    
    sorted_dates = np.sort(df['first_event_date'].unique())
    total_dates = len(sorted_dates)
    
    # Define an initial training size (e.g., 60% of the timeline)
    initial_train_prop = 0.6
    initial_train_idx = int(total_dates * initial_train_prop)
    
    # The rest of the data is divided into n_splits for sequential validation
    remaining_dates = total_dates - initial_train_idx
    if remaining_dates < n_splits:
        raise ValueError(
            f"Not enough data for {n_splits} splits after the initial training period. "
            f"Need at least {n_splits} unique dates for validation, but only {remaining_dates} are available. "
            "Consider reducing 'n_splits' or the data time range."
        )
    
    step_size = remaining_dates // n_splits
    splits = []

    for i in range(n_splits):
        train_end_idx = initial_train_idx + (i * step_size)
        
        # For the last split, ensure it includes all remaining data
        val_end_idx = total_dates - 1 if (i == n_splits - 1) else train_end_idx + step_size - 1
        
        # Define the date boundaries for this fold
        train_end_date = sorted_dates[train_end_idx - 1]
        val_start_date = sorted_dates[train_end_idx]
        val_end_date = sorted_dates[val_end_idx]
        
        train_fold = df[df['first_event_date'] <= train_end_date]
        val_fold = df[(df['first_event_date'] >= val_start_date) & 
                     (df['first_event_date'] <= val_end_date)]
        
        if len(train_fold) > 0 and len(val_fold) > 0:
            splits.append((train_fold, val_fold))
            logging.info(f"Fold {i+1}: Train dates up to {pd.to_datetime(train_end_date).date()}, "
                         f"Val dates from {pd.to_datetime(val_start_date).date()} to {pd.to_datetime(val_end_date).date()}")
            logging.info(f"         Train={len(train_fold)} users, Val={len(val_fold)} users")

    # If no valid splits were created, raise an error to halt the pipeline.
    if not splits:
        raise ValueError("Could not create any valid cross-validation splits with the current configuration. "
                         "Please check 'n_splits' and the time range of your data.")
    
    elif len(splits) != n_splits:
        logging.warning(f"Could only generate {len(splits)} out of {n_splits} requested splits. Please check data distribution.")

    return splits

def _perform_cross_validation(model_name: str, X_features: pd.DataFrame, y: pd.Series, 
                            df: pd.DataFrame, config: Dict[str, Any], best_params: Dict = None) -> Dict[str, List[float]]:
    """Performs time-series cross-validation for a model."""
    logging.info(f"Starting cross-validation for {model_name}")
    
    cv_config = config['training']['cross_validation']
    if not cv_config['enabled']:
        logging.info("Cross-validation is disabled. Skipping.")
        return {}
    
    splits = _create_time_series_splits(df, config)
    cv_scores = {'mae': [], 'rmse': [], 'r2': []}
    
    for fold_idx, (train_fold, val_fold) in enumerate(splits):
        logging.info(f"Processing fold {fold_idx + 1}/{len(splits)}")
        
        # Prepare fold data
        X_train_fold, y_train_fold = _get_features_target(train_fold, config)
        X_val_fold, y_val_fold = _get_features_target(val_fold, config)
        
        X_train_features = X_train_fold.drop(columns=['user_id', 'first_event_date'])
        X_val_features = X_val_fold.drop(columns=['user_id', 'first_event_date'])
        
        # Train model on fold
        fold_model = _train_model_on_fold(model_name, X_train_features, y_train_fold, config, best_params)
        
        # Generate predictions
        if model_name == 'hurdle_lgbm':
            y_prob = fold_model['classifier'].predict_proba(X_val_features)[:, 1]
            y_rev_pred = fold_model['regressor'].predict(X_val_features)
            y_pred_transformed = y_prob * y_rev_pred
        else:
            y_pred_transformed = fold_model.predict(X_val_features)
        
        # Apply inverse transformation if needed
        if config['training'].get('target_transformation'):
            y_pred = np.expm1(y_pred_transformed)
            y_true = np.expm1(y_val_fold)
        else:
            y_pred = y_pred_transformed
            y_true = y_val_fold
        
        # Calculate metrics
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)
        
        cv_scores['mae'].append(mae)
        cv_scores['rmse'].append(rmse)
        cv_scores['r2'].append(r2)
        
        logging.info(f"Fold {fold_idx + 1} - MAE: {mae:.4f}, RMSE: {rmse:.4f}, R2: {r2:.4f}")
    
    # Log summary statistics
    for metric, scores in cv_scores.items():
        mean_score = np.mean(scores)
        std_score = np.std(scores)
        logging.info(f"{model_name} CV {metric.upper()}: {mean_score:.4f} ± {std_score:.4f}")
    
    return cv_scores

def _train_model_on_fold(model_name: str, X_train, y_train, config: Dict[str, Any], best_params: Dict = None):
    """Trains a single model instance on a given fold of data."""
    train_config = config['training']
    base_params = {**train_config['model_params']['base'], 'random_state': train_config['random_state']}
    
    if model_name == 'lgbm':
        params = {**base_params, **train_config['model_params']['lgbm_base'], **(best_params or {})}
        model = lgb.LGBMRegressor(**params)
        model.fit(X_train, y_train)
    elif model_name == 'xgboost':
        base_params.pop('verbose', None)
        params = {**base_params, **train_config['model_params']['xgboost_base'], **(best_params or {})}
        model = xgb.XGBRegressor(**params)
        model.fit(X_train, y_train)
    elif model_name == 'quantile_lgbm':
        params = {**base_params, **train_config['model_params']['quantile_lgbm']}
        model = lgb.LGBMRegressor(**params)
        model.fit(X_train, y_train)
    elif model_name == 'hurdle_lgbm':
        # Classifier
        y_train_binary = (y_train > 0).astype(int)
        clf_params = {**base_params, **train_config['model_params']['hurdle_lgbm']['classifier']}
        classifier = lgb.LGBMClassifier(**clf_params)
        classifier.fit(X_train, y_train_binary)
        # Regressor
        paying_mask = y_train > 0
        reg_params = {**base_params, **train_config['model_params']['hurdle_lgbm']['regressor']}
        regressor = lgb.LGBMRegressor(**reg_params)
        regressor.fit(X_train[paying_mask], y_train[paying_mask])
        model = {'classifier': classifier, 'regressor': regressor}
    else:
        raise ValueError(f"Unknown model name '{model_name}'")
        
    return model

def _select_features(df: pd.DataFrame, config: Dict[str, Any]) -> List[str]:
    """Performs feature selection based on feature importance from a baseline model."""
    logging.info("--- Starting Automated Feature Selection ---")
    fs_config = config['training']['feature_selection']
    X, y = _get_features_target(df, config)
    X_features = X.drop(columns=['user_id', 'first_event_date'])
    
    # Train a quick baseline model for importances
    baseline_model = lgb.LGBMRegressor(random_state=config['training']['random_state'], verbose=-1)
    baseline_model.fit(X_features, y)
    
    importances = pd.DataFrame({
        'feature': X_features.columns,
        'importance': baseline_model.feature_importances_
    })
    
    if fs_config['method'] == 'importance_threshold':
        threshold = fs_config['threshold']
        selected_features = importances[importances['importance'] > threshold]['feature'].tolist()
        logging.info(f"Selected {len(selected_features)} out of {len(X_features.columns)} features "
                     f"with importance > {threshold}.")

    elif fs_config['method'] == 'top_k':
        k = fs_config['k']
        selected_features = importances.nlargest(k, 'importance')['feature'].tolist()
        logging.info(f"Selected top {k} features out of {len(X_features.columns)} total features.")

    elif fs_config['method'] == 'percentile':
        percentile = fs_config['percentile']
        if not 0 < percentile <= 100:
            raise ValueError("Percentile for feature selection must be between 0 and 100.")
        
        threshold_value = np.percentile(importances['importance'], 100 - percentile)
        selected_features = importances[importances['importance'] >= threshold_value]['feature'].tolist()
        logging.info(f"Selected top {percentile}% of features ({len(selected_features)} out of {len(X_features.columns)}) "
                     f"with importance >= {threshold_value:.2f}.")

    else:
        raise ValueError(f"Unsupported feature selection method: {fs_config['method']}")
        
    # Always keep essential ID and date columns for data handling
    return ['user_id', 'first_event_date', config['training']['target_column']] + selected_features

def train_pipeline(features_df: pd.DataFrame, config: Dict[str, Any]):
    """Main function to orchestrate the complete model training and evaluation pipeline."""
    logging.info("--- Starting model training pipeline ---")
    train_config = config['training']
    optuna.logging.enable_propagation()
    optuna.logging.disable_default_handler()
    
    # --- 1. Final Hold-out Split ---
    logging.info("Creating final hold-out test set based on user acquisition date...")
    sorted_dates = np.sort(features_df['first_event_date'].unique())
    split_index = int(len(sorted_dates) * (1 - train_config['test_size']))
    split_date = sorted_dates[split_index]
    
    train_full_df = features_df[features_df['first_event_date'] < split_date]
    test_df = features_df[features_df['first_event_date'] >= split_date]
    logging.info(f"Full training data: {len(train_full_df)} users. Test data: {len(test_df)} users.")

    # --- 2. Automated Feature Selection ---
    if train_config['feature_selection']['enabled']:
        selected_cols = _select_features(train_full_df.copy(), config)
        train_full_df = train_full_df[selected_cols]
        test_df = test_df[selected_cols]

    # --- 3. Prepare Data ---
    X_train_full, y_train_full = _get_features_target(train_full_df, config)
    X_test, y_test = _get_features_target(test_df, config)
    X_train_features = X_train_full.drop(columns=['user_id', 'first_event_date'])
    X_test_features = X_test.drop(columns=['user_id', 'first_event_date'])
    
    # --- 4. Train Models with HPO and Cross-Validation ---
    all_models = {}
    all_metrics = {}
    all_predictions = {}
    cv_results = {}
    hpo_enabled_models = train_config.get('hpo_enabled_models', ['lgbm', 'xgboost'])
    
    models_to_train = [m for m in train_config['models_to_train'] if m != 'ensemble']
    
    for model_name in models_to_train:
        logging.info(f"===== Training Model: {model_name.upper()} =====")
        
        # --- HPO Phase ---
        best_params = {}
        if model_name in hpo_enabled_models:
            logging.info(f"Running hyperparameter optimization for {model_name}")
            best_params = _run_hpo(model_name, X_train_features, y_train_full, config)
        else:
            logging.info(f"Skipping HPO for {model_name} (not in hpo_enabled_models)")
        
        # --- Cross-Validation Phase ---
        cv_scores = _perform_cross_validation(
            model_name, X_train_features, y_train_full, train_full_df, config, best_params
        )
        cv_results[model_name] = cv_scores
        
        # --- Final Model Training ---
        logging.info(f"Training final {model_name} model on full training set")
        final_model = _train_model_on_fold(model_name, X_train_features, y_train_full, config, best_params)
        all_models[model_name] = final_model
        _save_model(final_model, model_name, config)
        
        # --- Evaluation on Test Set ---
        y_test_actual = np.expm1(y_test) if train_config.get('target_transformation') else y_test
        
        if model_name == 'hurdle_lgbm':
            y_prob = final_model['classifier'].predict_proba(X_test_features)[:, 1]
            y_rev_pred = final_model['regressor'].predict(X_test_features)
            y_pred_transformed = y_prob * y_rev_pred
        else:
            y_pred_transformed = final_model.predict(X_test_features)
            
        y_pred = np.expm1(y_pred_transformed) if train_config.get('target_transformation') else y_pred_transformed
        all_predictions[model_name] = y_pred
        
        metrics = evaluate_model(y_test_actual, y_pred, test_df, final_model, X_test_features.columns, model_name, config)
        all_metrics[model_name] = metrics

    # Save cross-validation results
    _save_cv_results(cv_results, config)

    # --- 5. Create and Evaluate Ensemble Model ---
    if 'ensemble' in train_config['models_to_train'] and len(all_models) > 1:
        logging.info("===== Creating and Evaluating Ensemble Model =====")
        ensemble_config = train_config['ensemble_model']
        candidate_models = [m for m in ensemble_config['candidate_models'] if m in all_models]
        
        if len(candidate_models) < 2:
            logging.warning("Not enough candidate models for ensemble. Skipping ensemble creation.")
        else:
            # Calculate weights based on cross-validation performance
            if cv_results:
                cv_mae_scores = {m: np.mean(cv_results[m]['mae']) for m in candidate_models if m in cv_results}
                if cv_mae_scores:
                    # Use CV scores for weighting
                    inverse_scores = np.array([1 / (cv_mae_scores[m] + 1e-6) for m in candidate_models])
                    weights = inverse_scores / inverse_scores.sum()
                    ensemble_weights = dict(zip(candidate_models, weights))
                    logging.info(f"Ensemble weights (based on CV MAE): {ensemble_weights}")
                else:
                    # Fallback to test set performance
                    metric_values = np.array([all_metrics[m]['user_mae'] for m in candidate_models])
                    inverse_metrics = 1 / (metric_values + 1e-6)
                    weights = inverse_metrics / inverse_metrics.sum()
                    ensemble_weights = dict(zip(candidate_models, weights))
                    logging.info(f"Ensemble weights (based on test MAE): {ensemble_weights}")
            else:
                # Equal weights fallback
                ensemble_weights = {m: 1.0/len(candidate_models) for m in candidate_models}
                logging.info(f"Equal ensemble weights: {ensemble_weights}")

            ensemble_artifact = {'weights': ensemble_weights, 'models': candidate_models}
            _save_model(ensemble_artifact, 'ensemble', config)
            
            # Generate ensemble predictions
            ensemble_preds = np.zeros_like(y_test_actual)
            for model_name, weight in ensemble_weights.items():
                ensemble_preds += weight * all_predictions[model_name]
            
            all_predictions['ensemble'] = ensemble_preds
            
            metrics = evaluate_model(y_test_actual, ensemble_preds, test_df, None, X_test_features.columns, 'ensemble', config)
            all_metrics['ensemble'] = metrics
        
    # --- 6. Final Comprehensive Evaluation ---
    y_test_actual = np.expm1(y_test) if train_config.get('target_transformation') else y_test
    run_comprehensive_evaluation(all_predictions, y_test_actual, test_df, all_metrics, config)
    
    # Also plot feature correlation for the best model
    if all_metrics:
        from .evaluation import plot_feature_correlation_heatmap
        best_model_name = min(all_metrics.keys(), key=lambda k: all_metrics[k]['user_mae'])
        best_model = all_models.get(best_model_name)
        if best_model and best_model_name != 'ensemble':
            plots_dir = Path(config['paths']['plots'])
            plot_feature_correlation_heatmap(best_model, X_train_features, train_config['correlation_matrix_features'], plots_dir)

    logging.info("Model training pipeline finished.")