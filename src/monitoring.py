# src/monitoring.py

import pandas as pd
import numpy as np
import logging
import warnings
from pathlib import Path
from typing import Dict, Any, List
from datetime import datetime
import json
from src.data_loader import load_data
from src.feature_engineering import create_features

# Matplotlib imports for correlation matrix generation
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import base64
from io import BytesIO

# Try to import evidently, but make it optional
try:
    from evidently.report import Report
    from evidently.metric_preset import DataDriftPreset, DataQualityPreset
    from evidently.metrics import (
        DatasetDriftMetric,
        DatasetMissingValuesMetric,
        DatasetCorrelationsMetric,  # For correlation matrix
        ColumnCorrelationsMetric,   # For target correlation
    )
    from evidently.pipeline.column_mapping import ColumnMapping
    EVIDENTLY_AVAILABLE = True
except ImportError:
    EVIDENTLY_AVAILABLE = False
    logging.warning("Evidently AI not available. Monitoring will use basic drift detection.")

def _json_numpy_serializer(obj):
    """
    Custom JSON serializer for objects not serializable by default json code,
    especially for numpy types. Updated for NumPy 2.0 compatibility.
    """
    # Handle NumPy scalar types
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    elif pd.isna(obj):  # Handle pandas NA values
        return None
    elif hasattr(obj, 'item'):  # Fallback for any remaining NumPy scalars
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

def generate_correlation_matrix_html(df: pd.DataFrame, title: str = "Feature Correlation Matrix") -> str:
    """
    Generates an HTML string containing an embedded correlation matrix heatmap.
    """
    try:
        # Select only numeric columns for correlation
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Remove only exact matches of ID columns, not features that contain these substrings
        exclude_exact = ['user_id']
        numeric_cols = [col for col in numeric_cols if col not in exclude_exact]
        
        logging.info(f"Found {len(numeric_cols)} numeric columns for correlation analysis: {numeric_cols}")
        
        if len(numeric_cols) < 2:
            return f"<div class='section'><h2>{title}</h2><p>Insufficient numeric features ({len(numeric_cols)}) for correlation analysis.</p></div>"
        
        numeric_df = df[numeric_cols].copy()
        
        # Remove constant features (they cause correlation calculation issues)
        constant_cols = []
        for col in numeric_cols:
            if numeric_df[col].nunique() <= 1:
                constant_cols.append(col)
        
        if constant_cols:
            logging.info(f"Removing {len(constant_cols)} constant columns: {constant_cols}")
            numeric_df = numeric_df.drop(columns=constant_cols)
            numeric_cols = [col for col in numeric_cols if col not in constant_cols]
        
        if len(numeric_cols) < 2:
            return f"<div class='section'><h2>{title}</h2><p>After removing constant features, insufficient numeric features for correlation analysis.</p></div>"
        
        # Handle large feature sets by selecting most important ones
        max_features_for_display = 20
        if len(numeric_cols) > max_features_for_display:
            logging.info(f"Too many features ({len(numeric_cols)}) for readable correlation matrix. Selecting top {max_features_for_display} by variance.")
            
            # Calculate variance and select top features
            feature_variances = numeric_df.var().sort_values(ascending=False)
            selected_features = feature_variances.head(max_features_for_display).index.tolist()
            numeric_df = numeric_df[selected_features]
            logging.info(f"Selected features for correlation: {selected_features}")
        
        # Calculate correlation matrix
        try:
            corr_matrix = numeric_df.corr()
        except Exception as corr_error:
            logging.error(f"Error calculating correlation matrix: {corr_error}")
            return f"<div class='section'><h2>{title}</h2><p>Error calculating correlation matrix: {corr_error}</p></div>"
        
        # Set up the plot
        n_features = len(corr_matrix.columns)
        
        # Dynamic figure sizing
        fig_size = max(8, min(15, n_features * 0.7))
        plt.figure(figsize=(fig_size, fig_size))
        
        # Create heatmap with proper settings
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1) if n_features > 8 else None
        
        ax = sns.heatmap(
            corr_matrix,
            annot=n_features <= 15,  # Only show numbers if not too crowded
            mask=mask,
            cmap='RdBu_r',
            center=0,
            square=True,
            fmt='.2f',
            cbar_kws={'shrink': 0.8, 'label': 'Correlation'},
            xticklabels=True,
            yticklabels=True,
            linewidths=0.5
        )
        
        # Set title
        plt.title(title, fontsize=14, pad=20, weight='bold')
        
        # Fix axis labels - this addresses your y-axis issue
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right', fontsize=9)
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9)
        
        # Ensure proper layout
        plt.tight_layout()
        
        # Convert to base64
        buffer = BytesIO()
        plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight', 
                   facecolor='white', edgecolor='none')
        buffer.seek(0)
        img_base64 = base64.b64encode(buffer.getvalue()).decode()
        plt.close()  # Important: close the figure to free memory
        
        return f"""
        <div class="section">
            <h2>{title}</h2>
            <p>Feature correlation matrix ({n_features} numeric features)</p>
            <div style="text-align: center; margin: 20px 0;">
                <img src="data:image/png;base64,{img_base64}" 
                     style="max-width: 100%; height: auto; border: 1px solid #ddd; border-radius: 4px;">
            </div>
            <div style="font-size: 0.9em; color: #666; margin-top: 15px;">
                <p><strong>Reading the matrix:</strong></p>
                <ul style="text-align: left; margin-left: 20px;">
                    <li>Red colors indicate positive correlations (closer to +1)</li>
                    <li>Blue colors indicate negative correlations (closer to -1)</li>
                    <li>White/light colors indicate weak correlations (close to 0)</li>
                    {f"<li>Upper triangle hidden to reduce redundancy</li>" if mask is not None else ""}
                </ul>
            </div>
        </div>
        """
        
    except Exception as e:
        logging.error(f"Error generating correlation matrix: {str(e)}")
        return f"""
        <div class="section">
            <h2>{title}</h2>
            <p style="color: red;">Error generating correlation matrix: {str(e)}</p>
            <p>Available columns: {list(df.columns)}</p>
        </div>
        """

def calculate_distribution_drift(reference_col: pd.Series, current_col: pd.Series,
                               threshold: float = 0.1) -> Dict[str, Any]:
    """
    Calculate basic distribution drift metrics for the fallback report.
    """
    try:
        ref_mean, curr_mean = reference_col.mean(), current_col.mean()
        ref_std, curr_std = reference_col.std(), current_col.std()

        mean_drift = abs(curr_mean - ref_mean) / (abs(ref_mean) + 1e-6)
        std_drift = abs(curr_std - ref_std) / (abs(ref_std) + 1e-6)

        is_drifted = (mean_drift > threshold) or (std_drift > threshold)

        return {
            'mean_drift': mean_drift, 'std_drift': std_drift, 'is_drifted': is_drifted,
            'reference_mean': ref_mean, 'current_mean': curr_mean,
            'reference_std': ref_std, 'current_std': curr_std
        }
    except Exception as e:
        logging.error(f"Error calculating drift for column: {e}")
        return { 'mean_drift': 0, 'std_drift': 0, 'is_drifted': False, 'reference_mean': 0, 
                 'current_mean': 0, 'reference_std': 0, 'current_std': 0, 'error': str(e) }

def generate_basic_drift_report(reference_df: pd.DataFrame, current_df: pd.DataFrame,
                               config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generates a basic drift report when Evidently is not available or fails.
    """
    logging.info("Generating basic drift report as a fallback...")
    drift_threshold = config.get('monitoring', {}).get('alert_thresholds', {}).get('feature_drift', 0.3)
    numeric_cols = reference_df.select_dtypes(include=[np.number]).columns
    common_numeric_cols = [col for col in numeric_cols if col in current_df.columns and col != 'user_id']
    drift_results, drifted_features = {}, []
    for col in common_numeric_cols:
        drift_metrics = calculate_distribution_drift(reference_df[col], current_df[col], drift_threshold)
        drift_results[col] = drift_metrics
        if drift_metrics['is_drifted']: drifted_features.append(col)
    drift_percentage = (len(drifted_features) / len(common_numeric_cols)) * 100 if common_numeric_cols else 0
    return {
        'timestamp': datetime.now().isoformat(),
        'overall_drift': {
            'total_features': len(common_numeric_cols), 'drifted_features_count': len(drifted_features),
            'drift_percentage': drift_percentage, 'drifted_features': drifted_features,
            'is_dataset_drifted': drift_percentage > (drift_threshold * 100)
        },
        'feature_drift': drift_results,
        'data_quality': {
            'reference_shape': reference_df.shape, 'current_shape': current_df.shape,
            'reference_missing': reference_df.isnull().sum().sum(), 'current_missing': current_df.isnull().sum().sum(),
        },
        'configuration': config.get('monitoring', {})
    }

def save_enhanced_drift_report_html(report_data: Dict[str, Any], reference_df: pd.DataFrame, 
                                  current_df: pd.DataFrame, output_path: Path):
    """
    Enhanced HTML report that includes correlation matrices - used when Evidently fallback is needed.
    """
    # Generate correlation matrices
    ref_corr_html = generate_correlation_matrix_html(reference_df, "Reference Data - Feature Correlations")
    curr_corr_html = generate_correlation_matrix_html(current_df, "Current Data - Feature Correlations")
    
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Data Drift Monitoring Report</title>
        <style>
            body {{font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; margin: 0; padding: 20px; background-color: #f5f5f5;}}
            .container {{max-width: 1200px; margin: 0 auto; background: white; border-radius: 8px; box-shadow: 0 2px 10px rgba(0,0,0,0.1);}}
            .header {{background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 30px; border-radius: 8px 8px 0 0;}}
            .header h1 {{margin: 0; font-size: 28px;}}
            .header p {{margin: 10px 0 0 0; opacity: 0.9;}}
            .section {{margin: 20px; padding: 20px; background: white; border-radius: 6px; border-left: 4px solid #667eea;}}
            .metric {{margin: 15px 0; padding: 10px; background: #f8f9fa; border-radius: 4px;}}
            .drifted {{color: #dc3545; font-weight: bold;}}
            .normal {{color: #28a745; font-weight: bold;}}
            table {{border-collapse: collapse; width: 100%; margin-top: 15px;}}
            th, td {{border: 1px solid #dee2e6; padding: 12px; text-align: left;}}
            th {{background-color: #f8f9fa; font-weight: 600;}}
            tr:nth-child(even) {{background-color: #f8f9fa;}}
            .correlation-note {{font-size: 0.9em; color: #6c757d; margin-top: 20px; padding: 15px; background: #f8f9fa; border-radius: 4px;}}
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>Data Drift Monitoring Report</h1>
                <p>Generated on: {report_data['timestamp']}</p>
            </div>
            
            <div class="section">
                <h2>Overall Drift Summary</h2>
                <div class="metric"><strong>Total Features:</strong> {report_data['overall_drift']['total_features']}</div>
                <div class="metric"><strong>Drifted Features:</strong> {report_data['overall_drift']['drifted_features_count']}</div>
                <div class="metric"><strong>Drift Percentage:</strong> {report_data['overall_drift']['drift_percentage']:.1f}%</div>
                <div class="metric"><strong>Dataset Status:</strong> 
                    <span class="{'drifted' if report_data['overall_drift']['is_dataset_drifted'] else 'normal'}">
                        {'DRIFTED' if report_data['overall_drift']['is_dataset_drifted'] else 'NORMAL'}
                    </span>
                </div>
            </div>
            
            {ref_corr_html}
            {curr_corr_html}
            
            <div class="section">
                <h2>Data Quality Comparison</h2>
                <table>
                    <tr><th>Metric</th><th>Reference Dataset</th><th>Current Dataset</th></tr>
                    <tr><td>Dataset Shape</td><td>{report_data['data_quality']['reference_shape']}</td><td>{report_data['data_quality']['current_shape']}</td></tr>
                    <tr><td>Missing Values</td><td>{report_data['data_quality']['reference_missing']}</td><td>{report_data['data_quality']['current_missing']}</td></tr>
                </table>
            </div>
            
            <div class="section">
                <h2>Feature Drift Details</h2>
                <table>
                    <tr><th>Feature</th><th>Mean Drift</th><th>Std Drift</th><th>Status</th></tr>
    """
    
    for feature, metrics in report_data['feature_drift'].items():
        status = 'DRIFTED' if metrics['is_drifted'] else 'NORMAL'
        status_class = 'drifted' if metrics['is_drifted'] else 'normal'
        html_content += f"""
                    <tr>
                        <td>{feature}</td>
                        <td>{metrics['mean_drift']:.4f}</td>
                        <td>{metrics['std_drift']:.4f}</td>
                        <td class="{status_class}">{status}</td>
                    </tr>
        """
    
    html_content += f"""
                </table>
            </div>
            
            <div class="correlation-note">
                <h3>Understanding the Correlation Matrices</h3>
                <p><strong>What they show:</strong> The correlation matrices above display the linear relationships between numeric features in your reference and current datasets.</p>
                <ul>
                    <li><strong>Strong positive correlation (red, close to +1):</strong> Features that increase together</li>
                    <li><strong>Strong negative correlation (blue, close to -1):</strong> When one feature increases, the other decreases</li>
                    <li><strong>Weak correlation (white, close to 0):</strong> No clear linear relationship</li>
                </ul>
                <p><strong>Why it matters:</strong> Significant changes in feature correlations between reference and current data can indicate structural shifts in your data that may affect model performance.</p>
            </div>
        </div>
    </body>
    </html>
    """
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)

def save_drift_report_html(report_data: Dict[str, Any], output_path: Path):
    """
    Saves a basic HTML drift report when Evidently is not available - legacy function maintained for compatibility.
    """
    html_content = f"""
    <!DOCTYPE html><html><head><title>Data Drift Monitoring Report</title>
    <style>body{{font-family:Arial,sans-serif;margin:20px}}.header{{background-color:#f0f0f0;padding:20px;margin-bottom:20px}}.section{{margin-bottom:30px}}.metric{{margin:10px 0}}.drifted{{color:red;font-weight:bold}}.normal{{color:green}}table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #ddd;padding:8px;text-align:left}}th{{background-color:#f2f2f2}}</style>
    </head><body><div class="header"><h1>Data Drift Monitoring Report</h1><p>Generated on: {report_data['timestamp']}</p></div>
    <div class="section"><h2>Overall Drift Summary</h2>
    <div class="metric">Total Features: {report_data['overall_drift']['total_features']}</div>
    <div class="metric">Drifted Features: {report_data['overall_drift']['drifted_features_count']}</div>
    <div class="metric">Drift Percentage: {report_data['overall_drift']['drift_percentage']:.1f}%</div>
    <div class="metric">Dataset Status: <span class="{'drifted' if report_data['overall_drift']['is_dataset_drifted'] else 'normal'}">
    {'DRIFTED' if report_data['overall_drift']['is_dataset_drifted'] else 'NORMAL'}</span></div></div>
    <div class="section"><h2>Data Quality</h2><table><tr><th>Metric</th><th>Reference</th><th>Current</th></tr>
    <tr><td>Dataset Shape</td><td>{report_data['data_quality']['reference_shape']}</td><td>{report_data['data_quality']['current_shape']}</td></tr>
    <tr><td>Missing Values</td><td>{report_data['data_quality']['reference_missing']}</td><td>{report_data['data_quality']['current_missing']}</td></tr>
    </table></div><div class="section"><h2>Feature Drift Details</h2><table><tr><th>Feature</th><th>Mean Drift</th><th>Std Drift</th><th>Status</th></tr>
    """
    for feature, metrics in report_data['feature_drift'].items():
        status = 'DRIFTED' if metrics['is_drifted'] else 'NORMAL'
        html_content += f"<tr><td>{feature}</td><td>{metrics['mean_drift']:.4f}</td><td>{metrics['std_drift']:.4f}</td><td class='{'drifted' if metrics['is_drifted'] else 'normal'}'>{status}</td></tr>"
    html_content += """</table></div></body></html>"""
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)

def _suppress_evidently_warnings():
    """
    Contextually suppress specific warnings from Evidently AI that don't affect functionality.
    """
    warnings.filterwarnings('ignore', message='.*is a constant feature.*', category=UserWarning)
    warnings.filterwarnings('ignore', message='.*Converting input from bool to.*', category=RuntimeWarning)
    warnings.filterwarnings('ignore', message='.*The figure layout has changed to tight.*', category=UserWarning)

def _generate_monitoring_summary(config: Dict[str, Any], report_path: Path):
    """
    Generates the detailed summary text file of the monitoring results.
    """
    try:
        summary_path = report_path.parent / "monitoring_summary.txt"
        with open(summary_path, 'w') as f:
            f.write("="*60 + "\nDATA DRIFT MONITORING SUMMARY\n" + "="*60 + "\n\n")
            f.write(f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Monitoring Period: {config.get('monitoring', {}).get('monitoring_days', 30)} days\n\n")
            f.write("MONITORING CONFIGURATION:\n" + "-"*30 + "\n")
            monitoring_config = config.get('monitoring', {})
            for key, value in monitoring_config.items():
                f.write(f"  {key}: {value}\n")
            f.write(f"\nDetailed Report: {report_path.name}\n")
            f.write("\nRECOMMENDATIONS:\n" + "-"*20 + "\n")
            f.write("1. Review the detailed HTML report for specific drift metrics\n")
            f.write("2. Monitor key business metrics alongside feature drift\n")
            f.write("3. Set up automated alerts for critical drift thresholds\n")
            f.write("4. Consider model retraining if significant drift is detected\n")
            f.write("5. Pay attention to correlation matrix changes between reference and current data\n")
        logging.info(f"Monitoring summary saved to: {summary_path}")
    except Exception as e:
        logging.error(f"Error generating monitoring summary: {e}")

def run_monitoring_pipeline(config: Dict[str, Any], raw_df: pd.DataFrame):
    """
    Runs the definitive monitoring pipeline, generating the optimal report format with a robust fallback.
    """
    logging.info("--- Starting Final Monitoring Pipeline ---")
    if not EVIDENTLY_AVAILABLE:
        logging.error("Evidently AI library not found. Running basic fallback monitoring.")
    
    monitoring_config = config['monitoring']
    paths = config['paths']
    reference_path = Path(monitoring_config['reference_features_path'])
    if not reference_path.exists():
        logging.error(f"Reference features file not found at {reference_path}. Please run 'train' mode first.")
        return

    logging.info(f"Loading reference data from {reference_path}")
    reference_df = pd.read_parquet(reference_path)

    # Prepare current data
    raw_df['first_event_date'] = pd.to_datetime(raw_df['first_event_date'])
    monitoring_days = monitoring_config.get('monitoring_days', 30)
    current_cutoff_date = raw_df['first_event_date'].max() - pd.Timedelta(days=monitoring_days)
    current_raw_df = raw_df[raw_df['first_event_date'] >= current_cutoff_date]

    if current_raw_df.empty:
        logging.error("No recent data for monitoring period. Halting.")
        return

    logging.info(f"Generating features for current data (from {current_cutoff_date.date()} onward)...")
    current_df = create_features(
        current_raw_df,
        config['feature_engineering']['days_to_consider'],
        config['feature_engineering']['event_names']
    )

    # Align columns and sample data
    common_cols = list(set(reference_df.columns) & set(current_df.columns))
    reference_aligned = reference_df[common_cols].copy()
    current_aligned = current_df[common_cols].copy()
    sample_size = monitoring_config.get('monitoring_sample_size', 50000)
    if len(reference_aligned) > sample_size:
        reference_aligned = reference_aligned.sample(n=sample_size, random_state=config['training']['random_state'])
    if len(current_aligned) > sample_size:
        current_aligned = current_aligned.sample(n=sample_size, random_state=config['training']['random_state'])

    logging.info(f"Comparing {len(common_cols)} features between reference ({len(reference_aligned)} samples) "
                 f"and current ({len(current_aligned)} samples) datasets.")

    report_path_html = Path(paths['monitoring_report'])
    report_path_json = report_path_html.with_suffix('.json')
    report_path_html.parent.mkdir(parents=True, exist_ok=True)
    
    use_evidently = EVIDENTLY_AVAILABLE
    if use_evidently:
        try:
            logging.info("Generating comprehensive drift report using Evidently AI...")
            _suppress_evidently_warnings()
            
            # --- ENHANCED FEATURE TYPE IDENTIFICATION ---
            categorical_features: List[str] = []
            numerical_features: List[str] = []
            low_cardinality_threshold = 15 # Treat integer columns with <=15 unique values as categorical

            for col in reference_aligned.columns:
                # Skip IDs, dates, and the target variable from feature analysis
                if 'user_id' in col or 'date' in col or config['training']['target_column'] in col:
                    continue

                # Rule 1: One-hot encoded features are categorical
                is_one_hot = ('country_' in col or 'operating_system_' in col)
                
                # Rule 2: Low-cardinality integer columns are treated as categorical
                is_low_cardinality_int = (
                    pd.api.types.is_integer_dtype(reference_aligned[col].dtype) and
                    reference_aligned[col].nunique() <= low_cardinality_threshold
                )
                
                # Rule 3: Object/string columns are categorical
                is_object_type = pd.api.types.is_object_dtype(reference_aligned[col].dtype)

                if is_one_hot or is_low_cardinality_int or is_object_type:
                    categorical_features.append(col)
                elif pd.api.types.is_numeric_dtype(reference_aligned[col]):
                    numerical_features.append(col)
            
            logging.info(f"Identified {len(categorical_features)} categorical features for drift analysis.")
            logging.info(f"Identified {len(numerical_features)} numerical features for drift analysis.")

            column_mapping = ColumnMapping(
                target=config['training']['target_column'],
                prediction=None, # We are monitoring features, not predictions
                categorical_features=categorical_features,
                numerical_features=numerical_features,
            )

            # Enhanced metrics list with correlation support
            metrics_list = [
                DataDriftPreset(),
                DataQualityPreset(),
            ]
            
            # Try to add correlation metrics - gracefully handle if not available
            try:
                metrics_list.append(DatasetCorrelationsMetric())
                logging.info("Added dataset correlation metric to report.")
                
                # Add target correlation if target is in the data
                if config['training']['target_column'] in reference_aligned.columns:
                    metrics_list.append(ColumnCorrelationsMetric(column_name=config['training']['target_column']))
                    logging.info(f"Added target correlation metric for {config['training']['target_column']}.")
            except Exception as corr_error:
                logging.warning(f"Could not add correlation metrics: {corr_error}. Report will continue without correlation analysis.")

            drift_report = Report(metrics=metrics_list)
            
            drift_report.run(reference_data=reference_aligned, current_data=current_aligned, column_mapping=column_mapping)
            
            drift_report.save_html(str(report_path_html))
            report_dict = drift_report.as_dict()
            with open(report_path_json, 'w') as f:
                json.dump(report_dict, f, indent=4, default=_json_numpy_serializer)

            logging.info(f"Evidently HTML report saved to: {report_path_html}")
            logging.info(f"Evidently JSON report saved to: {report_path_json}")

        except Exception as e:
            logging.error(f"Error processing Evidently report: {e}. Falling back to basic drift detection.")
            use_evidently = False

    if not use_evidently:
        report_data = generate_basic_drift_report(reference_aligned, current_aligned, config)
        # Use enhanced HTML report with correlation matrices
        save_enhanced_drift_report_html(report_data, reference_aligned, current_aligned, report_path_html)
        logging.info(f"Enhanced drift report with correlation matrices saved to: {report_path_html}")
        with open(report_path_json, 'w') as f:
            json.dump(report_data, f, indent=4, default=_json_numpy_serializer)
        logging.info(f"Basic JSON report saved to: {report_path_json}")

    _generate_monitoring_summary(config, report_path_html)
    logging.info("--- Final Monitoring Pipeline Complete ---")