# src/evaluation.py

import pandas as pd
import numpy as np
import logging
import matplotlib.pyplot as plt
import matplotlib.colors as colors
import seaborn as sns
import shap
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from scipy import stats
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import json
from datetime import datetime

def calculate_cohort_mape(df: pd.DataFrame) -> float:
    """Calculates the Mean Absolute Percentage Error on a cohort level."""
    cohort_revenue = df.groupby('first_event_date').agg(
        actual_revenue=('first_year_revenue', 'sum'),
        predicted_revenue=('predicted_ltv', 'sum')
    )
    
    non_zero_actuals = cohort_revenue['actual_revenue'] != 0
    if not non_zero_actuals.any():
        logging.warning("No cohorts with non-zero actual revenue. MAPE is NaN.")
        return float('nan')
        
    mape = np.mean(
        np.abs((cohort_revenue['actual_revenue'][non_zero_actuals] - cohort_revenue['predicted_revenue'][non_zero_actuals]) /
               cohort_revenue['actual_revenue'][non_zero_actuals])
    ) * 100
    
    return mape

def format_analysis_table(df: pd.DataFrame) -> str:
    """Formats the final analysis dataframe into a clean, readable ASCII table."""
    headers = df.columns.tolist()
    col_widths = {col: max(len(str(x)) for x in df[col].tolist() + [col]) for col in headers}
    header_str = " | ".join(f"{h:<{col_widths[h]}}" for h in headers)
    separator_str = "-+-".join("-" * col_widths[h] for h in headers)
    row_strs = [
        " | ".join(f"{str(row[h]):<{col_widths[h]}}" for h in headers)
        for _, row in df.iterrows()
    ]
    return "\n".join([header_str, separator_str] + row_strs)

def analyze_customer_value_distribution(eval_df: pd.DataFrame) -> Optional[pd.DataFrame]:
    """
    Segments users into value tiers and a 'Predicted Non-Payers' group,
    then calculates in-depth business metrics for each segment.
    """
    logging.info("--- Customer Value Distribution Analysis (Based on Predictions) ---")
    
    df = eval_df.copy()
    zero_threshold = 0.01
    non_payer_df = df[df['predicted_ltv'] <= zero_threshold].copy()
    payer_df = df[df['predicted_ltv'] > zero_threshold].copy()
    
    logging.info(f"Segmenting {len(df)} users: {len(payer_df)} predicted payers, {len(non_payer_df)} predicted non-payers.")

    analysis_dfs = []

    if not payer_df.empty:
        tier_labels = ['Iron', 'Bronze', 'Silver', 'Gold', 'Diamond']
        try:
            payer_df['Tier'] = pd.qcut(payer_df['predicted_ltv'], q=5, labels=tier_labels, duplicates='drop')
        except ValueError:
            logging.warning("Could not create 5 dynamic tiers. Falling back to a simpler split.")
            payer_df['Tier'] = pd.qcut(payer_df['predicted_ltv'], q=2, labels=['Bronze', 'Gold'], duplicates='drop')
        
        paying_analysis = payer_df.groupby('Tier', observed=True).agg(
            User_Count=('user_id', 'count'),
            Avg_Predicted_LTV=('predicted_ltv', 'mean'),
            Avg_Actual_LTV=('first_year_revenue', 'mean'),
            Total_Actual_Revenue=('first_year_revenue', 'sum')
        )
        analysis_dfs.append(paying_analysis)

    if not non_payer_df.empty:
        non_payer_analysis = pd.DataFrame({
            'User_Count': [non_payer_df['user_id'].count()],
            'Avg_Predicted_LTV': [non_payer_df['predicted_ltv'].mean()],
            'Avg_Actual_LTV': [non_payer_df['first_year_revenue'].mean()],
            'Total_Actual_Revenue': [non_payer_df['first_year_revenue'].sum()]
        }, index=pd.Index(['Zero-LTV'], name='Tier'))
        analysis_dfs.append(non_payer_analysis)

    if not analysis_dfs:
        logging.warning("No data available for customer value analysis.")
        return None
    
    final_analysis = pd.concat(analysis_dfs).reset_index()
    total_users = df.shape[0]
    total_actual_revenue = df['first_year_revenue'].sum()
    overall_avg_actual_ltv = df['first_year_revenue'].mean()

    final_analysis['%_of_Total_Revenue'] = (final_analysis['Total_Actual_Revenue'] / total_actual_revenue * 100) if total_actual_revenue > 0 else 0.0
    final_analysis['%_of_Users'] = (final_analysis['User_Count'] / total_users) * 100
    final_analysis['Lift_vs_Avg_LTV'] = final_analysis['Avg_Actual_LTV'] / (overall_avg_actual_ltv + 1e-6)
    
    final_analysis = final_analysis.sort_values(by='Avg_Predicted_LTV', ascending=False).reset_index(drop=True)
    
    formatted_analysis = final_analysis.copy()
    formatted_analysis['User_Count'] = formatted_analysis['User_Count'].map('{:,.0f}'.format)
    formatted_analysis['Avg_Predicted_LTV'] = formatted_analysis['Avg_Predicted_LTV'].map('${:,.2f}'.format)
    formatted_analysis['Avg_Actual_LTV'] = formatted_analysis['Avg_Actual_LTV'].map('${:,.2f}'.format)
    formatted_analysis['Total_Actual_Revenue'] = formatted_analysis['Total_Actual_Revenue'].map('${:,.0f}'.format)
    formatted_analysis['%_of_Users'] = formatted_analysis['%_of_Users'].map('{:.1f}%'.format)
    formatted_analysis['%_of_Total_Revenue'] = formatted_analysis['%_of_Total_Revenue'].map('{:.1f}%'.format)
    formatted_analysis['Lift_vs_Avg_LTV'] = formatted_analysis['Lift_vs_Avg_LTV'].map('{:.2f}x'.format)
    
    formatted_analysis = formatted_analysis[[
        'Tier', '%_of_Users', 'User_Count', 'Avg_Predicted_LTV', 
        'Avg_Actual_LTV', 'Lift_vs_Avg_LTV', 'Total_Actual_Revenue', '%_of_Total_Revenue'
    ]]
    
    logging.info("Analysis of user segments based on their predicted LTV on the test set:")
    logging.info("\n\n" + format_analysis_table(formatted_analysis) + "\n")
    
    return formatted_analysis

def save_evaluation_report(model_name: str, metrics_summary: str, segmentation_table: Optional[pd.DataFrame], config: Dict[str, Any]):
    """Saves evaluation summary to a timestamped file."""
    evaluations_dir = Path(config['paths']['evaluations'])
    evaluations_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = evaluations_dir / f"evaluation_{model_name}_{timestamp}.txt"
    
    with open(report_path, 'w') as f:
        f.write(f"Evaluation Report for: {model_name}\n")
        f.write(f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(metrics_summary)
        if segmentation_table is not None:
            f.write("\n\n--- Customer Value Distribution Analysis ---\n\n")
            f.write(format_analysis_table(segmentation_table))
    
    logging.info(f"Evaluation summary saved to: {report_path}")
    return report_path

def perform_ab_test_analysis(y_true: np.ndarray, predictions_a: np.ndarray, predictions_b: np.ndarray, 
                           model_name_a: str, model_name_b: str, config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Performs statistical A/B testing between two model predictions.
    
    Args:
        y_true: Ground truth values
        predictions_a: Predictions from model A (control)
        predictions_b: Predictions from model B (treatment)
        model_name_a: Name of model A
        model_name_b: Name of model B
        config: Configuration dictionary
    
    Returns:
        Dictionary containing A/B test results
    """
    logging.info(f"--- A/B Testing: {model_name_a} vs {model_name_b} ---")
    
    # Calculate absolute errors for both models
    errors_a = np.abs(y_true - predictions_a)
    errors_b = np.abs(y_true - predictions_b)
    
    # Basic statistics
    mae_a = np.mean(errors_a)
    mae_b = np.mean(errors_b)
    
    # Statistical tests
    # 1. Paired t-test (since we're comparing same users)
    t_stat, t_pvalue = stats.ttest_rel(errors_a, errors_b)
    
    # 2. Wilcoxon signed-rank test (non-parametric alternative)
    wilcoxon_stat, wilcoxon_pvalue = stats.wilcoxon(errors_a, errors_b)
    
    # 3. Effect size (Cohen's d for paired samples)
    diff = errors_a - errors_b
    cohens_d = np.mean(diff) / np.std(diff)
    
    # 4. Confidence interval for difference in means
    diff_mean = np.mean(diff)
    diff_se = np.std(diff) / np.sqrt(len(diff))
    confidence_level = config.get('ab_testing', {}).get('confidence_level', 0.95)
    alpha = 1 - confidence_level
    t_critical = stats.t.ppf(1 - alpha/2, len(diff) - 1)
    ci_lower = diff_mean - t_critical * diff_se
    ci_upper = diff_mean + t_critical * diff_se
    
    # 5. Practical significance threshold
    min_detectable_effect = config.get('ab_testing', {}).get('min_detectable_effect', 0.05)
    is_practically_significant = abs(mae_a - mae_b) > min_detectable_effect
    
    # 6. Power analysis (simplified)
    sample_size = len(y_true)
    
    results = {
        'model_a': model_name_a,
        'model_b': model_name_b,
        'mae_a': mae_a,
        'mae_b': mae_b,
        'mae_difference': mae_a - mae_b,
        'relative_improvement': ((mae_a - mae_b) / mae_a) * 100,
        'sample_size': sample_size,
        'statistical_tests': {
            'paired_ttest': {
                'statistic': t_stat,
                'p_value': t_pvalue,
                'significant': t_pvalue < alpha
            },
            'wilcoxon_signed_rank': {
                'statistic': wilcoxon_stat,
                'p_value': wilcoxon_pvalue,
                'significant': wilcoxon_pvalue < alpha
            }
        },
        'effect_size': {
            'cohens_d': cohens_d,
            'interpretation': _interpret_cohens_d(cohens_d)
        },
        'confidence_interval': {
            'level': confidence_level,
            'lower_bound': ci_lower,
            'upper_bound': ci_upper,
            'contains_zero': ci_lower <= 0 <= ci_upper
        },
        'practical_significance': {
            'threshold': min_detectable_effect,
            'is_significant': is_practically_significant
        }
    }
    
    # Log results
    logging.info(f"MAE - {model_name_a}: {mae_a:.4f}, {model_name_b}: {mae_b:.4f}")
    logging.info(f"Difference (A-B): {mae_a - mae_b:.4f} ({((mae_a - mae_b) / mae_a) * 100:.2f}%)")
    logging.info(f"T-test p-value: {t_pvalue:.6f} ({'significant' if t_pvalue < alpha else 'not significant'})")
    logging.info(f"Effect size (Cohen's d): {cohens_d:.4f} ({_interpret_cohens_d(cohens_d)})")
    logging.info(f"{confidence_level*100:.0f}% CI for difference: [{ci_lower:.4f}, {ci_upper:.4f}]")
    
    return results

def _interpret_cohens_d(d: float) -> str:
    """Interprets Cohen's d effect size."""
    abs_d = abs(d)
    if abs_d < 0.2:
        return "negligible"
    elif abs_d < 0.5:
        return "small"
    elif abs_d < 0.8:
        return "medium"
    else:
        return "large"

def run_ab_test_pipeline(all_predictions: Dict[str, np.ndarray], y_true: np.ndarray, 
                        config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Runs A/B tests between all model pairs and saves results.
    
    Args:
        all_predictions: Dictionary of model predictions
        y_true: Ground truth values
        config: Configuration dictionary
    
    Returns:
        Dictionary containing all A/B test results
    """
    ab_results = {}
    model_names = list(all_predictions.keys())
    
    # Perform pairwise A/B tests
    for i, model_a in enumerate(model_names):
        for j, model_b in enumerate(model_names[i+1:], i+1):
            test_key = f"{model_a}_vs_{model_b}"
            ab_results[test_key] = perform_ab_test_analysis(
                y_true, all_predictions[model_a], all_predictions[model_b],
                model_a, model_b, config
            )
    
    # Save results
    results_dir = Path(config['paths']['reports'])
    results_dir.mkdir(parents=True, exist_ok=True)
    
    ab_results_path = results_dir / "ab_test_results.json"
    with open(ab_results_path, 'w') as f:
        json.dump(ab_results, f, indent=4, default=str)
    
    logging.info(f"A/B test results saved to {ab_results_path}")
    
    # Create A/B test summary report
    _create_ab_test_summary_report(ab_results, results_dir)
    
    return ab_results

def _create_ab_test_summary_report(ab_results: Dict[str, Any], results_dir: Path):
    """Creates a human-readable A/B test summary report."""
    summary_path = results_dir / "ab_test_summary.txt"
    
    with open(summary_path, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("A/B TEST SUMMARY REPORT\n")
        f.write("=" * 60 + "\n\n")
        
        for test_name, results in ab_results.items():
            f.write(f"TEST: {test_name}\n")
            f.write("-" * 40 + "\n")
            f.write(f"Control (A): {results['model_a']}\n")
            f.write(f"Treatment (B): {results['model_b']}\n")
            f.write(f"Sample Size: {results['sample_size']:,}\n\n")
            
            f.write("PERFORMANCE METRICS:\n")
            f.write(f"  MAE (A): {results['mae_a']:.4f}\n")
            f.write(f"  MAE (B): {results['mae_b']:.4f}\n")
            f.write(f"  Difference (A-B): {results['mae_difference']:.4f}\n")
            f.write(f"  Relative Improvement: {results['relative_improvement']:.2f}%\n\n")
            
            f.write("STATISTICAL SIGNIFICANCE:\n")
            ttest = results['statistical_tests']['paired_ttest']
            f.write(f"  T-test p-value: {ttest['p_value']:.6f}")
            f.write(f" ({'SIGNIFICANT' if ttest['significant'] else 'NOT SIGNIFICANT'})\n")
            
            wilcoxon = results['statistical_tests']['wilcoxon_signed_rank']
            f.write(f"  Wilcoxon p-value: {wilcoxon['p_value']:.6f}")
            f.write(f" ({'SIGNIFICANT' if wilcoxon['significant'] else 'NOT SIGNIFICANT'})\n\n")
            
            f.write("EFFECT SIZE:\n")
            effect = results['effect_size']
            f.write(f"  Cohen's d: {effect['cohens_d']:.4f} ({effect['interpretation']})\n\n")
            
            f.write("CONFIDENCE INTERVAL:\n")
            ci = results['confidence_interval']
            f.write(f"  {ci['level']*100:.0f}% CI: [{ci['lower_bound']:.4f}, {ci['upper_bound']:.4f}]\n")
            f.write(f"  Contains zero: {'YES' if ci['contains_zero'] else 'NO'}\n\n")
            
            f.write("PRACTICAL SIGNIFICANCE:\n")
            practical = results['practical_significance']
            f.write(f"  Threshold: {practical['threshold']:.4f}\n")
            f.write(f"  Is significant: {'YES' if practical['is_significant'] else 'NO'}\n\n")
            
            # Recommendation
            if ttest['significant'] and practical['is_significant']:
                if results['mae_difference'] > 0:
                    recommendation = f"RECOMMENDATION: Deploy {results['model_b']} (statistically and practically better)"
                else:
                    recommendation = f"RECOMMENDATION: Keep {results['model_a']} (statistically and practically better)"
            elif ttest['significant'] and not practical['is_significant']:
                recommendation = "OBSERVATION: Statistically significant but effect is small"
            else:
                recommendation = "OBSERVATION: No significant difference detected"
            
            f.write(f"{recommendation}\n")
            f.write("=" * 60 + "\n\n")
    
    logging.info(f"A/B test summary report saved to {summary_path}")

def plot_ab_test_results(ab_results: Dict[str, Any], plots_dir: Path):
    """Creates visualization plots for A/B test results."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    # Extract data for plotting
    test_names = []
    mae_differences = []
    p_values = []
    effect_sizes = []
    ci_lowers = []
    ci_uppers = []
    
    for test_name, results in ab_results.items():
        test_names.append(test_name.replace('_vs_', ' vs '))
        mae_differences.append(results['mae_difference'])
        p_values.append(results['statistical_tests']['paired_ttest']['p_value'])
        effect_sizes.append(results['effect_size']['cohens_d'])
        ci_lowers.append(results['confidence_interval']['lower_bound'])
        ci_uppers.append(results['confidence_interval']['upper_bound'])
    
    # Create subplot figure
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), facecolor='white')
    fig.suptitle('A/B Test Results Summary', fontsize=16, fontweight='bold')
    
    # Plot 1: MAE Differences with Confidence Intervals
    ax1 = axes[0, 0]
    y_pos = np.arange(len(test_names))
    
    # Color code based on significance
    colors = ['green' if p < 0.05 else 'red' for p in p_values]
    
    ax1.barh(y_pos, mae_differences, color=colors, alpha=0.7, edgecolor='black')
    ax1.errorbar(mae_differences, y_pos, xerr=[np.array(mae_differences) - np.array(ci_lowers),
                                              np.array(ci_uppers) - np.array(mae_differences)],
                fmt='none', color='black', capsize=5, capthick=2)
    
    ax1.axvline(x=0, color='black', linestyle='--', alpha=0.5)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(test_names)
    ax1.set_xlabel('MAE Difference (Control - Treatment)')
    ax1.set_title('Performance Differences with 95% CI\n(Green = Significant, Red = Not Significant)')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: P-values
    ax2 = axes[0, 1]
    bars = ax2.bar(range(len(test_names)), p_values, color=colors, alpha=0.7, edgecolor='black')
    ax2.axhline(y=0.05, color='red', linestyle='--', linewidth=2, label='α = 0.05')
    ax2.set_xticks(range(len(test_names)))
    ax2.set_xticklabels(test_names, rotation=45, ha='right')
    ax2.set_ylabel('P-value')
    ax2.set_title('Statistical Significance (T-test)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Add p-value labels on bars
    for i, (bar, pval) in enumerate(zip(bars, p_values)):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + max(p_values)*0.01,
                f'{pval:.4f}', ha='center', va='bottom', fontsize=9)
    
    # Plot 3: Effect Sizes
    ax3 = axes[1, 0]
    effect_colors = ['red' if abs(d) < 0.2 else 'orange' if abs(d) < 0.5 else 'yellow' if abs(d) < 0.8 else 'green' 
                     for d in effect_sizes]
    
    bars = ax3.bar(range(len(test_names)), effect_sizes, color=effect_colors, alpha=0.7, edgecolor='black')
    ax3.set_xticks(range(len(test_names)))
    ax3.set_xticklabels(test_names, rotation=45, ha='right')
    ax3.set_ylabel("Cohen's d")
    ax3.set_title('Effect Sizes\n(Red=Negligible, Orange=Small, Yellow=Medium, Green=Large)')
    ax3.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Summary heatmap
    ax4 = axes[1, 1]
    
    # Create summary matrix
    summary_data = []
    for results in ab_results.values():
        row = [
            1 if results['statistical_tests']['paired_ttest']['significant'] else 0,
            1 if results['practical_significance']['is_significant'] else 0,
            1 if abs(results['effect_size']['cohens_d']) >= 0.5 else 0,
            1 if results['mae_difference'] > 0 else 0  # Control better than treatment
        ]
        summary_data.append(row)
    
    summary_df = pd.DataFrame(summary_data, 
                             columns=['Statistical\nSignificant', 'Practical\nSignificant', 
                                     'Medium+\nEffect Size', 'Control\nBetter'],
                             index=[name.replace('_vs_', '\nvs ') for name in ab_results.keys()])
    
    im = ax4.imshow(summary_df.values, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
    ax4.set_xticks(range(len(summary_df.columns)))
    ax4.set_xticklabels(summary_df.columns, rotation=45, ha='right')
    ax4.set_yticks(range(len(summary_df.index)))
    ax4.set_yticklabels(summary_df.index)
    ax4.set_title('A/B Test Summary Matrix\n(Green=Yes, Red=No)')
    
    # Add text annotations
    for i in range(len(summary_df.index)):
        for j in range(len(summary_df.columns)):
            text = 'Yes' if summary_df.values[i, j] == 1 else 'No'
            ax4.text(j, i, text, ha='center', va='center', 
                    color='white' if summary_df.values[i, j] == 0 else 'black', fontweight='bold')
    
    plt.tight_layout()
    save_path = plots_dir / "_ab_test_results.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    
    logging.info(f"A/B test results plot saved to {save_path}")

def truncated(cmap, n_colors=None, start=0.0, end=0.5):
    """Creates a truncated version of a colormap and returns a list of colors."""
    # Handle both string names and direct colormap objects
    if isinstance(cmap, str):
        original_cmap = plt.colormaps[cmap]
        cmap_name = cmap
    else:
        original_cmap = cmap
        cmap_name = cmap.name
    
    # Create the truncated colormap object
    truncated_cmap = colors.LinearSegmentedColormap.from_list(
        f'{cmap_name}_trunc_{start}_{end}', 
        original_cmap(np.linspace(start, end, 256))
    )
    
    if n_colors is None:
        return truncated_cmap
    else:
        palette_colors = truncated_cmap(np.linspace(0, 1, n_colors)).tolist()
        return palette_colors

def generate_report(model_name: str, metrics: dict, report_dir: Path):
    report_path = report_dir / f"{model_name}_evaluation_report.json"
    with open(report_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    logging.info(f"Saved evaluation report to {report_path}")

def plot_cohort_level_evaluation(df_test, y_pred, model_name: str, plots_dir: Path, config: dict):
    """Generates a line plot comparing actual vs. predicted total revenue by user acquisition cohort."""
    target_col = config['training']['target_column']
    eval_df = df_test[['first_event_date']].copy()
    eval_df['actual_revenue'] = df_test[target_col]
    eval_df['predicted_revenue'] = y_pred
    cohort_revenue = eval_df.groupby('first_event_date').sum()
    
    # Set up the figure with white background
    plt.figure(figsize=(15, 7), facecolor='white')
    ax = plt.gca()
    ax.set_facecolor('white')
    
    cohort_revenue['actual_revenue'].plot(label='Actual Cohort Revenue', linewidth=2)
    cohort_revenue['predicted_revenue'].plot(label='Predicted Cohort Revenue', linestyle='--', linewidth=2)
    
    plt.title(f"Cohort-Level Evaluation: Daily Revenue ({model_name})", color='black', fontsize=14, pad=20)
    plt.xlabel("Cohort Date", color='black', fontsize=12)
    plt.ylabel("Total 1-Year Revenue", color='black', fontsize=12)
    
    # Customize legend
    legend = plt.legend()
    legend.get_frame().set_facecolor('white')
    legend.get_frame().set_edgecolor('black')
    for text in legend.get_texts():
        text.set_color('black')
    
    # Customize grid
    plt.grid(True, color='gray', linestyle='-', alpha=0.3)
    
    # Customize tick colors
    ax.tick_params(colors='black')
    
    # Customize spines
    for spine in ax.spines.values():
        spine.set_color('black')
    
    plt.tight_layout()
    save_path = plots_dir / f"{model_name}_cohort_level_evaluation.png"
    plt.savefig(save_path, dpi=150, facecolor='white', edgecolor='black')
    plt.close()

def plot_error_analysis_by_decile(y_true, y_pred, model_name: str, plots_dir: Path):
    """Generates and saves a plot showing MAE by actual revenue decile."""
    logging.info(f"Performing error analysis by revenue decile for {model_name}...")
    try:
        df = pd.DataFrame({'actual': y_true, 'predicted': y_pred})
        df['error'] = (df['actual'] - df['predicted']).abs()
        
        # Create deciles, handling the case of many zero-revenue users
        non_zero_revenue = df[df['actual'] > 0].copy()
        zero_revenue = df[df['actual'] == 0]
        
        # Calculate deciles only for users with revenue
        if not non_zero_revenue.empty:
            non_zero_revenue['decile'] = pd.qcut(non_zero_revenue['actual'], 10, labels=False, duplicates='drop')
            decile_mae = non_zero_revenue.groupby('decile')['error'].mean().reset_index()
            # Get the actual revenue range for each decile for better labels
            decile_ranges = non_zero_revenue.groupby('decile')['actual'].agg(['min', 'max']).reset_index()
            decile_mae = pd.merge(decile_mae, decile_ranges, on='decile')
            decile_mae['decile_label'] = decile_mae.apply(lambda row: f"D{row['decile']}\n(${row['min']:.1f}-${row['max']:.1f})", axis=1)
        
        # Calculate MAE for zero-revenue users
        zero_mae = zero_revenue['error'].mean()

        plt.figure(figsize=(14, 7))
        if not non_zero_revenue.empty:
            sns.barplot(
                x='decile_label',
                y='error',
                data=decile_mae,
                palette=truncated('Reds_r', len(decile_mae))[::-1],
                hue='decile_label',
                legend=False
            )
        
        # Add a line for the zero-revenue error
        if pd.notna(zero_mae):
             plt.axhline(y=zero_mae, color='r', linestyle='--', label=f'MAE for Zero Revenue Users (${zero_mae:.2f})')
             plt.legend()

        plt.title(f'Mean Absolute Error by Actual Revenue Decile ({model_name})', fontsize=14, pad=20)
        plt.xlabel('Revenue Decile (for paying users)', fontsize=12)
        plt.ylabel('Mean Absolute Error (MAE)', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        save_path = plots_dir / f"{model_name}_error_analysis_decile.png"
        plt.savefig(save_path, dpi=150)
        plt.close()
    except Exception as e:
        logging.error(f"Could not generate error analysis plot: {e}")

def plot_feature_importance(model, features, model_name: str, plots_dir: Path):
    """Generates a bar plot of the top 20 most important features for a given model."""
    if not hasattr(model, 'feature_importances_'):
        logging.warning(f"Model {model_name} does not have feature_importances_ attribute.")
        return
    importance_df = pd.DataFrame({'feature': features, 'importance': model.feature_importances_}).sort_values('importance', ascending=False).head(20)
    
    plt.figure(figsize=(10, 8))
    sns.barplot(
        x='importance', 
        y='feature', 
        data=importance_df, 
        palette=truncated('Blues_r', len(importance_df)),
        hue='feature',
        legend=False
    )
    
    plt.title(f"Top 20 Feature Importances ({model_name})", fontsize=14, pad=20)
    plt.ylabel("Feature", fontsize=12)
    if 'xgb' in model_name:
        plt.xlabel("Importance (Feature Weight)", fontsize=12)
    else: 
        plt.xlabel("Importance (Split Count)", fontsize=12)
    plt.tight_layout()
    save_path = plots_dir / f"{model_name}_feature_importance.png"
    plt.savefig(save_path, dpi=150)
    plt.close()

def plot_shap_dependence(shap_values, X_test_features: pd.DataFrame, model_name: str, plots_dir: Path, top_n: int = 3):
    """Generates and saves SHAP dependence plots."""
    logging.info(f"Generating SHAP dependence plots for top {top_n} features of {model_name}...")
    shap_values_to_use = shap_values[1] if isinstance(shap_values, list) else shap_values
    mean_abs_shap = np.abs(shap_values_to_use).mean(axis=0)
    top_feature_indices = np.argsort(mean_abs_shap)[::-1][:top_n]
    top_features = X_test_features.columns[top_feature_indices]

    for feature in top_features:
        try:
            fig, ax = plt.subplots(figsize=(12, 8))
            shap.dependence_plot(
                feature, 
                shap_values_to_use, 
                X_test_features, 
                interaction_index="auto", 
                ax=ax,
                show=False
            )
            
            ax.set_title(f"SHAP Dependence Plot for '{feature}' ({model_name})", fontsize=14)
            fig.tight_layout()
            fig.savefig(plots_dir / f"{model_name}_shap_dependence_{feature}.png", bbox_inches='tight', dpi=150)
            plt.close(fig)
            
        except Exception as e:
            logging.error(f"Could not generate SHAP dependence plot for feature '{feature}': {e}")
    logging.info("SHAP dependence plots saved.")

def plot_shap_summary(shap_values, X_test_features: pd.DataFrame, model_name: str, plots_dir: Path):
    """Generates and saves a SHAP summary plot."""
    shap_values_to_plot = shap_values[1] if isinstance(shap_values, list) else shap_values
    shap.summary_plot(shap_values_to_plot, X_test_features, show=False, max_display=20)
    fig = plt.gcf()
    fig.set_size_inches(10, 12)
    fig.suptitle(f"SHAP Summary Plot ({model_name})", fontsize=14)
    fig.tight_layout(rect=[0, 0.03, 1, 0.97])
    save_path = plots_dir / f"{model_name}_shap_summary.png"
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close(fig)

def plot_user_level_evaluation(y_true, y_pred, model_name: str, plots_dir: Path):
    """Generates a scatter plot of actual vs. predicted revenue for individual users."""
    plt.figure(figsize=(8, 8))
    
    sns.scatterplot(
        x=y_true, 
        y=y_pred, 
        alpha=0.6,
        s=15,
        edgecolor='white',
        linewidth=0.3
    )
    
    plt.plot(
        [min(y_true.min(), 0), y_true.max()], 
        [min(y_true.min(), 0), y_true.max()], 
        '--r', 
        linewidth=2, 
        alpha=0.8,
        label="Perfect Prediction"
    )
    plt.xlabel("Actual 1-Year Revenue", fontsize=12)
    plt.ylabel("Predicted 1-Year Revenue", fontsize=12)
    plt.title(f"User-Level Evaluation: Predicted vs. Actual ({model_name})", fontsize=14, pad=20)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    save_path = plots_dir / f"{model_name}_user_level_evaluation.png"
    plt.savefig(save_path, dpi=150)
    plt.close()

def evaluate_model(y_true, y_pred, df_test, model, features, model_name, config):
    """Performs a full evaluation for a single model and saves artifacts."""
    logging.info(f"--- Evaluating Model: {model_name} ---")
    
    plots_dir = Path(config['paths']['plots'])
    plots_dir.mkdir(parents=True, exist_ok=True)
    report_dir = Path(config['paths']['reports'])
    report_dir.mkdir(parents=True, exist_ok=True)
    target_col = config['training']['target_column']

    # --- Metrics Calculation ---
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    logging.info(f"User-Level MAE: {mae:.4f} | RMSE: {rmse:.4f} | R²: {r2:.4f}")
    
    # Cohort-level MAPE calculation
    cohort_df = df_test.copy()
    cohort_df['predicted_revenue'] = y_pred
    cohort_revenue = cohort_df.groupby('first_event_date').agg(
        actual_revenue=(target_col, 'sum'), 
        predicted_revenue=('predicted_revenue', 'sum')
    )
    non_zero_actuals = cohort_revenue['actual_revenue'] != 0
    if non_zero_actuals.any():
        mape = np.mean(
            np.abs((cohort_revenue['actual_revenue'][non_zero_actuals] - 
                   cohort_revenue['predicted_revenue'][non_zero_actuals]) / 
                  cohort_revenue['actual_revenue'][non_zero_actuals])
        ) * 100
    else:
        mape = float('nan')
    
    logging.info(f"Cohort-Level MAPE: {mape:.2f}%")
    metrics = {'user_mae': mae, 'user_rmse': rmse, 'user_r2': r2, 'cohort_mape': mape}
    
    # For hurdle models, add classifier AUC
    if isinstance(model, dict) and 'classifier' in model:
        y_true_binary = (df_test[target_col] > 0).astype(int)
        y_prob = model['classifier'].predict_proba(df_test[features])[:, 1]
        auc = roc_auc_score(y_true_binary, y_prob)
        metrics['classifier_auc'] = auc
        logging.info(f"Hurdle Classifier AUC: {auc:.4f}")

    # --- Plotting and Report Generation ---
    plot_user_level_evaluation(y_true, y_pred, model_name, plots_dir)
    plot_cohort_level_evaluation(df_test, y_pred, model_name, plots_dir, config)
    plot_error_analysis_by_decile(y_true, y_pred, model_name, plots_dir)
    
    # Feature importance and SHAP analysis (skip for ensemble)
    if model_name != 'ensemble' and model is not None:
        model_for_plots = model.get('regressor') if isinstance(model, dict) else model
        plot_feature_importance(model_for_plots, features, model_name, plots_dir)
        
        # --- SHAP ANALYSIS ---
        try:
            logging.info(f"Starting SHAP analysis for {model_name}...")
            X_test_df_for_shap = df_test[features]
            shap_sample_size = config['training'].get('shap_summary_sample_size', 2000)
            if len(X_test_df_for_shap) > shap_sample_size:
                logging.info(f"Test set is large ({len(X_test_df_for_shap)} samples). Subsampling to {shap_sample_size} for SHAP analysis.")
                X_test_df_for_shap = X_test_df_for_shap.sample(n=shap_sample_size, random_state=config['training']['random_state'])
            
            explainer = shap.TreeExplainer(model_for_plots)
            shap_values = explainer.shap_values(X_test_df_for_shap)
            
            plot_shap_summary(shap_values, X_test_df_for_shap, model_name, plots_dir)
            plot_shap_dependence(shap_values, X_test_df_for_shap, model_name, plots_dir)

        except Exception as e:
            logging.error(f"Could not complete SHAP analysis for {model_name}: {e}")
    else:
        if model_name == 'ensemble':
            logging.info("Skipping feature importance and SHAP analysis for ensemble model.")

    generate_report(model_name, metrics, report_dir)
    return metrics

def plot_model_comparison(all_metrics: dict, plots_dir: Path):
    """
    Generates and saves a bar plot comparing key performance metrics
    (User-Level MAE and Cohort-Level MAPE) across all trained models.
    """
    logging.info("--- Generating Model Comparison Plots ---")
    plots_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(all_metrics).T
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), facecolor='white')
    
    # Left plot: User-Level MAE
    mae_data = df['user_mae'].sort_values()
    colors1 = truncated('RdPu_r')(np.linspace(0.2, 0.8, len(mae_data)))[::-1]
    bars1 = mae_data.plot(kind='bar', ax=axes[0], color=colors1, edgecolor='black', linewidth=0.8)
    
    # Add value labels on bars
    for i, (bar, value) in enumerate(zip(axes[0].patches, mae_data.values)):
        height = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2., height + height*0.02,
                    f'{value:.3f}', ha='center', va='bottom', 
                    fontweight='bold', fontsize=10, color='black')
    
    # Add BEST indicator
    best_idx = 0
    axes[0].text(best_idx, mae_data.iloc[best_idx] + mae_data.max()*0.1, 'BEST',
                ha='center', va='bottom', fontsize=11, fontweight='bold', color='green',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='lightgreen', alpha=0.8))
    
    axes[0].set_title('Model Comparison: User-Level MAE (Lower is Better)', fontsize=14, color='black', pad=20)
    axes[0].set_ylabel('Mean Absolute Error (MAE)', fontsize=12, color='black')
    axes[0].tick_params(axis='x', rotation=45, colors='black')
    axes[0].tick_params(axis='y', colors='black')
    axes[0].grid(True, alpha=0.3, axis='y', color='gray')
    axes[0].set_facecolor('white')
    axes[0].spines['left'].set_color('black')
    axes[0].spines['bottom'].set_color('black')
    axes[0].spines['right'].set_color('black')
    axes[0].spines['top'].set_color('black')
    
    current_ylim_0 = axes[0].get_ylim()
    axes[0].set_ylim(top=current_ylim_0[1] * 1.05)
    
    # Right plot: Cohort-Level MAPE
    mape_data = df['cohort_mape'].sort_values()
    colors2 = truncated('inferno_r')(np.linspace(0.2, 0.8, len(mae_data)))
    bars2 = mape_data.plot(kind='bar', ax=axes[1], color=colors2, edgecolor='black', linewidth=0.8)
    
    # Add value labels on bars
    for i, (bar, value) in enumerate(zip(axes[1].patches, mape_data.values)):
        height = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2., height + height*0.02,
                    f'{value:.1f}%', ha='center', va='bottom', 
                    fontweight='bold', fontsize=10, color='black')
    
    # Add BEST indicator
    best_idx_mape = 0
    axes[1].text(best_idx_mape, mape_data.iloc[best_idx_mape] + mape_data.max()*0.1, 'BEST',
                ha='center', va='bottom', fontsize=11, fontweight='bold', color='green',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='lightgreen', alpha=0.8))
    
    axes[1].set_title('Model Comparison: Cohort-Level MAPE (Lower is Better)', fontsize=14, color='black', pad=20)
    axes[1].set_ylabel('Mean Absolute Percentage Error (MAPE)', fontsize=12, color='black')
    axes[1].tick_params(axis='x', rotation=45, colors='black')
    axes[1].tick_params(axis='y', colors='black')
    axes[1].grid(True, alpha=0.3, axis='y', color='gray')
    axes[1].set_facecolor('white')
    axes[1].spines['left'].set_color('black')
    axes[1].spines['bottom'].set_color('black')
    axes[1].spines['right'].set_color('black')
    axes[1].spines['top'].set_color('black')
    
    current_ylim_1 = axes[1].get_ylim()
    axes[1].set_ylim(top=current_ylim_1[1] * 1.05)
    
    plt.tight_layout()
    save_path = plots_dir / "_model_comparison_metrics.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close()
    logging.info(f"Saved model comparison plot to {save_path}")

def plot_cohort_comparison(y_true, all_predictions: Dict[str, np.ndarray], df_test: pd.DataFrame, plots_dir: Path, config: dict):
    """Generates a single plot comparing cohort-level predictions from all trained models against the actuals."""
    logging.info("--- Generating Cohort-Level Model Comparison Plot ---")
    target_col = config['training']['target_column']
    eval_df = df_test[['first_event_date']].copy()
    eval_df['actual_revenue'] = y_true
    for model_name, y_pred in all_predictions.items():
        eval_df[f'predicted_revenue_{model_name}'] = y_pred
    cohort_revenue = eval_df.groupby('first_event_date').sum()
    
    # Set up the figure with white background
    plt.figure(figsize=(16, 8), facecolor='white')
    ax = plt.gca()
    ax.set_facecolor('white')
    
    # Plot actual revenue in black
    cohort_revenue['actual_revenue'].plot(label='Actual Cohort Revenue', linewidth=3, color='black')
    
    # Define colors for different models
    colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown', 'pink', 'gray', 'olive', 'cyan']
    
    for i, model_name in enumerate(all_predictions.keys()):
        color = colors[i % len(colors)]
        cohort_revenue[f'predicted_revenue_{model_name}'].plot(
            label=f'Predicted Revenue ({model_name})', 
            linestyle='--', 
            color=color,
            linewidth=2
        )
    
    plt.title("Cohort-Level Comparison: Daily Revenue Across All Models", color='black', fontsize=14, pad=20)
    plt.xlabel("Cohort Date", color='black', fontsize=12)
    plt.ylabel("Total 1-Year Revenue", color='black', fontsize=12)
    
    # Customize legend
    legend = plt.legend()
    legend.get_frame().set_facecolor('white')
    legend.get_frame().set_edgecolor('black')
    for text in legend.get_texts():
        text.set_color('black')
    
    # Customize grid
    plt.grid(True, color='gray', linestyle='-', alpha=0.3)
    
    # Customize tick colors
    ax.tick_params(colors='black')
    
    # Customize spines
    for spine in ax.spines.values():
        spine.set_color('black')
    
    plt.tight_layout()
    save_path = plots_dir / "_model_comparison_cohorts.png"
    plt.savefig(save_path, dpi=150, facecolor='white', edgecolor='black')
    plt.close()
    logging.info(f"Saved cohort comparison plot to {save_path}")

def plot_feature_correlation_heatmap(model: Any, X_train_features: pd.DataFrame, top_n: int, plots_dir: Path):
    """
    Generates and saves a feature correlation heatmap for the top N most
    important features as determined by the provided model.
    """
    logging.info(f"--- Generating Feature Correlation Heatmap (Top {top_n} Features) ---")
    
    model_for_importance = model.get('regressor') if isinstance(model, dict) else model
    if not hasattr(model_for_importance, 'feature_importances_'):
        logging.warning("Model does not have feature_importances_ attribute. Skipping correlation plot.")
        return

    # Handle different ways models store feature names
    if hasattr(model_for_importance, 'feature_name_'):
        feature_names = model_for_importance.feature_name_
    elif hasattr(model_for_importance, 'feature_names_in_'):
        feature_names = model_for_importance.feature_names_in_
    else:
        feature_names = X_train_features.columns

    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': model_for_importance.feature_importances_
    }).sort_values('importance', ascending=False)

    top_features = importance_df['feature'].head(top_n).tolist()
    corr_matrix = X_train_features[top_features].corr()
    
    plt.figure(figsize=(14, 12))
    sns.heatmap(corr_matrix, cmap='RdBu_r', annot=False)
    plt.xticks(rotation=45, ha='right', fontsize=14)
    plt.yticks(fontsize=14)
    plt.title(f'Feature Correlation Matrix (Top {top_n} Features from Best Model)', fontsize=16, pad=20)
    plt.tight_layout()
    save_path = plots_dir / "_feature_correlation_heatmap.png"
    plt.savefig(save_path, dpi=150)
    plt.close()
    logging.info(f"Saved feature correlation heatmap to {save_path}")

def run_comprehensive_evaluation(all_predictions: Dict[str, np.ndarray], y_true: np.ndarray, 
                                df_test: pd.DataFrame, all_metrics: Dict[str, Any], 
                                config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Runs comprehensive evaluation including A/B testing and advanced analytics.
    
    Args:
        all_predictions: Dictionary of model predictions
        y_true: Ground truth values
        df_test: Test dataframe
        all_metrics: Dictionary of model metrics
        config: Configuration dictionary
    
    Returns:
        Dictionary containing comprehensive evaluation results
    """
    logging.info("--- Starting Comprehensive Evaluation ---")
    
    plots_dir = Path(config['paths']['plots'])
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Run A/B testing between models
    ab_results = {}
    if len(all_predictions) > 1:
        ab_results = run_ab_test_pipeline(all_predictions, y_true, config)
        plot_ab_test_results(ab_results, plots_dir)
    
    # 2. Generate comparison plots
    if len(all_metrics) > 1:
        plot_model_comparison(all_metrics, plots_dir)
        plot_cohort_comparison(y_true, all_predictions, df_test, plots_dir, config)
    
    # 3. Compile comprehensive results
    comprehensive_results = {
        'model_metrics': all_metrics,
        'ab_test_results': ab_results,
        'best_model': min(all_metrics.keys(), key=lambda k: all_metrics[k]['user_mae']),
        'total_models_evaluated': len(all_predictions),
        'test_set_size': len(y_true)
    }
    
    # 4. Save comprehensive results
    results_dir = Path(config['paths']['reports'])
    results_dir.mkdir(parents=True, exist_ok=True)
    
    comprehensive_path = results_dir / "comprehensive_evaluation_results.json"
    with open(comprehensive_path, 'w') as f:
        json.dump(comprehensive_results, f, indent=4, default=str)
    
    logging.info(f"Comprehensive evaluation results saved to {comprehensive_path}")
    logging.info("--- Comprehensive Evaluation Complete ---")
    
    return comprehensive_results