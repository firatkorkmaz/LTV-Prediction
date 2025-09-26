# LTV Prediction Pipeline

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python&logoColor=white)
[![License](https://img.shields.io/badge/License-MIT-yellow?logo=opensourceinitiative&logoColor=white)](LICENSE)
![Status](https://img.shields.io/badge/Status-Complete-success?logo=checkmarx&logoColor=white)
![Last Updated](https://img.shields.io/badge/Updated-September%202025-orange?logo=github&logoColor=white)

**Tags:** `LTV Prediction`, `Configurable Pipeline`, `Time-Series`, `Cross-Validation`, `Tiered Segmentation`, `Quantile Regression`, `Hurdle Model`, `LightGBM`, `XGBoost`, `SHAP`, `Evidently AI`, `Python`

This project implements an end-to-end machine learning pipeline to predict the 1-year **Lifetime Value (LTV)** of mobile app users based on their engagement during their first 15 days. The primary business goal is to provide early, accurate revenue forecasts for user acquisition cohorts, enabling marketing teams to optimize campaigns and allocate budgets more effectively.

The solution is built with a focus on modularity, reproducibility, and MLOps best practices. It handles the entire lifecycle from data validation and feature engineering to multi-model training, advanced evaluation, automated deployment selection, and production monitoring. This repository processes 7 million synthetic events across 2.4 million users and includes comprehensive Exploratory Data Analysis (EDA) for deep insights into user behavior patterns.

### ⚡ Quick Facts

* **ML Scope:** End-to-end LTV prediction pipeline with automated model selection and MLOps best practices
* **Top Model:** Quantile LGBM - **13.29% Cohort-Level MAPE** (41.47 percentage point improvement over baseline)
* **Scale:** 7 million synthetic events across 2.4 million users with comprehensive EDA
* **Key Innovation:** Automated champion model selection correctly identified Quantile LGBM for superior business forecasting
* **Multi-Model Strategy:** 5 distinct models including Hurdle, Quantile, and Ensemble approaches with statistical A/B testing
* **Tech Stack:** Python, LightGBM, XGBoost, SHAP, Evidently AI, Scikit-learn, Optuna
* **Runtime:** Full pipeline execution with 5-fold cross-validation and multi-model training

-----

### 📚 Table of Contents

- [Executive Summary](#-executive-summary)
- [Project Objectives](#-project-objectives)
- [Key Competencies](#-key-competencies)
- [Key Features](#-key-features)
- [Core Methodologies](#-core-methodologies)
- [Key Results](#-key-results)
- [Tech Stack](#%EF%B8%8F-tech-stack)
- [Project Structure](#-project-structure)
- [How to Run the Pipeline](#%E2%80%8D-how-to-run-the-pipeline)
- [Model Selection Rationale](#%EF%B8%8F-model-selection-rationale)
- [Business Value](#-business-value)

-----

## 💼 Executive Summary

This project successfully developed an automated pipeline that trains five distinct machine learning models to predict user LTV. The analysis of 7 million events revealed that standard regression models systematically under-forecasted cohort-level revenue due to the highly skewed nature of user spending.

The key innovation was implementing a **Quantile LGBM model** that predicts the 75th percentile of LTV rather than the mean, which proved far superior for business forecasting. The automated model selection process correctly identified it as the champion model, achieving a **Cohort-Level MAPE of 13.29%**—a **41.47 percentage point improvement** over the standard LGBM baseline. The pipeline translates these predictions into actionable business tiers, providing a strategic tool for data-driven marketing and budget allocation.

-----

## 📋 Project Objectives

To address the business problem, the following key objectives were defined for the analysis:

1. **Build an End-to-End MLOps Pipeline**: Create a fully automated workflow from data validation to model deployment with reproducible configurations and comprehensive logging.
2. **Implement Multi-Model Strategy**: Train and evaluate five distinct models to tackle LTV prediction from multiple angles, ensuring the best approach is selected for different business objectives.
3. **Enable Intelligent Model Selection**: Develop automated champion model selection based on Cohort-Level MAPE with statistical A/B testing to prove performance differences.
4. **Provide Actionable Business Insights**: Translate raw predictions into five distinct business tiers with revenue contribution analysis and strategic recommendations.
5. **Ensure Production Readiness**: Include proactive monitoring for data and feature drift using Evidently AI to maintain performance over time.
6. **Deliver Deep Model Interpretability**: Use SHAP analysis to provide explainable AI insights for stakeholder trust and model validation.

-----

## 🔑 Key Competencies

* **End-to-End Project Ownership**: Managed the entire pipeline from data ingestion and validation to model deployment and C-suite reporting.
* **Production-Ready Engineering**: Developed a configurable, versioned, and automated pipeline featuring robust data quality checks and automated feature selection.
* **Advanced Machine Learning**: Implemented and compared multiple gradient boosting models (XGBoost, LightGBM) and designed specialized solutions like Hurdle and Quantile models to address specific data challenges like zero-inflation and skewness.
* **Time-Series Forecasting & Feature Engineering**: Created sophisticated, time-aware features and utilized `TimeSeriesSplit` for chronologically-sound validation to prevent data leakage.
* **Business Acumen & Financial Analysis**: Translated model outputs into key business metrics, including Cohort-Level MAPE, actionable customer segmentation, and ROI analysis.
* **Explainable AI (XAI) & Stakeholder Communication**: Used SHAP to interpret "black box" models and delivered findings via automated dashboards and reports.

-----

## ✨ Key Features

* **End-to-End MLOps Workflow**: A fully automated pipeline managed via a simple CLI, covering the entire ML lifecycle: `Training`, `Prediction`, `Evaluation`, `Monitoring`, and `A/B Testing`.
* **Advanced Feature Engineering**: Generates a feature set capturing user monetization, engagement density, conversion intent, and behavioral patterns from 15-day observation windows.
* **Multi-Model Strategy**: Trains and evaluates five distinct models (LGBM, XGBoost, Hurdle, Quantile, Ensemble) to tackle the problem from multiple angles and ensure the best approach is selected for different business objectives—whether it's user-level precision or cohort-level forecast accuracy:
    * **LGBM & XGBoost**: Powerful gradient boosting models for high-performance baselines.
    * **Hurdle LGBM Model**: A two-part model that specifically addresses zero-inflation by first predicting the *probability* of a user paying and then the *amount* paid, providing deep insight into payer behavior.
    * **Quantile LGBM Model**: A specialized model that predicts the 75th percentile of LTV, designed to produce more accurate **cohort-level** forecasts by better capturing the impact of high-value users.
    * **Ensemble Model**: A weighted average of Hurdle LGBM (53.0% weight) and Quantile LGBM (47.0% weight) models, combining their strengths.
* **Intelligent Model Selection**:
    * **Automated Champion Model**: Automatically selects the best-performing model for production based on Cohort-Level MAPE, ensuring the most business-impactful model is deployed.
	* **Statistical A/B Testing**: Moves beyond simple metric comparison by automatically performing pairwise statistical tests between all models. This rigorously proves whether one model's performance is significantly better than another's, preventing unnecessary deployments based on random chance.
* **Actionable Business Insights**:
	* **User & Cohort Level Metrics**: Calculates both User-Level MAE/RMSE and Cohort-Level MAPE to evaluate individual prediction accuracy and business-level forecast accuracy.
    * **Actionable Customer Segmentation**: Translates raw predictions into five distinct business tiers (Diamond, Gold, Silver, Bronze, and Iron). This analysis reveals the model's business impact, calculating each tier's contribution to total revenue and its "Lift vs. Average LTV," turning the model into a strategic tool for marketing and product teams.
	* **Deep Model Diagnostics**: Generates a rich suite of plots for each model, including feature importance, **SHAP analysis** for interpretability, error analysis by revenue decile, and feature correlation heatmaps.
* **Proactive Production Monitoring**: Includes a `monitor` mode that uses **Evidently AI** to detect data and feature drift between the training data and new, incoming data. This provides an early warning system to prevent silent model degradation and maintain performance over time.
* **Reproducibility by Design**:
    * **Configuration Driven**: All paths, model parameters, and experimental settings are managed in a central `config.yaml` for easy iteration and control.
    * **Run Snapshots**: Saves the exact configuration files for every pipeline run, ensuring full traceability.
    * **Automated Feature Selection**: Uses importance-based feature selection to automatically identify the top 25% most impactful features, reducing complexity while maintaining performance.

-----

## 🎯 Core Methodologies

This project employs specific methodologies to address the unique challenges of LTV prediction:

* **Time-Based Validation**: The train-test split and cross-validation are performed on `first_event_date` to simulate a real-world scenario where a model trained on past users predicts the LTV of new, incoming users. This prevents data leakage and provides a realistic estimate of production performance.
* **Hurdle Model for Zero-Inflation**: The dataset is "zero-inflated," with most users never making a purchase. The Hurdle Model tackles this by separating the problem into two stages: a classifier to predict the *probability* of a user paying, and a regressor to predict the *amount* for predicted payers.
* **Quantile Regression for Skewed Data**: LTV is highly skewed by a few high-spending "whales." Standard models predicting the *mean* LTV are often dragged down and systematically under-forecast total cohort revenue. By predicting a higher quantile (e.g., the 75th percentile), the Quantile LGBM model better captures the impact of these valuable users, leading to more accurate **cohort-level** business forecasts.
* **Automated Feature Selection**: Before training, the pipeline uses a baseline model's feature importances to automatically select the most impactful features (top 25% by importance), reducing model complexity and training time while mitigating the risk of overfitting.

-----

## 📈 Key Results

The pipeline successfully trains five distinct models on 7 million events across 2.4 million users, with automatic model selection correctly identifying the **Quantile LGBM model** as the best performer for the primary business goal of cohort-level forecasting.

**Primary Business Metric (Cohort-Level MAPE - Lower is Better):**
* **🏆 Best Model: Quantile LGBM** - **13.29% MAPE**
* Ensemble - 28.62% MAPE
* Hurdle LGBM - 42.22% MAPE
* XGBoost - 49.34% MAPE
* LGBM - 54.76% MAPE

**User-Level Accuracy (MAE - Lower is Better):**
* **🏆 Best Model: LGBM** - **$8.84 MAE**
* XGBoost - $9.14 MAE
* Hurdle LGBM - $9.34 MAE
* Ensemble - $9.71 MAE
* Quantile LGBM - $10.57 MAE

The comprehensive A/B testing (n=492,069 users) confirms that while differences in MAE between models are statistically significant, the effect sizes are often negligible, highlighting the importance of choosing the right evaluation metric that aligns with the business case (Cohort MAPE for revenue forecasting).

* **Model Comparison Metrics**

![Model Comparison Metrics](outputs/plots/_model_comparison_metrics.png)

* **Model Comparison Cohorts**

![Model Comparison Cohorts](outputs/plots/_model_comparison_cohorts.png)

* **Feature Correlation Matrix**

![Feature Correlation Matrix](outputs/plots/_feature_correlation_heatmap.png)

-----

## 🛠️ Tech Stack

* **Core Math & Computation**: NumPy, SciPy
* **Data Handling**: Pandas, PyArrow
* **ML & Optimization**: Scikit-learn, LightGBM, XGBoost, Optuna
* **Visualization**: Matplotlib, Seaborn, Plotly
* **Model Explainability**: SHAP
* **Data Monitoring**: Evidently AI
* **Utilities**: setuptools, PyYAML, Joblib, Psutil, GPUtil
* **Testing**: PyTest

-----

## 📦 Project Structure

```
LTV-Prediction/
├── data/
│   ├── processed/
│   │   ├── features.parquet
│   │   └── user_metadata.parquet
│   └── raw/
│       ├── LTV_Data_Generator.py
│       ├── ltv_prediction_synthetic.parquet
│       └── ltv_prediction_synthetic_info.txt
├── logs/
│   ├── pipeline_abtest_[date].log
│   ├── pipeline_evaluate_[date].log
│   ├── pipeline_monitor_[date].log
│   ├── pipeline_predict_[date].log
│   └── pipeline_train_[date].log
├── notebooks/
│   ├── EDA.ipynb
│   ├── EDA.py
│   ├── LTV_Data_Playground.ipynb
│   └── ltv_prediction_synthetic_1000rows.csv
├── outputs/
│   ├── config_snapshots/
│   │   ├── config_snapshot_abtest_[date].yaml
│   │   ├── config_snapshot_monitor_[date].yaml
│   │   ├── config_snapshot_predict_[date].yaml
│   │   └── config_snapshot_train_[date].yaml
│   ├── evaluations/
│   │   ├── evaluation_ensemble_[date].txt
│   │   ├── evaluation_hurdle_[date].txt
│   │   ├── evaluation_lgbm_[date].txt
│   │   ├── evaluation_quantile_lgbm_[date].txt
│   │   └── evaluation_xgboost_[date].txt
│   ├── models/
│   │   ├── ensemble.joblib
│   │   ├── hurdle_lgbm.joblib
│   │   ├── lgbm.joblib
│   │   ├── quantile_lgbm.joblib
│   │   └── xgboost.joblib
│   ├── plots/
│   │   ├── _ab_test_results.png
│   │   ├── _feature_correlation_heatmap.png
│   │   ├── _model_comparison_cohorts.png
│   │   ├── _model_comparison_metrics.png
│   │   ├── [model_name]_cohort_level_evaluation.png
│   │   ├── [model_name]_error_analysis_decile.png
│   │   ├── [model_name]_feature_importance.png
│   │   ├── [model_name]_shap_dependence_initial_revenue.png
│   │   ├── [model_name]_shap_dependence_monetization_event_ratio.png
│   │   ├── [model_name]_shap_dependence_time_to_first_purchase.png
│   │   ├── [model_name]_shap_summary.png
│   │   └── [model_name]_user_level_evaluation.png
│   ├── predictions/
│   │   ├── predictions_ensemble.parquet
│   │   ├── predictions_hurdle_lgbm.parquet
│   │   ├── predictions_lgbm.parquet
│   │   ├── predictions_quantile_lgbm.parquet
│   │   └── predictions_xgboost.parquet
│   └── reports/
│       ├── ab_test_results.json
│       ├── ab_test_summary.txt
│       ├── comprehensive_evaluation_results.json
│       ├── cv_results.json
│       ├── ensemble_evaluation_report.json
│       ├── hurdle_lgbm_evaluation_report.json
│       ├── lgbm_evaluation_report.json
│       ├── monitoring_report.html
│       ├── monitoring_report.json
│       ├── monitoring_summary.txt
│       ├── quantile_lgbm_evaluation_report.json
│       └── xgboost_evaluation_report.json
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── evaluate_predictions.py
│   ├── evaluation.py
│   ├── feature_engineering.py
│   ├── monitoring.py
│   ├── predict.py
│   ├── train.py
│   └── utils.py
├── tests/
│   ├── test_data_loader.py
│   ├── test_features.py
│   └── test_utils.py
├── config.yaml
├── file_folder_tree.txt
├── full_cmd_output.txt
├── main.py
├── pytest.ini
├── README.md
└── requirements.txt
```

-----

## 🏃‍ How to Run the Pipeline

### 1. Setup

**Clone the repository and navigate to the directory:**

```bash
git clone https://github.com/firatkorkmaz/LTV-Prediction.git
cd LTV-Prediction
```

**Create and activate a virtual environment:**

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

**Install dependencies:**

```bash
pip install -r requirements.txt
```

**Place the dataset `ltv_prediction_synthetic.parquet` into the `data/raw/` directory.** *Alternatively, the pipeline will offer to download or generate the data automatically if not found.*

### 2. Data & Pre-trained Models

**📊 Dataset**: Due to file size constraints, the raw dataset (`ltv_prediction_synthetic.parquet`, ~134 MB) is not included in this repository. When running `train` mode for the first time, the pipeline will automatically offer to:
- Download the dataset from a remote source specified in the `config.yaml` file, or  
- Generate synthetic data locally using the included `LTV_Data_Generator.py` file in **data/raw/** folder, using `rows` and `seed` parameters from the `config.yaml` file

**🚀 Quick Start**: This repository includes pre-trained models and outputs, allowing you to immediately explore the pipeline's capabilities:
- **Skip Training**: Run `predict`, `evaluate`, `monitor`, or `abtest` modes directly
- **Full Pipeline**: Run `train` mode to retrain models with your own parameters or data

**Available Pre-trained Outputs**:
- 5 trained models (LGBM, XGBoost, Hurdle, Quantile, Ensemble)
- Sample predictions for model evaluation
- Comprehensive evaluation reports and visualizations
- Cross-validation results and A/B testing comparisons

### 3. Execution

The pipeline is controlled via `main.py` and supports five modes: `train`, `predict`, `evaluate`, `monitor`, and `abtest`

**1. Train Models**
Runs the full training pipeline: feature engineering, training multiple models with hyperparameter optimization (HPO), 5-fold time-series cross-validation, final model training, comprehensive model evaluation, A/B testing, and generation of plots with reports.

```bash
python main.py train
```

**2. Generate Predictions**
Loads the pre-processed features and uses the best-performing model (automatically selected by lowest `cohort_mape`) to generate predictions for all users and save the results.

```bash
python main.py predict
```

*Note: Automatic model selection can be changed in `config.yaml`:*
- `prediction` → `production_model_selection`: **'manual'** (to use a specific model)
- `prediction` → `production_model`: **'hurdle_lgbm'** (specify which model to use)

*To generate predictions for **all models**, use the `--batch` flag:*

```bash
python main.py predict --batch
```

*Prediction mode can also be run with specific models. For example, to predict LTV with only `xgboost` and `lgbm`, use the `--models` flag:*

```bash
python main.py predict --models xgboost lgbm
```

**3. Evaluate Predictions**
Interactively select a saved prediction file to perform a deep-dive evaluation, including business impact analysis by segmenting users into actionable value tiers **(Diamond, Gold, Silver, Bronze, and Iron)** based on their predicted LTV.

```bash
python main.py evaluate
```

*There is also an option of evaluation by `model name` or `saved predictions file`. For example, to run evaluation with the `hurdle_lgbm` model, use the `--model` flag:*

```bash
python main.py evaluate --model hurdle_lgbm
```

*If you would like to use the direct path of a saved predictions file for evaluation, such as `quantile_lgbm`, use the `--file` flag:*

```bash
python main.py evaluate --file outputs/predictions/predictions_quantile_lgbm.parquet
```

**4. Monitor for Data Drift**
Compares the latest 30 days of data against the training data to detect feature drift, monitoring model relevance over time using Evidently AI.

```bash
python main.py monitor
```

**5. A/B Test Models**
Runs a comprehensive statistical comparison between all model predictions to determine if performance differences are significant using t-tests, Wilcoxon tests, and effect size analysis.

```bash
python main.py abtest
```

*There is also an option of A/B testing with specific models, using the `--models` flag. For example, to run A/B testing with the `xgboost` and `lgbm` models:*

```bash
python main.py abtest --models xgboost lgbm
```

### 4. Running Tests

The project also includes unit tests for key components. To run the tests:

```bash
pytest
```

All tests should pass, validating core functionality across data loading, feature engineering, and utility functions.

-----

## ⚖️ Model Selection Rationale

This pipeline prioritizes **Cohort-Level MAPE** as the primary business metric because:

1. **Business Impact**: Marketing teams need accurate forecasts of total cohort revenue for budget allocation.
2. **Skewed Distribution**: Individual user LTV is heavily skewed by high-value users ("whales").
3. **Practical Application**: Cohort-level accuracy is more actionable for strategic decision-making than individual user precision.

The **Quantile LGBM** model's superior performance (13.29% MAPE vs. 54.76% for standard LGBM) demonstrates the value of specialized approaches for business forecasting scenarios.

-----

## 💼 Business Value

* **Early Revenue Forecasting**: Predict cohort LTV within 15 days of user acquisition.
* **Marketing Optimization**: Identify high-value user segments for targeted campaigns. 
* **Budget Allocation**: Make data-driven decisions on user acquisition spend.
* **Risk Management**: Monitor model performance and data quality over time.
* **Strategic Planning**: Understand customer value distribution across business tiers.
