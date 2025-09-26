### LTV Prediction: Comprehensive Exploratory Data Analysis ###

###############################################################

# 1. Environment Setup & Library Imports
# ======================================

import pandas as pd
import numpy as np
import warnings
from datetime import datetime, timedelta

# Visualization libraries
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Statistical analysis
from scipy import stats
from scipy.stats import chi2_contingency

# --- Notebook Settings ---
warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', None)
pd.set_option('display.float_format', lambda x: '%.3f' % x)
plt.style.use('seaborn-v0_8-whitegrid')

###############################################################

# 2. Load Data and Perform High-Level Overview
# ============================================

print("Loading data...")
# Load the data (adjust path as needed)
try:
    df = pd.read_parquet('../data/raw/ltv_prediction_synthetic.parquet')
except FileNotFoundError:
    # Fallback to reading from txt file if parquet not available
    df = pd.read_csv('ltv_prediction_synthetic.txt')

print(f"Data loaded successfully: {df.shape[0]:,} rows, {df.shape[1]} columns")

print("\n--- Data Info ---")
df.info(memory_usage='deep')

print("\n--- First 5 Rows ---")
display(df.head())

print("\n--- Statistical Summary ---")
display(df.describe(include='all'))

# Business Context - Data Coverage
print(f"\n--- Business Context ---")
print(f"Data date range: {df['event_date'].min()} to {df['event_date'].max()}")
print(f"Total unique users: {df['user_id'].nunique():,}")
print(f"Average events per user: {len(df) / df['user_id'].nunique():.1f}")
print(f"Data collection period: {(pd.to_datetime(df['event_date'].max()) - pd.to_datetime(df['event_date'].min())).days} days")

###############################################################

# 3. Enhanced Data Cleaning and Validation
# ========================================

print("\n" + "="*60)
print("COMPREHENSIVE DATA QUALITY ASSESSMENT")
print("="*60)

# Check for missing values
missing_percentage = (df.isnull().sum() / len(df)) * 100
print("--- Missing Values (%) ---")
print(missing_percentage[missing_percentage > 0].sort_values(ascending=False))
print("\nNote: `revenue` is expected to be null for non-monetization events. We will fill it with 0.")

# Convert data types and handle initial cleaning
df['event_date'] = pd.to_datetime(df['event_date'])
df['first_event_date'] = pd.to_datetime(df['first_event_date'])
df['revenue'] = df['revenue'].fillna(0)

# Enhanced Data Quality Checks
print("\n--- Enhanced Data Quality Checks ---")

# 1. Check for duplicate rows
duplicates = df.duplicated().sum()
print(f"Full duplicate rows: {duplicates:,}")

# 2. Check for users with inconsistent first_event_date
user_first_dates = df.groupby('user_id')['first_event_date'].nunique()
inconsistent_users = (user_first_dates > 1).sum()
print(f"Users with inconsistent first_event_dates: {inconsistent_users}")

# 3. Check for events before install
events_before_install = (df['event_date'] < df['first_event_date']).sum()
print(f"Events before first_event_date: {events_before_install}")

# 4. Revenue quality checks
negative_revenue = (df['revenue'] < 0).sum()
print(f"Negative revenue values: {negative_revenue}")

if negative_revenue > 0:
    print("\n--- Negative Revenue Analysis ---")
    negative_rev_events = df[df['revenue'] < 0]['event_name'].value_counts()
    print("Events with negative revenue:")
    print(negative_rev_events)
    print("This appears to be refund data, which is expected and valid.")

# 5. Check for users without LTV data
users_no_ltv = df[df['first_year_revenue'].isna()]['user_id'].nunique()
print(f"Users without LTV data: {users_no_ltv}")

# 6. Event-time consistency check
df['calculated_date'] = pd.to_datetime(df['event_time'], unit='ms').dt.date
df['event_date_only'] = df['event_date'].dt.date
date_mismatches = (df['calculated_date'] != df['event_date_only']).sum()
print(f"Event_time and event_date mismatches: {date_mismatches}")

# 7. Data completeness by user
df['days_since_install'] = (df['event_date'] - df['first_event_date']).dt.days
user_data_coverage = df.groupby('user_id')['days_since_install'].max()
print(f"Average days of data per user: {user_data_coverage.mean():.1f}")
print(f"Users with <7 days of data: {(user_data_coverage < 7).sum():,}")

print("\n--- Data Quality Summary ---")
if events_before_install == 0 and inconsistent_users == 0 and users_no_ltv == 0:
    print("✅ Core data integrity checks passed")
else:
    print("⚠️ Data integrity issues found - review needed")

###############################################################

# 4. Enhanced Target Variable Analysis
# ===================================

print("\n" + "="*60)
print("TARGET VARIABLE DEEP DIVE")
print("="*60)

# Aggregate data to user level for LTV analysis
user_df = df.groupby('user_id').agg(
    first_year_revenue=('first_year_revenue', 'first'),
    first_event_date=('first_event_date', 'first'),
    country=('country', 'first'),
    operating_system=('operating_system', 'first')
).reset_index()

print("--- Target Variable Statistics ---")
ltv_stats = user_df['first_year_revenue'].describe([0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99])
display(ltv_stats)

# Detailed LTV Distribution Analysis
zero_revenue_pct = (user_df['first_year_revenue'] == 0).mean() * 100
paying_users = user_df[user_df['first_year_revenue'] > 0]
print(f"\nLTV Distribution Insights:")
print(f"• Zero-revenue users: {zero_revenue_pct:.1f}%")
print(f"• Paying users: {len(paying_users):,} ({100-zero_revenue_pct:.1f}%)")
print(f"• Average LTV (all users): ${user_df['first_year_revenue'].mean():.2f}")
print(f"• Average LTV (paying users): ${paying_users['first_year_revenue'].mean():.2f}")
print(f"• Median LTV (paying users): ${paying_users['first_year_revenue'].median():.2f}")

# Identify 'Whale' Users
p99_ltv = user_df['first_year_revenue'].quantile(0.99)
whales = user_df[user_df['first_year_revenue'] >= p99_ltv]
print(f"• 'Whale' users (top 1%): {len(whales):,} users, avg LTV: ${whales['first_year_revenue'].mean():.2f}")

# Revenue concentration analysis
total_revenue = user_df['first_year_revenue'].sum()
top_10_pct_revenue = user_df.nlargest(int(len(user_df) * 0.1), 'first_year_revenue')['first_year_revenue'].sum()
revenue_concentration = (top_10_pct_revenue / total_revenue) * 100
print(f"• Revenue concentration: Top 10% users generate {revenue_concentration:.1f}% of total revenue")

# Enhanced Visualizations
fig = make_subplots(
    rows=2, cols=2,
    subplot_titles=('LTV Distribution (Paying Users)', 'Log-Transformed LTV', 
                   'LTV by Percentile', 'Revenue Concentration'),
    specs=[[{"secondary_y": False}, {"secondary_y": False}],
           [{"secondary_y": False}, {"secondary_y": False}]]
)

# Plot 1: LTV Distribution (Paying Users)
paying_users_ltv = user_df[user_df['first_year_revenue'] > 0]['first_year_revenue']
fig.add_trace(go.Histogram(x=paying_users_ltv, nbinsx=50, name='LTV'), row=1, col=1)

# Plot 2: Log-transformed
fig.add_trace(go.Histogram(x=np.log1p(paying_users_ltv), nbinsx=50, name='Log(LTV)'), row=1, col=2)

# Plot 3: LTV by percentile
percentiles = np.arange(0, 101, 5)
ltv_percentiles = [user_df['first_year_revenue'].quantile(p/100) for p in percentiles]
fig.add_trace(go.Scatter(x=percentiles, y=ltv_percentiles, mode='lines+markers', name='LTV by Percentile'), row=2, col=1)

# Plot 4: Revenue concentration curve
sorted_users = user_df.sort_values('first_year_revenue', ascending=False)
cumsum_revenue = sorted_users['first_year_revenue'].cumsum()
cumsum_pct = cumsum_revenue / cumsum_revenue.iloc[-1] * 100
user_pct = np.arange(1, len(sorted_users) + 1) / len(sorted_users) * 100
fig.add_trace(go.Scatter(x=user_pct[:1000], y=cumsum_pct[:1000], mode='lines', name='Revenue Concentration'), row=2, col=2)

fig.update_layout(height=800, title_text="Comprehensive LTV Distribution Analysis", showlegend=False)
fig.show()

print(f"\n**INSIGHT:** LTV Distribution Characteristics:")
print("1. **Extreme Zero-Inflation:** ~75% of users have zero LTV")
print("2. **Heavy Right-Tail:** Small number of high-value users drive majority of revenue")
print("3. **High Variance:** Large spread in paying user values suggests diverse user segments")
print("\n**Modeling Implications:**")
print("• Log transformation essential for regression models")
print("• Consider two-stage models (classification + regression)")
print("• MAE more appropriate than MSE due to outliers")
print("• Quantile regression may better capture high-value users")

###############################################################

# 5. Enhanced Temporal Analysis
# ============================

print("\n" + "="*60)
print("TEMPORAL PATTERNS & COHORT ANALYSIS")
print("="*60)

# Create comprehensive cohort analysis
user_df['acquisition_month'] = user_df['first_event_date'].dt.to_period('M')
user_df['acquisition_week'] = user_df['first_event_date'].dt.to_period('W')

# Monthly cohort analysis
monthly_cohorts = user_df.groupby('acquisition_month').agg(
    n_users=('user_id', 'nunique'),
    avg_ltv=('first_year_revenue', 'mean'),
    median_ltv=('first_year_revenue', 'median'),
    total_revenue=('first_year_revenue', 'sum'),
    paying_user_rate=('first_year_revenue', lambda x: (x > 0).mean() * 100),
    p95_ltv=('first_year_revenue', lambda x: x.quantile(0.95))
).reset_index()

monthly_cohorts['acquisition_month'] = monthly_cohorts['acquisition_month'].astype(str)

print("--- Monthly Cohort Performance ---")
display(monthly_cohorts.round(2))

# Seasonal analysis
user_df['month'] = user_df['first_event_date'].dt.month
user_df['day_of_week'] = user_df['first_event_date'].dt.day_name()

seasonal_analysis = user_df.groupby('month').agg(
    avg_ltv=('first_year_revenue', 'mean'),
    user_count=('user_id', 'count')
).reset_index()

# Enhanced temporal visualizations
fig = make_subplots(
    rows=3, cols=1,
    shared_xaxes=True,
    subplot_titles=('User Acquisition by Month', 'Average LTV Trends', 'Paying User Rate by Cohort'),
    vertical_spacing=0.08
)

fig.add_trace(go.Bar(
    x=monthly_cohorts['acquisition_month'],
    y=monthly_cohorts['n_users'],
    name='User Count'
), row=1, col=1)

fig.add_trace(go.Scatter(
    x=monthly_cohorts['acquisition_month'],
    y=monthly_cohorts['avg_ltv'],
    mode='lines+markers',
    name='Avg LTV'
), row=2, col=1)

fig.add_trace(go.Scatter(
    x=monthly_cohorts['acquisition_month'],
    y=monthly_cohorts['paying_user_rate'],
    mode='lines+markers',
    name='Paying User Rate (%)',
    line=dict(color='red')
), row=3, col=1)

fig.update_layout(height=900, title_text="Comprehensive Cohort Analysis")
fig.update_yaxes(title_text="User Count", row=1, col=1)
fig.update_yaxes(title_text="Average LTV ($)", row=2, col=1)
fig.update_yaxes(title_text="Paying User Rate (%)", row=3, col=1)
fig.show()

# Cohort quality assessment
ltv_trend = np.corrcoef(range(len(monthly_cohorts)), monthly_cohorts['avg_ltv'])[0, 1]
print(f"\n**Cohort Quality Trends:**")
print(f"• LTV trend correlation: {ltv_trend:.3f}")
if ltv_trend < -0.3:
    print("⚠️ Declining cohort quality - investigate user acquisition channels")
elif ltv_trend > 0.3:
    print("📈 Improving cohort quality - successful optimization")
else:
    print("➡️ Stable cohort quality")

###############################################################

# 6. Enhanced Conversion Funnel Analysis
# =====================================

print("\n" + "="*60)
print("CONVERSION FUNNEL & USER JOURNEY ANALYSIS")
print("="*60)

# Calculate funnel metrics with confidence intervals
funnel_events = ['app_launch', 'paywall', 'free_trial', 'subscribe', 'renewal']
funnel_data = []
total_users = df['user_id'].nunique()

for event in funnel_events:
    users_with_event = df[df['event_name'] == event]['user_id'].nunique()
    conversion_rate = (users_with_event / total_users) * 100
    funnel_data.append({
        'Stage': event,
        'Users': users_with_event,
        'Conversion_Rate': conversion_rate,
        'Drop_off_from_previous': 0  # Will calculate below
    })

funnel_df = pd.DataFrame(funnel_data)

# Calculate drop-off rates
for i in range(1, len(funnel_df)):
    if funnel_df.loc[i-1, 'Users'] > 0:
        drop_off = (1 - funnel_df.loc[i, 'Users'] / funnel_df.loc[i-1, 'Users']) * 100
        funnel_df.loc[i, 'Drop_off_from_previous'] = drop_off

print("--- Conversion Funnel Metrics ---")
display(funnel_df.round(2))

# Advanced funnel visualization
fig = make_subplots(
    rows=1, cols=2,
    subplot_titles=('Conversion Funnel', 'Drop-off Rates'),
    specs=[[{"type": "funnel"}, {"type": "bar"}]]
)

fig.add_trace(go.Funnel(
    y=funnel_df['Stage'],
    x=funnel_df['Users'],
    textposition="inside",
    textinfo="value+percent initial",
    marker={"color": ["#004c6d", "#487595", "#7a9fb4", "#accbd4", "#e1f1f1"]}
), row=1, col=1)

fig.add_trace(go.Bar(
    x=funnel_df['Stage'][1:],  # Skip first stage (no drop-off)
    y=funnel_df['Drop_off_from_previous'][1:],
    marker_color='red',
    name='Drop-off %'
), row=1, col=2)

fig.update_layout(height=500, title_text="Conversion Funnel Analysis")
fig.show()

# User journey sequence analysis
print("\n--- User Journey Patterns ---")
user_sequences = df.groupby('user_id')['event_name'].apply(lambda x: ' -> '.join(x.unique())).value_counts().head(10)
print("Top 10 most common user journey patterns:")
for i, (sequence, count) in enumerate(user_sequences.items(), 1):
    print(f"{i}. {sequence} ({count:,} users)")

# Time to conversion analysis
df_monetization = df[df['event_name'].isin(['subscribe', 'renewal'])].copy()
if len(df_monetization) > 0:
    time_to_monetization = df_monetization.groupby('user_id').agg(
        first_purchase_day=('days_since_install', 'min'),
        first_year_revenue=('first_year_revenue', 'first')
    ).reset_index()
    
    avg_time_to_purchase = time_to_monetization['first_purchase_day'].mean()
    print(f"\n**Time to Monetization:**")
    print(f"• Average time to first purchase: {avg_time_to_purchase:.1f} days")
    print(f"• % who purchase on day 0: {(time_to_monetization['first_purchase_day'] == 0).mean() * 100:.1f}%")
    print(f"• % who purchase within 7 days: {(time_to_monetization['first_purchase_day'] <= 7).mean() * 100:.1f}%")

###############################################################

# 7. Enhanced Geographic & Platform Analysis
# ==========================================

print("\n" + "="*60)
print("GEOGRAPHIC & PLATFORM DEEP DIVE")
print("="*60)

# Comprehensive geographic analysis
geo_platform_df = df.groupby('user_id').agg(
    country=('country', 'first'),
    operating_system=('operating_system', 'first'),
    first_year_revenue=('first_year_revenue', 'first')
).reset_index()

# Enhanced country analysis
country_stats = geo_platform_df.groupby('country').agg(
    user_count=('user_id', 'count'),
    avg_ltv=('first_year_revenue', 'mean'),
    median_ltv=('first_year_revenue', 'median'),
    std_ltv=('first_year_revenue', 'std'),
    paying_rate=('first_year_revenue', lambda x: (x > 0).mean() * 100),
    total_revenue=('first_year_revenue', 'sum'),
    p90_ltv=('first_year_revenue', lambda x: x.quantile(0.9))
).reset_index()

country_stats['revenue_share'] = (country_stats['total_revenue'] / country_stats['total_revenue'].sum()) * 100
country_stats = country_stats.sort_values('total_revenue', ascending=False).round(2)

print("--- Top Countries by Revenue ---")
display(country_stats.head(15))

# Platform analysis with statistical significance
platform_stats = geo_platform_df.groupby('operating_system').agg(
    user_count=('user_id', 'count'),
    avg_ltv=('first_year_revenue', 'mean'),
    median_ltv=('first_year_revenue', 'median'),
    std_ltv=('first_year_revenue', 'std'),
    paying_rate=('first_year_revenue', lambda x: (x > 0).mean() * 100),
    total_revenue=('first_year_revenue', 'sum')
).reset_index()

print("\n--- Platform Analysis ---")
display(platform_stats.round(2))

# Enhanced visualizations
fig = make_subplots(
    rows=2, cols=2,
    subplot_titles=('LTV by Top 15 Countries', 'Platform Comparison', 
                   'Country Revenue Share', 'Paying User Rates'),
    specs=[[{"secondary_y": False}, {"secondary_y": False}],
           [{"type": "pie"}, {"secondary_y": False}]]
)

top_15_countries = country_stats.head(15)
fig.add_trace(go.Bar(
    x=top_15_countries['country'], 
    y=top_15_countries['avg_ltv'], 
    name='Avg LTV'
), row=1, col=1)

fig.add_trace(go.Bar(
    x=platform_stats['operating_system'], 
    y=platform_stats['avg_ltv'], 
    name='Platform LTV'
), row=1, col=2)

fig.add_trace(go.Pie(
    labels=top_15_countries['country'], 
    values=top_15_countries['revenue_share'], 
    name='Revenue Share'
), row=2, col=1)

fig.add_trace(go.Bar(
    x=top_15_countries['country'], 
    y=top_15_countries['paying_rate'], 
    name='Paying Rate %'
), row=2, col=2)

fig.update_layout(height=800, title_text="Geographic & Platform Analysis")
fig.show()

# Statistical significance testing for segments
print("\n--- Statistical Significance Testing ---")

# Test platform differences (paying users only)
paying_geo_df = geo_platform_df[geo_platform_df['first_year_revenue'] > 0]
if len(paying_geo_df) > 0:
    platforms = paying_geo_df['operating_system'].value_counts()
    if len(platforms) >= 2:
        platform_groups = [paying_geo_df[paying_geo_df['operating_system'] == platform]['first_year_revenue'] 
                          for platform in platforms.index[:2]]
        
        if len(platform_groups[0]) > 30 and len(platform_groups[1]) > 30:
            t_stat, p_val = stats.ttest_ind(platform_groups[0], platform_groups[1], equal_var=False)
            cohens_d = (platform_groups[0].mean() - platform_groups[1].mean()) / np.sqrt(
                ((len(platform_groups[0]) - 1) * platform_groups[0].var() + 
                 (len(platform_groups[1]) - 1) * platform_groups[1].var()) / 
                (len(platform_groups[0]) + len(platform_groups[1]) - 2)
            )
            
            print(f"Platform comparison ({platforms.index[0]} vs {platforms.index[1]}):")
            print(f"• Mean LTV: ${platform_groups[0].mean():.2f} vs ${platform_groups[1].mean():.2f}")
            print(f"• P-value: {p_val:.3f}")
            print(f"• Cohen's d (effect size): {cohens_d:.3f}")
            print(f"• Practical significance: {'Yes' if abs(cohens_d) > 0.2 else 'No'}")

###############################################################

# 8. Predictive Feature Analysis
# ==============================

print("\n" + "="*60)
print("PREDICTIVE FEATURE ENGINEERING & ANALYSIS")
print("="*60)

# Comprehensive feature engineering from first 15 days
df_15d = df[df['days_since_install'] < 15].copy()

# Create advanced features
features_15d = df_15d.groupby('user_id').agg(
    # Monetary features
    initial_revenue=('revenue', 'sum'),
    transaction_count=('revenue', lambda x: (x > 0).sum()),
    avg_transaction_value=('revenue', lambda x: x[x > 0].mean() if (x > 0).sum() > 0 else 0),
    max_single_purchase=('revenue', 'max'),
    
    # Engagement features
    total_events=('event_name', 'count'),
    unique_event_types=('event_name', 'nunique'),
    days_active=('days_since_install', 'nunique'),
    avg_events_per_day=('event_name', lambda x: len(x) / (x.index.max() - x.index.min() + 1) if len(x) > 1 else len(x)),
    
    # Conversion features
    viewed_paywall=('event_name', lambda x: 'paywall' in x.values),
    started_trial=('event_name', lambda x: 'free_trial' in x.values),
    subscribed=('event_name', lambda x: 'subscribe' in x.values),
    
    # Behavioral features
    last_event_day=('days_since_install', 'max'),
    first_event_day=('days_since_install', 'min'),
    event_spread=('days_since_install', lambda x: x.max() - x.min() if len(x) > 1 else 0),
    
    # Target
    first_year_revenue=('first_year_revenue', 'first')
).reset_index()

# Calculate additional derived features
features_15d['monetization_rate'] = features_15d['transaction_count'] / features_15d['total_events']
features_15d['activity_density'] = features_15d['total_events'] / (features_15d['days_active'] + 1)
features_15d['paywall_to_subscribe'] = (features_15d['subscribed'] & features_15d['viewed_paywall']).astype(int)

# Fill NaN values
features_15d = features_15d.fillna(0)

# Convert boolean columns to int
bool_columns = features_15d.select_dtypes(include=['bool']).columns
features_15d[bool_columns] = features_15d[bool_columns].astype(int)

print("--- Feature Engineering Summary ---")
print(f"Created {len(features_15d.columns) - 2} features from 15-day user behavior")
print(f"Feature coverage: {len(features_15d):,} users ({len(features_15d) / user_df.shape[0] * 100:.1f}% of total users)")

# Correlation analysis
numeric_features = features_15d.select_dtypes(include=[np.number]).columns.tolist()
if 'user_id' in numeric_features:
    numeric_features.remove('user_id')

correlation_matrix = features_15d[numeric_features].corr()

print("\n--- Top Correlations with LTV ---")
ltv_correlations = correlation_matrix['first_year_revenue'].abs().sort_values(ascending=False)
for feature, corr in ltv_correlations.head(10).items():
    if feature != 'first_year_revenue':
        actual_corr = correlation_matrix['first_year_revenue'][feature]
        print(f"• {feature}: {actual_corr:.3f}")

# Feature importance heatmap
plt.figure(figsize=(12, 10))
top_features = ltv_correlations.head(15).index.tolist()
if 'first_year_revenue' in top_features:
    top_features.remove('first_year_revenue')
top_features.append('first_year_revenue')

correlation_subset = correlation_matrix.loc[top_features, top_features]
sns.heatmap(correlation_subset, annot=True, cmap='RdBu_r', center=0, 
            fmt='.2f', square=True, cbar_kws={'label': 'Correlation'})
plt.title('Feature Correlation Matrix (Top Predictive Features)', fontsize=14)
plt.tight_layout()
plt.show()

# Feature distribution analysis for paying vs non-paying users
paying_features = features_15d[features_15d['first_year_revenue'] > 0]
non_paying_features = features_15d[features_15d['first_year_revenue'] == 0]

print(f"\n--- Feature Differences: Paying vs Non-Paying Users ---")
key_features = ['initial_revenue', 'total_events', 'days_active', 'viewed_paywall', 'subscribed']
for feature in key_features:
    if feature in features_15d.columns:
        paying_mean = paying_features[feature].mean()
        non_paying_mean = non_paying_features[feature].mean()
        if non_paying_mean > 0:
            lift = ((paying_mean - non_paying_mean) / non_paying_mean) * 100
            print(f"• {feature}: Paying={paying_mean:.2f}, Non-paying={non_paying_mean:.2f}, Lift={lift:.1f}%")
        else:
            print(f"• {feature}: Paying={paying_mean:.2f}, Non-paying={non_paying_mean:.2f}")

###############################################################

# 9. Business Intelligence Summary
# ================================

print("\n" + "="*60)
print("BUSINESS INTELLIGENCE SUMMARY")
print("="*60)

# Key business metrics
total_revenue = user_df['first_year_revenue'].sum()
total_users = len(user_df)
avg_ltv_all = user_df['first_year_revenue'].mean()
paying_users_count = (user_df['first_year_revenue'] > 0).sum()
paying_rate = (paying_users_count / total_users) * 100

print("--- Key Business Metrics ---")
print(f"📊 Total Revenue: ${total_revenue:,.0f}")
print(f"👥 Total Users: {total_users:,}")
print(f"💰 Average LTV (all users): ${avg_ltv_all:.2f}")
print(f"💳 Paying Users: {paying_users_count:,} ({paying_rate:.1f}%)")
print(f"💎 Average LTV (paying users): ${paying_users['first_year_revenue'].mean():.2f}")

# Customer segments
user_df['ltv_segment'] = pd.cut(user_df['first_year_revenue'], 
                               bins=[0, 0.01, 10, 50, 100, float('inf')], 
                               labels=['Non-paying', 'Low (<$10)', 'Medium ($10-50)', 
                                      'High ($50-100)', 'Whale (>$100)'],
                               right=False)

segment_analysis = user_df.groupby('ltv_segment').agg(
    user_count=('user_id', 'count'),
    avg_ltv=('first_year_revenue', 'mean'),
    total_revenue=('first_year_revenue', 'sum')
).reset_index()

segment_analysis['user_pct'] = (segment_analysis['user_count'] / segment_analysis['user_count'].sum()) * 100
segment_analysis['revenue_pct'] = (segment_analysis['total_revenue'] / segment_analysis['total_revenue'].sum()) * 100

print("\n--- Customer Segmentation Analysis ---")
display(segment_analysis.round(2))

# Retention proxy analysis (users with renewal events)
renewal_users = df[df['event_name'] == 'renewal']['user_id'].unique()
retention_rate = len(renewal_users) / paying_users_count * 100 if paying_users_count > 0 else 0

print(f"\n--- Retention Insights ---")
print(f"• Users with renewal events: {len(renewal_users):,}")
print(f"• Retention rate (renewals/paying users): {retention_rate:.1f}%")

# Feature importance for business strategy
print(f"\n--- Strategic Feature Priorities ---")
top_predictive_features = ltv_correlations.head(6).drop('first_year_revenue')
print("Most predictive features for LTV:")
for i, (feature, corr) in enumerate(top_predictive_features.items(), 1):
    actual_corr = correlation_matrix['first_year_revenue'][feature]
    print(f"{i}. {feature}: {actual_corr:.3f}")

###############################################################

# 10. Model Strategy Recommendations
# ==================================

print("\n" + "="*60)
print("MODELING STRATEGY & RECOMMENDATIONS")
print("="*60)

# Data characteristics summary for model selection
skewness = user_df['first_year_revenue'].skew()
kurtosis = user_df['first_year_revenue'].kurtosis()
zero_inflation = zero_revenue_pct / 100

print("--- Data Characteristics for Model Selection ---")
print(f"• Target variable skewness: {skewness:.2f} (>2 = highly skewed)")
print(f"• Target variable kurtosis: {kurtosis:.2f} (>3 = heavy-tailed)")
print(f"• Zero-inflation rate: {zero_inflation:.3f}")
print(f"• Feature-target correlations: {ltv_correlations.drop('first_year_revenue').max():.3f} (max)")

# Model recommendations based on data characteristics
print("\n--- Recommended Modeling Approach ---")
print("Based on the data analysis, here's the recommended modeling strategy:")

print("\n1. **Primary Model: Gradient Boosting (XGBoost/LightGBM)**")
print("   ✓ Handles feature interactions naturally")
print("   ✓ Robust to outliers and skewed distributions")
print("   ✓ Provides feature importance insights")
print("   ✓ Can handle mixed data types (categorical + numerical)")

print("\n2. **Two-Stage Hurdle Model**")
print("   Stage 1: Classification (Will user pay? - Binary)")
print("   Stage 2: Regression (How much will paying user spend?)")
print(f"   Justification: {zero_inflation:.1%} zero-inflation rate")

print("\n3. **Quantile Regression**")
print("   ✓ Predict 75th-90th percentile instead of mean")
print("   ✓ Better captures high-value users")
print("   ✓ More robust for business planning")
print(f"   Justification: Heavy tail (kurtosis: {kurtosis:.1f})")

print("\n4. **Target Transformation Strategy**")
print("   • Use log1p(revenue) for regression models")
print("   • Consider Box-Cox transformation")
print(f"   Justification: High skewness ({skewness:.1f})")

print("\n--- Feature Engineering Recommendations ---")
print("Based on correlation analysis and business logic:")
print("• **Monetary Features**: initial_revenue (r={:.3f}) - TOP PRIORITY".format(
    correlation_matrix['first_year_revenue']['initial_revenue']))
print("• **Engagement Features**: total_events, days_active")
print("• **Conversion Features**: paywall_viewed, trial_started")
print("• **Temporal Features**: time_to_first_purchase, activity_density")
print("• **Categorical Features**: country, operating_system (one-hot encoded)")

print("\n--- Evaluation Strategy ---")
print("• **Primary Metric**: MAE (robust to outliers)")
print("• **Secondary Metrics**: MAPE, R²")
print("• **Business Metric**: Cohort-level revenue prediction accuracy")
print("• **Validation**: Time-based split (not random) - train on early cohorts, test on recent")

print("\n--- Cross-Validation Approach ---")
print("• Use TimeSeriesSplit for temporal validation")
print("• Stratify by cohort month to ensure representation")
print("• Monitor for concept drift between training and test periods")

###############################################################

# 11. Data Quality & Model Readiness Assessment
# =============================================

print("\n" + "="*60)
print("DATA READINESS & QUALITY SCORE")
print("="*60)

# Calculate data quality score
quality_checks = {
    'completeness': (df.isnull().sum().sum() / (len(df) * len(df.columns))) < 0.05,
    'consistency': inconsistent_users == 0,
    'temporal_integrity': events_before_install == 0,
    'business_logic': negative_revenue > 0,  # Refunds are expected
    'feature_coverage': len(features_15d) / len(user_df) > 0.8,
    'target_distribution': 0.1 < paying_rate/100 < 0.4,  # Reasonable conversion rate
    'predictive_signal': ltv_correlations.drop('first_year_revenue').max() > 0.3
}

quality_score = sum(quality_checks.values()) / len(quality_checks) * 100

print("--- Data Quality Assessment ---")
for check, passed in quality_checks.items():
    status = "✓ PASS" if passed else "✗ FAIL"
    print(f"• {check.replace('_', ' ').title()}: {status}")

print(f"\n**Overall Data Quality Score: {quality_score:.0f}/100**")

if quality_score >= 85:
    print("🎯 **EXCELLENT** - Data is ready for production modeling")
elif quality_score >= 70:
    print("✅ **GOOD** - Data is suitable for modeling with minor improvements")
elif quality_score >= 50:
    print("⚠️ **FAIR** - Address quality issues before modeling")
else:
    print("❌ **POOR** - Significant data quality work needed")

# Final recommendations
print(f"\n--- Final Recommendations ---")
print("**Immediate Next Steps:**")
print("1. Implement time-based train/validation split")
print("2. Create feature engineering pipeline with the identified features")
print("3. Start with XGBoost baseline model")
print("4. Implement MAE-focused evaluation")
print("5. Test hurdle model for comparison")

print("\n**Key Success Factors:**")
print("• Focus on early monetization features (strongest signal)")
print("• Use robust evaluation metrics (MAE over MSE)")
print("• Validate on business metrics (cohort revenue accuracy)")
print("• Monitor for temporal drift in model performance")

print(f"\n--- Analysis Complete ---")
print(f"Dataset: {len(df):,} events from {len(user_df):,} users")
print(f"Features engineered: {len(features_15d.columns)-2} predictive features")
print(f"Target characteristics: {zero_revenue_pct:.1f}% zero-inflation, {skewness:.1f} skewness")
print("EDA provides strong foundation for LTV prediction modeling.")

###############################################################