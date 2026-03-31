import numpy as np
import pandas as pd

from config import TARGET_VAR

zero_dominated_cols = ['Pool Area', '3Ssn Porch', 'Low Qual Fin SF', 'Misc Val']

# Columns that should never be log-transformed regardless of skew
_EXCLUDE_FROM_LOG = [
    'House Age', 'Remod Age', 'Is Remodeled', 'Total Bath',
    'GrLivArea_x_OverallQual',
] + ['has_' + col.lower().replace(' ', '_') for col in zero_dominated_cols]


def create_age_features(data):
    data = data.copy()
    data['House Age'] = data['Yr Sold'] - data['Year Built']
    data['Remod Age'] = data['Yr Sold'] - data['Year Remod/Add']
    data['Is Remodeled'] = (data['Year Built'] != data['Year Remod/Add']).astype(int)
    return data


def create_total_bath(data):
    data = data.copy()
    data['Total Bath'] = (
        data['Full Bath']
        + 0.5 * data['Half Bath']
        + data['Bsmt Full Bath']
        + 0.5 * data['Bsmt Half Bath']
    )
    return data


def create_interaction_terms(data):
    data = data.copy()
    data['GrLivArea_x_OverallQual'] = data['Gr Liv Area'] * data['Overall Qual']
    return data


def add_binary_indicators(data):
    data = data.copy()
    for col in zero_dominated_cols:
        indicator_name = 'has_' + col.lower().replace(' ', '_')
        data[indicator_name] = (data[col] > 0).astype(int)
    return data


def log_transform_skewed(data, threshold=1.0):
    """
    Log-transforms numeric columns with skewness above threshold.
    Excludes target, derived features, binary indicators, and interaction terms.
    Returns (transformed_data, list_of_transformed_columns).
    The column list must be saved and reused on test data.
    """
    data = data.copy()
    numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
    cols_to_transform = [
        col for col in numeric_cols
        if col != TARGET_VAR
        and col not in _EXCLUDE_FROM_LOG
        and data[col].skew() > threshold
    ]
    for col in cols_to_transform:
        data[col] = np.log1p(data[col])
    return data, cols_to_transform


def drop_yr_sold(data):
    return data.drop(columns=['Yr Sold'], errors='ignore')


def run_feature_engineering(data):
    """
    Full feature engineering pipeline.
    Returns (transformed_data, transformed_cols).
    transformed_cols must be saved and applied identically on test data.
    """
    data = create_age_features(data)
    data = create_total_bath(data)
    data = create_interaction_terms(data)
    data = add_binary_indicators(data)
    data, transformed_cols = log_transform_skewed(data)
    data = drop_yr_sold(data)
    return data, transformed_cols