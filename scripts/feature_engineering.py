import json

import numpy as np
import pandas as pd

from config import PROCESSED_DATA_DIR, TARGET_VAR

zero_dominated_cols = ['Pool Area', '3Ssn Porch', 'Low Qual Fin SF', 'Misc Val']

# Columns that should never be log-transformed regardless of skew
_EXCLUDE_FROM_LOG = [
    TARGET_VAR,
    'House Age', 'Remod Age', 'Is Remodeled', 'Total Bath',
    'GrLivArea_x_OverallQual',
] + ['has_' + col.lower().replace(' ', '_') for col in zero_dominated_cols]


# Pure arithmetic steps — safe to call on any dataset


def create_age_features(data):
    data = data.copy()
    data['House Age'] = (data['Yr Sold'] - data['Year Built']).clip(lower=0)
    data['Remod Age'] = (data['Yr Sold'] - data['Year Remod/Add']).clip(lower=0)
    data['Is Remodeled'] = (data['Year Built'] != data['Year Remod/Add']).astype(int)
    return data


def create_total_bath(data):
    data = data.copy()
    data['Total Bath'] = (
        data['Full Bath'].fillna(0)
        + 0.5 * data['Half Bath'].fillna(0)
        + data['Bsmt Full Bath'].fillna(0)
        + 0.5 * data['Bsmt Half Bath'].fillna(0)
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


def drop_yr_sold(data):
    return data.drop(columns=['Yr Sold'], errors='ignore')


# Log transform — fit on train, apply to any dataset


def fit_log_transform(train, threshold=1.0):
    """
    Detect which columns to log-transform based on skewness in train data only.
    Saves the column list to PROCESSED_DATA_DIR/transformed_cols.json.
    Returns the list of column names to transform.
    """
    numeric_cols = train.select_dtypes(include=[np.number]).columns.tolist()
    cols_to_transform = [
        col for col in numeric_cols
        if col not in _EXCLUDE_FROM_LOG
        and train[col].skew() > threshold
    ]
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(PROCESSED_DATA_DIR / 'transformed_cols.json', 'w') as f:
        json.dump(cols_to_transform, f)
    return cols_to_transform


def apply_log_transform(data, transformed_cols):
    """
    Apply log1p to a fixed list of columns.
    No skewness detection — uses the list learned from train.
    """
    data = data.copy()
    for col in transformed_cols:
        if col in data.columns:
            data[col] = np.log1p(data[col])
    return data



# Top-level interface

def fit_feature_engineering(train):
    """
    Run all feature engineering steps on train data.
    Fits the log transform and saves transformed_cols to disk.
    Returns (engineered_train, transformed_cols).

    Usage:
        train_eng, transformed_cols = fit_feature_engineering(train)
        test_eng = apply_feature_engineering(test, transformed_cols)
    """
    train = create_age_features(train)
    train = create_total_bath(train)
    train = create_interaction_terms(train)
    train = add_binary_indicators(train)
    transformed_cols = fit_log_transform(train)
    train = apply_log_transform(train, transformed_cols)
    train = drop_yr_sold(train)
    return train, transformed_cols


def apply_feature_engineering(data, transformed_cols):
    """
    Apply all feature engineering steps using the column list learned from train.
    Safe to call on test data.
    """
    data = create_age_features(data)
    data = create_total_bath(data)
    data = create_interaction_terms(data)
    data = add_binary_indicators(data)
    data = apply_log_transform(data, transformed_cols)
    data = drop_yr_sold(data)
    return data