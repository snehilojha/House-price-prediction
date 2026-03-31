import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from statsmodels.stats.outliers_influence import variance_inflation_factor

from config import PROCESSED_DATA_DIR, TARGET_VAR


# Numeric columns required by feature engineering — protected from VIF elimination
_FE_PROTECTED_COLS = [
    'Yr Sold', 'Year Built', 'Year Remod/Add',   # age features
    'Full Bath',                                   # total bath
    'Gr Liv Area', 'Overall Qual',                 # interaction terms
]


# Module-level column lists — fixed domain knowledge, not learned from data


structural_absence_cols = [
    'Alley', 'Garage Type', 'Garage Finish', 'Garage Qual', 'Garage Cond',
    'Fireplace Qu', 'Pool QC', 'Fence', 'Misc Feature',
    'Bsmt Qual', 'Bsmt Cond', 'Bsmt Exposure', 'BsmtFin Type 1',
    'BsmtFin Type 2', 'Mas Vnr Type',
]

numeric_zero_cols = [
    'Garage Area', 'Garage Cars', 'Pool Area', 'Total Bsmt SF',
    'BsmtFin SF 1', 'BsmtFin SF 2', 'Bsmt Unf SF', 'Bsmt Full Bath', 'Bsmt Half Bath',
    'Mas Vnr Area',
]

cols_to_drop = [
    'Order', 'PID',               # identifiers
    'Street', 'Utilities',        # near-constant
    'Heating',                    # near-constant
    'Sale Type', 'Sale Condition' # transaction descriptors, leakage risk
]

ordinal_map = {
    'Exter Qual':     {'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5},
    'Exter Cond':     {'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5},
    'Bsmt Qual':      {'None': 0, 'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5},
    'Bsmt Cond':      {'None': 0, 'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5},
    'Bsmt Exposure':  {'None': 0, 'No': 1, 'Mn': 2, 'Av': 3, 'Gd': 4},
    'BsmtFin Type 1': {'None': 0, 'Unf': 1, 'LwQ': 2, 'Rec': 3, 'BLQ': 4, 'ALQ': 5, 'GLQ': 6},
    'BsmtFin Type 2': {'None': 0, 'Unf': 1, 'LwQ': 2, 'Rec': 3, 'BLQ': 4, 'ALQ': 5, 'GLQ': 6},
    'Heating QC':     {'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5},
    'Kitchen Qual':   {'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5},
    'Fireplace Qu':   {'None': 0, 'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5},
    'Garage Qual':    {'None': 0, 'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5},
    'Garage Cond':    {'None': 0, 'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5},
    'Garage Finish':  {'None': 0, 'Unf': 1, 'RFn': 2, 'Fin': 3},
    'Pool QC':        {'None': 0, 'Fa': 1, 'TA': 2, 'Gd': 3, 'Ex': 4},
    'Fence':          {'None': 0, 'MnWw': 1, 'GdWo': 2, 'MnPrv': 3, 'GdPrv': 4},
    'Functional':     {'Sal': 1, 'Sev': 2, 'Maj2': 3, 'Maj1': 4, 'Mod': 5, 'Min2': 6, 'Min1': 7, 'Typ': 8},
    'Land Slope':     {'Sev': 1, 'Mod': 2, 'Gtl': 3},
    'Lot Shape':      {'IR3': 1, 'IR2': 2, 'IR1': 3, 'Reg': 4},
    'Paved Drive':    {'N': 1, 'P': 2, 'Y': 3},
}

nominal_cols = [
    'MS Zoning', 'Alley', 'Land Contour', 'Lot Config', 'Neighborhood',
    'Condition 1', 'Condition 2', 'Bldg Type', 'House Style', 'Roof Style',
    'Roof Matl', 'Exterior 1st', 'Exterior 2nd', 'Mas Vnr Type', 'Foundation',
    'Central Air', 'Electrical', 'Garage Type', 'Misc Feature', 'MS SubClass',
]


# Step functions — fixed operations, safe on any dataset


def handle_structural_absence(data):
    """Fill NaNs that mean 'feature does not exist' with sentinel 'None'."""
    data = data.copy()
    data[structural_absence_cols] = data[structural_absence_cols].fillna('None')
    return data


def drop_unwanted_cols(data, cols):
    """Drop identifiers, near-constants, and transaction descriptors."""
    return data.drop(columns=cols, errors='ignore')


def encode_ordinal(data, ordinal_map):
    """Map quality/condition columns to integers using fixed domain ordering."""
    data = data.copy()
    for col, mapping in ordinal_map.items():
        if col not in data.columns:
            continue
        unmapped = data[col][~data[col].isin(mapping)]
        if not unmapped.empty:
            raise ValueError(
                f"encode_ordinal: column '{col}' contains values not in mapping: "
                f"{unmapped.unique().tolist()}"
            )
        data[col] = data[col].map(mapping)
    return data


def log_transform_target(data, target_var):
    """Apply log1p to target column. Fixed operation — no data-driven decisions."""
    data = data.copy()
    data[target_var] = np.log1p(data[target_var])
    return data


# Fit functions — learn parameters from train data only, save to disk


def fit_imputer(train):
    """
    Compute imputation values from train data only.
    Returns an imputer_params dict and saves it to PROCESSED_DATA_DIR.
    """
    imputer_params = {
        'lot_frontage_median': train['Lot Frontage'].median(),
        'electrical_mode': train['Electrical'].mode()[0],
        'functional_mode': train['Functional'].mode()[0],
    }
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(PROCESSED_DATA_DIR / 'imputer_params.json', 'w') as f:
        json.dump(imputer_params, f)
    return imputer_params


def apply_imputer(data, imputer_params):
    """Apply imputation using params learned from train."""
    data = data.copy()
    data[numeric_zero_cols] = data[numeric_zero_cols].fillna(0)
    data['Lot Frontage'] = data['Lot Frontage'].fillna(imputer_params['lot_frontage_median'])
    data['Electrical'] = data['Electrical'].fillna(imputer_params['electrical_mode'])
    data['Functional'] = data['Functional'].fillna(imputer_params['functional_mode'])
    data['Garage Yr Blt'] = data['Garage Yr Blt'].fillna(data['Year Built'])
    return data


def fit_vif_elimination(train, vif_threshold=10):
    """
    Run iterative VIF elimination on train numeric columns.
    Saves the list of columns to keep to PROCESSED_DATA_DIR.
    Returns the list of columns to keep.
    """
    numeric_cols = train.select_dtypes(include=[np.number]).columns.tolist()
    # Exclude target — VIF is for features only
    if TARGET_VAR in numeric_cols:
        numeric_cols.remove(TARGET_VAR)

    # Exclude columns needed by feature engineering so VIF cannot drop them
    protected = [c for c in _FE_PROTECTED_COLS if c in numeric_cols]
    for c in protected:
        numeric_cols.remove(c)

    vif_data = train[numeric_cols].copy()

    nan_counts = vif_data.isnull().sum()
    inf_mask = np.isinf(vif_data).any()
    bad_cols = nan_counts[nan_counts > 0].index.tolist() + inf_mask[inf_mask].index.tolist()
    if bad_cols:
        raise ValueError(
            f"fit_vif_elimination: NaN or inf found in numeric columns before VIF: {bad_cols}. "
            "Ensure all imputation steps have run before calling this function."
        )

    while True:
        vif_scores = [
            variance_inflation_factor(vif_data.values, i)
            for i in range(len(vif_data.columns))
        ]
        max_vif = max(vif_scores)
        if max_vif > vif_threshold:
            drop_col = vif_data.columns[vif_scores.index(max_vif)]
            vif_data = vif_data.drop(columns=[drop_col])
        else:
            break

    cols_to_keep = vif_data.columns.tolist() + protected
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(PROCESSED_DATA_DIR / 'vif_cols_to_keep.json', 'w') as f:
        json.dump(cols_to_keep, f)
    return cols_to_keep


def apply_vif_elimination(data, cols_to_keep):
    """Drop any numeric columns not in cols_to_keep. Preserves all categorical cols."""
    categorical_cols = data.select_dtypes(exclude=[np.number]).columns.tolist()
    # TARGET_VAR is numeric — keep it even though it's not in cols_to_keep
    target_col = [TARGET_VAR] if TARGET_VAR in data.columns else []
    return data[cols_to_keep + target_col + categorical_cols]


def fit_rare_grouper(train, rare_threshold=10):
    """
    Compute valid (non-rare) levels for each categorical column from train only.
    Saves to PROCESSED_DATA_DIR. Returns dict of {col: [valid_levels]}.
    """
    categorical_cols = train.select_dtypes(include=['object']).columns.tolist()
    valid_levels = {}
    for col in categorical_cols:
        counts = train[col].value_counts()
        valid_levels[col] = counts[counts >= rare_threshold].index.tolist()

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(PROCESSED_DATA_DIR / 'valid_levels.json', 'w') as f:
        json.dump(valid_levels, f)
    return valid_levels


def apply_rare_grouper(data, valid_levels):
    """Replace any level not in valid_levels with 'Other'."""
    data = data.copy()
    for col, levels in valid_levels.items():
        if col in data.columns:
            data[col] = data[col].where(data[col].isin(levels), 'Other')
    return data


def fit_ohe(train, nominal_cols):
    """
    Fit OneHotEncoder on train nominal columns only.
    Returns fitted encoder. Does not save to disk — caller should pickle if needed.
    """
    encoder = OneHotEncoder(
        handle_unknown='ignore',  # unseen levels in test → all zeros, no crash
        drop='first',             # drop_first=True equivalent
        sparse_output=False,
        dtype=int,
    )
    present_cols = [c for c in nominal_cols if c in train.columns]
    encoder.fit(train[present_cols])
    encoder.feature_names_in_ = np.array(present_cols)  # save col order explicitly
    return encoder


def apply_ohe(data, encoder):
    """Transform nominal columns using a fitted OneHotEncoder."""
    present_cols = encoder.feature_names_in_.tolist()
    encoded = encoder.transform(data[present_cols])
    encoded_df = pd.DataFrame(
        encoded,
        columns=encoder.get_feature_names_out(present_cols),
        index=data.index,
    )
    return pd.concat([data.drop(columns=present_cols), encoded_df], axis=1)


# Top-level interface


def fit_preprocessor(train, vif_threshold=10, rare_threshold=10):
    """
    Fit all data-driven preprocessing steps on train data.
    Returns a preprocessor_state dict containing all learned parameters/objects.
    Also persists imputer_params, vif_cols_to_keep, and valid_levels to disk.

    Usage:
        state = fit_preprocessor(train)
        train_clean = apply_preprocessor(train, state)
        test_clean  = apply_preprocessor(test, state)
    """
    # Fixed steps first — bring data into clean state before fitting
    train = handle_structural_absence(train)
    train = drop_unwanted_cols(train, cols_to_drop)

    # Impute before ordinal encoding — Functional nulls must be filled
    # before encode_ordinal raises on unmapped values
    imputer_params = fit_imputer(train)
    train = apply_imputer(train, imputer_params)

    train = encode_ordinal(train, ordinal_map)

    vif_cols_to_keep = fit_vif_elimination(train, vif_threshold)
    train = apply_vif_elimination(train, vif_cols_to_keep)

    valid_levels = fit_rare_grouper(train, rare_threshold)
    train = apply_rare_grouper(train, valid_levels)

    ohe = fit_ohe(train, nominal_cols)

    return {
        'imputer_params': imputer_params,
        'vif_cols_to_keep': vif_cols_to_keep,
        'valid_levels': valid_levels,
        'ohe': ohe,
    }


def apply_preprocessor(data, state):
    """
    Apply all preprocessing steps using parameters learned during fit.
    Safe to call on train or test.
    """
    data = handle_structural_absence(data)
    data = drop_unwanted_cols(data, cols_to_drop)
    data = apply_imputer(data, state['imputer_params'])
    data = encode_ordinal(data, ordinal_map)
    data = apply_vif_elimination(data, state['vif_cols_to_keep'])
    data = apply_rare_grouper(data, state['valid_levels'])
    data = apply_ohe(data, state['ohe'])
    data = log_transform_target(data, TARGET_VAR)
    return data