from pathlib import Path
import pandas as pd
import numpy as np
from statsmodels.stats.outliers_influence import variance_inflation_factor


from config import PROCESSED_DATA_DIR, RAW_CSV_PATH, TARGET_VAR
from scripts.data_loader import load_csv

structural_absence_cols = ['Alley',
                            'Garage Type',
                            'Garage Finish',
                            'Garage Qual',
                            'Garage Cond',
                            'Fireplace Qu',
                            'Pool QC',
                            'Fence',
                            'Misc Feature',
                            'Bsmt Qual',
                            'Bsmt Cond',
                            'Bsmt Exposure',
                            'BsmtFin Type 1',
                            'BsmtFin Type 2',
                            'Mas Vnr Type']

numeric_zero_cols = ['Garage Area',
                        'Garage Cars', 
                        'Pool Area', 
                        'Total Bsmt SF', 
                        'BsmtFin SF 1', 
                        'BsmtFin SF 2',
                        'Mas Vnr Area']
    
numeric_missing_cols = ['Lot Frontage', 'Electrical','Garage Yr Blt']

def handle_structural_absence(data):
    data = data.copy()
    data[structural_absence_cols] = data[structural_absence_cols].fillna('None')
    return data

def handle_missing_values(data):
    data = data.copy()
    data[numeric_zero_cols] = data[numeric_zero_cols].fillna(0)
    data['Lot Frontage'] = data['Lot Frontage'].fillna(data['Lot Frontage'].median())
    data['Electrical'] = data['Electrical'].fillna(data['Electrical'].mode()[0])
    data['Garage Yr Blt'] = data['Garage Yr Blt'].fillna(data['Year Built'])
    return data

cols_to_drop = [
    # Identifiers — no predictive value
    'Order', 'PID','Yr Sold',
    
    # Near-constant — flagged in ED
    'Street', 'Utilities', 'Heating',
    
    # Leakage candidates — describe the transaction not the house
    'Sale Type', 'Sale Condition'
]

def drop_unwanted_cols(data, cols_to_drop):
    return data.drop(columns=cols_to_drop, errors= 'ignore')

def remove_multicollinear_columns(data, vif_threshold):
    numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
    vif_data = data[numeric_cols].copy()
    
    while True:
        vif_scores = [variance_inflation_factor(vif_data.values, i)
                      for i in range(len(vif_data.columns))]
        max_vif = max(vif_scores)
        
        if max_vif > vif_threshold:
            drop_col = vif_data.columns[vif_scores.index(max_vif)]
            vif_data = vif_data.drop(columns=[drop_col])
        else:
            break
    
    return data[vif_data.columns.tolist() + 
                data.select_dtypes(exclude=[np.number]).columns.tolist()]
    

def group_rare_categories(data, rare_threshold):
    categorical_cols = data.select_dtypes(include=['object']).columns.tolist()
    rare_level_df = data[categorical_cols].copy()
    for col in categorical_cols:
        value_counts = rare_level_df[col].value_counts()
        rare_mask = value_counts < rare_threshold
        rare_level_df[col] = rare_level_df[col].where(rare_level_df[col].isin(value_counts[~rare_mask].index), 'Other')
    
    return pd.concat([rare_level_df, 
                      data.select_dtypes(exclude=['object'])], axis=1)

ordinal_map = {
    'Exter Qual':  {'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5},
    'Exter Cond':  {'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5},
    'Bsmt Qual':   {'None': 0, 'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5},
    'Bsmt Cond':   {'None': 0, 'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5},
    'Bsmt Exposure': {'None': 0, 'No': 1, 'Mn': 2, 'Av': 3, 'Gd': 4},
    'BsmtFin Type 1': {'None': 0, 'Unf': 1, 'LwQ': 2, 'Rec': 3, 'BLQ': 4, 'ALQ': 5, 'GLQ': 6},
    'BsmtFin Type 2': {'None': 0, 'Unf': 1, 'LwQ': 2, 'Rec': 3, 'BLQ': 4, 'ALQ': 5, 'GLQ': 6},
    'Heating QC':  {'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5},
    'Kitchen Qual':{'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5},
    'Fireplace Qu':{'None': 0, 'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5},
    'Garage Qual': {'None': 0, 'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5},
    'Garage Cond': {'None': 0, 'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5},
    'Garage Finish':{'None': 0, 'Unf': 1, 'RFn': 2, 'Fin': 3},
    'Pool QC':     {'None': 0, 'Fa': 1, 'TA': 2, 'Gd': 3, 'Ex': 4},
    'Fence':       {'None': 0, 'MnWw': 1, 'GdWo': 2, 'MnPrv': 3, 'GdPrv': 4},
    'Functional':  {'Sal': 1, 'Sev': 2, 'Maj2': 3, 'Maj1': 4, 'Mod': 5, 'Min2': 6, 'Min1': 7, 'Typ': 8},
    'Land Slope':  {'Sev': 1, 'Mod': 2, 'Gtl': 3},
    'Lot Shape':   {'IR3': 1, 'IR2': 2, 'IR1': 3, 'Reg': 4},
    'Paved Drive': {'N': 1, 'P': 2, 'Y': 3},
}
def encode_ordinal(data, ordinal_map):
    data = data.copy()
    for col, mapping in ordinal_map.items():
        data[col] = data[col].map(mapping)
    return data

nominal_cols = [
    'MS Zoning', 'Alley', 'Land Contour',
    'Lot Config', 'Neighborhood', 'Condition 1', 'Condition 2',
    'Bldg Type', 'House Style', 'Roof Style', 'Roof Matl',
    'Exterior 1st', 'Exterior 2nd', 'Mas Vnr Type', 'Foundation',
    'Central Air', 'Electrical', 'Garage Type',
    'Misc Feature', 'MS SubClass'
]
def encode_nominal(data, nominal_cols):
    return pd.get_dummies(data, columns=nominal_cols, drop_first=True, dtype=int)

def log_transform_target(data, target_var):
    data = data.copy()
    data[target_var] = np.log1p(data[target_var])
    return data


def preprocess(data, ordinal_map, nominal_cols, cols_to_drop, vif_threshold = 10, rare_threshold=10):
    data = handle_structural_absence(data)
    data = handle_missing_values(data)
    data = drop_unwanted_cols(data, cols_to_drop)
    data = remove_multicollinear_columns(data, vif_threshold)
    data = group_rare_categories(data, rare_threshold)
    data = encode_ordinal(data, ordinal_map)
    data = encode_nominal(data, nominal_cols)
    data = log_transform_target(data, TARGET_VAR)
    return data

