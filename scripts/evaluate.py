# scripts/evaluate.py
import sys
import json
import pickle
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error

from config import (
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    TARGET_VAR,
    TEST_SPLIT,
    RANDOM_STATE,
)
from scripts.data_loader import load_csv
from scripts.preprocess import apply_preprocessor
from scripts.feature_engineering import apply_feature_engineering

MODELS_DIR = PROJECT_ROOT / "models"


def load_artifacts():
    with open(MODELS_DIR / "lasso_model.pkl", "rb") as f:
        model = pickle.load(f)

    with open(MODELS_DIR / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    with open(MODELS_DIR / "feature_names.json", "r") as f:
        feature_names = json.load(f)

    with open(MODELS_DIR / "ohe.pkl", "rb") as f:
        ohe = pickle.load(f)

    # Load preprocessing state artifacts
    with open(PROCESSED_DATA_DIR / "imputer_params.json", "r") as f:
        imputer_params = json.load(f)

    with open(PROCESSED_DATA_DIR / "vif_cols_to_keep.json", "r") as f:
        vif_cols = json.load(f)

    with open(PROCESSED_DATA_DIR / "valid_levels.json", "r") as f:
        valid_levels = json.load(f)

    with open(PROCESSED_DATA_DIR / "transformed_cols.json", "r") as f:
        transformed_cols = json.load(f)

    print("Artifacts loaded.")
    return model, scaler, feature_names, imputer_params, vif_cols, valid_levels, transformed_cols, ohe


def get_test_data():
    from config import RAW_CSV_PATH
    from sklearn.model_selection import train_test_split

    df = load_csv(RAW_CSV_PATH)
    _, test_raw = train_test_split(
        df, test_size=TEST_SPLIT, random_state=RANDOM_STATE
    )
    return test_raw


def preprocess_test(test_raw, imputer_params, vif_cols, valid_levels, ohe):
    # Reconstruct state dict from saved artifacts
    state = {
        "imputer_params": imputer_params,
        "vif_cols_to_keep": vif_cols,
        "valid_levels": valid_levels,
        "ohe": ohe,
    }
    return apply_preprocessor(test_raw, state)


def engineer_test(test_pre, transformed_cols):
    return apply_feature_engineering(test_pre, transformed_cols)


def scale_test(test_eng, scaler, feature_names):
    X = test_eng.drop(columns=[TARGET_VAR])
    y = test_eng[TARGET_VAR]

    # Align columns to training feature order
    X = X.reindex(columns=feature_names, fill_value=0)

    X_scaled = pd.DataFrame(
        scaler.transform(X),
        columns=feature_names
    )
    return X_scaled, y


def evaluate(model, X_scaled, y):
    preds_log = model.predict(X_scaled)

    rmse_log  = root_mean_squared_error(y, preds_log)
    rmse_real = root_mean_squared_error(np.expm1(y), np.expm1(preds_log))

    print(f"\n── Evaluation Results ──")
    print(f"RMSE (log scale) : {rmse_log:.4f}")
    print(f"RMSE ($)         : ${rmse_real:,.0f}")
    print(f"Median home price: ~$160,000")
    print(f"Relative error   : ~{rmse_real/160_000*100:.1f}%")


def main():
    print("── Loading artifacts ──")
    model, scaler, feature_names, imputer_params, vif_cols, valid_levels, transformed_cols, ohe = load_artifacts()

    print("── Loading test data ──")
    test_raw = get_test_data()

    print("── Preprocessing ──")
    test_pre = preprocess_test(test_raw, imputer_params, vif_cols, valid_levels, ohe)

    print("── Feature engineering ──")
    test_eng = engineer_test(test_pre, transformed_cols)

    print("── Scaling ──")
    X_scaled, y = scale_test(test_eng, scaler, feature_names)

    print("── Evaluating ──")
    evaluate(model, X_scaled, y)


if __name__ == "__main__":
    main()