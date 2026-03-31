# scripts/train.py
import sys
import json
import pickle
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LassoCV

from config import (
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    TARGET_VAR,
    TEST_SPLIT,
    RANDOM_STATE,
)
from scripts.data_loader import load_csv
from scripts.preprocess import fit_preprocessor, apply_preprocessor
from scripts.feature_engineering import fit_feature_engineering, apply_feature_engineering

MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)


def load_data():
    from config import RAW_CSV_PATH
    return load_csv(RAW_CSV_PATH)


def split_data(df):
    from sklearn.model_selection import train_test_split
    train, _ = train_test_split(
        df, test_size=TEST_SPLIT, random_state=RANDOM_STATE
    )
    return train


def preprocess(train_raw):
    state = fit_preprocessor(train_raw)
    train_pre = apply_preprocessor(train_raw, state)
    return train_pre, state


def engineer(train_pre):
    train_eng, transformed_cols = fit_feature_engineering(train_pre)
    return train_eng


def scale(train_eng, state):
    X = train_eng.drop(columns=[TARGET_VAR])
    y = train_eng[TARGET_VAR]

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(
        scaler.fit_transform(X),
        columns=X.columns
    )

    # Save scaler and feature names
    with open(MODELS_DIR / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    with open(MODELS_DIR / "feature_names.json", "w") as f:
        json.dump(list(X.columns), f)
    
    with open(MODELS_DIR / "ohe.pkl", "wb") as f:
        pickle.dump(state["ohe"], f)

    print(f"Scaler saved. Features: {X_scaled.shape[1]}")
    return X_scaled, y


def train(X_scaled, y):
    alphas = np.logspace(-3, 4, 100)
    lasso = LassoCV(alphas=alphas, cv=5, max_iter=10_000)
    lasso.fit(X_scaled, y)

    print(f"Best alpha : {lasso.alpha_:.6f}")
    print(f"Non-zero coefficients : {(lasso.coef_ != 0).sum()} / {len(lasso.coef_)}")

    with open(MODELS_DIR / "lasso_model.pkl", "wb") as f:
        pickle.dump(lasso, f)

    print(f"Model saved to {MODELS_DIR / 'lasso_model.pkl'}")
    return lasso


def main():
    print("── Loading data ──")
    df = load_data()

    print("── Splitting ──")
    train_raw = split_data(df)

    print("── Preprocessing ──")
    train_pre, state = preprocess(train_raw)

    print("── Feature engineering ──")
    train_eng = engineer(train_pre)

    print("── Scaling ──")
    X_scaled, y = scale(train_eng, state)

    print("── Training ──")
    train(X_scaled, y)

    print("── Done ──")


if __name__ == "__main__":
    main()