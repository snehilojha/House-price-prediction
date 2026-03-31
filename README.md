# Housing Price prediction

A production-style machine learning pipeline for predicting residential sale prices using the Ames Housing dataset. Built as Project 1 of a structured ML portfolio roadmap.

---

## Project Goal

Predict house sale prices from 80+ structural, locational, and quality features. The project emphasises pipeline correctness — no leakage, reproducible artifacts, clean separation between fitting and applying — over chasing the lowest possible error.

---

## Dataset

**Ames Housing Dataset** — 2,930 residential property sales in Ames, Iowa (2006–2010).
- 82 columns: 39 numeric, 43 categorical
- Target variable: `SalePrice` (log-transformed during modeling)
- Source: Dean De Cock (2011), used widely as a more modern alternative to the Boston Housing dataset

---

## Results

| Model | Best Alpha | RMSE (log) | RMSE ($)  |
|-------|------------|------------|-----------|
| Ridge | 17.4753    | 0.1263     | $29,259   |
| Lasso | 0.0014     | 0.1259     | $30,099   |

- Median home price in dataset: ~$160,000
- Relative error: ~18–19%
- **Final model: Lasso** — 44 of 162 features zeroed out with no meaningful performance cost

---

## Pipeline
```
Raw Data
   │
   ▼
01_eda.ipynb              # Data health, univariate, multivariate, VIF, interactions
   │
   ▼
preprocess.py             # Structural absence, imputation, ordinal encoding,
                          # VIF elimination, rare grouping, OHE, log target
   │
   ▼
feature_engineering.py    # Age features, bath aggregation, interaction term,
                          # binary indicators, skewness-based log transforms
   │
   ▼
train.py                  # Fits Lasso via LassoCV, serializes all artifacts
   │
   ▼
evaluate.py               # Loads artifacts from disk, scores held-out test set
```

---

## Project Structure
```
housing_price_elasticity_engine/
├── config.py
├── data/
│   ├── raw/
│   │   └── AmesHousing.csv
│   └── processed/
│       ├── imputer_params.json
│       ├── vif_cols_to_keep.json
│       ├── valid_levels.json
│       └── transformed_cols.json
├── models/
│   ├── lasso_model.pkl
│   ├── scaler.pkl
│   ├── ohe.pkl
│   └── feature_names.json
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_feature_engineering.ipynb
│   └── 03_modeling.ipynb
├── scripts/
│   ├── data_loader.py
│   ├── preprocess.py
│   ├── feature_engineering.py
│   ├── train.py
│   └── evaluate.py
├── requirements.txt
└── README.md
```

---

## Key Design Decisions

**No leakage.** Every data-driven step (imputation values, VIF columns, valid category levels, log-transform candidates, scaler statistics) is fit on training data only and applied mechanically to test using saved artifacts.

**Iterative VIF elimination.** Multicollinearity is severe in this dataset — year features had VIF > 20,000. Dropping all high-VIF columns at once removes more than necessary. The algorithm drops one column per round and recalculates before the next drop.

**Structural absence vs. missingness.** Features like `Pool QC` and `Fence` are null because most homes lack those features entirely — not because the data is missing. These are encoded as `'None'` separately from genuinely missing values that are imputed.

**Lasso over Ridge.** Both models perform within $840 of each other. Lasso's sparsity (44 features zeroed) makes coefficients more interpretable and the model leaner, which aligns with the "elasticity engine" framing of the project.

**Feature-protected VIF elimination.** Six columns required downstream by feature engineering (`Gr Liv Area`, `Overall Qual`, `Year Built`, `Year Remod/Add`, `Full Bath`, `Yr Sold`) are excluded from VIF elimination and reattached unconditionally, preventing KeyError crashes.

---

## Key Findings

- `Overall Qual` and `Gr Liv Area` are the two strongest predictors — quality and size dominate residential valuation
- Age penalty is real: `House Age` and `Remod Age` both carry significant negative coefficients even after controlling for quality
- `Neighborhood` contributes both a baseline price difference and a slope difference (price-per-sqft varies by neighborhood)
- The `GrLivArea × OverallQual` interaction term was zeroed by Lasso despite being visually confirmed in EDA — raw product terms are absorbed by main effects when components are correlated. The interaction is real; the encoding was insufficient.

---

## How to Run

**Install dependencies:**
```bash
pip install -r requirements.txt
```

**Train the model:**
```bash
python scripts/train.py
```

**Evaluate on held-out test set:**
```bash
python scripts/evaluate.py
```

**Explore the analysis:**
Open notebooks in order: `01_eda.ipynb` → `02_feature_engineering.ipynb` → `03_modeling.ipynb`

---

## Requirements
```
pandas
numpy
matplotlib
seaborn
scikit-learn
statsmodels
jupyter
```

---

## What's Next

This is Project 1 of a 7-project ML portfolio roadmap. Subsequent projects cover clustering, classification and ensemble methods, time series forecasting, NLP, CNNs, and a production RAG system.