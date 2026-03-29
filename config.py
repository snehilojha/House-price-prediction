from pathlib import Path

# Train/test split

TEST_SPLIT = 0.2

# target

TARGET_VAR = 'SalePrice'

# paths

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DATA_DIR = PROJECT_ROOT / 'data' / 'raw'
RAW_CSV_PATH = RAW_DATA_DIR / 'AmesHousing.csv'
PROCESSED_DATA_DIR = PROJECT_ROOT / 'data' / 'processed'

# model parameters

RANDOM_STATE = 42