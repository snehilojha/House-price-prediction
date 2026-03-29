import pandas as pd
from pathlib import Path

from config import RAW_CSV_PATH

def load_csv(file_path=RAW_CSV_PATH):
    """
    Load CSV file from the specified path.

    args:
        file_path (str | Path): Path to the CSV file.

    returns:
        pd.DataFrame: Loaded data.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Input file not found: {file_path}")
    return pd.read_csv(file_path)
 

if __name__ == "__main__":
    df = load_csv()
    print(df.head())
