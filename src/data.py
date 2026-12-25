
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"

def load_training_data():
    file_path = DATA_DIR / "aps_failure_training_set.csv"

    df = pd.read_csv(
        file_path,
        skiprows=20,
        na_values=["na"]
    )

    return df
