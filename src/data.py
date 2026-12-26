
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


def load_test_data():
    """Load the official unlabeled test set when it is available."""
    file_path = DATA_DIR / "aps_failure_test_set.csv"
    if not file_path.exists():
        raise FileNotFoundError(f"Missing official test set: {file_path}")
    return pd.read_csv(file_path, skiprows=20, na_values=["na"])
