
import pandas as pd
from .config import DATA_PATH

def load_dataset() -> pd.DataFrame:
    """Charge le dataset biomédical."""
    df = pd.read_csv(DATA_PATH)
    return df
