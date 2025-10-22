
import pandas as pd
from pathlib import Path

def ensure_dir(path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)

def read_parquet(path: str) -> pd.DataFrame:
    return pd.read_parquet(path)

def write_parquet(df: pd.DataFrame, path: str):
    ensure_dir(path)
    df.to_parquet(path, index=False)
