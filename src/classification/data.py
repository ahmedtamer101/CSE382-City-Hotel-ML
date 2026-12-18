"""Historical native classifier development CSV helpers."""
from pathlib import Path

import pandas as pd

from src.classification.config import DATA_DIR, GROUP_COL, TARGET
from src.preprocessing.cleaning import ID_COLUMNS
from src.preprocessing.development import binary_target
from src.preprocessing.io import read_development_csv


def load_split(split: str, data_dir: Path = DATA_DIR):
    if split not in ("train", "val"):
        raise ValueError("Only train and val are available in the development loader")
    return read_development_csv(data_dir / f"{split}.csv", dtype=dict.fromkeys(ID_COLUMNS, "string"))


def split_xy(df):
    """Return features, exact binary labels and groups as separate objects."""
    y = pd.Series(binary_target(df[TARGET]), index=df.index, name=TARGET)
    groups = df[GROUP_COL] if GROUP_COL in df.columns else None
    return df.drop(columns=[TARGET, GROUP_COL], errors="ignore"), y, groups
