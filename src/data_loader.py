"""Data loading, fixed universes of discourse, and scaling utilities."""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

FEATURE_COLS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

# Fixed universes of discourse U in original physical units (CONTEXT.md)
UNIVERSES = {
    "N": (0.0, 140.0),
    "P": (5.0, 145.0),
    "K": (5.0, 205.0),
    "temperature": (8.0, 45.0),
    "humidity": (14.0, 100.0),
    "ph": (3.5, 10.0),
    "rainfall": (20.0, 300.0),
}

SEED = 42


def _ensure_splits() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load pre-computed 60/20/20 splits or generate them deterministically."""
    train_path = DATA_DIR / "train.csv"
    val_path = DATA_DIR / "val.csv"
    test_path = DATA_DIR / "test.csv"

    if train_path.exists() and val_path.exists() and test_path.exists():
        return (
            pd.read_csv(train_path),
            pd.read_csv(val_path),
            pd.read_csv(test_path),
        )

    df = pd.read_csv(DATA_DIR / "Crop_recommendation.csv")
    df_tmp, df_te = train_test_split(
        df, test_size=0.20, stratify=df["label"], random_state=SEED
    )
    df_tr, df_va = train_test_split(
        df_tmp, test_size=0.25, stratify=df_tmp["label"], random_state=SEED
    )
    return df_tr.reset_index(drop=True), df_va.reset_index(drop=True), df_te.reset_index(drop=True)


def load_data(
    scale: bool = False,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    LabelEncoder,
    Optional[MinMaxScaler],
]:
    """Load Train (1320), Validation (440), and Test (440) splits.

    Args:
        scale: If True, fit MinMaxScaler on Train only and transform all splits
            (required for MLP). If False, keep original physical units (required
            for FIS and ANFIS).
    """
    df_tr, df_va, df_te = _ensure_splits()

    X_tr = df_tr[FEATURE_COLS].to_numpy(dtype=np.float32)
    X_va = df_va[FEATURE_COLS].to_numpy(dtype=np.float32)
    X_te = df_te[FEATURE_COLS].to_numpy(dtype=np.float32)

    le = LabelEncoder()
    y_tr = le.fit_transform(df_tr["label"].to_numpy())
    y_va = le.transform(df_va["label"].to_numpy())
    y_te = le.transform(df_te["label"].to_numpy())

    scaler: Optional[MinMaxScaler] = None
    if scale:
        scaler = MinMaxScaler()
        X_tr = scaler.fit_transform(X_tr).astype(np.float32)
        X_va = scaler.transform(X_va).astype(np.float32)
        X_te = scaler.transform(X_te).astype(np.float32)

    return X_tr, y_tr, X_va, y_va, X_te, y_te, le, scaler


if __name__ == "__main__":
    X_tr, y_tr, X_va, y_va, X_te, y_te, le, _ = load_data(scale=False)
    print(f"Raw shapes -> Train: {X_tr.shape}, Val: {X_va.shape}, Test: {X_te.shape}")
    print(f"Classes: {len(le.classes_)} | Train class counts min/max: {np.bincount(y_tr).min()}/{np.bincount(y_tr).max()}")
    X_tr_s, _, X_va_s, _, X_te_s, _, _, scaler = load_data(scale=True)
    print(f"Scaled Train min/max: {X_tr_s.min():.4f} / {X_tr_s.max():.4f}")
    assert X_tr.shape == (1320, 7) and X_va.shape == (440, 7) and X_te.shape == (440, 7)
    assert len(le.classes_) == 22
    print("data_loader.py self-test PASSED.")
