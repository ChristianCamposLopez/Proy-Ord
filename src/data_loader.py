"""Data loading, fixed universes of discourse, scaling and K-Fold utilities."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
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


@dataclass
class FoldSplit:
    """One leakage-free 60/20/20 split produced by StratifiedKFold.

    ``X_*`` arrays keep the original physical units.  ``X_*_scaled`` are the
    MinMax-scaled copies used by the neural models; the scaler is fitted on
    ``X_train`` only.  ``train_idx``, ``val_idx`` and ``test_idx`` are positions
    in the original 2,200-row dataframe and are kept for auditability.
    """

    fold: int
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    X_train_scaled: np.ndarray = field(default=None, repr=False)
    X_val_scaled: np.ndarray = field(default=None, repr=False)
    X_test_scaled: np.ndarray = field(default=None, repr=False)
    scaler: Optional[MinMaxScaler] = field(default=None, repr=False)


def load_full_dataset(validate: bool = True) -> pd.DataFrame:
    """Load the complete 2,200-parcel dataset used by the K-Fold protocol.

    When ``validate`` is True, hard assertions guard the assumptions of the
    final experiments: 2,200 rows, 22 crops, exactly 100 parcels per crop and
    no duplicated records.
    """
    df = pd.read_csv(DATA_DIR / "Crop_recommendation.csv")
    if not validate:
        return df

    assert len(df) == 2200, f"Expected 2200 rows, got {len(df)}"
    assert df["label"].nunique() == 22, "Expected 22 crops"
    counts = df["label"].value_counts()
    assert (counts == 100).all(), f"Unbalanced crops:\n{counts}"
    assert int(df.duplicated().sum()) == 0, "Dataset contains duplicated rows"
    assert list(df.columns) == FEATURE_COLS + ["label"], "Unexpected columns"
    return df


def make_stratified_folds(
    n_splits: int = 5,
    seed: int = SEED,
    val_fraction: float = 0.25,
    scale: bool = True,
) -> Tuple[List[FoldSplit], LabelEncoder]:
    """Build K stratified folds with an inner Train/Validation split.

    For every outer fold the full dataset is divided into:

    * ``X_test_fold``: 20 % held out by ``StratifiedKFold`` (440 parcels).
    * ``X_train_inner``: 75 % of the remaining 80 % (1,320 parcels).
    * ``X_val_inner``: 25 % of the remaining 80 % (440 parcels).

    ``val_fraction`` is the share of the *development* split, not of the full
    dataset: 0.25 gives the 60/20/20 proportions of the protocol.

    Everything that learns from data (MinMaxScaler, K-Means prototypes, model
    weights and GA fitness) sees only ``X_train_inner`` / ``X_val_inner``.  The
    outer test fold is never touched until the final evaluation.
    """
    df = load_full_dataset()
    X = df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y_raw = df["label"].to_numpy()

    le = LabelEncoder().fit(y_raw)
    y = le.transform(y_raw).astype(np.int64)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds: List[FoldSplit] = []

    for fold, (dev_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        train_idx, val_idx = train_test_split(
            dev_idx,
            test_size=val_fraction,
            stratify=y[dev_idx],
            random_state=seed + fold,
        )

        # Anti-leakage guards: the three index sets must be pairwise disjoint.
        assert set(train_idx).isdisjoint(val_idx)
        assert set(train_idx).isdisjoint(test_idx)
        assert set(val_idx).isdisjoint(test_idx)
        assert len(train_idx) + len(val_idx) + len(test_idx) == len(df)

        scaler: Optional[MinMaxScaler] = None
        X_train_scaled = X_val_scaled = X_test_scaled = None
        if scale:
            scaler = MinMaxScaler().fit(X[train_idx])
            X_train_scaled = scaler.transform(X[train_idx]).astype(np.float32)
            X_val_scaled = scaler.transform(X[val_idx]).astype(np.float32)
            X_test_scaled = scaler.transform(X[test_idx]).astype(np.float32)

        folds.append(
            FoldSplit(
                fold=fold,
                train_idx=train_idx,
                val_idx=val_idx,
                test_idx=test_idx,
                X_train=X[train_idx],
                y_train=y[train_idx],
                X_val=X[val_idx],
                y_val=y[val_idx],
                X_test=X[test_idx],
                y_test=y[test_idx],
                X_train_scaled=X_train_scaled,
                X_val_scaled=X_val_scaled,
                X_test_scaled=X_test_scaled,
                scaler=scaler,
            )
        )

    return folds, le


if __name__ == "__main__":
    X_tr, y_tr, X_va, y_va, X_te, y_te, le, _ = load_data(scale=False)
    print(f"Raw shapes -> Train: {X_tr.shape}, Val: {X_va.shape}, Test: {X_te.shape}")
    print(f"Classes: {len(le.classes_)} | Train class counts min/max: {np.bincount(y_tr).min()}/{np.bincount(y_tr).max()}")
    X_tr_s, _, X_va_s, _, X_te_s, _, _, scaler = load_data(scale=True)
    print(f"Scaled Train min/max: {X_tr_s.min():.4f} / {X_tr_s.max():.4f}")
    assert X_tr.shape == (1320, 7) and X_va.shape == (440, 7) and X_te.shape == (440, 7)
    assert len(le.classes_) == 22

    folds, le_folds = make_stratified_folds(n_splits=5, seed=SEED, scale=True)
    assert len(folds) == 5 and len(le_folds.classes_) == 22
    for split in folds:
        assert split.X_train.shape == (1320, 7)
        assert split.X_val.shape == (440, 7)
        assert split.X_test.shape == (440, 7)
        assert len(split.train_idx) + len(split.val_idx) + len(split.test_idx) == 2200
    print(f"K-Fold -> {len(folds)} folds of 1320/440/440 (Train/Val/Test).")
    print("data_loader.py self-test PASSED.")
