import glob
import os

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, StandardScaler
from torch.utils.data import Dataset

def _read_csvs(folder):
    files = sorted(glob.glob(os.path.join(folder, "**", "*.csv"), recursive=True))
    if not files:
        raise FileNotFoundError(f"No CSV files found in '{folder}'")
    frames = []
    for f in files:
        print(f"  reading {f}")
        frames.append(pd.read_csv(f, low_memory=False))
    df = pd.concat(frames, ignore_index=True)
    df.columns = df.columns.str.strip()
    return df


def load_dataset(ds_cfg, data_dir, seed):
    df = _read_csvs(os.path.join(data_dir, ds_cfg["folder"]))

    label_col = next((c for c in ds_cfg["label_candidates"] if c in df.columns), None)
    if label_col is None:
        raise KeyError(f"None of the label columns {ds_cfg['label_candidates']} found. "
                       f"Available columns: {list(df.columns)}")
    print(f"  label column: '{label_col}'")

    df = df[df[label_col].notna()].copy()
    y = df[label_col].astype(str).str.strip()

    excl = [c.lower() for c in ds_cfg.get("exclude_classes", [])]
    if excl:
        keep = ~y.str.lower().isin(excl)
        df, y = df[keep], y[keep]

    n_cap = ds_cfg.get("samples_per_class")
    if n_cap:
        rng = np.random.RandomState(seed)
        keep_idx = []
        for cls in sorted(y.unique()):
            idx = np.where(y.values == cls)[0]
            if len(idx) > n_cap:
                idx = rng.choice(idx, n_cap, replace=False)
            keep_idx.append(idx)
        keep_idx = np.sort(np.concatenate(keep_idx))     # keep original record order
        df, y = df.iloc[keep_idx], y.iloc[keep_idx]

    drop = [c for c in set(ds_cfg["drop_columns"]) | set(ds_cfg["label_candidates"])
            if c in df.columns]
    X = df.drop(columns=drop).reset_index(drop=True)
    y = y.reset_index(drop=True)

    print(f"  samples: {len(X)} | raw features: {X.shape[1]}")
    print("  class distribution:\n" + y.value_counts().to_string())
    return X, y

def split_indices(y, test_size, seed):
    """Stratified 70:30 split; indices are sorted so the original record order
    is preserved inside each subset (needed for sequence construction)."""
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=test_size, stratify=y, random_state=seed)
    return np.sort(tr), np.sort(te)


def preprocess(X_train, X_test, use_zscore=True):
    """Encode categoricals, clean inf/NaN, drop constant columns, Z-score standardize.
    All statistics are fitted on the training data only."""
    X_train, X_test = X_train.copy(), X_test.copy()

    def _is_categorical(s):
        if pd.api.types.is_bool_dtype(s):
            return True
        if pd.api.types.is_numeric_dtype(s):
            return False
        return pd.to_numeric(s, errors="coerce").notna().mean() < 0.95

    cat_cols = [c for c in X_train.columns if _is_categorical(X_train[c])]
    num_cols = [c for c in X_train.columns if c not in cat_cols]

    if cat_cols:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        X_train[cat_cols] = enc.fit_transform(X_train[cat_cols].astype(str))
        X_test[cat_cols] = enc.transform(X_test[cat_cols].astype(str))

    for c in num_cols:
        X_train[c] = pd.to_numeric(X_train[c], errors="coerce")
        X_test[c] = pd.to_numeric(X_test[c], errors="coerce")

    X_train = X_train.replace([np.inf, -np.inf], np.nan)
    X_test = X_test.replace([np.inf, -np.inf], np.nan)
    medians = X_train.median().fillna(0.0)
    X_train = X_train.fillna(medians)
    X_test = X_test.fillna(medians)


    const = [c for c in X_train.columns if X_train[c].nunique() <= 1]
    if const:
        print(f"  dropping {len(const)} constant column(s): {const}")
        X_train = X_train.drop(columns=const)
        X_test = X_test.drop(columns=const)

    feature_names = list(X_train.columns)
    Xtr = X_train.values.astype(np.float64)
    Xte = X_test.values.astype(np.float64)

    if use_zscore:                       # Eq. (1): z = (x - mu) / sigma
        scaler = StandardScaler().fit(Xtr)
        Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)

    return Xtr.astype(np.float32), Xte.astype(np.float32), feature_names


def prepare_data(ds_cfg, cfg, use_zscore=True):
    X, y_str = load_dataset(ds_cfg, cfg["DATA_DIR"], cfg["SEED"])

    le = LabelEncoder().fit(y_str)
    y = le.transform(y_str).astype(np.int64)
    class_names = list(le.classes_)

    tr, te = split_indices(y, cfg["TEST_SIZE"], cfg["SEED"])
    Xtr, Xte, feat = preprocess(X.iloc[tr], X.iloc[te], use_zscore)
    print(f"  train: {len(tr)} | test: {len(te)} | features after cleaning: {len(feat)}")

    return dict(X_train=Xtr, y_train=y[tr], X_test=Xte, y_test=y[te],
                feature_names=feat, class_names=class_names)

class SequenceDataset(Dataset):

    def __init__(self, X, y, seq_len):
        if len(X) < seq_len:
            raise ValueError(f"Need at least {seq_len} records, got {len(X)}")
        self.X = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
        self.y = torch.from_numpy(np.asarray(y, dtype=np.int64))
        self.L = seq_len

    def __len__(self):
        return len(self.X) - self.L + 1

    def __getitem__(self, i):
        return self.X[i:i + self.L], self.y[i + self.L - 1]

    @property
    def labels(self):
        return self.y[self.L - 1:].numpy()
