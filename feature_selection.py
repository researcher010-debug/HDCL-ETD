import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import RFE, chi2, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler, StandardScaler

HYBRID_METHODS = ["ig", "chi2", "rfe", "mad", "dr"]


def _norm(v):
    v = np.nan_to_num(np.asarray(v, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = v.min(), v.max()
    return (v - lo) / (hi - lo) if hi > lo else np.zeros_like(v)

def score_ig(X, Xm, y, cfg):
    return mutual_info_classif(X, y, n_neighbors=cfg["MI_NEIGHBORS"],
                               random_state=cfg["SEED"])


def score_chi2(X, Xm, y, cfg):
    s, _ = chi2(Xm, y)
    return s


def score_rfe(X, Xm, y, cfg):
    est = RandomForestClassifier(n_estimators=cfg["RFE_ESTIMATORS"],
                                 random_state=cfg["SEED"], n_jobs=-1)
    rfe = RFE(est, n_features_to_select=1, step=1).fit(X, y)
    return X.shape[1] - rfe.ranking_ + 1


def score_mad(X, Xm, y, cfg):
    return np.mean(np.abs(Xm - Xm.mean(axis=0)), axis=0)


def score_dr(X, Xm, y, cfg):
    Xp = Xm.astype(np.float64) + 1.0
    am = Xp.mean(axis=0)
    gm = np.exp(np.log(Xp).mean(axis=0))
    return am / gm

def score_l1(X, Xm, y, cfg):
    Xs = StandardScaler().fit_transform(X)
    clf = LogisticRegression(penalty="l1", solver="saga", C=1.0, max_iter=1000,
                             random_state=cfg["SEED"]).fit(Xs, y)
    return np.abs(clf.coef_).sum(axis=0)


def score_rf(X, Xm, y, cfg):
    return RandomForestClassifier(n_estimators=100, random_state=cfg["SEED"],
                                  n_jobs=-1).fit(X, y).feature_importances_


def score_et(X, Xm, y, cfg):
    return ExtraTreesClassifier(n_estimators=100, random_state=cfg["SEED"],
                                n_jobs=-1).fit(X, y).feature_importances_


SCORERS = {"ig": score_ig, "chi2": score_chi2, "rfe": score_rfe, "mad": score_mad,
           "dr": score_dr, "l1": score_l1, "rf": score_rf, "et": score_et}

def select_features(X_train, y_train, feature_names, k, method, cfg):
    X = np.asarray(X_train, dtype=np.float64)
    y = np.asarray(y_train)

    n_max = cfg.get("FS_MAX_SAMPLES")
    if n_max and len(X) > n_max:
        from sklearn.model_selection import train_test_split
        idx, _ = train_test_split(np.arange(len(X)), train_size=n_max, stratify=y,
                                  random_state=cfg["SEED"])
        X, y = X[idx], y[idx]

    Xm = MinMaxScaler().fit_transform(X)
    methods = HYBRID_METHODS if method == "hybrid" else [method]

    table = pd.DataFrame({"feature": feature_names})
    for m in methods:
        print(f"  scoring features with {m.upper()} ...")
        raw = SCORERS[m](X, Xm, y, cfg)
        table[f"{m}_raw"] = raw
        table[f"{m}_norm"] = _norm(raw)                    

    norm_cols = [f"{m}_norm" for m in methods]
    table["final_score"] = table[norm_cols].mean(axis=1)    
    table = table.sort_values("final_score", ascending=False, kind="mergesort")
    table["rank"] = np.arange(1, len(table) + 1)

    if k > len(feature_names):
        print(f"  WARNING: k={k} > available features ({len(feature_names)}); using all")
        k = len(feature_names)
    selected = table.index.values[:k]                      
    table["selected"] = table.index.isin(selected)
    return np.sort(selected), table.reset_index(drop=True)
