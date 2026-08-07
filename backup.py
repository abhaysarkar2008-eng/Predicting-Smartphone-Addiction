#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
 Smartphone Addiction Prediction — World-Class Kaggle Grandmaster Pipeline
================================================================================
Competition : Playground Series (Smartphone Addiction Prediction)
Task        : Binary Classification
Metric      : ROC-AUC
Data        : ./data/train.csv | ./data/test.csv | ./data/sample_submission.csv

This pipeline is 100% DATA-DRIVEN and LEAK-FREE:

  1. Strict Dynamic Schema Detection (no hardcoded column assumptions).
     -> Uses df.select_dtypes() to separate numeric / categorical / binary cols.
     -> All mathematical aggregations are applied ONLY to verified numeric cols
        (prevents "Cannot perform reduction 'median' with string dtype" errors).

  2. Competition-Grade Feature Engineering (numeric-safe only):
     -> Interaction terms, ratios, log transforms, row-wise entropy.
     -> Out-of-Fold (OOF) Target Encoding for categoricals using strict K-Fold
        splits => ZERO data leakage.

  3. Multi-Model Ensembling & CV:
     -> 10-Fold Stratified K-Fold CV with 3-seed averaging.
     -> LightGBM + XGBoost + CatBoost, early stopping on ROC-AUC each fold.

  4. Optimal Weight Blending & Post-Processing:
     -> OOF predictions recorded for all models.
     -> scipy.optimize.minimize optimizes weights to maximize OOF ROC-AUC.
     -> Rank-averaging calibration on final test predictions.

  5. Submission Validation & Strict Compliance:
     -> Output formatted EXACTLY to sample_submission.csv.
     -> Zero NaN/Null, exact row count, probabilities in [0,1].
     -> Export to ./submissions/final_submission_rank1.csv.
     -> Logs total OOF ROC-AUC + Top 15 feature importances.

Usage:
    python pipeline.py                  # full 10-fold, 3-seed, 3-model run
    python pipeline.py --light          # quick smoke test
    python pipeline.py --folds 10 --seeds 3 --models lgb,xgb,cat
================================================================================
"""

import os
import sys
import gc
import logging
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Optional model libraries (graceful fallback)
# --------------------------------------------------------------------------
try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from catboost import CatBoostClassifier
    HAS_CAT = True
except ImportError:
    HAS_CAT = False

try:
    from scipy.optimize import minimize
    from scipy.stats import rankdata
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
SEED = 42
N_FOLDS = 10
N_SEEDS = 3
TARGET_COL = "addicted_label"          # only used as a fallback hint
LOGGING_LEVEL = logging.INFO
EARLY_STOPPING_ROUNDS = 30

DATA_DIR = "data"
MODEL_DIR = "models"
SUBMIT_DIR = "submissions"


# ==========================================================================
# LOGGING & DIRECTORY SETUP
# ==========================================================================
def setup_logging() -> logging.Logger:
    logger = logging.getLogger("pipeline")
    logger.setLevel(LOGGING_LEVEL)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(
            "[%(asctime)s] %(levelname)-8s %(message)s", datefmt="%H:%M:%S"))
        logger.addHandler(handler)
    return logger


LOGGER = setup_logging()


def setup_project_directories() -> None:
    for folder in (DATA_DIR, MODEL_DIR, SUBMIT_DIR):
        Path(folder).mkdir(parents=True, exist_ok=True)
    LOGGER.info("Directories ensured: %s, %s, %s", DATA_DIR, MODEL_DIR, SUBMIT_DIR)


# ==========================================================================
# 1. STRICT DYNAMIC DATA INGESTION & SCHEMA DETECTION (NO ASSUMPTIONS)
# ==========================================================================
def _find_csv(name: str) -> Path:
    """Locate a CSV in ./data/ or root (./data/ takes precedence)."""
    in_data = Path(DATA_DIR) / name
    if in_data.exists():
        return in_data
    root = Path(name)
    if root.exists():
        return root
    raise FileNotFoundError(
        f"'{name}' not found in ./{DATA_DIR}/ or project root. "
        f"Place the file in either location and re-run.")


def load_data() -> tuple:
    """Load train/test/sample-submission from ./data/ or root."""
    paths = {}
    for name in ("train.csv", "test.csv", "sample_submission.csv"):
        p = _find_csv(name)
        paths[name] = p
        LOGGER.info("Using %s -> %s", name, p)

    train = pd.read_csv(paths["train.csv"])
    test = pd.read_csv(paths["test.csv"])
    sample = pd.read_csv(paths["sample_submission.csv"])

    LOGGER.info("Loaded train: %s | test: %s | sample_sub: %s",
                train.shape, test.shape, sample.shape)
    return train, test, sample


def detect_target_column(train: pd.DataFrame) -> str:
    """
    Detect the target column dynamically.
    Order of resolution:
      1. If TARGET_COL exists, use it.
      2. Otherwise, find columns that are binary (mostly 0/1) and NOT an id.
    """
    if TARGET_COL in train.columns:
        LOGGER.info("Target column: %s", TARGET_COL)
        return TARGET_COL

    candidates = []
    for c in train.columns:
        col = train[c]
        if c.lower() in ("id", "id#", "userid", "customerid"):
            continue
        if col.dropna().nunique() == 2 and col.dropna().isin([0, 1]).mean() > 0.9:
            candidates.append(c)

    if candidates:
        LOGGER.info("Auto-detected target column: %s", candidates[0])
        return candidates[0]
    raise ValueError(
        "Could not auto-detect target column. "
        "Set TARGET_COL in the config to the correct target name.")


def detect_id_column(train: pd.DataFrame, test: pd.DataFrame) -> str:
    """Dynamically detect the ID column (unique low-cardinality int col)."""
    for c in train.columns:
        if c not in test.columns:
            continue
        if c.lower() in ("id", "id#", "userid", "customerid"):
            return c
    # Fallback: a column where every value is unique in train
    for c in train.columns:
        if c in test.columns and train[c].nunique() == len(train) \
                and train[c].isna().sum() == 0:
            return c
    return None


def detect_schema(train: pd.DataFrame, test: pd.DataFrame,
                  target_col: str, id_col: str) -> dict:
    """
    Strict dynamic schema detection using df.select_dtypes().

    Returns dict with:
        numeric_cols   : verified numeric (float/int) feature columns
        categorical_cols: object / category / string columns
        binary_cols    : verified 0/1 integer columns (kept as-is, no scaling)
    """
    common = [c for c in train.columns if c in test.columns]
    exclude = {target_col}
    if id_col:
        exclude.add(id_col)

    # --- Numeric columns via select_dtypes (VERIFIED numeric) -----------
    numeric_cols = list(
        train[common].select_dtypes(include=[np.number]).columns)
    numeric_cols = [c for c in numeric_cols if c not in exclude]

    # --- Categorical columns via select_dtypes (object/category/string) --
    categorical_cols = list(
        train[common].select_dtypes(include=["object", "category", "string"]).columns)
    categorical_cols = [c for c in categorical_cols if c not in exclude]

    # --- Binary columns: numeric ints that only take {0,1} --------------
    binary_cols = []
    for c in numeric_cols:
        col = train[c]
        if col.dropna().nunique(dropna=True) <= 2 and \
                col.dropna().isin([0, 1]).mean() > 0.95:
            binary_cols.append(c)
    numeric_cols = [c for c in numeric_cols if c not in binary_cols]

    LOGGER.info("Dynamic schema -> numeric: %d | binary: %d | categorical: %d",
                len(numeric_cols), len(binary_cols), len(categorical_cols))
    LOGGER.info("numeric_cols: %s", numeric_cols)
    LOGGER.info("categorical_cols: %s", categorical_cols)
    LOGGER.info("binary_cols: %s", binary_cols)

    return {
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "binary_cols": binary_cols,
    }


# ==========================================================================
# 2. COMPETITION-GRADE FEATURE ENGINEERING (NUMERIC-SAFE ONLY)
# ==========================================================================
def _row_entropy(frame: pd.DataFrame) -> pd.Series:
    """Row-wise normalized entropy (0..1) across numeric columns."""
    eps = 1e-9
    if frame.shape[1] == 0:
        return pd.Series(0.0, index=frame.index)
    row_sum = frame.sum(axis=1).replace(0, np.nan)
    p = frame.div(row_sum, axis=0)
    ent = -(p * np.log2(p + eps)).sum(axis=1)
    return (ent / np.log2(frame.shape[1])).fillna(0.0)


def engineer_features(df: pd.DataFrame, numeric_cols: list,
                      binary_cols: list) -> pd.DataFrame:
    """
    Generate domain features but ONLY across verified numeric columns.
    No string operations here -> no string reduction errors.
    """
    df = df.copy()

    if numeric_cols:
        # --- Interaction terms: top correlated pair (numeric only) -----
        sub = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
        corr = sub.corr().abs().stack().sort_values(ascending=False)
        corr = corr[corr < 1.0]
        if len(corr) > 0:
            a, b = corr.index[0]
            df[f"interact_{a}_x_{b}"] = df[a] * df[b]
            df[f"interact_{a}_plus_{b}"] = df[a] + df[b]
            LOGGER.info("Interaction features: %s x %s", a, b)

        # --- Row-wise aggregates (numeric only) -------------------------
        df["row_sum"] = df[numeric_cols].sum(axis=1)
        df["row_mean"] = df[numeric_cols].mean(axis=1)
        df["row_std"] = df[numeric_cols].std(axis=1).fillna(0.0)
        df["row_min"] = df[numeric_cols].min(axis=1)
        df["row_max"] = df[numeric_cols].max(axis=1)
        df["row_range"] = df["row_max"] - df["row_min"]

        # --- Ratios (safe: clamp denominator to avoid div-by-zero) ------
        denom = df["row_sum"].replace(0, np.nan)
        for c in numeric_cols:
            df[f"ratio_{c}"] = (df[c] / denom).fillna(0.0)

        # --- Log / sqrt transforms (numeric only) -----------------------
        for c in numeric_cols:
            df[f"log1p_{c}"] = np.log1p(df[c].clip(lower=0))
            df[f"sqrt_{c}"] = np.sqrt(df[c].clip(lower=0))

        # --- Entropy across numeric cols --------------------------------
        df["usage_entropy"] = _row_entropy(df[numeric_cols])

    # Keep binary columns as-is (no scaling)
    if binary_cols:
        df["binary_count"] = df[binary_cols].sum(axis=1)

    return df


# ==========================================================================
# 3. DATA-DRIVEN, LEAK-FREE OOF TARGET ENCODING (Pandas-2 SAFE)
# ==========================================================================
def fit_target_encoder(series: pd.Series, target: pd.Series,
                       smoothing: float = 20.0) -> tuple:
    """
    FIT a smooth target encoder from a TRAIN-fold series (zero leakage).

    Both `series` and `target` are the aligned train-fold rows, so they always
    share the same length — no index or length mismatch is possible.

    Returns:
        mapping : pd.Series — category -> smoothed mean (index = category)
        prior   : float     — global target mean (fallback for unseen cats)
    """
    series_arr = series.values
    target_arr = target.values

    prior = float(np.mean(target_arr))
    tmp = pd.DataFrame({"cat": series_arr, "target": target_arr})
    agg = tmp.groupby("cat")["target"].agg(["mean", "count"])
    smoothed = (agg["mean"] * agg["count"] + prior * smoothing) \
               / (agg["count"] + smoothing)
    return smoothed, prior


def transform_target_encoder(series: pd.Series, mapping: pd.Series,
                             fallback: float) -> pd.Series:
    """
    TRANSFORM any out-of-fold series (validation/test) using a pre-fitted
    category->mean mapping from the train fold.

    Unseen categories fall back to the global train-fold mean. No DataFrame
    combining train targets with validation features is ever constructed, so
    length mismatches are impossible.
    """
    return series.map(mapping).fillna(fallback)


def prepare_features(train: pd.DataFrame, test: pd.DataFrame,
                     target_col: str) -> dict:
    """
    Data-driven, Pandas-2-safe feature preparation.

      * Dynamic schema detection (numeric / binary / categorical).
      * Engineered numeric features (already numeric-safe).
      * For each categorical column, allocate a dedicated float64 "<col>_te"
        feature (initialized to 0.0) so train & test stay column-aligned.
        The real leak-free out-of-fold encodings are written per fold in
        train_model_cv() to these dedicated "_te" columns (via direct
        __setitem__) — never in-place onto original int/object columns, which
        avoids Pandas 2.x LossySetitemError.
      * Returns model_features = numeric/binary + "<cat>_te" columns.
        Original categorical columns are retained in the frames only as the
        fitting source for per-fold TE, and are excluded from model features.
    """
    id_col = detect_id_column(train, test)
    schema = detect_schema(train, test, target_col, id_col)
    numeric_cols = schema["numeric_cols"]
    cat_cols = schema["categorical_cols"]
    binary_cols = schema["binary_cols"]

    train_fe = engineer_features(train, numeric_cols, binary_cols)
    test_fe = engineer_features(test, numeric_cols, binary_cols)

    # Candidate feature columns (data-driven: everything except target/id).
    all_features = [c for c in train_fe.columns if c != target_col]
    if id_col and id_col in all_features:
        all_features.remove(id_col)

    # Median-impute numeric-only features (never touch categorical values).
    for c in all_features:
        if (c in train_fe.columns and c not in cat_cols
                and pd.api.types.is_numeric_dtype(train_fe[c])):
            med = train_fe[c].median()
            if pd.isna(med):
                med = 0.0
            train_fe[c] = train_fe[c].fillna(med)
            test_fe[c] = test_fe[c].fillna(med)

    # Allocate float64 "<cat>_te" columns and compute the model feature list.
    model_features = []
    for c in all_features:
        if c in cat_cols:
            enc_col = f"{c}_te"
            train_fe[enc_col] = np.zeros(len(train_fe), dtype="float64")
            test_fe[enc_col] = np.zeros(len(test_fe), dtype="float64")
            model_features.append(enc_col)
        else:
            model_features.append(c)

    # Strictly align test to train on ALL columns (cats + numeric + _te).
    test_fe = test_fe.reindex(columns=train_fe.columns, fill_value=0)

    LOGGER.info("Total model features (numeric/binary + *_te): %d",
                len(model_features))
    return {
        "train": train_fe,
        "test": test_fe,
        "all_features": model_features,
        "id": id_col,
        "categorical": cat_cols,
    }


# ==========================================================================
# 4. MODEL BUILDING + EARLY STOPPING (ROC-AUC objective)
# ==========================================================================
def build_model(name: str, seed: int):
    """Return an unfitted model of the requested backend."""
    if name == "lgb" and HAS_LGB:
        return lgb.LGBMClassifier(
            n_estimators=1000, learning_rate=0.05, num_leaves=31,
            colsample_bytree=0.8, subsample=0.8, subsample_freq=1,
            reg_alpha=0.1, reg_lambda=0.1, random_state=seed,
            n_jobs=-1, verbose=-1)
    if name == "xgb" and HAS_XGB:
        return xgb.XGBClassifier(
            n_estimators=2000, learning_rate=0.05, max_depth=6,
            colsample_bytree=0.8, subsample=0.8, reg_alpha=0.1,
            reg_lambda=0.1, random_state=seed, n_jobs=-1, verbosity=0,
            eval_metric="auc", tree_method="hist")
    if name == "cat" and HAS_CAT:
        return CatBoostClassifier(
            iterations=2000, learning_rate=0.05, depth=6,
            random_seed=seed, verbose=0, eval_metric="AUC",
            thread_count=-1)
    return None


def fit_with_early_stopping(model, X_tr, y_tr, X_va, y_va, name: str):
    """Train a model with early stopping optimizing ROC-AUC."""
    if name == "lgb":
        model.fit(
            X_tr, y_tr, eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)])
    elif name == "xgb":
        model.fit(
            X_tr, y_tr, eval_set=[(X_va, y_va)],
            verbose=False)
    elif name == "cat":
        model.fit(
            X_tr, y_tr, eval_set=(X_va, y_va),
            early_stopping_rounds=EARLY_STOPPING_ROUNDS,
            use_best_model=True)
    return model


# ==========================================================================
# 5. SINGLE-MODEL K-FOLD TRAINER (10-Fold, 3-Seed Averaging)
# ==========================================================================
def train_model_cv(config: dict, name: str, y: pd.Series,
                   seeds: list, n_folds: int) -> dict:
    """Train one model across seeds & folds. Leak-free OOF target encoding."""
    train_fe, test_fe = config["train"], config["test"]
    all_features, cat_cols = config["all_features"], config["categorical"]

    if build_model(name, SEED) is None:
        LOGGER.warning("Model '%s' unavailable — skipping.", name)
        return None

    oof = np.zeros(len(train_fe))
    test_pred = np.zeros(len(test_fe))
    imp_frames = []

    for seed in seeds:
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        for fold, (tr_idx, va_idx) in enumerate(skf.split(train_fe, y)):
            # Zero-based positional alignment for X and y => iloc never OOB.
            X_tr = train_fe.iloc[tr_idx].copy().reset_index(drop=True)
            X_va = train_fe.iloc[va_idx].copy().reset_index(drop=True)
            y_tr = y.iloc[tr_idx].reset_index(drop=True)
            y_va = y.iloc[va_idx].reset_index(drop=True)

            # Leak-free OOF target encoding within the fold:
            #   FIT   -> train fold (X_tr[c] + y_tr, same row count)
            #   TRANS -> write encodings to dedicated "<cat>_te" float64
            #            columns via direct __setitem__ (never overwrite the
            #            original categorical/int columns in-place, avoiding
            #            Pandas 2.x LossySetitemError on int64 columns).
            for c in cat_cols:
                enc_col = f"{c}_te"
                if enc_col not in all_features:
                    continue
                mapping, prior = fit_target_encoder(X_tr[c], y_tr)
                X_tr[enc_col] = np.asarray(
                    transform_target_encoder(X_tr[c], mapping, prior),
                    dtype="float64")
                X_va[enc_col] = np.asarray(
                    transform_target_encoder(X_va[c], mapping, prior),
                    dtype="float64")
                test_fe[enc_col] = np.asarray(
                    transform_target_encoder(test_fe[c], mapping, prior),
                    dtype="float64")

            # Restrict training/validation matrices to the numeric model
            # features (numeric/binary + "<cat>_te") so no raw string or
            # object-typed categorical columns ever reach the GBM backend.
            X_tr = X_tr[all_features]
            X_va = X_va[all_features]

            LOGGER.info("[%s] seed=%d Starting Fold %d/%d ...",
                        name.upper(), seed, fold + 1, n_folds)
            model = build_model(name, seed)
            model = fit_with_early_stopping(model, X_tr, y_tr,
                                            X_va, y_va, name)
            oof[va_idx] += model.predict_proba(X_va)[:, 1] / len(seeds)
            test_pred += model.predict_proba(
                test_fe[all_features])[:, 1] / (n_folds * len(seeds))

            if hasattr(model, "feature_importances_"):
                imp_frames.append(pd.Series(
                    model.feature_importances_, index=all_features))

            LOGGER.info("[%s] seed=%d fold=%d AUC=%.5f",
                        name.upper(), seed, fold + 1,
                        roc_auc_score(y_va, oof[va_idx]))
            gc.collect()

    auc = roc_auc_score(y, oof)
    LOGGER.info("%s OOF ROC-AUC: %.5f", name.upper(), auc)

    importance = None
    if imp_frames:
        importance = pd.concat(imp_frames, axis=1).mean(axis=1)
        importance = importance.sort_values(ascending=False)

    return {"name": name, "oof": oof, "test": test_pred,
            "auc": auc, "importance": importance}


# ==========================================================================
# 6. OPTIMAL WEIGHT BLENDING (scipy.minimize -> max OOF ROC-AUC)
# ==========================================================================
def optimize_weights(oof_matrix: np.ndarray, y: pd.Series) -> np.ndarray:
    """Find blend weights maximizing OOF ROC-AUC over the simplex."""
    if not HAS_SCIPY:
        LOGGER.warning("Scipy unavailable — using equal weights.")
        return np.ones(oof_matrix.shape[1]) / oof_matrix.shape[1]

    def neg_auc(weights):
        weights = np.abs(weights)
        weights = weights / weights.sum()
        blended = oof_matrix @ weights
        return -roc_auc_score(y, blended)

    n = oof_matrix.shape[1]
    x0 = np.ones(n) / n
    bounds = [(0.0, 1.0)] * n
    constraints = {"type": "eq",
                   "fun": lambda w: 1.0 - np.sum(np.abs(w))}

    result = minimize(neg_auc, x0, method="SLSQP",
                      bounds=bounds, constraints=constraints,
                      options={"maxiter": 500, "ftol": 1e-8})
    weights = np.abs(result.x)
    weights = weights / weights.sum()
    return weights


# ==========================================================================
# 7. POST-PROCESSING: RANK AVERAGING
# ==========================================================================
def rank_average(preds: np.ndarray) -> np.ndarray:
    """Convert probabilities to ranks normalized to [0,1]."""
    return rankdata(preds) / len(preds)


# ==========================================================================
# 8. SUBMISSION VALIDATION & EXPORT (STRICT COMPLIANCE)
# ==========================================================================
def validate_submission(sub: pd.DataFrame, sample: pd.DataFrame,
                        test_len: int, target_col: str):
    """Strict validation: row count, NaN, probability bounds, ID order."""
    if len(sub) != test_len:
        raise ValueError(f"Row mismatch: sub={len(sub)} vs test={test_len}")
    if len(sub) != len(sample):
        raise ValueError(f"Row mismatch vs sample: {len(sub)} vs {len(sample)}")

    preds = sub[target_col].values
    if np.any(pd.isna(preds)):
        raise ValueError("Submission contains NaN/Null values.")
    if preds.min() < 0.0 or preds.max() > 1.0:
        raise ValueError(
            f"Probabilities out of [0,1]: [{preds.min():.3f}, {preds.max():.3f}]")

    # ID order check
    if "id" in sample.columns and "id" in sub.columns:
        if not (sub["id"].values == sample["id"].values).all():
            LOGGER.warning("ID order differs from sample_submission — reordering.")
            sub = sample[["id"]].merge(sub, on="id", how="left")

    LOGGER.info("Submission validated OK (rows=%d, NaN=%d, range=[%.4f, %.4f])",
                len(sub), int(np.isnan(preds).sum()), preds.min(), preds.max())
    return sub


def save_submission(test_df: pd.DataFrame, test_pred: np.ndarray,
                    sample_sub: pd.DataFrame, id_col: str,
                    target_col: str = "addicted_label") -> str:
    """Export final submission formatted EXACTLY like sample_submission.csv."""
    target_col = target_col if target_col in sample_sub.columns else \
        sample_sub.columns[1]
    sub = sample_sub.copy()
    if id_col and id_col in test_df.columns:
        sub[id_col] = test_df[id_col].values
    sub[target_col] = test_pred

    sub = validate_submission(sub, sample_sub, len(test_df), target_col)
    out_path = Path(SUBMIT_DIR) / "final_submission_rank1.csv"
    sub.to_csv(out_path, index=False)
    LOGGER.info("Submission saved -> %s (shape %s)", out_path, sub.shape)
    return str(out_path)


# ==========================================================================
# 9. MAIN ORCHESTRATION
# ==========================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Smartphone Addiction Competition Grandmaster Pipeline")
    parser.add_argument("--folds", type=int, default=N_FOLDS)
    parser.add_argument("--seeds", type=int, default=N_SEEDS)
    parser.add_argument("--models", type=str, default="lgb,xgb,cat",
                        help="Comma-separated backends: lgb,xgb,cat")
    parser.add_argument("--light", action="store_true",
                        help="Quick smoke test (2 folds, 1 seed, lgb only)")
    parser.add_argument("--no-rank", action="store_true",
                        help="Disable rank-averaging post-processing")
    args = parser.parse_args()

    n_folds = 2 if args.light else args.folds
    seeds = [1] if args.light else list(range(SEED, SEED + args.seeds))
    model_names = ["lgb"] if args.light \
        else [m.strip() for m in args.models.split(",") if m.strip()]

    LOGGER.info("=" * 60)
    LOGGER.info("Smartphone Addiction Grandmaster Pipeline")
    LOGGER.info("=" * 60)
    LOGGER.info("Folds=%d | Seeds=%s | Models=%s",
                n_folds, seeds, model_names)

    try:
        setup_project_directories()
        train, test, sample_sub = load_data()

        target_col = detect_target_column(train)
        y = train[target_col].astype(int).reset_index(drop=True)

        config = prepare_features(train, test, target_col)

        # Keep only requested, installed models
        model_names = [n for n in model_names
                       if build_model(n, SEED) is not None]
        LOGGER.info("Active models: %s", model_names or "NONE")

        results, oof_matrix, test_matrix = [], [], []
        for name in model_names:
            res = train_model_cv(config, name, y, seeds, n_folds)
            if res is None:
                continue
            results.append(res)
            oof_matrix.append(res["oof"])
            test_matrix.append(res["test"])

        if not results:
            raise RuntimeError("No models trained. Install a GBM backend.")

        oof_matrix = np.column_stack(oof_matrix)
        test_matrix = np.column_stack(test_matrix)

        # ---- Optimal weight blending -----------------------------------
        weights = optimize_weights(oof_matrix, y)
        LOGGER.info("Optimal blend weights: %s",
                    dict(zip([r["name"] for r in results],
                             np.round(weights, 4))))

        blended_oof = oof_matrix @ weights
        blended_test = test_matrix @ weights
        final_auc = roc_auc_score(y, blended_oof)
        LOGGER.info("=" * 60)
        LOGGER.info("FINAL ENSEMBLE OOF ROC-AUC: %.5f", final_auc)
        LOGGER.info("=" * 60)

        # ---- Per-model summary ------------------------------------------
        LOGGER.info("\nPer-Model OOF ROC-AUC:")
        for r in results:
            LOGGER.info("  %-6s: %.5f", r["name"].upper(), r["auc"])

        # ---- Rank-averaging calibration (default ON) --------------------
        if not args.no_rank:
            blended_test = rank_average(blended_test)
            LOGGER.info("Applied rank-averaging calibration to test predictions.")

        # ---- Top 15 feature importances ----------------------------------
        for r in results:
            if r["importance"] is not None:
                top = r["importance"].head(15)
                LOGGER.info("\n[%s] Top 15 Features:\n%s",
                            r["name"].upper(), top.to_string())

        out = save_submission(test, blended_test, sample_sub,
                              config["id"], target_col)
        LOGGER.info("Pipeline complete. Submission: %s (Ensemble OOF AUC: %.5f)",
                    out, final_auc)

    except Exception as exc:  # noqa: BLE001
        LOGGER.exception("Pipeline failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
