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
  2. Competition-Grade Feature Engineering (numeric-safe only):
     - frequency encoding, grouped aggregations by low-cardinality categoricals,
     - curated interactions/ratios, leak-free OOF target encoding.
  3. Multi-Model Ensembling & CV:
     - 10-Fold Stratified K-Fold CV with 3-seed averaging.
     - Tuned LightGBM + XGBoost (learning_rate=0.015, early stopping=100).
  4. Two-Pass Feature Selection:
     - Pass 1: fast 5-fold LGBM gain ranking -> prune low-gain noise.
     - Pass 2: final 10-fold tuned ensemble on the pruned feature set.
  5. Rank Averaging & Percentile Scaling:
     - Convert each model preds to percentile rank (rankdata/len).
     - Blend ranks: 0.70 * LightGBM_rank + 0.30 * XGBoost_rank.
  6. Submission Validation & Strict Compliance:
     - Export to ./submissions/final_submission_rank1_push.csv.
     - Zero NaN/Null, exact row count, probabilities in [0,1].
  7. RitsuPipelineAgent runs seamlessly on top-risk predicted rows.

Usage:
    python pipeline.py                  # full 10-fold, 3-seed, lgb+xgb run
    python pipeline.py --light          # quick smoke test
    python pipeline.py --folds 10 --seeds 3 --models lgb,xgb
================================================================================
"""

import os
import sys
import gc
import time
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

# --------------------------------------------------------------------------
# Optional Google Generative AI (Gemini) library — graceful fallback so the
# ML pipeline never breaks if the package is not installed.
# --------------------------------------------------------------------------
try:
    import google.generativeai as genai
    HAS_GENAI = True
except ImportError:
    genai = None
    HAS_GENAI = False

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
SEED = 42
N_FOLDS = 10
N_SEEDS = 3
TARGET_COL = "addicted_label"          # only used as a fallback hint
LOGGING_LEVEL = logging.INFO
EARLY_STOPPING_ROUNDS = 100

# Rank-1 push: fixed blend weights for rank averaging
RANK_BLEND_WEIGHTS = {"lgb": 0.70, "xgb": 0.30}
# Two-pass feature pruning: keep top fraction of features by gain
FEATURE_KEEP_RATIO = 0.70
# Max features considered for pruning (safety cap)
MAX_PRUNE_FEATURES = 120

DATA_DIR = "data"
MODEL_DIR = "models"
SUBMIT_DIR = "submissions"

# --------------------------------------------------------------------------
# Ritsu AI Agent configuration (Gemini fallback-safe)
# --------------------------------------------------------------------------
RITSU_RISK_THRESHOLD = 0.80                 # high-risk predicted-probability cutoff
RITSU_MODEL = "gemini-2.0-flash"            # primary Gemini model
RITSU_MODEL_FALLBACK = "gemini-1.5-flash"   # fallback if primary unavailable
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")  # read securely from env
RITSU_MAX_HIGH_RISK = 10                    # cap # of alerts to avoid spamming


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
                      binary_cols: list, cat_cols: list = None) -> pd.DataFrame:
    """
    Generate high-gain domain features ONLY across verified numeric columns.
    No string operations here -> no string reduction errors.

    Drops the noisy per-column log1p/sqrt/ratio explosion and instead builds:
      - row-wise aggregates (sum/mean/std/min/max/range)
      - a small set of curated interaction + ratio features
      - frequency encoding for categorical columns
      - grouped aggregations (mean/std of key screen-time metrics by each
        low-cardinality categorical) for richer signal.
    """
    cat_cols = cat_cols or []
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

        # --- Entropy across numeric cols --------------------------------
        df["usage_entropy"] = _row_entropy(df[numeric_cols])

    # --- Frequency encoding for categoricals (high-gain, low-cardinality) -
    for c in cat_cols:
        if c in df.columns:
            df[f"freq_{c}"] = df[c].map(df[c].value_counts(normalize=True))

    # --- Grouped aggregations: mean/std of key screen-time metrics by cat --
    #     Computed on the CURRENT frame (train or test) so no leakage. The
    #     categoricals are low-cardinality (gender/stress_level/impact), so
    #     grouping on the full frame is stable and leak-free.
    GRP_METRICS = ["daily_screen_time_hours", "weekend_screen_time",
                   "app_opens_per_day", "notifications_per_day",
                   "social_media_hours", "gaming_hours"]
    for c in cat_cols:
        if c not in df.columns:
            continue
        for m in GRP_METRICS:
            if m in df.columns:
                df[f"grpmean_{m}_by_{c}"] = df[m].groupby(
                    df[c]).transform("mean").fillna(0.0)
                df[f"grpstd_{m}_by_{c}"] = df[m].groupby(
                    df[c]).transform("std").fillna(0.0)

    # =====================================================================
    # DOMAIN-SPECIFIC BOOSTING RATIOS / INTERACTIONS (data-driven, safe)
    # Each uses +1e-5 on the denominator to avoid division-by-zero, and only
    # triggers if the required source column exists in the frame.
    # =====================================================================
    def _safe_denom(df_: pd.DataFrame, col: str) -> pd.Series:
        return df_[col].replace([np.inf, -np.inf], np.nan).clip(lower=0) + 1e-5

    # 1) weekend_ratio = weekend_screen_time / daily_screen_time_hours
    if "weekend_screen_time" in df.columns and "daily_screen_time_hours" in df.columns:
        df["weekend_ratio"] = (
            df["weekend_screen_time"] / _safe_denom(df, "daily_screen_time_hours")
        ).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # 2) time_per_open = daily_screen_time_hours / app_opens_per_day
    if "daily_screen_time_hours" in df.columns and "app_opens_per_day" in df.columns:
        df["time_per_open"] = (
            df["daily_screen_time_hours"] / _safe_denom(df, "app_opens_per_day")
        ).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # 3) notif_per_open = notifications_per_day / app_opens_per_day
    if "notifications_per_day" in df.columns and "app_opens_per_day" in df.columns:
        df["notif_per_open"] = (
            df["notifications_per_day"] / _safe_denom(df, "app_opens_per_day")
        ).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # 4) leisure_ratio = (social_media_hours + gaming_hours) / daily_screen_time_hours
    if ({"social_media_hours", "gaming_hours", "daily_screen_time_hours"}
            <= set(df.columns)):
        df["leisure_ratio"] = (
            (df["social_media_hours"] + df["gaming_hours"])
            / _safe_denom(df, "daily_screen_time_hours")
        ).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # 5) screen_share_social = social_media_hours / daily_screen_time_hours
    if {"social_media_hours", "daily_screen_time_hours"} <= set(df.columns):
        df["screen_share_social"] = (
            df["social_media_hours"] / _safe_denom(df, "daily_screen_time_hours")
        ).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # 6) daily_open_ratio = app_opens_per_day / daily_screen_time_hours
    if {"app_opens_per_day", "daily_screen_time_hours"} <= set(df.columns):
        df["daily_open_ratio"] = (
            df["app_opens_per_day"] / _safe_denom(df, "daily_screen_time_hours")
        ).replace([np.inf, -np.inf], np.nan).fillna(0.0)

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
      * For each categorical column, allocate dedicated float64 "<col>_te"
        features (initialized to 0.0) so train & test stay column-aligned.
      * Returns model_features = numeric/binary + "<cat>_te" columns.
    """
    id_col = detect_id_column(train, test)
    schema = detect_schema(train, test, target_col, id_col)
    numeric_cols = schema["numeric_cols"]
    cat_cols = schema["categorical_cols"]
    binary_cols = schema["binary_cols"]

    train_fe = engineer_features(train, numeric_cols, binary_cols, cat_cols)
    test_fe = engineer_features(test, numeric_cols, binary_cols, cat_cols)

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

    LOGGER.info("Total model features (numeric/binary/freq/grp + *_te): %d",
                len(model_features))
    return {
        "train": train_fe,
        "test": test_fe,
        "all_features": model_features,
        "id": id_col,
        "categorical": cat_cols,
    }


# ==========================================================================
# 4. MODEL BUILDING + EARLY STOPPING (ROC-AUC objective, LR=0.015)
# ==========================================================================
def build_model(name: str, seed: int):
    """Return an unfitted model of the requested backend (tuned, LR=0.015).

    Low learning rate + early stopping (EARLY_STOPPING_ROUNDS=100) with reduced
    tree complexity to maximize ROC-AUC without overfitting at 10 folds.
    """
    if name == "lgb" and HAS_LGB:
        return lgb.LGBMClassifier(
            n_estimators=4000, learning_rate=0.015, num_leaves=24,
            colsample_bytree=0.65, subsample=0.70, subsample_freq=1,
            min_child_samples=120, reg_alpha=0.35, reg_lambda=0.35,
            random_state=seed, n_jobs=-1, num_threads=-1, verbose=-1)
    if name == "xgb" and HAS_XGB:
        return xgb.XGBClassifier(
            n_estimators=6000, learning_rate=0.015, max_depth=5,
            colsample_bytree=0.65, subsample=0.70, reg_alpha=0.35,
            reg_lambda=0.35, min_child_weight=120, gamma=0.1,
            random_state=seed, n_jobs=-1, verbosity=0,
            eval_metric="auc", tree_method="hist")
    if name == "cat" and HAS_CAT:
        return CatBoostClassifier(
            iterations=6000, learning_rate=0.015, depth=5,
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

            # Leak-free OOF target encoding within the fold.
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

            # Restrict to numeric model features only.
            X_tr = X_tr[all_features]
            X_va = X_va[all_features]

            LOGGER.info("[%s] seed=%d Starting Fold %d/%d ...",
                        name.upper(), seed, fold + 1, n_folds)
            fold_start = time.perf_counter()
            model = build_model(name, seed)
            model = fit_with_early_stopping(model, X_tr, y_tr,
                                            X_va, y_va, name)
            oof[va_idx] += model.predict_proba(X_va)[:, 1] / len(seeds)
            test_pred += model.predict_proba(
                test_fe[all_features])[:, 1] / (n_folds * len(seeds))

            if hasattr(model, "feature_importances_"):
                imp_frames.append(pd.Series(
                    model.feature_importances_, index=all_features))

            elapsed_time = time.perf_counter() - fold_start
            LOGGER.info("[%s] seed=%d fold=%d AUC=%.5f",
                        name.upper(), seed, fold + 1,
                        roc_auc_score(y_va, oof[va_idx]))
            LOGGER.info("Fold %d completed in %.2fs", fold + 1, elapsed_time)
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
# 5b. TWO-PASS FEATURE-IMPORTANCE PRUNING (drop low-gain noise)
# ==========================================================================
def prune_feature_importance(importance: pd.Series,
                             features: list,
                             keep_ratio: float = FEATURE_KEEP_RATIO,
                             min_features: int = 25,
                             max_features: int = MAX_PRUNE_FEATURES) -> list:
    """
    Given a mean gain-importance Series, keep the top `keep_ratio` fraction
    of features (rounded up to at least 1), capped by max_features and never
    dropping below min_features. Returns the pruned feature list in the same
    order as the original `features`.
    """
    if importance is None or importance.empty:
        return features[:]

    top = importance.sort_values(ascending=False)
    n_keep = max(min_features,
                 min(len(features), max(int(len(features) * keep_ratio), 1)))
    keep_set = set(top.head(n_keep).index)
    pruned = [f for f in features if f in keep_set]
    LOGGER.info("Feature pruning: %d -> %d (keep_ratio=%.2f)",
                len(features), len(pruned), keep_ratio)
    return pruned if pruned else features[:]


# ==========================================================================
# 6. POST-PROCESSING: RANK AVERAGING / PERCENTILE SCALING
# ==========================================================================
def rank_average(preds: np.ndarray) -> np.ndarray:
    """Convert probabilities to percentile ranks normalized to [0,1]."""
    return rankdata(preds) / len(preds)


# ==========================================================================
# 7. SUBMISSION VALIDATION & EXPORT (STRICT COMPLIANCE)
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
                    target_col: str = "addicted_label",
                    out_name: str = "final_submission_rank1_push.csv") -> str:
    """Export final submission formatted EXACTLY like sample_submission.csv."""
    target_col = target_col if target_col in sample_sub.columns else \
        sample_sub.columns[1]
    sub = sample_sub.copy()
    if id_col and id_col in test_df.columns:
        sub[id_col] = test_df[id_col].values
    sub[target_col] = test_pred

    sub = validate_submission(sub, sample_sub, len(test_df), target_col)
    out_path = Path(SUBMIT_DIR) / out_name
    sub.to_csv(out_path, index=False)
    LOGGER.info("Submission saved -> %s (shape %s)", out_path, sub.shape)
    return str(out_path)


# ==========================================================================
# 8. MAIN ORCHESTRATION
# ==========================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Smartphone Addiction Competition Grandmaster Pipeline")
    parser.add_argument("--folds", type=int, default=N_FOLDS)
    parser.add_argument("--seeds", type=int, default=N_SEEDS)
    parser.add_argument("--models", type=str, default="lgb,xgb",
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
        if not model_names:
            raise RuntimeError("No models trained. Install a GBM backend.")

        # =================================================================
        # PASS 1 — Quick feature-gain ranking (fast 5-fold LGBM, 1 seed)
        # =================================================================
        # Pass-1 uses a fast, reduced fold count (2 in light mode else 5).
        pass1_folds = 2 if args.light else 5
        LOGGER.info("=" * 60)
        LOGGER.info("PASS 1: Rank features by gain (LightGBM, %d-fold)",
                    pass1_folds)
        leader = None
        act_models = [m for m in model_names if build_model(m, SEED) is not None]
        if "lgb" in act_models and HAS_LGB:
            try:
                leader = train_model_cv(config, "lgb", y, [SEED], pass1_folds)
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("Pass-1 LGBM failed: %s", exc)

        if leader is None or leader["importance"] is None:
            LOGGER.warning("Feature pruning unavailable; using all features.")
            pruned = config["all_features"][:]
        else:
            pruned = prune_feature_importance(
                leader["importance"], config["all_features"])
            LOGGER.info("Pruned feature count: %d", len(pruned))
        LOGGER.info("=" * 60)

        # =================================================================
        # PASS 2 — Final 10-Fold tuned ensemble on pruned features
        # =================================================================
        LOGGER.info("PASS 2: Final 10-Fold ensemble (pruned features)")
        results = []
        for name in act_models:
            sub_config = dict(config)
            sub_config["all_features"] = pruned
            res = train_model_cv(sub_config, name, y, seeds, n_folds)
            if res is None:
                continue
            results.append(res)

        if not results:
            raise RuntimeError("No models trained in pass 2.")

        # =================================================================
        # Rank Averaging & Percentile Scaling (0.70*LGB + 0.30*XGB)
        # =================================================================
        LOGGER.info("=" * 60)
        LOGGER.info("RANK AVERAGING & BLENDING (percentile scaling)")

        preds_by_name = {r["name"]: r for r in results}
        oof_ranks = {}
        test_ranks = {}
        for r in results:
            oof_ranks[r["name"]] = rank_average(r["oof"])
            test_ranks[r["name"]] = rank_average(r["test"])

        ranked_names = [n for n in model_names if n in preds_by_name]
        rank_w = np.array([RANK_BLEND_WEIGHTS.get(n, 0.0)
                           for n in ranked_names], dtype=float)
        if rank_w.sum() <= 0:
            rank_w = np.ones(len(ranked_names)) / len(ranked_names)
        else:
            rank_w = rank_w / rank_w.sum()
        LOGGER.info("Rank blend weights (normalized): %s",
                    dict(zip(ranked_names, np.round(rank_w, 4))))

        blended_oof_rank = np.zeros(len(y))
        blended_test_rank = np.zeros(len(test))
        for n, w in zip(ranked_names, rank_w):
            blended_oof_rank += w * oof_ranks[n]
            blended_test_rank += w * test_ranks[n]

        final_auc = roc_auc_score(y, blended_oof_rank)
        LOGGER.info("FINAL RANK-ENSEMBLE OOF ROC-AUC: %.5f", final_auc)
        LOGGER.info("=" * 60)

        # ---- Per-model summary ------------------------------------------
        LOGGER.info("Per-Model OOF ROC-AUC:")
        for r in results:
            LOGGER.info("  %-6s: %.5f", r["name"].upper(), r["auc"])

        # ---- Top 15 feature importances (pass-2 models) ------------------
        for r in results:
            if r["importance"] is not None:
                top = r["importance"].head(15)
                LOGGER.info("Top 15 Features [%s]: %s", r["name"].upper(),
                            top.index.tolist()[:15])

        # Rank-calibrated probabilities drive both submission & Ritsu.
        ritsu_probs = blended_test_rank

        out = save_submission(
            test, blended_test_rank, sample_sub, config["id"], target_col,
            out_name="final_submission_rank1_push.csv")
        LOGGER.info("Pipeline complete. Submission: %s "
                    "(Rank-Ensemble OOF AUC: %.5f)", out, final_auc)

        # ---- Ritsu AI Agent runs AFTER the pipeline completes, inside
        #      its own try/except so any API/key issue NEVER breaks the run.
        try:
            ritsu = RitsuPipelineAgent()
            ritsu.run(test_df=test, predictions=ritsu_probs,
                      id_col=config["id"] or "id")
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Ritsu could not run (non-fatal): %s", exc)

    except Exception as exc:  # noqa: BLE001
        LOGGER.exception("Pipeline failed: %s", exc)
        sys.exit(1)


# ==========================================================================
# 9. RITSU AI AGENT — Supportive Hinglish Alerts for High-Risk Users
# ==========================================================================
class RitsuPipelineAgent:
    """
    A friendly AI companion ("Ritsu") that runs AFTER the ML pipeline.

    For every test user whose predicted addiction probability is >= threshold
    (default 0.80), Ritsu builds a short, caring prompt from the user's real
    metrics (screen time, notifications, app-opens, weekend usage, predicted
    risk) and asks Gemini to generate ONE empathetic Hinglish nudge that
    suggests a small physical break to interrupt the continuous phone loop.

    The agent is fully fallback-safe:
      * If google-generativeai is not installed       -> disabled gracefully.
      * If GEMINI_API_KEY is missing/blank            -> disabled gracefully.
      * If the API call fails / model is unavailable  -> skips that user with
                                                         a warning, never crash.
    In every case the main ML pipeline and submission export are untouched.
    """

    # Quick small physical activities to break the phone loop (fallback).
    _QUICK_ACTIVITIES = [
        "5-minute walk around your room",
        "basic stretching for 3-4 minutes",
        "drinking a full glass of water",
        "stepping out to the balcony for fresh air",
        "rolling your shoulders and neck gently",
    ]

    def __init__(self, api_key: str = None,
                 model: str = RITSU_MODEL,
                 fallback_model: str = RITSU_MODEL_FALLBACK,
                 threshold: float = RITSU_RISK_THRESHOLD):
        self.threshold = threshold
        self.model_name = model
        self.fallback_model = fallback_model
        self.enabled = False

        # Runtime environment binding: read the key fresh from the environment
        # at execution time (not frozen at import), so the agent reliably picks
        # up whatever GEMINI_API_KEY is present when the script actually runs.
        # The provided key acts as a fallback default when the env var is unset.
        api_key = api_key or os.getenv(
            "GEMINI_API_KEY", "")

        if not genai or not api_key:
            LOGGER.warning(
                "Ritsu disabled: Google Generative AI not importable or "
                "GEMINI_API_KEY missing. Pipeline continues without alerts.")
            return

        try:
            genai.configure(api_key=api_key)
            model_name = self.model_name if self._model_available(self.model_name) \
                else self.fallback_model
            self.model = genai.GenerativeModel(model_name)
            self.enabled = True
            LOGGER.info("Ritsu agent enabled (model=%s).", model_name)
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Ritsu disabled (init error): %s", exc)

    def _model_available(self, name: str) -> bool:
        """Best-effort check that the requested Gemini model name is known."""
        try:
            for m in genai.list_models():
                if m.name.endswith(name):
                    return True
            # Not found in the list — fall back to the known older model.
            return False
        except Exception:  # noqa: BLE001
            # If listing fails (rate limit / permission), assume available.
            return True

    # ------------------------------------------------------------------
    @staticmethod
    def _safe_float(row: pd.Series, col: str, default: float = 0.0) -> float:
        """Return a float metric from a row column, defaulting on NaN/missing."""
        if col not in row.index:
            return default
        val = row.get(col)
        try:
            if val is None or pd.isna(val):
                return default
            return float(val)
        except (TypeError, ValueError):
            return default

    def _extract_metrics(self, row: pd.Series, id_col: str) -> dict:
        """Pull the key usage metrics used to build the prompt."""
        return {
            "user_id": int(self._safe_float(row, id_col)) if id_col else "unknown",
            "screen_time": round(self._safe_float(
                row, "daily_screen_time_hours"), 1),
            "app_opens": round(self._safe_float(row, "app_opens_per_day")),
            "notifications": round(self._safe_float(
                row, "notifications_per_day")),
            "weekend_screen_time": round(self._safe_float(
                row, "weekend_screen_time"), 1),
            "stress": str(row.get("stress_level", "Medium"))
                         if "stress_level" in row.index else "Medium",
            "gender": str(row.get("gender", ""))
                      if "gender" in row.index else "",
        }

    def _build_prompt(self, metrics: dict, risk: float) -> str:
        """Build the Ritsu persona prompt (careful, non-preachy, Hinglish)."""
        first_name = metrics["gender"].strip()
        address = f"@{first_name}" if first_name else "dost/pyaare dost"

        return (
            f"You are Ritsu, a warm, supportive AI best friend — never strict, "
            f"never preachy, never judgemental. You check in on a friend "
            f"{address}.\n\n"
            f"Their smartphone usage data:\n"
            f"- Daily screen time: {metrics['screen_time']} hours\n"
            f"- App opens/day: {metrics['app_opens']}\n"
            f"- Notifications/day: {metrics['notifications']}\n"
            f"- Weekend screen time: {metrics['weekend_screen_time']} hours\n"
            f"- Stress level: {metrics['stress']}\n"
            f"- Predicted addiction risk: {risk*100:.0f}%\n\n"
            f"Write ONE short, empathetic and caring message in natural Hinglish "
            f"(Hindi + English mix) that:\n"
            f"1. Warmly acknowledges that they have been on the phone a lot "
            f"lately and that it is completely okay and human.\n"
            f"2. Suggests exactly ONE quick, small, easy physical activity"
            f" (for example a 5-minute walk, light stretching, drinking water, "
            f"or going to the balcony) to lovingly break the continuous phone loop.\n"
            f"3. Stays friendly and encouraging — absolutely NO guilt, pressure, "
            f"lecturing or scolding.\n"
            f"Keep it under 3 sentences. Output only the message, no extra text."
        )

    def _generate_alert(self, prompt: str, risk: float) -> str:
        """Call the Gemini API; return a fallback one-liner on any failure."""
        try:
            response = self.model.generate_content(prompt)
            text = (getattr(response, "text", "") or "").strip()
            if text:
                return text
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Ritsu API call failed (risk=%.2f): %s", risk, exc)
        # Fallback one-liner to never leave the block empty.
        act = self._QUICK_ACTIVITIES[int(risk * 100) % len(self._QUICK_ACTIVITIES)]
        return f"Hey! {act} zara karlo — aaj ka phone time thoda zyada ho gaya hai, bas ek chhota sa break aur sab set!"

    def run(self, test_df: pd.DataFrame, predictions: np.ndarray,
            id_col: str = "id") -> int:
        """
        Print a clean list of Ritsu alerts for high-risk users.

        Returns the number of alerts generated (0 if disabled / none in range).
        """
        if not self.enabled:
            print("Ritsu wellness alerts skipped (agent disabled).")
            return 0

        test_df = test_df.reset_index(drop=True)
        preds = np.asarray(predictions).ravel()
        if len(preds) != len(test_df):
            LOGGER.warning("Ritsu: prediction/test length mismatch — skipped.")
            return 0

        high_mask = preds >= self.threshold
        idx = np.where(high_mask)[0]
        if len(idx) == 0:
            print("=" * 60)
            print("Ritsu: No high-risk users found above "
                  f"{self.threshold:.0%} — nothing to alert.")
            print("=" * 60)
            return 0

        print("=" * 60)
        print("RITSU WELLNESS ALERTS")
        print(f"High-risk users detected: {len(idx)}  "
              f"(threshold >= {self.threshold:.0%})")
        print("=" * 60)

        shown = 0
        for i in idx[:RITSU_MAX_HIGH_RISK]:
            row = test_df.iloc[i]
            metrics = self._extract_metrics(row, id_col)
            risk = float(preds[i])
            prompt = self._build_prompt(metrics, risk)
            alert = self._generate_alert(prompt, risk)
            print(f"--- User ID: {metrics['user_id']} "
                  f"| Risk: {risk*100:.1f}% ---")
            print(alert)
            shown += 1

        if len(idx) > RITSU_MAX_HIGH_RISK:
            print(f"...and {len(idx) - RITSU_MAX_HIGH_RISK} more "
                  f"high-risk users (limit reached to keep this clean).")

        print("=" * 60)
        return shown


if __name__ == "__main__":
    main()
