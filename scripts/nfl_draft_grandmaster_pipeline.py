"""
High-performance NFL Draft pipeline built for leaderboard AUC.

Why the baseline underperforms:
1. It drops School, which is one of the strongest priors in the dataset.
2. It uses global mean imputation, which destroys position-specific structure.
3. It ignores informative missingness. In this data, "missing Age" is highly predictive.
4. It relies on a single shallow RandomForest that underfits nonlinear interactions.
5. The stronger notebook still has avoidable leakage:
   - target encodings are fit before CV
   - KNN imputation is fit on train + test together
   - CatBoost loses its edge when categoricals are label-encoded first
6. Several derived features were computed with mixed measurement systems.

This pipeline redesigns everything from scratch:
- metric-correct athletic features
- position-relative features
- fold-safe target encoding and frequency encoding
- smart group-wise imputation
- LightGBM + XGBoost + CatBoost ensemble
- Optuna tuning on AUC
- final submission.csv with Id,Drafted

Expected usage:
1. Set NFL_COMPETITION_DIR to the folder that contains input/train.csv and input/test.csv.
2. Run the notebook or script in Google Colab.
3. Submit the generated submission.csv.
"""

from __future__ import annotations

import os
import random
import subprocess
import sys
import warnings
from dataclasses import dataclass
from typing import Dict, List, Tuple


def ensure_packages() -> None:
    required = {
        "numpy": "numpy",
        "pandas": "pandas",
        "sklearn": "scikit-learn",
        "optuna": "optuna",
        "lightgbm": "lightgbm",
        "xgboost": "xgboost",
        "catboost": "catboost",
    }
    for module_name, package_name in required.items():
        try:
            __import__(module_name)
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", package_name])


ensure_packages()

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight


warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)


@dataclass
class Config:
    competition_dir: str = os.environ.get("NFL_COMPETITION_DIR", "/content/drive/MyDrive/competition")
    output_filename: str = "submission.csv"
    n_splits: int = 10
    tuning_folds: int = 5
    random_seed: int = 42
    model_seeds: Tuple[int, ...] = (42, 2026)
    run_optuna: bool = True
    lgb_trials: int = 30
    xgb_trials: int = 25
    cat_trials: int = 20
    target_col: str = "Drafted"
    id_col: str = "Id"

    @property
    def input_dir(self) -> str:
        return os.path.join(self.competition_dir, "input")

    @property
    def train_path(self) -> str:
        return os.path.join(self.input_dir, "train.csv")

    @property
    def test_path(self) -> str:
        return os.path.join(self.input_dir, "test.csv")

    @property
    def output_path(self) -> str:
        return os.path.join(self.competition_dir, self.output_filename)

    @property
    def sample_submission_path(self) -> str:
        return os.path.join(self.input_dir, "sample_submission.csv")


CFG = Config()


RAW_NUMERIC_COLS = [
    "Year",
    "Age",
    "Height",
    "Weight",
    "Sprint_40yd",
    "Vertical_Jump",
    "Bench_Press_Reps",
    "Broad_Jump",
    "Agility_3cone",
    "Shuttle",
]

CATEGORICAL_COLS = ["School", "Player_Type", "Position_Type", "Position"]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def load_competition_data(cfg: Config) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(cfg.train_path)
    test = pd.read_csv(cfg.test_path)
    return train, test


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()

    for col in CATEGORICAL_COLS:
        if col in data.columns:
            data[col] = data[col].fillna("__MISSING__").astype(str)

    if {"School", "Position"}.issubset(data.columns):
        data["School_Position"] = data["School"] + "__" + data["Position"]
    else:
        data["School_Position"] = "__UNKNOWN__"

    drill_cols = [
        c
        for c in [
            "Age",
            "Sprint_40yd",
            "Vertical_Jump",
            "Bench_Press_Reps",
            "Broad_Jump",
            "Agility_3cone",
            "Shuttle",
        ]
        if c in data.columns
    ]
    for col in drill_cols:
        data[f"{col}_missing"] = data[col].isna().astype(int)

    if {"Weight", "Height"}.issubset(data.columns):
        data["Weight_lb"] = data["Weight"] * 2.20462
        data["Height_in"] = data["Height"] * 39.3701
        data["BMI"] = data["Weight"] / (data["Height"] ** 2)
        data["Mass_per_Height"] = data["Weight"] / data["Height"]
        data["Frame_Index"] = data["Height_in"] / np.cbrt(data["Weight_lb"])
        data["Height_Weight_Product"] = data["Height"] * data["Weight"]

    if "Broad_Jump" in data.columns:
        data["Broad_Jump_in"] = data["Broad_Jump"] / 2.54
        data["Broad_Jump_m"] = data["Broad_Jump"] / 100.0

    if "Vertical_Jump" in data.columns:
        data["Vertical_Jump_in"] = data["Vertical_Jump"] / 2.54

    if {"Weight_lb", "Sprint_40yd"}.issubset(data.columns):
        data["Speed_Score"] = 200.0 * data["Weight_lb"] / (data["Sprint_40yd"] ** 4)
        data["Sprint_per_Weight"] = data["Sprint_40yd"] / data["Weight_lb"]

    if {"Vertical_Jump", "Broad_Jump"}.issubset(data.columns):
        data["Explosion_Sum"] = data["Vertical_Jump"] + data["Broad_Jump"]
        data["Explosion_Product"] = data["Vertical_Jump"] * data["Broad_Jump"]
        data["Jump_Balance"] = data["Vertical_Jump"] / data["Broad_Jump"]

    if {"Bench_Press_Reps", "Weight_lb"}.issubset(data.columns):
        data["Strength_per_Weight"] = data["Bench_Press_Reps"] / data["Weight_lb"]
        data["Strength_x_Mass"] = data["Bench_Press_Reps"] * data["Weight"]

    if {"Agility_3cone", "Shuttle"}.issubset(data.columns):
        data["Agility_Sum"] = data["Agility_3cone"] + data["Shuttle"]
        data["Agility_Ratio"] = data["Agility_3cone"] / data["Shuttle"]

    if {"Sprint_40yd", "Shuttle"}.issubset(data.columns):
        data["Burst_Ratio"] = data["Sprint_40yd"] / data["Shuttle"]

    if {"Sprint_40yd", "Agility_3cone"}.issubset(data.columns):
        data["Long_to_Short_Agility"] = data["Agility_3cone"] / data["Sprint_40yd"]

    if {"Speed_Score", "Explosion_Sum"}.issubset(data.columns):
        data["Speed_x_Explosion"] = data["Speed_Score"] * data["Explosion_Sum"]

    if {"BMI", "Sprint_40yd"}.issubset(data.columns):
        data["BMI_per_Sprint"] = data["BMI"] / data["Sprint_40yd"]

    if {"Weight", "Vertical_Jump"}.issubset(data.columns):
        data["Power_Score"] = data["Weight"] * data["Vertical_Jump"]

    athletic_subset = [
        c
        for c in [
            "Sprint_40yd",
            "Vertical_Jump",
            "Bench_Press_Reps",
            "Broad_Jump",
            "Agility_3cone",
            "Shuttle",
        ]
        if c in data.columns
    ]
    if athletic_subset:
        data["Athletic_Missing_Count"] = data[athletic_subset].isna().sum(axis=1)
        data["Athletic_Available_Count"] = data[athletic_subset].notna().sum(axis=1)
        data["Athletic_Available_Rate"] = data["Athletic_Available_Count"] / len(athletic_subset)

    if "Player_Type" in data.columns:
        data["Is_Special_Teams"] = (data["Player_Type"] == "special_teams").astype(int)
        data["Is_Defense"] = (data["Player_Type"] == "defense").astype(int)
        data["Is_Offense"] = (data["Player_Type"] == "offense").astype(int)

    if "Position_Type" in data.columns:
        data["Is_Linebacker_Group"] = data["Position_Type"].eq("line_backer").astype(int)
        data["Is_OLine_Group"] = data["Position_Type"].eq("offensive_lineman").astype(int)
        data["Is_DLine_Group"] = data["Position_Type"].eq("defensive_lineman").astype(int)

    return data


class FoldAwarePreprocessor:
    def __init__(self, target_col: str, id_col: str):
        self.target_col = target_col
        self.id_col = id_col
        self.base_cat_cols = [c for c in CATEGORICAL_COLS if c]
        self.extended_cat_cols = self.base_cat_cols + ["School_Position"]
        self.freq_cols = ["School", "School_Position", "Position", "Position_Type", "Player_Type"]
        self.te_cols = ["School", "School_Position", "Position", "Position_Type", "Player_Type"]
        self.numeric_cols_: List[str] = []
        self.position_norm_cols_: List[str] = []
        self.gbdt_feature_names_: List[str] = []
        self.catboost_feature_names_: List[str] = []
        self.catboost_cat_features_: List[str] = []

    def fit(self, train_df: pd.DataFrame, y: np.ndarray) -> "FoldAwarePreprocessor":
        df = train_df.copy()
        for col in self.extended_cat_cols:
            if col in df.columns:
                df[col] = df[col].fillna("__MISSING__").astype(str)

        numeric_candidates = df.select_dtypes(include=[np.number]).columns.tolist()
        drop_numeric = {self.target_col, self.id_col}
        self.numeric_cols_ = [c for c in numeric_candidates if c not in drop_numeric]

        self.global_medians_ = df[self.numeric_cols_].median()
        self.global_means_ = df[self.numeric_cols_].mean()

        self.position_medians_: Dict[str, Dict[str, float]] = {}
        self.position_type_medians_: Dict[str, Dict[str, float]] = {}
        if "Position" in df.columns:
            for col in self.numeric_cols_:
                self.position_medians_[col] = df.groupby("Position")[col].median().to_dict()
        if "Position_Type" in df.columns:
            for col in self.numeric_cols_:
                self.position_type_medians_[col] = df.groupby("Position_Type")[col].median().to_dict()

        temp = self._fill_numeric(df.copy())

        self.clip_bounds_: Dict[str, Tuple[float, float]] = {}
        for col in self.numeric_cols_:
            lower = temp[col].quantile(0.005)
            upper = temp[col].quantile(0.995)
            self.clip_bounds_[col] = (lower, upper)

        preferred_norm_cols = [
            "Age",
            "Height",
            "Weight",
            "Sprint_40yd",
            "Vertical_Jump",
            "Bench_Press_Reps",
            "Broad_Jump",
            "Agility_3cone",
            "Shuttle",
            "BMI",
            "Speed_Score",
            "Explosion_Sum",
            "Power_Score",
            "Strength_per_Weight",
        ]
        self.position_norm_cols_ = [c for c in preferred_norm_cols if c in temp.columns]
        self.position_stats_: Dict[str, Dict[str, Dict[str, float]]] = {}
        if "Position" in temp.columns:
            grouped = temp.groupby("Position")
            for col in self.position_norm_cols_:
                stats = grouped[col].agg(["mean", "std"]).reset_index()
                self.position_stats_[col] = {
                    "mean": dict(zip(stats["Position"], stats["mean"])),
                    "std": dict(zip(stats["Position"], stats["std"].replace(0, np.nan))),
                }

        self.global_target_mean_ = float(np.mean(y))
        self.target_encodings_: Dict[str, Dict[str, float]] = {}
        self.frequency_maps_: Dict[str, Dict[str, int]] = {}
        self.label_maps_: Dict[str, Dict[str, int]] = {}

        target_df = temp.copy()
        target_df[self.target_col] = y

        for col in self.freq_cols:
            if col in target_df.columns:
                self.frequency_maps_[col] = target_df[col].value_counts(dropna=False).to_dict()

        for col in self.te_cols:
            if col in target_df.columns:
                grp = target_df.groupby(col)[self.target_col].agg(["mean", "count"])
                smoothing = 1.0 / (1.0 + np.exp(-(grp["count"] - 20.0) / 10.0))
                encoded = self.global_target_mean_ * (1.0 - smoothing) + grp["mean"] * smoothing
                self.target_encodings_[col] = encoded.to_dict()

        for col in self.extended_cat_cols:
            if col in target_df.columns:
                categories = pd.Index(target_df[col].astype(str).unique()).sort_values()
                self.label_maps_[col] = {cat: idx for idx, cat in enumerate(categories)}

        return self

    def _fill_numeric(self, df: pd.DataFrame) -> pd.DataFrame:
        for col in self.numeric_cols_:
            if col not in df.columns:
                continue
            series = df[col]
            if not series.isna().any():
                continue
            if "Position" in df.columns and col in self.position_medians_:
                series = series.fillna(df["Position"].map(self.position_medians_[col]))
            if "Position_Type" in df.columns and col in self.position_type_medians_:
                series = series.fillna(df["Position_Type"].map(self.position_type_medians_[col]))
            series = series.fillna(self.global_medians_[col])
            df[col] = series
        return df

    def _common_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        data = df.copy()

        for col in self.extended_cat_cols:
            if col in data.columns:
                data[col] = data[col].fillna("__MISSING__").astype(str)

        data = self._fill_numeric(data)

        for col, (lower, upper) in self.clip_bounds_.items():
            if col in data.columns:
                data[col] = data[col].clip(lower, upper)

        if "Position" in data.columns:
            for col in self.position_norm_cols_:
                mean_map = self.position_stats_[col]["mean"]
                std_map = self.position_stats_[col]["std"]
                pos_mean = data["Position"].map(mean_map).fillna(self.global_means_[col])
                pos_std = data["Position"].map(std_map).fillna(data[col].std())
                pos_std = pos_std.replace(0, np.nan)
                data[f"{col}_pos_delta"] = data[col] - pos_mean
                data[f"{col}_pos_z"] = (data[col] - pos_mean) / pos_std
                data[f"{col}_pos_z"] = data[f"{col}_pos_z"].replace([np.inf, -np.inf], 0.0).fillna(0.0)

        for col in self.freq_cols:
            if col in data.columns:
                freq_map = self.frequency_maps_.get(col, {})
                data[f"{col}_freq"] = data[col].map(freq_map).fillna(0).astype(float)

        for col in self.te_cols:
            if col in data.columns:
                te_map = self.target_encodings_.get(col, {})
                data[f"{col}_te"] = data[col].map(te_map).fillna(self.global_target_mean_).astype(float)

        for col in self.extended_cat_cols:
            if col in data.columns:
                label_map = self.label_maps_.get(col, {})
                data[f"{col}_le"] = data[col].map(label_map).fillna(-1).astype(int)

        if "School" in data.columns:
            seen_school = set(self.frequency_maps_.get("School", {}).keys())
            data["School_seen_in_train"] = data["School"].isin(seen_school).astype(int)
        if "Age_missing" in data.columns and "School_te" in data.columns:
            data["AgeMissing_x_SchoolTE"] = data["Age_missing"] * data["School_te"]

        return data

    def transform_gbdt(self, df: pd.DataFrame) -> pd.DataFrame:
        data = self._common_transform(df)
        drop_cols = [self.target_col, self.id_col] + self.extended_cat_cols
        features = data.drop(columns=drop_cols, errors="ignore")
        features = features.select_dtypes(include=[np.number]).replace([np.inf, -np.inf], np.nan).fillna(0.0)

        if not self.gbdt_feature_names_:
            self.gbdt_feature_names_ = features.columns.tolist()
        else:
            for col in self.gbdt_feature_names_:
                if col not in features.columns:
                    features[col] = 0.0
            features = features[self.gbdt_feature_names_]
        return features

    def transform_catboost(self, df: pd.DataFrame) -> pd.DataFrame:
        data = self._common_transform(df)
        features = data.drop(columns=[self.target_col, self.id_col], errors="ignore")

        cat_cols = [c for c in self.extended_cat_cols if c in features.columns]
        for col in cat_cols:
            features[col] = features[col].fillna("__MISSING__").astype(str)

        numeric_cols = [c for c in features.columns if c not in cat_cols]
        features[numeric_cols] = (
            features[numeric_cols]
            .select_dtypes(include=[np.number])
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
        )

        if not self.catboost_feature_names_:
            self.catboost_feature_names_ = features.columns.tolist()
            self.catboost_cat_features_ = cat_cols
        else:
            for col in self.catboost_feature_names_:
                if col not in features.columns:
                    if col in self.catboost_cat_features_:
                        features[col] = "__MISSING__"
                    else:
                        features[col] = 0.0
            features = features[self.catboost_feature_names_]
        return features


def default_lgb_params() -> Dict[str, float]:
    return {
        "objective": "binary",
        "metric": "auc",
        "n_estimators": 2000,
        "learning_rate": 0.02,
        "num_leaves": 63,
        "max_depth": -1,
        "min_child_samples": 25,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.5,
        "reg_lambda": 2.0,
        "verbosity": -1,
        "n_jobs": -1,
    }


def default_xgb_params() -> Dict[str, float]:
    return {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "n_estimators": 1800,
        "learning_rate": 0.025,
        "max_depth": 5,
        "min_child_weight": 4,
        "subsample": 0.85,
        "colsample_bytree": 0.75,
        "gamma": 0.5,
        "reg_alpha": 0.2,
        "reg_lambda": 2.0,
        "tree_method": "hist",
        "verbosity": 0,
        "n_jobs": -1,
    }


def default_cat_params() -> Dict[str, float]:
    return {
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "iterations": 2500,
        "learning_rate": 0.02,
        "depth": 6,
        "l2_leaf_reg": 6.0,
        "random_strength": 1.2,
        "bagging_temperature": 0.4,
        "border_count": 254,
        "verbose": False,
    }


def tune_lgbm(train_df: pd.DataFrame, y: np.ndarray, cfg: Config) -> Dict[str, float]:
    cv = StratifiedKFold(n_splits=cfg.tuning_folds, shuffle=True, random_state=cfg.random_seed)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "binary",
            "metric": "auc",
            "n_estimators": trial.suggest_int("n_estimators", 1000, 2600),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.05, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 31, 255),
            "max_depth": trial.suggest_int("max_depth", 4, 10),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 80),
            "subsample": trial.suggest_float("subsample", 0.65, 0.98),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 0.95),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "verbosity": -1,
            "n_jobs": -1,
            "random_state": cfg.random_seed,
        }
        scores = []
        for train_idx, valid_idx in cv.split(train_df, y):
            tr_df = train_df.iloc[train_idx].copy()
            va_df = train_df.iloc[valid_idx].copy()
            y_tr, y_va = y[train_idx], y[valid_idx]

            prep = FoldAwarePreprocessor(cfg.target_col, cfg.id_col).fit(tr_df, y_tr)
            x_tr = prep.transform_gbdt(tr_df)
            x_va = prep.transform_gbdt(va_df)

            sample_weight = compute_sample_weight(class_weight="balanced", y=y_tr)
            model = lgb.LGBMClassifier(**params)
            model.fit(
                x_tr,
                y_tr,
                sample_weight=sample_weight,
                eval_set=[(x_va, y_va)],
                callbacks=[lgb.early_stopping(200, verbose=False)],
            )
            pred = model.predict_proba(x_va)[:, 1]
            scores.append(roc_auc_score(y_va, pred))
        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=cfg.random_seed))
    study.optimize(objective, n_trials=cfg.lgb_trials)
    best = default_lgb_params()
    best.update(study.best_params)
    return best


def tune_xgboost(train_df: pd.DataFrame, y: np.ndarray, cfg: Config) -> Dict[str, float]:
    cv = StratifiedKFold(n_splits=cfg.tuning_folds, shuffle=True, random_state=cfg.random_seed)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "n_estimators": trial.suggest_int("n_estimators", 900, 2200),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.05, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "subsample": trial.suggest_float("subsample", 0.65, 0.98),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 0.95),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "tree_method": "hist",
            "n_jobs": -1,
            "random_state": cfg.random_seed,
        }
        scores = []
        for train_idx, valid_idx in cv.split(train_df, y):
            tr_df = train_df.iloc[train_idx].copy()
            va_df = train_df.iloc[valid_idx].copy()
            y_tr, y_va = y[train_idx], y[valid_idx]

            prep = FoldAwarePreprocessor(cfg.target_col, cfg.id_col).fit(tr_df, y_tr)
            x_tr = prep.transform_gbdt(tr_df)
            x_va = prep.transform_gbdt(va_df)

            sample_weight = compute_sample_weight(class_weight="balanced", y=y_tr)
            model = xgb.XGBClassifier(**params)
            model.fit(
                x_tr,
                y_tr,
                sample_weight=sample_weight,
                eval_set=[(x_va, y_va)],
                early_stopping_rounds=200,
                verbose=False,
            )
            pred = model.predict_proba(x_va)[:, 1]
            scores.append(roc_auc_score(y_va, pred))
        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=cfg.random_seed))
    study.optimize(objective, n_trials=cfg.xgb_trials)
    best = default_xgb_params()
    best.update(study.best_params)
    return best


def tune_catboost(train_df: pd.DataFrame, y: np.ndarray, cfg: Config) -> Dict[str, float]:
    cv = StratifiedKFold(n_splits=cfg.tuning_folds, shuffle=True, random_state=cfg.random_seed)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "loss_function": "Logloss",
            "eval_metric": "AUC",
            "iterations": trial.suggest_int("iterations", 1200, 3000),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.05, log=True),
            "depth": trial.suggest_int("depth", 4, 8),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 12.0),
            "random_strength": trial.suggest_float("random_strength", 0.5, 3.0),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.0),
            "border_count": trial.suggest_int("border_count", 64, 254),
            "verbose": False,
            "random_seed": cfg.random_seed,
        }
        scores = []
        for train_idx, valid_idx in cv.split(train_df, y):
            tr_df = train_df.iloc[train_idx].copy()
            va_df = train_df.iloc[valid_idx].copy()
            y_tr, y_va = y[train_idx], y[valid_idx]

            prep = FoldAwarePreprocessor(cfg.target_col, cfg.id_col).fit(tr_df, y_tr)
            x_tr = prep.transform_catboost(tr_df)
            x_va = prep.transform_catboost(va_df)
            cat_features = [x_tr.columns.get_loc(col) for col in prep.catboost_cat_features_ if col in x_tr.columns]

            sample_weight = compute_sample_weight(class_weight="balanced", y=y_tr)
            model = CatBoostClassifier(**params)
            model.fit(
                x_tr,
                y_tr,
                sample_weight=sample_weight,
                eval_set=(x_va, y_va),
                cat_features=cat_features,
                use_best_model=True,
                early_stopping_rounds=200,
            )
            pred = model.predict_proba(x_va)[:, 1]
            scores.append(roc_auc_score(y_va, pred))
        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=cfg.random_seed))
    study.optimize(objective, n_trials=cfg.cat_trials)
    best = default_cat_params()
    best.update(study.best_params)
    return best


def with_seed(params: Dict[str, float], model_name: str, seed: int) -> Dict[str, float]:
    updated = params.copy()
    if model_name == "lgb":
        updated["random_state"] = seed
    elif model_name == "xgb":
        updated["random_state"] = seed
    elif model_name == "cat":
        updated["random_seed"] = seed
    return updated


def train_single_model(
    model_name: str,
    params: Dict[str, float],
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y: np.ndarray,
    cfg: Config,
) -> Dict[str, object]:
    seed_oof = []
    seed_test = []
    seed_scores = []

    for seed in cfg.model_seeds:
        cv = StratifiedKFold(n_splits=cfg.n_splits, shuffle=True, random_state=seed)
        oof = np.zeros(len(train_df))
        test_pred = np.zeros(len(test_df))
        fold_scores = []

        for fold, (train_idx, valid_idx) in enumerate(cv.split(train_df, y), start=1):
            tr_df = train_df.iloc[train_idx].copy()
            va_df = train_df.iloc[valid_idx].copy()
            y_tr, y_va = y[train_idx], y[valid_idx]

            prep = FoldAwarePreprocessor(cfg.target_col, cfg.id_col).fit(tr_df, y_tr)
            sample_weight = compute_sample_weight(class_weight="balanced", y=y_tr)

            if model_name in {"lgb", "xgb"}:
                x_tr = prep.transform_gbdt(tr_df)
                x_va = prep.transform_gbdt(va_df)
                x_te = prep.transform_gbdt(test_df)

                if model_name == "lgb":
                    model = lgb.LGBMClassifier(**with_seed(params, "lgb", seed))
                    model.fit(
                        x_tr,
                        y_tr,
                        sample_weight=sample_weight,
                        eval_set=[(x_va, y_va)],
                        callbacks=[lgb.early_stopping(200, verbose=False)],
                    )
                else:
                    model = xgb.XGBClassifier(**with_seed(params, "xgb", seed))
                    model.fit(
                        x_tr,
                        y_tr,
                        sample_weight=sample_weight,
                        eval_set=[(x_va, y_va)],
                        early_stopping_rounds=200,
                        verbose=False,
                    )
            else:
                x_tr = prep.transform_catboost(tr_df)
                x_va = prep.transform_catboost(va_df)
                x_te = prep.transform_catboost(test_df)
                cat_features = [x_tr.columns.get_loc(col) for col in prep.catboost_cat_features_ if col in x_tr.columns]

                model = CatBoostClassifier(**with_seed(params, "cat", seed))
                model.fit(
                    x_tr,
                    y_tr,
                    sample_weight=sample_weight,
                    eval_set=(x_va, y_va),
                    cat_features=cat_features,
                    use_best_model=True,
                    early_stopping_rounds=200,
                )

            val_pred = model.predict_proba(x_va)[:, 1]
            fold_auc = roc_auc_score(y_va, val_pred)
            fold_scores.append(fold_auc)
            oof[valid_idx] = val_pred
            test_pred += model.predict_proba(x_te)[:, 1] / cfg.n_splits
            print(f"{model_name.upper()} | seed={seed} | fold={fold:02d} | auc={fold_auc:.5f}")

        seed_auc = roc_auc_score(y, oof)
        seed_scores.append(seed_auc)
        seed_oof.append(oof)
        seed_test.append(test_pred)
        print(f"{model_name.upper()} | seed={seed} | oof_auc={seed_auc:.5f} | fold_std={np.std(fold_scores):.5f}")

    final_oof = np.mean(seed_oof, axis=0)
    final_test = np.mean(seed_test, axis=0)
    final_auc = roc_auc_score(y, final_oof)

    return {
        "oof": final_oof,
        "test": final_test,
        "auc": final_auc,
        "seed_scores": seed_scores,
    }


def rank_average(predictions: List[np.ndarray], weights: np.ndarray) -> np.ndarray:
    ranked = [pd.Series(pred).rank(method="average").values / len(pred) for pred in predictions]
    return np.average(np.column_stack(ranked), axis=1, weights=weights)


def build_ensemble(
    y: np.ndarray,
    lgb_result: Dict[str, object],
    xgb_result: Dict[str, object],
    cat_result: Dict[str, object],
    cfg: Config,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    model_names = ["lgb", "xgb", "cat"]
    oof_matrix = np.column_stack([lgb_result["oof"], xgb_result["oof"], cat_result["oof"]])
    test_matrix = np.column_stack([lgb_result["test"], xgb_result["test"], cat_result["test"]])
    aucs = np.array([lgb_result["auc"], xgb_result["auc"], cat_result["auc"]])
    weights = aucs / aucs.sum()

    weighted_oof = np.average(oof_matrix, axis=1, weights=weights)
    weighted_test = np.average(test_matrix, axis=1, weights=weights)
    weighted_auc = roc_auc_score(y, weighted_oof)

    ranked_oof = rank_average([lgb_result["oof"], xgb_result["oof"], cat_result["oof"]], weights)
    ranked_test = rank_average([lgb_result["test"], xgb_result["test"], cat_result["test"]], weights)
    ranked_auc = roc_auc_score(y, ranked_oof)

    meta_cv = StratifiedKFold(n_splits=cfg.n_splits, shuffle=True, random_state=cfg.random_seed)
    meta_oof = np.zeros(len(y))
    meta_test = np.zeros(test_matrix.shape[0])
    for train_idx, valid_idx in meta_cv.split(oof_matrix, y):
        meta_model = LogisticRegression(
            C=0.25,
            class_weight="balanced",
            max_iter=2000,
            random_state=cfg.random_seed,
        )
        meta_model.fit(oof_matrix[train_idx], y[train_idx])
        meta_oof[valid_idx] = meta_model.predict_proba(oof_matrix[valid_idx])[:, 1]
        meta_test += meta_model.predict_proba(test_matrix)[:, 1] / cfg.n_splits
    meta_auc = roc_auc_score(y, meta_oof)

    scores = {
        "lgb_auc": float(lgb_result["auc"]),
        "xgb_auc": float(xgb_result["auc"]),
        "cat_auc": float(cat_result["auc"]),
        "weighted_auc": float(weighted_auc),
        "ranked_auc": float(ranked_auc),
        "stacked_auc": float(meta_auc),
    }

    if meta_auc >= max(weighted_auc, ranked_auc):
        final_oof = 0.75 * meta_oof + 0.25 * weighted_oof
        final_test = 0.75 * meta_test + 0.25 * weighted_test
        scores["final_strategy"] = "stacked_blend"
    elif ranked_auc >= weighted_auc:
        final_oof = ranked_oof
        final_test = ranked_test
        scores["final_strategy"] = "rank_average"
    else:
        final_oof = weighted_oof
        final_test = weighted_test
        scores["final_strategy"] = "weighted_average"

    scores["final_auc"] = float(roc_auc_score(y, final_oof))
    scores["model_weights"] = {name: float(weight) for name, weight in zip(model_names, weights)}
    return final_oof, final_test, scores


def save_submission(test_df: pd.DataFrame, predictions: np.ndarray, cfg: Config) -> pd.DataFrame:
    submission = pd.read_csv(cfg.sample_submission_path)
    submission[cfg.id_col] = test_df[cfg.id_col].values
    submission[cfg.target_col] = predictions
    submission[cfg.target_col] = submission[cfg.target_col].clip(0.0, 1.0)
    submission = submission[[cfg.id_col, cfg.target_col]]
    submission.to_csv(cfg.output_path, index=False)
    return submission


def main() -> None:
    seed_everything(CFG.random_seed)

    train_raw, test_raw = load_competition_data(CFG)
    y = train_raw[CFG.target_col].astype(int).values

    train = add_domain_features(train_raw)
    test = add_domain_features(test_raw)

    print(f"train shape: {train_raw.shape}")
    print(f"test shape : {test_raw.shape}")
    print(f"positive rate: {y.mean():.4f}")
    print(f"competition dir: {CFG.competition_dir}")

    if CFG.run_optuna:
        print("\nRunning Optuna tuning...")
        lgb_params = tune_lgbm(train, y, CFG)
        xgb_params = tune_xgboost(train, y, CFG)
        cat_params = tune_catboost(train, y, CFG)
    else:
        lgb_params = default_lgb_params()
        xgb_params = default_xgb_params()
        cat_params = default_cat_params()

    print("\nBest parameter sets:")
    print("LightGBM:", lgb_params)
    print("XGBoost :", xgb_params)
    print("CatBoost:", cat_params)

    print("\nTraining base models...")
    lgb_result = train_single_model("lgb", lgb_params, train, test, y, CFG)
    xgb_result = train_single_model("xgb", xgb_params, train, test, y, CFG)
    cat_result = train_single_model("cat", cat_params, train, test, y, CFG)

    final_oof, final_test, scores = build_ensemble(y, lgb_result, xgb_result, cat_result, CFG)

    print("\nAUC summary:")
    for key, value in scores.items():
        print(f"{key}: {value}")

    submission = save_submission(test_raw, final_test, CFG)
    print(f"\nFinal OOF AUC: {roc_auc_score(y, final_oof):.5f}")
    print(f"Saved submission to: {CFG.output_path}")
    print(submission.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
