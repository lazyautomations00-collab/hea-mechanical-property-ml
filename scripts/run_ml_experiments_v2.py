"""Upgraded ML experiments for the HEA XAI manuscript (v2).

Additions over v1:
  * Two descriptor variants: composition-only (screening scenario) and
    full (composition + phase + processing + test metadata upper bound).
  * Extra learners: XGBoost and LightGBM.
  * 20 repeated random and alloy-family-grouped splits with dispersion.
  * Split-conformal prediction intervals (standard and normalized) with
    grouped calibration/test family separation and calibration curves.
  * Leave-one-family-out (LOFO) case study on the largest alloy families.
  * Composition-only virtual screening demo with conformal intervals.
  * Publication-grade figures written to elsevier_cas_manuscript/figs.
"""
from __future__ import annotations

import itertools
import json
import math
import re
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from joblib import dump
from lightgbm import LGBMRegressor
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    VotingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
RAW_DATA = ROOT / "data" / "raw" / "MPEA_dataset.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
TABLES_DIR = ROOT / "tables" / "v2"
EXPERIMENTS_DIR = ROOT / "experiments" / "v2"
FIGS_DIR = ROOT / "elsevier_cas_manuscript" / "figs"
for d in [PROCESSED_DIR, TABLES_DIR, EXPERIMENTS_DIR, FIGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

N_REPEATS = 20
NOMINAL = 0.90

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9.5,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "legend.frameon": False,
        "figure.dpi": 120,
        "savefig.dpi": 450,
        "savefig.bbox": "tight",
    }
)

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_GREEN = "#009E73"
C_RED = "#D55E00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_YELLOW = "#F0E442"
C_GREY = "#7F7F7F"

ELEMENT_PROPS = {
    "Ag": {"Z": 47, "weight": 107.8682, "radius": 144, "en": 1.93, "tm": 1234.93, "density": 10.49, "group": 11, "period": 5, "vec": 11},
    "Al": {"Z": 13, "weight": 26.9815, "radius": 143, "en": 1.61, "tm": 933.47, "density": 2.70, "group": 13, "period": 3, "vec": 3},
    "B": {"Z": 5, "weight": 10.81, "radius": 87, "en": 2.04, "tm": 2349.0, "density": 2.34, "group": 13, "period": 2, "vec": 3},
    "C": {"Z": 6, "weight": 12.011, "radius": 67, "en": 2.55, "tm": 3823.0, "density": 2.26, "group": 14, "period": 2, "vec": 4},
    "Ca": {"Z": 20, "weight": 40.078, "radius": 197, "en": 1.00, "tm": 1115.0, "density": 1.54, "group": 2, "period": 4, "vec": 2},
    "Co": {"Z": 27, "weight": 58.9332, "radius": 125, "en": 1.88, "tm": 1768.0, "density": 8.90, "group": 9, "period": 4, "vec": 9},
    "Cr": {"Z": 24, "weight": 51.9961, "radius": 128, "en": 1.66, "tm": 2180.0, "density": 7.19, "group": 6, "period": 4, "vec": 6},
    "Cu": {"Z": 29, "weight": 63.546, "radius": 128, "en": 1.90, "tm": 1357.77, "density": 8.96, "group": 11, "period": 4, "vec": 11},
    "Fe": {"Z": 26, "weight": 55.845, "radius": 126, "en": 1.83, "tm": 1811.0, "density": 7.87, "group": 8, "period": 4, "vec": 8},
    "Ga": {"Z": 31, "weight": 69.723, "radius": 135, "en": 1.81, "tm": 302.91, "density": 5.91, "group": 13, "period": 4, "vec": 3},
    "Hf": {"Z": 72, "weight": 178.49, "radius": 159, "en": 1.30, "tm": 2506.0, "density": 13.31, "group": 4, "period": 6, "vec": 4},
    "Li": {"Z": 3, "weight": 6.94, "radius": 152, "en": 0.98, "tm": 453.65, "density": 0.53, "group": 1, "period": 2, "vec": 1},
    "Mg": {"Z": 12, "weight": 24.305, "radius": 160, "en": 1.31, "tm": 923.0, "density": 1.74, "group": 2, "period": 3, "vec": 2},
    "Mn": {"Z": 25, "weight": 54.938, "radius": 127, "en": 1.55, "tm": 1519.0, "density": 7.30, "group": 7, "period": 4, "vec": 7},
    "Mo": {"Z": 42, "weight": 95.95, "radius": 139, "en": 2.16, "tm": 2896.0, "density": 10.28, "group": 6, "period": 5, "vec": 6},
    "Nb": {"Z": 41, "weight": 92.906, "radius": 146, "en": 1.60, "tm": 2750.0, "density": 8.57, "group": 5, "period": 5, "vec": 5},
    "Nd": {"Z": 60, "weight": 144.242, "radius": 181, "en": 1.14, "tm": 1297.0, "density": 7.01, "group": 3, "period": 6, "vec": 3},
    "Ni": {"Z": 28, "weight": 58.6934, "radius": 124, "en": 1.91, "tm": 1728.0, "density": 8.90, "group": 10, "period": 4, "vec": 10},
    "Pd": {"Z": 46, "weight": 106.42, "radius": 137, "en": 2.20, "tm": 1828.05, "density": 12.02, "group": 10, "period": 5, "vec": 10},
    "Re": {"Z": 75, "weight": 186.207, "radius": 137, "en": 1.90, "tm": 3459.0, "density": 21.02, "group": 7, "period": 6, "vec": 7},
    "Sc": {"Z": 21, "weight": 44.956, "radius": 162, "en": 1.36, "tm": 1814.0, "density": 2.99, "group": 3, "period": 4, "vec": 3},
    "Si": {"Z": 14, "weight": 28.085, "radius": 111, "en": 1.90, "tm": 1687.0, "density": 2.33, "group": 14, "period": 3, "vec": 4},
    "Sn": {"Z": 50, "weight": 118.71, "radius": 158, "en": 1.96, "tm": 505.08, "density": 7.31, "group": 14, "period": 5, "vec": 4},
    "Ta": {"Z": 73, "weight": 180.948, "radius": 146, "en": 1.50, "tm": 3290.0, "density": 16.69, "group": 5, "period": 6, "vec": 5},
    "Ti": {"Z": 22, "weight": 47.867, "radius": 147, "en": 1.54, "tm": 1941.0, "density": 4.51, "group": 4, "period": 4, "vec": 4},
    "V": {"Z": 23, "weight": 50.942, "radius": 134, "en": 1.63, "tm": 2183.0, "density": 6.11, "group": 5, "period": 4, "vec": 5},
    "W": {"Z": 74, "weight": 183.84, "radius": 139, "en": 2.36, "tm": 3695.0, "density": 19.25, "group": 6, "period": 6, "vec": 6},
    "Y": {"Z": 39, "weight": 88.906, "radius": 180, "en": 1.22, "tm": 1799.0, "density": 4.47, "group": 3, "period": 5, "vec": 3},
    "Zn": {"Z": 30, "weight": 65.38, "radius": 134, "en": 1.65, "tm": 692.68, "density": 7.14, "group": 12, "period": 4, "vec": 12},
    "Zr": {"Z": 40, "weight": 91.224, "radius": 160, "en": 1.33, "tm": 2128.0, "density": 6.52, "group": 4, "period": 5, "vec": 4},
}

TARGETS = {
    "HV": ("PROPERTY: HV", "Hardness (HV)"),
    "YS_MPa": ("PROPERTY: YS (MPa)", "Yield strength (MPa)"),
    "UTS_MPa": ("PROPERTY: UTS (MPa)", "Ultimate tensile strength (MPa)"),
    "Elongation_pct": ("PROPERTY: Elongation (%)", "Elongation (%)"),
}
TARGET_TITLES = {"HV": "Hardness", "YS_MPa": "Yield strength", "UTS_MPa": "UTS", "Elongation_pct": "Elongation"}


def parse_formula(formula: str) -> dict[str, float]:
    tokens = re.findall(r"([A-Z][a-z]?)([0-9]*\.?[0-9]*)", str(formula))
    amounts: dict[str, float] = {}
    for element, amount_text in tokens:
        amount = float(amount_text) if amount_text else 1.0
        amounts[element] = amounts.get(element, 0.0) + amount
    total = sum(amounts.values())
    if total <= 0:
        return {}
    return {el: amt / total for el, amt in amounts.items()}


def weighted_mean(v, w):
    return float(np.sum(v * w))


def weighted_std(v, w):
    m = weighted_mean(v, w)
    return float(np.sqrt(np.sum(w * (v - m) ** 2)))


def clean_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.replace({"": np.nan, " ": np.nan}), errors="coerce")


def phase_flags(value: object) -> dict[str, int]:
    text = str(value).upper()
    return {
        "phase_has_fcc": int("FCC" in text),
        "phase_has_bcc": int("BCC" in text),
        "phase_has_hcp": int("HCP" in text),
        "phase_has_amorphous": int("AMOR" in text),
        "phase_has_secondary": int(("SEC" in text) or ("IM" in text) or ("LAVES" in text)),
        "phase_is_multiphase_text": int(("+" in text) or ("MULTI" in text)),
    }


def composition_row(fractions: dict[str, float]) -> dict[str, float]:
    row: dict[str, float] = {}
    elements = sorted(ELEMENT_PROPS)
    prop_names = ["Z", "weight", "radius", "en", "tm", "density", "group", "period", "vec"]
    for el in elements:
        row[f"frac_{el}"] = fractions.get(el, 0.0)
    used = [el for el, fr in fractions.items() if fr > 0 and el in ELEMENT_PROPS]
    if not used:
        return {}
    w = np.array([fractions[el] for el in used], dtype=float)
    w = w / w.sum()
    row["n_elements"] = len(used)
    row["max_fraction"] = float(np.max(w))
    row["min_fraction"] = float(np.min(w))
    row["fraction_range"] = row["max_fraction"] - row["min_fraction"]
    row["config_entropy_R"] = float(-np.sum(w * np.log(w)))
    row["equiatomic_deviation"] = float(np.sum(np.abs(w - 1.0 / len(w))))
    radii = np.array([ELEMENT_PROPS[el]["radius"] for el in used], dtype=float)
    r_mean = weighted_mean(radii, w)
    row["atomic_size_mismatch_pct"] = float(100.0 * np.sqrt(np.sum(w * (1.0 - radii / r_mean) ** 2)))
    for prop in prop_names:
        vals = np.array([ELEMENT_PROPS[el][prop] for el in used], dtype=float)
        row[f"{prop}_mean"] = weighted_mean(vals, w)
        row[f"{prop}_std"] = weighted_std(vals, w)
        row[f"{prop}_range"] = float(np.max(vals) - np.min(vals))
    return row


def build_feature_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    rows, groups = [], []
    for _, record in df.iterrows():
        fractions = parse_formula(record["FORMULA"])
        row = composition_row(fractions)
        used = [el for el, fr in fractions.items() if fr > 0 and el in ELEMENT_PROPS]
        groups.append("-".join(sorted(used)) if used else "unknown")
        if not row:
            row = {f"frac_{el}": 0.0 for el in sorted(ELEMENT_PROPS)}
        row.update(phase_flags(record.get("PROPERTY: Microstructure", "")))
        row["microstructure"] = str(record.get("PROPERTY: Microstructure", "missing")).strip() or "missing"
        row["phase_label"] = str(record.get("PROPERTY: BCC/FCC/other", "missing")).strip() or "missing"
        row["processing_method"] = str(record.get("PROPERTY: Processing method", "missing")).strip() or "missing"
        row["test_type"] = str(record.get("PROPERTY: Type of test", "missing")).strip() or "missing"
        row["grain_size_um"] = clean_numeric(pd.Series([record.get("PROPERTY: grain size ($\\mu$m)")])).iloc[0]
        row["test_temperature_C"] = clean_numeric(pd.Series([record.get("PROPERTY: Test temperature ($^\\circ$C)")])).iloc[0]
        row["calculated_density_g_cm3"] = clean_numeric(pd.Series([record.get("PROPERTY: Calculated Density (g/cm$^3$)")])).iloc[0]
        rows.append(row)
    X = pd.DataFrame(rows)
    comp_cols = [c for c in X.columns if c.startswith("frac_")] + [
        "n_elements", "max_fraction", "min_fraction", "fraction_range", "config_entropy_R",
        "equiatomic_deviation", "atomic_size_mismatch_pct",
    ] + [f"{p}_{s}" for p in ["Z", "weight", "radius", "en", "tm", "density", "group", "period", "vec"] for s in ["mean", "std", "range"]]
    comp_cols = [c for c in comp_cols if c in X.columns]
    full_cols = comp_cols + [
        "phase_has_fcc", "phase_has_bcc", "phase_has_hcp", "phase_has_amorphous",
        "phase_has_secondary", "phase_is_multiphase_text",
        "microstructure", "phase_label", "processing_method", "test_type",
        "grain_size_um", "test_temperature_C", "calculated_density_g_cm3",
    ]
    return X, pd.Series(groups, name="alloy_family"), comp_cols, full_cols


def build_preprocessor(X: pd.DataFrame, scale_numeric: bool) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        steps.append(("scaler", StandardScaler()))
    transformers = [("num", Pipeline(steps), numeric_cols)]
    if categorical_cols:
        transformers.append(
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False, min_frequency=2)),
            ]), categorical_cols)
        )
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def make_models(X: pd.DataFrame, random_state: int) -> dict[str, Pipeline]:
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, max_features="sqrt", n_jobs=-1, random_state=random_state)
    et = ExtraTreesRegressor(n_estimators=300, min_samples_leaf=2, max_features="sqrt", n_jobs=-1, random_state=random_state)
    hgb = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.04, l2_regularization=0.05, random_state=random_state)
    xgb = XGBRegressor(
        n_estimators=500, learning_rate=0.04, max_depth=6, subsample=0.85, colsample_bytree=0.8,
        reg_lambda=1.0, n_jobs=-1, random_state=random_state, verbosity=0,
    )
    lgbm = LGBMRegressor(
        n_estimators=500, learning_rate=0.04, num_leaves=31, subsample=0.85, colsample_bytree=0.8,
        reg_lambda=1.0, n_jobs=-1, random_state=random_state, verbosity=-1,
    )
    voting = VotingRegressor(
        estimators=[("et", clone(et)), ("hgb", clone(hgb)), ("xgb", clone(xgb)), ("lgbm", clone(lgbm))],
        n_jobs=1,
    )
    defs = {
        "Ridge": (Ridge(alpha=5.0), True),
        "RandomForest": (rf, False),
        "ExtraTrees": (et, False),
        "HistGradientBoosting": (hgb, False),
        "XGBoost": (xgb, False),
        "LightGBM": (lgbm, False),
        "VotingEnsemble": (voting, False),
    }
    return {
        name: Pipeline([("preprocessor", build_preprocessor(X, scale)), ("model", est)])
        for name, (est, scale) in defs.items()
    }


def metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "r2": r2_score(y_true, y_pred),
        "rmse": math.sqrt(mean_squared_error(y_true, y_pred)),
        "mae": mean_absolute_error(y_true, y_pred),
    }


def target_frames(raw, X_all, groups_all):
    """Yield (target, X, y, groups) with valid targets."""
    for tname, (tcol, _) in TARGETS.items():
        y_full = clean_numeric(raw[tcol])
        mask = y_full.notna().to_numpy()
        X = X_all.loc[mask].reset_index(drop=True)
        y = y_full.loc[mask].astype(float).reset_index(drop=True)
        g = groups_all.loc[mask].fillna("unknown").reset_index(drop=True)
        yield tname, X, y, g


# ---------------------------------------------------------------- validation
def run_validation(X, y, groups, comp_cols, full_cols, target_name) -> pd.DataFrame:
    records = []
    variants = {"composition": comp_cols, "full": full_cols}
    for seed in range(100, 100 + N_REPEATS):
        rand_idx = train_test_split(np.arange(len(y)), test_size=0.25, random_state=seed)
        gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
        grp_idx = next(gss.split(X, y, groups))
        for variant, cols in variants.items():
            Xv = X[cols]
            models = make_models(Xv, random_state=seed)
            for scheme, (tr, te) in {"random_split": rand_idx, "grouped_family_split": grp_idx}.items():
                for mname, model in models.items():
                    m = clone(model)
                    m.fit(Xv.iloc[tr], y.iloc[tr])
                    pred = m.predict(Xv.iloc[te])
                    records.append({
                        "target": target_name, "variant": variant, "validation": scheme,
                        "repeat": seed, "model": mname, **metrics(y.iloc[te], pred),
                    })
        print(f"  [{target_name}] seed {seed} done", flush=True)
    return pd.DataFrame(records)


# ---------------------------------------------------------------- conformal
def ensemble_sigma(Xt_train, y_train, Xt_other, seed) -> np.ndarray:
    """Per-sample difficulty estimate: std of ExtraTrees member predictions."""
    et = ExtraTreesRegressor(n_estimators=300, min_samples_leaf=2, max_features="sqrt", n_jobs=-1, random_state=seed)
    et.fit(Xt_train, y_train)
    preds = np.vstack([t.predict(Xt_other) for t in et.estimators_])
    return preds.std(axis=0)


def conformal_run(Xv, y, groups, model_pipeline, seed, alphas=(0.5, 0.6, 0.7, 0.8, 0.9, 0.95)):
    """One grouped train/calib/test conformal repetition. Returns dict of results."""
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
    trainval_idx, test_idx = next(gss1.split(Xv, y, groups))
    g_tv = groups.iloc[trainval_idx]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed + 7)
    tr_rel, cal_rel = next(gss2.split(Xv.iloc[trainval_idx], y.iloc[trainval_idx], g_tv))
    tr_idx = trainval_idx[tr_rel]
    cal_idx = trainval_idx[cal_rel]

    m = clone(model_pipeline)
    m.fit(Xv.iloc[tr_idx], y.iloc[tr_idx])
    pred_cal = m.predict(Xv.iloc[cal_idx])
    pred_test = m.predict(Xv.iloc[test_idx])

    pre = m.named_steps["preprocessor"]
    Xt_tr = pre.transform(Xv.iloc[tr_idx])
    Xt_cal = pre.transform(Xv.iloc[cal_idx])
    Xt_test = pre.transform(Xv.iloc[test_idx])
    sig_all = ensemble_sigma(Xt_tr, y.iloc[tr_idx].to_numpy(), np.vstack([Xt_cal, Xt_test]), seed)
    sig_cal, sig_test = sig_all[: len(cal_idx)], sig_all[len(cal_idx):]
    floor = max(np.percentile(sig_cal, 5), 1e-8)
    sig_cal = np.maximum(sig_cal, floor)
    sig_test = np.maximum(sig_test, floor)

    res_cal = np.abs(y.iloc[cal_idx].to_numpy() - pred_cal)
    n_cal = len(res_cal)
    y_test = y.iloc[test_idx].to_numpy()

    out = {"curves": [], "seed": seed}
    for alpha_cov in alphas:
        q_level = min(1.0, math.ceil((n_cal + 1) * alpha_cov) / n_cal)
        # standard split conformal
        q_std = np.quantile(res_cal, q_level, method="higher")
        cov_std = float(((y_test >= pred_test - q_std) & (y_test <= pred_test + q_std)).mean())
        # normalized conformal
        q_nrm = np.quantile(res_cal / sig_cal, q_level, method="higher")
        lo, hi = pred_test - q_nrm * sig_test, pred_test + q_nrm * sig_test
        cov_nrm = float(((y_test >= lo) & (y_test <= hi)).mean())
        out["curves"].append({
            "nominal": alpha_cov,
            "coverage_standard": cov_std, "width_standard": float(2 * q_std),
            "coverage_normalized": cov_nrm, "width_normalized": float(np.mean(hi - lo)),
        })
        if abs(alpha_cov - NOMINAL) < 1e-9:
            out["test_detail"] = pd.DataFrame({
                "actual": y_test, "predicted": pred_test, "lower": lo, "upper": hi,
                "family": groups.iloc[test_idx].to_numpy(),
            })
    out["n_test"] = len(test_idx)
    return out


# ---------------------------------------------------------------- LOFO
def lofo_study(Xv, y, groups, model_pipeline, target_name, top_k=10, min_records=8) -> pd.DataFrame:
    counts = groups.value_counts()
    fams = [f for f in counts.index if counts[f] >= min_records][:top_k]
    rows = []
    preds_store = []
    for fam in fams:
        te = groups[groups == fam].index.to_numpy()
        tr = groups[groups != fam].index.to_numpy()
        m = clone(model_pipeline)
        m.fit(Xv.iloc[tr], y.iloc[tr])
        pred = m.predict(Xv.iloc[te])
        yt = y.iloc[te].to_numpy()
        rows.append({
            "target": target_name, "family": fam, "n_records": len(te),
            "rmse": math.sqrt(mean_squared_error(yt, pred)),
            "mae": mean_absolute_error(yt, pred),
            "mean_actual": float(np.mean(yt)),
            "bias": float(np.mean(pred - yt)),
        })
        preds_store.append(pd.DataFrame({"family": fam, "actual": yt, "predicted": pred}))
    detail = pd.concat(preds_store, ignore_index=True) if preds_store else pd.DataFrame()
    return pd.DataFrame(rows), detail


# ---------------------------------------------------------------- screening
def build_candidate_space() -> tuple[pd.DataFrame, list[str]]:
    pool = ["Al", "Co", "Cr", "Cu", "Fe", "Mn", "Ni", "Ti", "V", "Nb", "Mo", "Zr"]
    formulas = []
    # equiatomic quaternaries and quinaries
    for k in (4, 5):
        for combo in itertools.combinations(pool, k):
            formulas.append({el: 1.0 for el in combo})
    # Al_x sweeps over popular 3d bases
    bases = [("Co", "Cr", "Fe", "Ni"), ("Co", "Cr", "Fe", "Mn", "Ni"), ("Cr", "Fe", "Ni", "Ti"), ("Co", "Fe", "Ni", "V")]
    for base in bases:
        for x in np.arange(0.1, 2.01, 0.1):
            comp = {el: 1.0 for el in base}
            comp["Al"] = float(x)
            formulas.append(comp)
    rows, names, fams = [], [], []
    for comp in formulas:
        total = sum(comp.values())
        fractions = {el: v / total for el, v in comp.items()}
        row = composition_row(fractions)
        if not row:
            continue
        rows.append(row)
        label = "".join(f"{el}{comp[el]:.2g}" for el in sorted(comp))
        names.append(label)
        fams.append("-".join(sorted(comp)))
    Xc = pd.DataFrame(rows).fillna(0.0)
    Xc["formula"] = names
    Xc["family"] = fams
    return Xc, names


def screening_study(X, y, groups, comp_cols, best_comp_model):
    """Composition-only conformal screening for hardness."""
    Xv = X[comp_cols]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    tr_idx, cal_idx = next(gss.split(Xv, y, groups))
    m = clone(best_comp_model)
    m.fit(Xv.iloc[tr_idx], y.iloc[tr_idx])
    pred_cal = m.predict(Xv.iloc[cal_idx])
    pre = m.named_steps["preprocessor"]
    Xt_tr = pre.transform(Xv.iloc[tr_idx])

    cand, _ = build_candidate_space()
    cand_X = cand.reindex(columns=comp_cols, fill_value=0.0)
    pred_c = m.predict(cand_X)

    Xt_cal = pre.transform(Xv.iloc[cal_idx])
    Xt_cand = pre.transform(cand_X)
    sig_all = ensemble_sigma(Xt_tr, y.iloc[tr_idx].to_numpy(), np.vstack([Xt_cal, Xt_cand]), 42)
    sig_cal, sig_cand = sig_all[: len(cal_idx)], sig_all[len(cal_idx):]
    floor = max(np.percentile(sig_cal, 5), 1e-8)
    sig_cal = np.maximum(sig_cal, floor)
    sig_cand = np.maximum(sig_cand, floor)
    res = np.abs(y.iloc[cal_idx].to_numpy() - pred_cal)
    q = np.quantile(res / sig_cal, min(1.0, math.ceil((len(res) + 1) * NOMINAL) / len(res)), method="higher")

    train_fams = set(groups.iloc[tr_idx]) | set(groups.iloc[cal_idx])
    out = pd.DataFrame({
        "formula": cand["formula"], "family": cand["family"],
        "predicted_HV": pred_c,
        "lower_HV": pred_c - q * sig_cand,
        "upper_HV": pred_c + q * sig_cand,
        "interval_width": 2 * q * sig_cand,
        "family_in_training": [f in train_fams for f in cand["family"]],
    })
    out = out.sort_values("lower_HV", ascending=False).reset_index(drop=True)
    return out


# ---------------------------------------------------------------- figures
def panel_label(ax, letter):
    ax.text(-0.12, 1.06, f"({letter})", transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")


def fig_workflow():
    fig, ax = plt.subplots(figsize=(10.5, 3.4))
    ax.axis("off")
    steps = [
        ("Data ingestion", "Citrine MPEA dataset\n1545 records\nproperties, phase,\nprocessing metadata"),
        ("Descriptor\nengineering", "element fractions\nweighted atomic statistics\nentropy, size mismatch\nphase/process/test"),
        ("Validation design", "random vs alloy-family\ngrouped splits\n20 repeated seeds\nLOFO case study"),
        ("Model training", "Ridge, RF, ExtraTrees,\nHistGB, XGBoost,\nLightGBM, Voting\n2 descriptor variants"),
        ("XAI + conformal\nuncertainty", "SHAP attribution\nsplit-conformal intervals\ncalibration curves"),
        ("Screening &\ndesign guidance", "composition-only model\nconfidence-ranked\ncandidate alloys"),
    ]
    n = len(steps)
    colors = ["#DBEAFE", "#DCFCE7", "#FEF3C7", "#F3E8FF", "#CFFAFE", "#FEE2E2"]
    w, gap = 0.145, 0.026
    x0 = (1 - (n * w + (n - 1) * gap)) / 2
    for i, ((title, body), color) in enumerate(zip(steps, colors)):
        x = x0 + i * (w + gap)
        ax.add_patch(plt.Rectangle((x, 0.18), w, 0.62, facecolor=color, edgecolor="#334155", linewidth=1.0, transform=ax.transAxes))
        ax.text(x + w / 2, 0.72, title, transform=ax.transAxes, ha="center", va="center", fontsize=8.6, fontweight="bold", color="#0F172A")
        ax.text(x + w / 2, 0.42, body, transform=ax.transAxes, ha="center", va="center", fontsize=6.9, color="#1E293B")
        if i < n - 1:
            ax.annotate("", xy=(x + w + gap - 0.004, 0.49), xytext=(x + w + 0.004, 0.49),
                        xycoords=ax.transAxes, textcoords=ax.transAxes,
                        arrowprops=dict(arrowstyle="-|>", color="#334155", lw=1.4))
    ax.text(0.5, 0.045, "Design principle: evaluate accuracy, explanations, and uncertainty under alloy-family distribution shift, not only random splits.",
            transform=ax.transAxes, ha="center", fontsize=8.4, style="italic", color="#334155")
    fig.savefig(FIGS_DIR / "fig1_workflow.png")
    plt.close(fig)


def fig_validation_concept():
    rng = np.random.default_rng(3)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    centers = [(0.22, 0.7), (0.5, 0.32), (0.75, 0.72), (0.42, 0.78), (0.8, 0.3), (0.18, 0.28)]
    fams = []
    for cx, cy in centers:
        pts = rng.normal([cx, cy], 0.045, size=(9, 2))
        fams.append(pts)
    for ax, mode in zip(axes, ["random", "grouped"]):
        for fi, pts in enumerate(fams):
            if mode == "random":
                mask = rng.random(len(pts)) < 0.7
            else:
                mask = np.ones(len(pts), bool) if fi not in (1, 4) else np.zeros(len(pts), bool)
            ax.scatter(pts[mask, 0], pts[mask, 1], c=C_BLUE, s=26, label="Train" if fi == 0 else None, zorder=3)
            ax.scatter(pts[~mask, 0], pts[~mask, 1], c=C_ORANGE, s=30, marker="s", label="Test" if fi == 0 else None, zorder=3)
            circ = plt.Circle(pts.mean(axis=0), 0.11, fill=False, ls="--", color=C_GREY, lw=0.9)
            ax.add_patch(circ)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("Descriptor space (schematic)")
        ax.set_title("Random split: families leak across sets" if mode == "random" else "Grouped split: whole families held out")
        ax.legend(loc="lower right")
    panel_label(axes[0], "a")
    panel_label(axes[1], "b")
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig2_validation_concept.png")
    plt.close(fig)


def fig_dataset(raw, groups_all):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    letters = "abcdef"
    for i, (tname, (tcol, xlabel)) in enumerate(TARGETS.items()):
        ax = axes.ravel()[i]
        vals = clean_numeric(raw[tcol]).dropna()
        ax.hist(vals, bins=36, color=C_BLUE, alpha=0.85, edgecolor="white", linewidth=0.3)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Records")
        ax.set_title(f"{TARGET_TITLES[tname]} (n = {len(vals)})")
        panel_label(ax, letters[i])
    # family sizes
    ax = axes.ravel()[4]
    counts = groups_all.value_counts()
    ax.hist(counts.values, bins=np.logspace(0, np.log10(counts.max()), 24), color=C_GREEN, alpha=0.85, edgecolor="white", linewidth=0.3)
    ax.set_xscale("log")
    ax.set_xlabel("Records per alloy family")
    ax.set_ylabel("Families")
    ax.set_title(f"Family-size distribution ({counts.size} families)")
    panel_label(ax, "e")
    # top families
    ax = axes.ravel()[5]
    top = counts.head(10)[::-1]
    ax.barh(np.arange(len(top)), top.values, color=C_ORANGE, alpha=0.9)
    ax.set_yticks(np.arange(len(top)))
    ax.set_yticklabels([f.replace("-", "–") for f in top.index], fontsize=7)
    ax.set_xlabel("Records")
    ax.set_title("Largest alloy families")
    panel_label(ax, "f")
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig3_dataset_overview.png")
    plt.close(fig)


def fig_performance(summary):
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.4), sharey=True)
    letters = "abcd"
    order = list(TARGETS)
    for i, tname in enumerate(order):
        ax = axes[i]
        sub = summary[summary["target"] == tname]
        xs = np.arange(2)
        width = 0.38
        for j, (variant, color) in enumerate([("composition", C_SKY), ("full", C_BLUE)]):
            vals, errs = [], []
            for scheme in ["random_split", "grouped_family_split"]:
                s2 = sub[(sub["variant"] == variant) & (sub["validation"] == scheme)]
                best = s2.sort_values("rmse_mean").iloc[0]
                vals.append(best["r2_mean"])
                errs.append(best["r2_std"])
            ax.bar(xs + (j - 0.5) * width, vals, width * 0.92, yerr=errs, capsize=3,
                   color=color, alpha=0.92, label=f"{variant} descriptors", error_kw=dict(lw=0.9))
        ax.set_xticks(xs)
        ax.set_xticklabels(["Random", "Grouped"])
        ax.set_title(TARGET_TITLES[tname])
        ax.axhline(0, color="black", lw=0.7)
        if i == 0:
            ax.set_ylabel(r"Best mean $R^2$ (20 splits)")
            ax.legend(loc="upper right", fontsize=7.5)
        panel_label(ax, letters[i])
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig4_performance.png")
    plt.close(fig)


def fig_parity(details):
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.4))
    letters = "abcd"
    for i, tname in enumerate(TARGETS):
        ax = axes[i]
        det = details[tname]
        lim_lo = min(det["actual"].min(), det["predicted"].min())
        lim_hi = max(det["actual"].max(), det["predicted"].max())
        pad = 0.05 * (lim_hi - lim_lo)
        ax.plot([lim_lo - pad, lim_hi + pad], [lim_lo - pad, lim_hi + pad], color=C_RED, lw=1.1, zorder=2)
        ax.scatter(det["actual"], det["predicted"], s=14, c=C_BLUE, alpha=0.55, linewidths=0, zorder=3)
        r2 = r2_score(det["actual"], det["predicted"])
        rmse = math.sqrt(mean_squared_error(det["actual"], det["predicted"]))
        ax.text(0.04, 0.94, f"$R^2$ = {r2:.2f}\nRMSE = {rmse:.0f}", transform=ax.transAxes, va="top", fontsize=8)
        ax.set_xlabel(f"Measured {TARGETS[tname][1]}")
        ax.set_ylabel(f"Predicted")
        ax.set_title(TARGET_TITLES[tname] + " (grouped held-out)")
        panel_label(ax, letters[i])
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig5_parity_grid.png")
    plt.close(fig)


def fig_lofo(lofo_tables):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, tname, letter in [(axes[0], "HV", "a"), (axes[1], "YS_MPa", "b")]:
        tab = lofo_tables[tname].sort_values("rmse")
        ypos = np.arange(len(tab))
        ax.barh(ypos, tab["rmse"], color=C_BLUE, alpha=0.9)
        ax.set_yticks(ypos)
        ax.set_yticklabels([f"{f.replace('-', chr(0x2013))}  (n={n})" for f, n in zip(tab["family"], tab["n_records"])], fontsize=7)
        ax.set_xlabel(f"LOFO RMSE ({TARGETS[tname][1].split('(')[-1].rstrip(')')})")
        ax.set_title(f"{TARGET_TITLES[tname]}: leave-one-family-out")
        med = tab["rmse"].median()
        ax.axvline(med, color=C_RED, lw=1, ls="--")
        panel_label(ax, letter)
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig6_lofo.png")
    plt.close(fig)


def fig_shap_grid(shap_tables):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.5))
    letters = "abcd"
    for i, tname in enumerate(TARGETS):
        ax = axes.ravel()[i]
        tab = shap_tables[tname].head(12)[::-1]
        ax.barh(np.arange(len(tab)), tab["mean_abs_shap"], color=C_BLUE, alpha=0.9)
        ax.set_yticks(np.arange(len(tab)))
        ax.set_yticklabels(tab["feature"], fontsize=7.5, family="monospace")
        ax.set_xlabel("Mean |SHAP value|")
        ax.set_title(TARGET_TITLES[tname])
        panel_label(ax, letters[i])
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig7_shap_grid.png")
    plt.close(fig)


def fig_calibration(curve_tables):
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.3), sharey=True)
    letters = "abcd"
    for i, tname in enumerate(TARGETS):
        ax = axes[i]
        tab = curve_tables[tname]
        ax.plot([0.45, 1.0], [0.45, 1.0], color=C_GREY, lw=1, ls="--", label="Ideal")
        g = tab.groupby("nominal").agg(
            cs=("coverage_standard", "mean"), cs_sd=("coverage_standard", "std"),
            cn=("coverage_normalized", "mean"), cn_sd=("coverage_normalized", "std"),
        ).reset_index()
        ax.errorbar(g["nominal"], g["cs"], yerr=g["cs_sd"], marker="o", ms=4, lw=1.2, capsize=2.5, color=C_BLUE, label="Standard conformal")
        ax.errorbar(g["nominal"], g["cn"], yerr=g["cn_sd"], marker="s", ms=4, lw=1.2, capsize=2.5, color=C_ORANGE, label="Normalized conformal")
        ax.set_xlabel("Nominal coverage")
        if i == 0:
            ax.set_ylabel("Empirical coverage")
            ax.legend(fontsize=7.2, loc="upper left")
        ax.set_title(TARGET_TITLES[tname])
        ax.set_xlim(0.45, 1.0)
        ax.set_ylim(0.35, 1.02)
        panel_label(ax, letters[i])
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig8_calibration.png")
    plt.close(fig)


def fig_intervals(interval_details):
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5))
    letters = "abcd"
    for i, tname in enumerate(TARGETS):
        ax = axes.ravel()[i]
        det = interval_details[tname]
        det = det.sort_values("predicted").reset_index(drop=True)
        if len(det) > 90:
            det = det.iloc[np.linspace(0, len(det) - 1, 90).astype(int)]
        xs = np.arange(len(det))
        ax.fill_between(xs, det["lower"], det["upper"], color=C_SKY, alpha=0.45, label="90% conformal interval")
        ax.plot(xs, det["predicted"], color=C_BLUE, lw=1.2, label="Prediction")
        ax.scatter(xs, det["actual"], s=10, color=C_RED, zorder=3, label="Measured")
        ax.set_xlabel("Held-out sample (sorted by prediction)")
        ax.set_ylabel(TARGETS[tname][1])
        ax.set_title(TARGET_TITLES[tname])
        if i == 0:
            ax.legend(fontsize=7.2, loc="upper left")
        panel_label(ax, letters[i])
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig9_intervals.png")
    plt.close(fig)


def fig_screening(scr):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    ax = axes[0]
    seen = scr[scr["family_in_training"]]
    novel = scr[~scr["family_in_training"]]
    ax.scatter(seen["predicted_HV"], seen["interval_width"], s=9, c=C_GREY, alpha=0.45, label="Family in training data", linewidths=0)
    ax.scatter(novel["predicted_HV"], novel["interval_width"], s=11, c=C_ORANGE, alpha=0.65, label="Unseen family", linewidths=0)
    top = scr.head(12)
    ax.scatter(top["predicted_HV"], top["interval_width"], s=34, facecolor="none", edgecolor=C_RED, linewidths=1.2, label="Top-12 by lower bound")
    ax.set_xlabel("Predicted hardness (HV)")
    ax.set_ylabel("90% interval width (HV)")
    ax.set_title("Composition-only conformal screening")
    ax.legend(fontsize=7.2)
    panel_label(ax, "a")

    ax = axes[1]
    top = scr.head(12)[::-1]
    ypos = np.arange(len(top))
    ax.errorbar(top["predicted_HV"], ypos,
                xerr=[top["predicted_HV"] - top["lower_HV"], top["upper_HV"] - top["predicted_HV"]],
                fmt="o", ms=4.5, color=C_BLUE, ecolor=C_SKY, elinewidth=2.2, capsize=3)
    ax.set_yticks(ypos)
    ax.set_yticklabels(top["formula"], fontsize=7)
    ax.set_xlabel("Predicted hardness with 90% interval (HV)")
    ax.set_title("Confidence-ranked candidates")
    panel_label(ax, "b")
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig10_screening.png")
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    raw = pd.read_csv(RAW_DATA)
    X_all, groups_all, comp_cols, full_cols = build_feature_frame(raw)
    print(f"Features: {len(comp_cols)} composition-only, {len(full_cols)} full", flush=True)

    # fig_workflow()  # disabled: fig1_workflow.png is a curated designer image, not auto-generated
    fig_validation_concept()
    fig_dataset(raw, groups_all)

    # ---- repeated validation (cached if already computed)
    val_path = TABLES_DIR / "validation_repeats.csv"
    if val_path.exists() and len(pd.read_csv(val_path)) >= 4 * 2 * 2 * N_REPEATS * 7 - 10:
        validation = pd.read_csv(val_path)
        print("Validation stage loaded from cache", flush=True)
    else:
        all_val = []
        for tname, X, y, g in target_frames(raw, X_all, groups_all):
            print(f"Validation: {tname} (n={len(y)}, families={g.nunique()})", flush=True)
            all_val.append(run_validation(X, y, g, comp_cols, full_cols, tname))
        validation = pd.concat(all_val, ignore_index=True)
        validation.to_csv(val_path, index=False)
    summary = (
        validation.groupby(["target", "variant", "validation", "model"], as_index=False)
        .agg(r2_mean=("r2", "mean"), r2_std=("r2", "std"), rmse_mean=("rmse", "mean"),
             rmse_std=("rmse", "std"), mae_mean=("mae", "mean"), mae_std=("mae", "std"))
    )
    summary.to_csv(TABLES_DIR / "model_performance_summary.csv", index=False)
    fig_performance(summary)
    print("Validation stage complete", flush=True)

    # best grouped models per target/variant
    best = {}
    for tname in TARGETS:
        for variant in ["composition", "full"]:
            sub = summary[(summary["target"] == tname) & (summary["variant"] == variant)
                          & (summary["validation"] == "grouped_family_split") & (summary["model"] != "Ridge")]
            best[(tname, variant)] = sub.sort_values("rmse_mean").iloc[0]["model"]
    json.dump({f"{k[0]}|{k[1]}": v for k, v in best.items()}, open(TABLES_DIR / "best_models.json", "w"), indent=2)

    # ---- conformal + intervals + parity + SHAP + LOFO
    curve_tables, interval_details, parity_details, shap_tables, lofo_tables = {}, {}, {}, {}, {}
    conf_summary_rows, lofo_all = [], []
    for tname, X, y, g in target_frames(raw, X_all, groups_all):
        variant = "full"
        cols = full_cols
        mname = best[(tname, variant)]
        model = make_models(X[cols], random_state=2026)[mname]
        print(f"Conformal/SHAP/LOFO: {tname} using {mname}", flush=True)

        # conformal over 10 repeats
        curves, details = [], None
        for seed in range(300, 310):
            res = conformal_run(X[cols], y, g, model, seed)
            for c in res["curves"]:
                curves.append({"target": tname, "seed": seed, **c})
            if details is None:
                details = res["test_detail"]
        ct = pd.DataFrame(curves)
        curve_tables[tname] = ct
        interval_details[tname] = details
        at90 = ct[np.isclose(ct["nominal"], NOMINAL)]
        conf_summary_rows.append({
            "target": tname, "model": mname,
            "coverage_std_mean": at90["coverage_standard"].mean(), "coverage_std_sd": at90["coverage_standard"].std(),
            "width_std_mean": at90["width_standard"].mean(),
            "coverage_nrm_mean": at90["coverage_normalized"].mean(), "coverage_nrm_sd": at90["coverage_normalized"].std(),
            "width_nrm_mean": at90["width_normalized"].mean(),
        })

        # fixed grouped split for parity + SHAP
        gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=2026)
        tr, te = next(gss.split(X[cols], y, g))
        m = clone(model)
        m.fit(X[cols].iloc[tr], y.iloc[tr])
        pred = m.predict(X[cols].iloc[te])
        parity_details[tname] = pd.DataFrame({"actual": y.iloc[te].to_numpy(), "predicted": pred})
        dump(m, EXPERIMENTS_DIR / f"{tname}_{mname}_full.joblib")

        pre = m.named_steps["preprocessor"]
        reg = m.named_steps["model"]
        if isinstance(reg, VotingRegressor):
            reg = reg.named_estimators_["lgbm"]
        Xt = pre.transform(X[cols].iloc[te])
        names = pre.get_feature_names_out()
        Xs = Xt[: min(300, Xt.shape[0])]
        try:
            expl = shap.TreeExplainer(reg)
            sv = expl.shap_values(Xs)
        except Exception as exc:  # xgboost/shap loader incompatibilities
            print(f"  TreeExplainer failed ({exc}); using xgboost pred_contribs", flush=True)
            import xgboost as xgb_mod
            contribs = reg.get_booster().predict(xgb_mod.DMatrix(np.asarray(Xs, dtype=np.float32)), pred_contribs=True)
            sv = contribs[:, :-1]
        shap_tables[tname] = (
            pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(sv).mean(axis=0)})
            .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        )
        shap_tables[tname].to_csv(TABLES_DIR / f"shap_{tname}.csv", index=False)

        # LOFO
        lofo_tab, _ = lofo_study(X[cols], y, g, model, tname)
        lofo_tables[tname] = lofo_tab
        lofo_all.append(lofo_tab)

    pd.DataFrame(conf_summary_rows).to_csv(TABLES_DIR / "conformal_summary.csv", index=False)
    pd.concat([ct.assign(target=t) for t, ct in curve_tables.items()]).to_csv(TABLES_DIR / "conformal_curves.csv", index=False)
    pd.concat(lofo_all, ignore_index=True).to_csv(TABLES_DIR / "lofo_results.csv", index=False)
    fig_calibration(curve_tables)
    fig_intervals(interval_details)
    fig_parity(parity_details)
    fig_shap_grid(shap_tables)
    fig_lofo(lofo_tables)
    print("Conformal/SHAP/LOFO stage complete", flush=True)

    # ---- screening (hardness, composition-only)
    for tname, X, y, g in target_frames(raw, X_all, groups_all):
        if tname != "HV":
            continue
        mname = best[("HV", "composition")]
        model = make_models(X[comp_cols], random_state=7)[mname]
        scr = screening_study(X, y, g, comp_cols, model)
        scr.to_csv(TABLES_DIR / "screening_candidates.csv", index=False)
        fig_screening(scr)
        print(f"Screening complete using {mname}: {len(scr)} candidates", flush=True)

    # dataset table
    rows = []
    for tname, X, y, g in target_frames(raw, X_all, groups_all):
        rows.append({"target": tname, "n_records": len(y), "n_families": g.nunique(),
                     "median": float(y.median()), "iqr_lo": float(y.quantile(0.25)), "iqr_hi": float(y.quantile(0.75))})
    pd.DataFrame(rows).to_csv(TABLES_DIR / "dataset_summary.csv", index=False)

    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
