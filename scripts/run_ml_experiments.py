from __future__ import annotations

import math
import re
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from joblib import dump
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor, VotingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
RAW_DATA = ROOT / "data" / "raw" / "MPEA_dataset.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
FIGURES_DIR = ROOT / "figures"
TABLES_DIR = ROOT / "tables"
EXPERIMENTS_DIR = ROOT / "experiments"

for directory in [PROCESSED_DIR, FIGURES_DIR, TABLES_DIR, EXPERIMENTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


# Atomic-property table for all elements appearing in the Citrine MPEA dataset.
# Values are approximate standard tabulated values; they are used as descriptors,
# not as experimental measurements from the target dataset.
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
    "HV": "PROPERTY: HV",
    "YS_MPa": "PROPERTY: YS (MPa)",
    "UTS_MPa": "PROPERTY: UTS (MPa)",
    "Elongation_pct": "PROPERTY: Elongation (%)",
}


def parse_formula(formula: str) -> dict[str, float]:
    tokens = re.findall(r"([A-Z][a-z]?)([0-9]*\.?[0-9]*)", str(formula))
    amounts: dict[str, float] = {}
    for element, amount_text in tokens:
        amount = float(amount_text) if amount_text else 1.0
        amounts[element] = amounts.get(element, 0.0) + amount
    total = sum(amounts.values())
    if total <= 0:
        return {}
    return {element: amount / total for element, amount in amounts.items()}


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    return float(np.sum(values * weights))


def weighted_std(values: np.ndarray, weights: np.ndarray) -> float:
    mean = weighted_mean(values, weights)
    return float(np.sqrt(np.sum(weights * (values - mean) ** 2)))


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


def build_feature_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    rows: list[dict[str, object]] = []
    groups: list[str] = []
    elements = sorted(ELEMENT_PROPS)
    prop_names = ["Z", "weight", "radius", "en", "tm", "density", "group", "period", "vec"]

    for _, record in df.iterrows():
        fractions = parse_formula(record["FORMULA"])
        row: dict[str, object] = {}
        for element in elements:
            row[f"frac_{element}"] = fractions.get(element, 0.0)

        used_elements = [el for el, frac in fractions.items() if frac > 0 and el in ELEMENT_PROPS]
        groups.append("-".join(sorted(used_elements)))

        if used_elements:
            weights = np.array([fractions[el] for el in used_elements], dtype=float)
            weights = weights / weights.sum()
            row["n_elements"] = len(used_elements)
            row["max_fraction"] = float(np.max(weights))
            row["min_fraction"] = float(np.min(weights))
            row["fraction_range"] = row["max_fraction"] - row["min_fraction"]
            row["config_entropy_R"] = float(-np.sum(weights * np.log(weights)))
            row["equiatomic_deviation"] = float(np.sum(np.abs(weights - (1.0 / len(weights)))))

            radii = np.array([ELEMENT_PROPS[el]["radius"] for el in used_elements], dtype=float)
            r_mean = weighted_mean(radii, weights)
            row["atomic_size_mismatch_pct"] = float(100.0 * np.sqrt(np.sum(weights * (1.0 - radii / r_mean) ** 2)))

            for prop in prop_names:
                values = np.array([ELEMENT_PROPS[el][prop] for el in used_elements], dtype=float)
                row[f"{prop}_mean"] = weighted_mean(values, weights)
                row[f"{prop}_std"] = weighted_std(values, weights)
                row[f"{prop}_range"] = float(np.max(values) - np.min(values))
        else:
            row["n_elements"] = np.nan
            row["max_fraction"] = np.nan
            row["min_fraction"] = np.nan
            row["fraction_range"] = np.nan
            row["config_entropy_R"] = np.nan
            row["equiatomic_deviation"] = np.nan
            row["atomic_size_mismatch_pct"] = np.nan
            for prop in prop_names:
                row[f"{prop}_mean"] = np.nan
                row[f"{prop}_std"] = np.nan
                row[f"{prop}_range"] = np.nan

        row.update(phase_flags(record.get("PROPERTY: Microstructure", "")))
        row["microstructure"] = str(record.get("PROPERTY: Microstructure", "missing")).strip() or "missing"
        row["phase_label"] = str(record.get("PROPERTY: BCC/FCC/other", "missing")).strip() or "missing"
        row["processing_method"] = str(record.get("PROPERTY: Processing method", "missing")).strip() or "missing"
        row["test_type"] = str(record.get("PROPERTY: Type of test", "missing")).strip() or "missing"

        row["grain_size_um"] = clean_numeric(pd.Series([record.get("PROPERTY: grain size ($\\mu$m)")])).iloc[0]
        row["test_temperature_C"] = clean_numeric(pd.Series([record.get("PROPERTY: Test temperature ($^\\circ$C)")])).iloc[0]
        row["calculated_density_g_cm3"] = clean_numeric(pd.Series([record.get("PROPERTY: Calculated Density (g/cm$^3$)")])).iloc[0]
        row["calculated_young_modulus_GPa"] = clean_numeric(pd.Series([record.get("PROPERTY: Calculated Young modulus (GPa)")])).iloc[0]
        rows.append(row)

    return pd.DataFrame(rows), pd.Series(groups, name="alloy_family")


def build_preprocessor(X: pd.DataFrame, scale_numeric: bool) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [col for col in X.columns if col not in numeric_cols]

    if scale_numeric:
        numeric_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
    else:
        numeric_pipeline = Pipeline([("imputer", SimpleImputer(strategy="median"))])

    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False, min_frequency=2)),
        ]
    )

    return ColumnTransformer(
        [
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def model_specs(random_state: int) -> dict[str, Pipeline]:
    tree_models = {
        "RandomForest": RandomForestRegressor(
            n_estimators=250,
            min_samples_leaf=2,
            max_features="sqrt",
            n_jobs=-1,
            random_state=random_state,
        ),
        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=250,
            min_samples_leaf=2,
            max_features="sqrt",
            n_jobs=-1,
            random_state=random_state,
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=350,
            learning_rate=0.04,
            l2_regularization=0.05,
            random_state=random_state,
        ),
    }
    voting = VotingRegressor(
        estimators=[
            ("rf", clone(tree_models["RandomForest"])),
            ("et", clone(tree_models["ExtraTrees"])),
            ("hgb", clone(tree_models["HistGradientBoosting"])),
        ],
        n_jobs=-1,
    )
    return {
        "Ridge": Pipeline([("preprocessor", build_preprocessor_placeholder(True)), ("model", Ridge(alpha=5.0))]),
        "RandomForest": Pipeline([("preprocessor", build_preprocessor_placeholder(False)), ("model", tree_models["RandomForest"])]),
        "ExtraTrees": Pipeline([("preprocessor", build_preprocessor_placeholder(False)), ("model", tree_models["ExtraTrees"])]),
        "HistGradientBoosting": Pipeline([("preprocessor", build_preprocessor_placeholder(False)), ("model", tree_models["HistGradientBoosting"])]),
        "VotingEnsemble": Pipeline([("preprocessor", build_preprocessor_placeholder(False)), ("model", voting)]),
    }


def build_preprocessor_placeholder(scale_numeric: bool) -> str:
    # Replaced after target-specific X columns are known.
    return f"PREPROCESSOR_SCALE_{int(scale_numeric)}"


def instantiate_models(X: pd.DataFrame, random_state: int) -> dict[str, Pipeline]:
    specs = model_specs(random_state)
    instantiated = {}
    for name, pipeline in specs.items():
        scale_numeric = pipeline.steps[0][1] == "PREPROCESSOR_SCALE_1"
        instantiated[name] = Pipeline(
            [
                ("preprocessor", build_preprocessor(X, scale_numeric=scale_numeric)),
                ("model", pipeline.steps[1][1]),
            ]
        )
    return instantiated


def evaluate_split(model: Pipeline, X_train, X_test, y_train, y_test) -> dict[str, float]:
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    return {
        "r2": r2_score(y_test, pred),
        "rmse": math.sqrt(mean_squared_error(y_test, pred)),
        "mae": mean_absolute_error(y_test, pred),
    }


def run_validation(X: pd.DataFrame, y: pd.Series, groups: pd.Series, target_name: str, repeats: int = 8) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for seed in range(100, 100 + repeats):
        models = instantiate_models(X, random_state=seed)

        X_train, X_test, y_train, y_test, _, _ = train_test_split(
            X,
            y,
            groups,
            test_size=0.25,
            random_state=seed,
        )
        for model_name, model in models.items():
            scores = evaluate_split(clone(model), X_train, X_test, y_train, y_test)
            records.append({"target": target_name, "validation": "random_split", "repeat": seed, "model": model_name, **scores})

        splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
        train_idx, test_idx = next(splitter.split(X, y, groups))
        X_train_g, X_test_g = X.iloc[train_idx], X.iloc[test_idx]
        y_train_g, y_test_g = y.iloc[train_idx], y.iloc[test_idx]
        for model_name, model in models.items():
            scores = evaluate_split(clone(model), X_train_g, X_test_g, y_train_g, y_test_g)
            records.append({"target": target_name, "validation": "grouped_family_split", "repeat": seed, "model": model_name, **scores})

    return pd.DataFrame(records)


def summarize_metrics(results: pd.DataFrame) -> pd.DataFrame:
    summary = (
        results.groupby(["target", "validation", "model"], as_index=False)
        .agg(
            r2_mean=("r2", "mean"),
            r2_std=("r2", "std"),
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
        )
        .sort_values(["target", "validation", "rmse_mean"])
    )
    return summary


def save_markdown_table(df: pd.DataFrame, path: Path) -> None:
    path.write_text(df.to_markdown(index=False), encoding="utf-8")


def plot_dataset_summary(df: pd.DataFrame) -> None:
    counts = []
    for target_name, col in TARGETS.items():
        series = clean_numeric(df[col])
        counts.append({"target": target_name, "available_records": int(series.notna().sum())})
    summary = pd.DataFrame(counts)
    summary.to_csv(TABLES_DIR / "dataset_target_counts.csv", index=False)

    plt.figure(figsize=(7, 4))
    sns.barplot(data=summary, x="target", y="available_records", color="#4C78A8")
    plt.ylabel("Available records")
    plt.xlabel("Target")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "dataset_target_counts.png", dpi=300)
    plt.close()

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, (target_name, col) in zip(axes.ravel(), TARGETS.items()):
        values = clean_numeric(df[col]).dropna()
        sns.histplot(values, bins=30, ax=ax, color="#4C78A8")
        ax.set_title(target_name)
        ax.set_xlabel(col)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "target_distributions.png", dpi=300)
    plt.close()


def plot_performance(summary: pd.DataFrame) -> None:
    for target in summary["target"].unique():
        subset = summary[summary["target"] == target].copy()
        plt.figure(figsize=(10, 5))
        sns.barplot(data=subset, x="model", y="r2_mean", hue="validation")
        plt.axhline(0, color="black", linewidth=0.8)
        plt.xticks(rotation=30, ha="right")
        plt.ylabel("Mean R2")
        plt.title(f"{target}: random vs grouped validation")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / f"performance_{target}.png", dpi=300)
        plt.close()


def train_final_explainable_model(X: pd.DataFrame, y: pd.Series, groups: pd.Series, target_name: str, model_name: str) -> tuple[Pipeline, pd.DataFrame, pd.Series, np.ndarray]:
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=2026)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    model = instantiate_models(X, random_state=2026)[model_name]
    model.fit(X.iloc[train_idx], y.iloc[train_idx])
    pred = model.predict(X.iloc[test_idx])

    diagnostics = pd.DataFrame(
        {
            "formula": X.iloc[test_idx].index.map(str),
            "actual": y.iloc[test_idx].to_numpy(),
            "predicted": pred,
            "alloy_family": groups.iloc[test_idx].to_numpy(),
        }
    )
    diagnostics.to_csv(TABLES_DIR / f"heldout_predictions_{target_name}.csv", index=False)

    plt.figure(figsize=(5, 5))
    sns.scatterplot(x=diagnostics["actual"], y=diagnostics["predicted"], color="#4C78A8", s=28)
    min_val = float(np.nanmin([diagnostics["actual"].min(), diagnostics["predicted"].min()]))
    max_val = float(np.nanmax([diagnostics["actual"].max(), diagnostics["predicted"].max()]))
    plt.plot([min_val, max_val], [min_val, max_val], color="#E45756", linewidth=1.5)
    plt.xlabel("Measured")
    plt.ylabel("Predicted")
    plt.title(f"{target_name}: grouped held-out predictions")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"predicted_vs_actual_{target_name}.png", dpi=300)
    plt.close()

    return model, X.iloc[test_idx], y.iloc[test_idx], pred


def explain_tree_model(model: Pipeline, X_test: pd.DataFrame, target_name: str) -> pd.DataFrame:
    preprocessor = model.named_steps["preprocessor"]
    regressor = model.named_steps["model"]
    feature_names = preprocessor.get_feature_names_out()
    X_trans = preprocessor.transform(X_test)
    sample_size = min(250, X_trans.shape[0])
    X_sample = X_trans[:sample_size]

    if isinstance(regressor, VotingRegressor):
        regressor = regressor.named_estimators_["et"]

    explainer = shap.TreeExplainer(regressor)
    shap_values = explainer.shap_values(X_sample)
    mean_abs = np.abs(shap_values).mean(axis=0)
    feature_table = (
        pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .head(30)
    )
    feature_table.to_csv(TABLES_DIR / f"top_shap_features_{target_name}.csv", index=False)

    plt.figure(figsize=(8, 6))
    shap.summary_plot(shap_values, X_sample, feature_names=feature_names, max_display=20, show=False, plot_type="bar")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"shap_bar_{target_name}.png", dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8, 6))
    shap.summary_plot(shap_values, X_sample, feature_names=feature_names, max_display=20, show=False)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"shap_beeswarm_{target_name}.png", dpi=300, bbox_inches="tight")
    plt.close()
    return feature_table


def uncertainty_from_trees(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, target_name: str) -> dict[str, float]:
    preprocessor = model.named_steps["preprocessor"]
    regressor = model.named_steps["model"]
    if isinstance(regressor, VotingRegressor):
        regressor = regressor.named_estimators_["et"]
    if not hasattr(regressor, "estimators_"):
        return {}

    X_trans = preprocessor.transform(X_test)
    tree_preds = np.vstack([tree.predict(X_trans) for tree in regressor.estimators_])
    lower = np.percentile(tree_preds, 5, axis=0)
    upper = np.percentile(tree_preds, 95, axis=0)
    center = np.mean(tree_preds, axis=0)
    y_true = y_test.to_numpy()
    covered = ((y_true >= lower) & (y_true <= upper)).mean()
    width = np.mean(upper - lower)

    out = pd.DataFrame({"actual": y_true, "predicted": center, "lower_p05": lower, "upper_p95": upper, "interval_width": upper - lower})
    out.to_csv(TABLES_DIR / f"uncertainty_intervals_{target_name}.csv", index=False)

    order = np.argsort(center)[: min(80, len(center))]
    plt.figure(figsize=(10, 5))
    plt.errorbar(
        np.arange(len(order)),
        center[order],
        yerr=[center[order] - lower[order], upper[order] - center[order]],
        fmt="o",
        markersize=3,
        color="#4C78A8",
        ecolor="#72B7B2",
        elinewidth=0.8,
        capsize=1.5,
    )
    plt.scatter(np.arange(len(order)), y_true[order], s=14, color="#E45756", label="Measured")
    plt.ylabel(target_name)
    plt.xlabel("Grouped held-out sample index, sorted by prediction")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"uncertainty_intervals_{target_name}.png", dpi=300)
    plt.close()

    return {
        "target": target_name,
        "interval": "tree_5_95_percentile",
        "coverage": float(covered),
        "mean_interval_width": float(width),
        "n_test": int(len(y_true)),
    }


def main() -> None:
    if not RAW_DATA.exists():
        raise FileNotFoundError(f"Missing dataset: {RAW_DATA}")

    raw = pd.read_csv(RAW_DATA)
    plot_dataset_summary(raw)

    X_all, groups_all = build_feature_frame(raw)
    X_all.index = raw["FORMULA"].astype(str)
    processed = pd.concat([raw[["FORMULA", "REFERENCE: doi", "REFERENCE: year"]], X_all.reset_index(drop=True), groups_all], axis=1)
    processed.to_csv(PROCESSED_DIR / "mpea_features.csv", index=False)

    all_validation = []
    dataset_rows = []
    for target_name, target_col in TARGETS.items():
        y_full = clean_numeric(raw[target_col])
        mask = y_full.notna()
        X = X_all.loc[mask.to_numpy()].copy()
        y = y_full.loc[mask].astype(float)
        groups = groups_all.loc[mask].fillna("unknown")
        valid_groups = int(groups.nunique())
        dataset_rows.append({"target": target_name, "n_records": int(mask.sum()), "n_alloy_families": valid_groups})
        if mask.sum() < 80 or valid_groups < 10:
            continue
        all_validation.append(run_validation(X, y, groups, target_name=target_name, repeats=8))

    dataset_summary = pd.DataFrame(dataset_rows)
    dataset_summary.to_csv(TABLES_DIR / "dataset_summary.csv", index=False)
    save_markdown_table(dataset_summary, TABLES_DIR / "dataset_summary.md")

    validation = pd.concat(all_validation, ignore_index=True)
    validation.to_csv(TABLES_DIR / "validation_repeats.csv", index=False)
    summary = summarize_metrics(validation)
    summary.to_csv(TABLES_DIR / "model_performance_summary.csv", index=False)
    save_markdown_table(summary.round(4), TABLES_DIR / "model_performance_summary.md")
    plot_performance(summary)

    uncertainty_records = []
    for target_name, target_col in TARGETS.items():
        y_full = clean_numeric(raw[target_col])
        mask = y_full.notna()
        X = X_all.loc[mask.to_numpy()].copy()
        y = y_full.loc[mask].astype(float)
        groups = groups_all.loc[mask].fillna("unknown")
        if mask.sum() < 80 or groups.nunique() < 10:
            continue

        target_summary = summary[(summary["target"] == target_name) & (summary["validation"] == "grouped_family_split")]
        explainable_candidates = target_summary[target_summary["model"].isin(["RandomForest", "ExtraTrees", "VotingEnsemble"])]
        selected_model = explainable_candidates.sort_values("rmse_mean").iloc[0]["model"]
        model, X_test, y_test, _ = train_final_explainable_model(X, y, groups, target_name, selected_model)
        dump(model, EXPERIMENTS_DIR / f"{target_name}_{selected_model}.joblib")
        explain_tree_model(model, X_test, target_name)
        rec = uncertainty_from_trees(model, X_test, y_test, target_name)
        if rec:
            rec["model"] = selected_model
            uncertainty_records.append(rec)

    uncertainty_summary = pd.DataFrame(uncertainty_records)
    uncertainty_summary.to_csv(TABLES_DIR / "uncertainty_summary.csv", index=False)
    if not uncertainty_summary.empty:
        save_markdown_table(uncertainty_summary.round(4), TABLES_DIR / "uncertainty_summary.md")

    print("Experiment completed")
    print(f"Rows: {len(raw)}")
    print(f"Outputs: {TABLES_DIR} and {FIGURES_DIR}")


if __name__ == "__main__":
    main()
