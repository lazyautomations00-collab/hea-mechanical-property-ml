"""Physics-informed descriptor ablation (v3).

Adds Miedema mixing enthalpy (dH_mix), the Yang-Zhang solid-solution parameter
Omega = T_m * dS_mix / |dH_mix|, and the atomic-size mismatch delta (already in
the composition set) as thermodynamic descriptors. Tests whether these
hand-crafted physics features improve grouped-family generalization over the
purely statistical composition descriptors, and draws a delta-Omega phase map
of the virtual screening candidates coloured by predicted hardness.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupShuffleSplit

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import run_ml_experiments_v2 as v2  # noqa: E402
import miedema as MI  # noqa: E402

ROOT = v2.ROOT
TABLES = ROOT / "tables" / "v3"
FIGS = v2.FIGS_DIR
TABLES.mkdir(parents=True, exist_ok=True)
R_GAS = 8.314
TARGETS = v2.TARGETS
TT = v2.TARGET_TITLES
N_SEEDS = 10


def physics_features(raw):
    rows = []
    for _, rec in raw.iterrows():
        fr = v2.parse_formula(rec["FORMULA"])
        els = [e for e in fr if e in v2.ELEMENT_PROPS and fr[e] > 0]
        if not els:
            rows.append({"hmix_kjmol": np.nan, "omega": np.nan})
            continue
        w = np.array([fr[e] for e in els])
        w = w / w.sum()
        c = {e: wi for e, wi in zip(els, w)}
        hmix = MI.enthalpy_of_mixing(c)  # kJ/mol
        s_r = -np.sum(w * np.log(w))       # dS/R
        tm = float(np.sum([c[e] * v2.ELEMENT_PROPS[e]["tm"] for e in els]))
        dS = s_r * R_GAS
        omega = (tm * dS) / (abs(hmix) * 1000.0) if abs(hmix) > 1e-6 else np.nan
        rows.append({"hmix_kjmol": hmix, "omega": min(omega, 100) if np.isfinite(omega) else np.nan})
    return pd.DataFrame(rows)


def ablation(raw, X_all, groups_all, comp_cols, phys):
    best = {k.split("|")[0]: v for k, v in
            json.load(open(ROOT / "tables" / "v2" / "best_models.json")).items()
            if k.endswith("|composition")}
    Xp = pd.concat([X_all.reset_index(drop=True), phys.reset_index(drop=True)], axis=1)
    phys_cols = comp_cols + ["hmix_kjmol", "omega"]
    rows = []
    for tname, _, y, g in v2.target_frames(raw, X_all, groups_all):
        mask = (v2.clean_numeric(raw[TARGETS[tname][0]]).notna()).to_numpy()
        Xt = Xp.loc[mask].reset_index(drop=True)
        mname = best[tname]
        for variant, cols in [("composition", comp_cols), ("composition+physics", phys_cols)]:
            r2s = []
            for seed in range(500, 500 + N_SEEDS):
                gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
                tr, te = next(gss.split(Xt[cols], y, g))
                m = clone(v2.make_models(Xt[cols], random_state=seed)[mname])
                m.fit(Xt[cols].iloc[tr], y.iloc[tr])
                r2s.append(v2.r2_score(y.iloc[te], m.predict(Xt[cols].iloc[te]))
                           if hasattr(v2, "r2_score") else
                           __import__("sklearn.metrics", fromlist=["r2_score"]).r2_score(y.iloc[te], m.predict(Xt[cols].iloc[te])))
            rows.append({"target": tname, "variant": variant, "model": mname,
                         "r2_mean": float(np.mean(r2s)), "r2_std": float(np.std(r2s))})
    return pd.DataFrame(rows)


def fig_phase_map(raw, X_all, groups_all, comp_cols, phys):
    # predicted hardness (composition model) for screening candidates + their delta,Omega
    from sklearn.impute import SimpleImputer
    best = {k.split("|")[0]: v for k, v in
            json.load(open(ROOT / "tables" / "v2" / "best_models.json")).items()
            if k.endswith("|composition")}
    # train composition hardness model on all HV data
    mask = (v2.clean_numeric(raw[TARGETS["HV"][0]]).notna()).to_numpy()
    y = v2.clean_numeric(raw[TARGETS["HV"][0]]).loc[mask].astype(float).reset_index(drop=True)
    Xtr = X_all.loc[mask, comp_cols].reset_index(drop=True)
    m = clone(v2.make_models(Xtr, random_state=7)[best["HV"]])
    m.fit(Xtr, y)

    cand, _ = v2.build_candidate_space()
    predHV = m.predict(cand.reindex(columns=comp_cols, fill_value=0.0))
    # delta and Omega for candidates
    deltas, omegas = [], []
    for f in cand["formula"]:
        fr = v2.parse_formula(f)
        els = [e for e in fr if e in v2.ELEMENT_PROPS and fr[e] > 0]
        w = np.array([fr[e] for e in els]); w = w / w.sum()
        c = {e: wi for e, wi in zip(els, w)}
        radii = np.array([v2.ELEMENT_PROPS[e]["radius"] for e in els])
        rbar = float(np.sum(w * radii))
        delta = 100 * math.sqrt(np.sum(w * (1 - radii / rbar) ** 2))
        hmix = MI.enthalpy_of_mixing(c)
        s_r = -np.sum(w * np.log(w))
        tm = float(np.sum([c[e] * v2.ELEMENT_PROPS[e]["tm"] for e in els]))
        om = (tm * s_r * R_GAS) / (abs(hmix) * 1000) if abs(hmix) > 1e-6 else np.nan
        deltas.append(delta); omegas.append(om)
    df = pd.DataFrame({"delta": deltas, "omega": omegas, "predHV": predHV, "formula": cand["formula"]})
    df = df[np.isfinite(df.omega) & (df.omega < 30)]

    fig, ax = plt.subplots(figsize=(6.6, 5.0))
    sc = ax.scatter(df.delta, df.omega, c=df.predHV, s=16, cmap="viridis", alpha=0.85, linewidths=0)
    # Yang-Zhang solid-solution region: Omega >= 1.1 and delta <= 6.6
    ax.axhline(1.1, color=v2.C_RED, ls="--", lw=1)
    ax.axvline(6.6, color=v2.C_RED, ls="--", lw=1)
    ax.text(0.4, 1.25, "solid-solution region\n($\\Omega\\geq1.1,\\ \\delta\\leq6.6\\%$)",
            fontsize=7.5, color=v2.C_RED, va="bottom")
    ax.set_yscale("log")
    ax.set_xlabel("Atomic-size mismatch $\\delta$ (%)")
    ax.set_ylabel("Solid-solution parameter $\\Omega$")
    ax.set_title("Physics-map view of composition-only hardness screening")
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("Predicted hardness (HV)")
    fig.tight_layout()
    fig.savefig(FIGS / "fig14_phase_map.png")
    plt.close(fig)
    return df


def main():
    raw = pd.read_csv(v2.RAW_DATA)
    X_all, groups_all, comp_cols, full_cols = v2.build_feature_frame(raw)
    phys = physics_features(raw)
    phys.to_csv(TABLES / "physics_features.csv", index=False)
    print("dH_mix range:", phys.hmix_kjmol.min(), phys.hmix_kjmol.max(), flush=True)

    abl = ablation(raw, X_all, groups_all, comp_cols, phys)
    abl.to_csv(TABLES / "physics_ablation.csv", index=False)
    print("ABLATION:\n", abl.round(4).to_string(), flush=True)

    dfmap = fig_phase_map(raw, X_all, groups_all, comp_cols, phys)
    dfmap.to_csv(TABLES / "phase_map_points.csv", index=False)
    # correlation of physics with hardness (interpretability check)
    hv_mask = v2.clean_numeric(raw[TARGETS["HV"][0]]).notna().to_numpy()
    hv = v2.clean_numeric(raw[TARGETS["HV"][0]])[hv_mask]
    from scipy.stats import spearmanr
    print("Spearman(HV, dH_mix)=", round(spearmanr(phys.hmix_kjmol[hv_mask], hv, nan_policy="omit")[0], 3), flush=True)
    print("Spearman(HV, Omega) =", round(spearmanr(phys.omega[hv_mask], hv, nan_policy="omit")[0], 3), flush=True)
    print("PHYSICS DONE", flush=True)


if __name__ == "__main__":
    main()
