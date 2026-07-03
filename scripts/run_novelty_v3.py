"""Novel-contribution experiments (v3) for the HEA XAI manuscript.

Central thesis: for MPEA mechanical-property models, the standard
applicability-domain assumption -- that prediction error grows with distance
to the training set in descriptor space -- is empirically FALSE. Error is
instead governed by local model disagreement, which tracks the measurement
heterogeneity of the alloy family. We (i) demonstrate this reframing at both
the point and family level, (ii) show that a disagreement-conditional
(Mondrian) split-conformal predictor achieves conditional coverage that
marginal and distance-conditional conformal do not, and (iii) provide a
family-level error-forecasting rule usable before synthesis.

Reuses the v2 feature/model machinery via import.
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
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import run_ml_experiments_v2 as v2  # noqa: E402

ROOT = v2.ROOT
TABLES = ROOT / "tables" / "v3"
FIGS = v2.FIGS_DIR
TABLES.mkdir(parents=True, exist_ok=True)

N_SEEDS = 15
K_NN = 5
MIN_REC = 5
NOMINAL = v2.NOMINAL
TARGETS = v2.TARGETS
TT = v2.TARGET_TITLES
C_BLUE, C_ORANGE, C_GREEN, C_RED = v2.C_BLUE, v2.C_ORANGE, v2.C_GREEN, v2.C_RED
C_SKY, C_GREY, C_PURPLE = v2.C_SKY, v2.C_GREY, v2.C_PURPLE
STRATA = ["Low", "Mid", "High"]


def conformal_quantile(residuals, alpha):
    n = len(residuals)
    lvl = min(1.0, math.ceil((n + 1) * alpha) / n)
    return float(np.quantile(residuals, lvl, method="higher"))


def tercile_edges(v):
    e = np.quantile(v, [0, 1 / 3, 2 / 3, 1.0])
    e[0], e[-1] = -np.inf, np.inf
    return e


def assign_stratum(v, edges):
    return np.clip(np.digitize(v, edges[1:-1], right=True), 0, 2)


def mondrian_quantiles(res_cal, s_cal, alpha, edges):
    q = []
    strat = assign_stratum(s_cal, edges)
    for b in range(3):
        r = res_cal[strat == b]
        if len(r) < 5:
            r = res_cal
        q.append(conformal_quantile(r, alpha))
    return np.array(q)


def run_target(tname, X, y, g, comp_cols, full_cols, model_name):
    rows_cov, rows_pt = [], []
    for seed in range(400, 400 + N_SEEDS):
        gss1 = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
        tv_idx, te_idx = next(gss1.split(X, y, g))
        g_tv = g.iloc[tv_idx]
        gss2 = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed + 11)
        tr_rel, cal_rel = next(gss2.split(X.iloc[tv_idx], y.iloc[tv_idx], g_tv))
        tr_idx, cal_idx = tv_idx[tr_rel], tv_idx[cal_rel]

        m = clone(v2.make_models(X[full_cols], random_state=seed)[model_name])
        m.fit(X[full_cols].iloc[tr_idx], y.iloc[tr_idx])
        pred_cal = m.predict(X[full_cols].iloc[cal_idx])
        pred_te = m.predict(X[full_cols].iloc[te_idx])
        res_cal = np.abs(y.iloc[cal_idx].to_numpy() - pred_cal)
        y_te = y.iloc[te_idx].to_numpy()
        err_te = np.abs(y_te - pred_te)

        # --- reliability signal 1: model disagreement (sigma)
        pre = m.named_steps["preprocessor"]
        Xt_tr = pre.transform(X[full_cols].iloc[tr_idx])
        sig_all = v2.ensemble_sigma(Xt_tr, y.iloc[tr_idx].to_numpy(),
                                    np.vstack([pre.transform(X[full_cols].iloc[cal_idx]),
                                               pre.transform(X[full_cols].iloc[te_idx])]), seed)
        s_cal, s_te = sig_all[: len(cal_idx)], sig_all[len(cal_idx):]

        # --- reliability signal 2: composition-space distance (applicability domain)
        imp = SimpleImputer(strategy="median").fit(X[comp_cols].iloc[tr_idx])
        sc = StandardScaler().fit(imp.transform(X[comp_cols].iloc[tr_idx]))
        Ztr = sc.transform(imp.transform(X[comp_cols].iloc[tr_idx]))
        nn = NearestNeighbors(n_neighbors=min(K_NN, len(Ztr) - 1)).fit(Ztr)
        d_cal = nn.kneighbors(sc.transform(imp.transform(X[comp_cols].iloc[cal_idx])))[0].mean(1)
        d_te = nn.kneighbors(sc.transform(imp.transform(X[comp_cols].iloc[te_idx])))[0].mean(1)

        # conformal predictors
        alpha = NOMINAL
        q_marg = conformal_quantile(res_cal, alpha)
        e_sig = tercile_edges(s_cal)
        e_dist = tercile_edges(d_cal)
        q_sig = mondrian_quantiles(res_cal, s_cal, alpha, e_sig)
        q_dist = mondrian_quantiles(res_cal, d_cal, alpha, e_dist)
        te_sig_str = assign_stratum(s_te, e_sig)
        te_dist_str = assign_stratum(d_te, e_dist)
        cov_marg = (y_te >= pred_te - q_marg) & (y_te <= pred_te + q_marg)
        q_sig_te = q_sig[te_sig_str]
        cov_sig = (y_te >= pred_te - q_sig_te) & (y_te <= pred_te + q_sig_te)
        q_dist_te = q_dist[te_dist_str]
        cov_dist = (y_te >= pred_te - q_dist_te) & (y_te <= pred_te + q_dist_te)

        # coverage stratified by the *disagreement* axis (the meaningful one)
        for b in range(3):
            mask = te_sig_str == b
            if mask.sum() == 0:
                continue
            rows_cov.append({
                "target": tname, "seed": seed, "sigma_stratum": STRATA[b], "n": int(mask.sum()),
                "cov_marginal": float(cov_marg[mask].mean()),
                "cov_sigma_cond": float(cov_sig[mask].mean()),
                "cov_dist_cond": float(cov_dist[mask].mean()),
                "width_marginal": float(2 * q_marg),
                "width_sigma_cond": float(2 * q_sig_te[mask].mean()),
            })
        rows_cov.append({
            "target": tname, "seed": seed, "sigma_stratum": "Overall", "n": int(len(y_te)),
            "cov_marginal": float(cov_marg.mean()), "cov_sigma_cond": float(cov_sig.mean()),
            "cov_dist_cond": float(cov_dist.mean()),
            "width_marginal": float(2 * q_marg), "width_sigma_cond": float(2 * q_sig_te.mean()),
        })
        # per-point signals (rank-normalized within seed for pooling)
        for e, s, d in zip(err_te, s_te, d_te):
            rows_pt.append({"target": tname, "seed": seed, "abs_error": float(e),
                            "sigma": float(s), "distance": float(d)})
    return pd.DataFrame(rows_cov), pd.DataFrame(rows_pt)


def family_law(X, y, g, comp_cols, full_cols, model_name, tname):
    counts = g.value_counts()
    fams = [f for f in counts.index if counts[f] >= MIN_REC]
    imp = SimpleImputer(strategy="median").fit(X[comp_cols])
    sc = StandardScaler().fit(imp.transform(X[comp_cols]))
    Z = sc.transform(imp.transform(X[comp_cols]))
    cents = {f: Z[(g == f).to_numpy()].mean(0) for f in g.unique()}
    proc, ttype = X["processing_method"].astype(str), X["test_type"].astype(str)
    rows = []
    for f in fams:
        te = (g == f).to_numpy()
        m = clone(v2.make_models(X[full_cols], random_state=2027)[model_name])
        m.fit(X[full_cols][~te], y[~te])
        pred = m.predict(X[full_cols][te])
        rmse = math.sqrt(mean_squared_error(y[te], pred))
        others = sorted(np.linalg.norm(cents[f] - cents[o]) for o in g.unique() if o != f)
        idx = np.where(te)[0]
        rows.append({"target": tname, "family": f, "n": int(te.sum()), "rmse": rmse,
                     "y_std": float(y[te].std()), "dist_near3": float(np.mean(others[:3])),
                     "n_test_conditions": int(ttype.iloc[idx].nunique() * proc.iloc[idx].nunique())})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- figures
def fig_reframe(pt_df):
    """The core figure: error rises with model disagreement, not with distance."""
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.4))
    letters = "abcd"
    for i, tname in enumerate(TARGETS):
        ax = axes[i]
        sub = pt_df[pt_df.target == tname].copy()
        for col, color, mk, lab in [("sigma", C_ORANGE, "o", "Model disagreement $\\sigma$"),
                                     ("distance", C_GREY, "s", "Composition distance")]:
            r = sub[col].rank(pct=True)
            dec = (r * 10).clip(upper=9.999).astype(int)
            e_norm = sub["abs_error"] / sub["abs_error"].median()
            dm = pd.DataFrame({"dec": dec, "e": e_norm}).groupby("dec")["e"].mean()
            rho, _ = spearmanr(sub[col], sub["abs_error"])
            ax.plot(np.arange(len(dm)) / 9, dm.values, mk + "-", color=color, ms=4.5, lw=1.4,
                    label=f"{lab} ($\\rho$={rho:.2f})")
        ax.set_xlabel("Reliability-signal percentile")
        ax.set_ylabel("Relative |error| (median = 1)")
        ax.set_title(TT[tname])
        ax.legend(fontsize=6.6, loc="upper left")
        v2.panel_label(ax, letters[i])
    fig.tight_layout()
    fig.savefig(FIGS / "fig11_reliability_reframe.png")
    plt.close(fig)


def fig_conditional_coverage(cov_df):
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.3), sharey=True)
    letters = "abcd"
    for i, tname in enumerate(TARGETS):
        ax = axes[i]
        sub = cov_df[(cov_df.target == tname) & (cov_df.sigma_stratum.isin(STRATA))]
        gb = sub.groupby("sigma_stratum").agg(
            mm=("cov_marginal", "mean"), sm=("cov_marginal", "std"),
            md=("cov_dist_cond", "mean"), sd=("cov_dist_cond", "std"),
            ms=("cov_sigma_cond", "mean"), ss=("cov_sigma_cond", "std")).reindex(STRATA)
        x = np.arange(3)
        w = 0.27
        ax.bar(x - w, gb["mm"], w, yerr=gb["sm"], capsize=2.5, color=C_SKY, label="Marginal", error_kw=dict(lw=0.7))
        ax.bar(x, gb["md"], w, yerr=gb["sd"], capsize=2.5, color=C_GREY, label="Distance-cond.", error_kw=dict(lw=0.7))
        ax.bar(x + w, gb["ms"], w, yerr=gb["ss"], capsize=2.5, color=C_ORANGE, label="Disagreement-cond.", error_kw=dict(lw=0.7))
        ax.axhline(NOMINAL, color=C_RED, lw=1.1, ls="--")
        ax.set_xticks(x)
        ax.set_xticklabels(STRATA)
        ax.set_ylim(0.6, 1.02)
        ax.set_xlabel("Model-disagreement stratum")
        ax.set_title(TT[tname])
        if i == 0:
            ax.set_ylabel("Empirical coverage")
            ax.legend(fontsize=6.4, loc="lower left")
        v2.panel_label(ax, letters[i])
    fig.tight_layout()
    fig.savefig(FIGS / "fig12_conditional_coverage.png")
    plt.close(fig)


def fig_family_law(fam_df):
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.3))
    letters = "abcd"
    for i, tname in enumerate(TARGETS):
        ax = axes[i]
        sub = fam_df[fam_df.target == tname]
        ax.scatter(sub["y_std"], sub["rmse"], s=22, c=C_BLUE, alpha=0.7, linewidths=0)
        rho, p = spearmanr(sub["y_std"], sub["rmse"])
        rho_d, _ = spearmanr(sub["dist_near3"], sub["rmse"])
        # robust trend
        b, a = np.polyfit(sub["y_std"], sub["rmse"], 1)
        xs = np.linspace(sub["y_std"].min(), sub["y_std"].max(), 30)
        ax.plot(xs, a + b * xs, color=C_RED, lw=1.3, ls="--")
        unit = TARGETS[tname][1].split("(")[-1].rstrip(")")
        ax.set_xlabel(f"Within-family scatter ({unit})")
        ax.set_ylabel("LOFO RMSE")
        ax.set_title(f"{TT[tname]}: $\\rho_{{het}}$={rho:.2f}, $\\rho_{{dist}}$={rho_d:.2f}")
        v2.panel_label(ax, letters[i])
    fig.tight_layout()
    fig.savefig(FIGS / "fig13_family_error_law.png")
    plt.close(fig)


def main():
    raw = pd.read_csv(v2.RAW_DATA)
    X_all, groups_all, comp_cols, full_cols = v2.build_feature_frame(raw)
    best = {k.split("|")[0]: v for k, v in
            json.load(open(ROOT / "tables" / "v2" / "best_models.json")).items()
            if k.endswith("|full")}

    all_cov, all_pt, all_fam = [], [], []
    for tname, X, y, g in v2.target_frames(raw, X_all, groups_all):
        mname = best[tname]
        print(f"[{tname}] conformal reframing with {mname}", flush=True)
        cov, pt = run_target(tname, X, y, g, comp_cols, full_cols, mname)
        all_cov.append(cov)
        all_pt.append(pt)
        print(f"[{tname}] family-level LOFO law", flush=True)
        all_fam.append(family_law(X, y, g, comp_cols, full_cols, mname, tname))
    cov_df = pd.concat(all_cov, ignore_index=True)
    pt_df = pd.concat(all_pt, ignore_index=True)
    fam_df = pd.concat(all_fam, ignore_index=True)
    cov_df.to_csv(TABLES / "conditional_coverage.csv", index=False)
    pt_df.to_csv(TABLES / "point_signals.csv", index=False)
    fam_df.to_csv(TABLES / "family_law.csv", index=False)

    # correlation summary
    corr_rows = []
    for tname in TARGETS:
        p = pt_df[pt_df.target == tname]
        f = fam_df[fam_df.target == tname]
        corr_rows.append({
            "target": tname,
            "pt_rho_sigma": spearmanr(p.sigma, p.abs_error)[0],
            "pt_rho_distance": spearmanr(p.distance, p.abs_error)[0],
            "fam_rho_yspread": spearmanr(f.y_std, f.rmse)[0],
            "fam_rho_conditions": spearmanr(f.n_test_conditions, f.rmse)[0],
            "fam_rho_distance": spearmanr(f.dist_near3, f.rmse)[0],
            "fam_rmse_ratio": f.rmse.max() / f.rmse.min(),
        })
    corr = pd.DataFrame(corr_rows)
    corr.to_csv(TABLES / "correlation_summary.csv", index=False)

    # conditional-coverage summary (High-sigma stratum is where marginal fails)
    cs = []
    for tname in TARGETS:
        s = cov_df[cov_df.target == tname]
        hi = s[s.sigma_stratum == "High"]
        lo = s[s.sigma_stratum == "Low"]
        cs.append({"target": tname,
                   "marg_low": lo.cov_marginal.mean(), "marg_high": hi.cov_marginal.mean(),
                   "distc_high": hi.cov_dist_cond.mean(), "sigc_high": hi.cov_sigma_cond.mean(),
                   "sigc_low": lo.cov_sigma_cond.mean()})
    pd.DataFrame(cs).to_csv(TABLES / "coverage_summary.csv", index=False)

    fig_reframe(pt_df)
    fig_conditional_coverage(cov_df)
    fig_family_law(fam_df)
    print("CORRELATIONS:\n", corr.round(3).to_string(), flush=True)
    print("COVERAGE:\n", pd.DataFrame(cs).round(3).to_string(), flush=True)
    print("V3 DONE", flush=True)


if __name__ == "__main__":
    main()
