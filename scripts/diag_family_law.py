"""Diagnostic: is family-level LOFO error forecastable from chemistry alone?

For every alloy family with >= MIN_REC records, hold it out entirely, train the
best model on all other families, and record the LOFO RMSE. Then test whether a
purely a-priori family descriptor -- the composition-space distance from the
family centroid to the nearest training-family centroids -- predicts that error.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import run_ml_experiments_v2 as v2  # noqa: E402

MIN_REC = 5


def main():
    raw = pd.read_csv(v2.RAW_DATA)
    X_all, groups_all, comp_cols, full_cols = v2.build_feature_frame(raw)
    best = {k.split("|")[0]: v for k, v in
            json.load(open(v2.ROOT / "tables" / "v2" / "best_models.json")).items()
            if k.endswith("|full")}

    for tname, X, y, g in v2.target_frames(raw, X_all, groups_all):
        mname = best[tname]
        counts = g.value_counts()
        fams = [f for f in counts.index if counts[f] >= MIN_REC]
        if len(fams) < 12:
            print(f"[{tname}] only {len(fams)} families >= {MIN_REC} recs, skipping")
            continue

        # family centroids in standardized composition space (fit on all data;
        # for distance ranking this is fine and a-priori wrt the property)
        imp = SimpleImputer(strategy="median").fit(X[comp_cols])
        sc = StandardScaler().fit(imp.transform(X[comp_cols]))
        Z = sc.transform(imp.transform(X[comp_cols]))
        cent = {f: Z[(g == f).to_numpy()].mean(axis=0) for f in g.unique()}

        rows = []
        for f in fams:
            te = (g == f).to_numpy()
            tr = ~te
            m = clone(v2.make_models(X[full_cols], random_state=2027)[mname])
            m.fit(X[full_cols][tr], y[tr])
            pred = m.predict(X[full_cols][te])
            rmse = math.sqrt(mean_squared_error(y[te], pred))
            # a-priori distance: mean of 3 nearest OTHER-family centroids
            others = [np.linalg.norm(cent[f] - cent[o]) for o in g.unique() if o != f]
            d3 = float(np.mean(sorted(others)[:3]))
            rows.append({"family": f, "n": int(te.sum()), "rmse": rmse,
                         "dist_near3": d3, "mean_y": float(y[te].mean())})
        df = pd.DataFrame(rows)
        rho_d, p_d = spearmanr(df.dist_near3, df.rmse)
        rho_n, p_n = spearmanr(df.n, df.rmse)
        # combined: normalize distance and inverse-size
        print(f"\n[{tname}] {mname}  n_families={len(df)}")
        print(f"  Spearman(rmse, distance_near3) = {rho_d:.3f} (p={p_d:.3g})")
        print(f"  Spearman(rmse, n_records)      = {rho_n:.3f} (p={p_n:.3g})")
        print(f"  RMSE range {df.rmse.min():.0f}-{df.rmse.max():.0f} "
              f"({df.rmse.max()/df.rmse.min():.1f}x)")


if __name__ == "__main__":
    main()
