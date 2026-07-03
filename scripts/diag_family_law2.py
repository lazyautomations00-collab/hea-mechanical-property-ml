"""Diagnostic 2: what actually forecasts family-level LOFO error?

Tests whether within-family heterogeneity of testing/processing conditions
predicts LOFO error better than chemical novelty does.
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
            continue
        # metadata columns available in X (full descriptor frame)
        proc = X["processing_method"].astype(str)
        ttype = X["test_type"].astype(str)
        temp = pd.to_numeric(X["test_temperature_C"], errors="coerce")

        rows = []
        for f in fams:
            te = (g == f).to_numpy()
            tr = ~te
            m = clone(v2.make_models(X[full_cols], random_state=2027)[mname])
            m.fit(X[full_cols][tr], y[tr])
            pred = m.predict(X[full_cols][te])
            rmse = math.sqrt(mean_squared_error(y[te], pred))
            sub = np.where(te)[0]
            rows.append({
                "family": f, "n": int(te.sum()), "rmse": rmse,
                "y_std": float(y[te].std()),
                "n_proc": int(proc.iloc[sub].nunique()),
                "n_ttype": int(ttype.iloc[sub].nunique()),
                "temp_range": float(np.nan_to_num(temp.iloc[sub].max() - temp.iloc[sub].min())),
            })
        df = pd.DataFrame(rows)
        print(f"\n[{tname}] {mname}  n_families={len(df)}  RMSE {df.rmse.min():.0f}-{df.rmse.max():.0f}")
        for col in ["y_std", "n_proc", "n_ttype", "temp_range", "n"]:
            rho, p = spearmanr(df[col], df.rmse)
            print(f"  Spearman(rmse, {col:11s}) = {rho:+.3f} (p={p:.3g})")


if __name__ == "__main__":
    main()
