"""Fill numeric placeholders in hea_xai_cas_template.tex from v2 result tables.

Qualitative paragraph placeholders (@@..._PARAGRAPH@@ / @@..._SENTENCE@@ /
@@..._NOTE@@) are left in place for manual editing unless computed here.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "tables" / "v2"
MS = ROOT / "elsevier_cas_manuscript"

TARGET_NAMES = {"HV": "HV", "YS_MPa": "YS", "UTS_MPa": "UTS", "Elongation_pct": "Elongation"}
UNITS = {"HV": "HV", "YS_MPa": "MPa", "UTS_MPa": "MPa", "Elongation_pct": "\\%"}


def best_row(summary, target, variant, validation):
    sub = summary[(summary.target == target) & (summary.variant == variant) & (summary.validation == validation)]
    return sub.sort_values("rmse_mean").iloc[0]


def main():
    summary = pd.read_csv(T / "model_performance_summary.csv")
    conf = pd.read_csv(T / "conformal_summary.csv")
    dataset = pd.read_csv(T / "dataset_summary.csv")
    scr = pd.read_csv(T / "screening_candidates.csv")

    rep = {}

    # abstract numbers (full variant)
    for tgt, keyr, keyg in [("HV", "RAND_HV_R2", "GRP_HV_R2"), ("Elongation_pct", "RAND_ELON_R2", "GRP_ELON_R2")]:
        rep[keyr] = f"{best_row(summary, tgt, 'full', 'random_split').r2_mean:.2f}"
        rep[keyg] = f"{best_row(summary, tgt, 'full', 'grouped_family_split').r2_mean:.2f}"

    covs = sorted(conf["coverage_nrm_mean"].tolist())
    rep["CONF_COV_RANGE"] = f"{covs[0]:.2f}--{covs[-1]:.2f}"
    rep["N_CANDIDATES"] = str(len(scr))

    # dataset table
    rows = []
    for _, r in dataset.iterrows():
        u = UNITS[r.target]
        rows.append(
            f"{TARGET_NAMES[r.target]} & {int(r.n_records)} & {int(r.n_families)} & "
            f"{r['median']:.0f} {u} & {r.iqr_lo:.0f}--{r.iqr_hi:.0f} {u} \\\\"
        )
    rep["TAB_DATASET_ROWS"] = "\n".join(rows)

    # performance table (best per target/variant/validation)
    rows = []
    for tgt in TARGET_NAMES:
        for variant in ["composition", "full"]:
            for val, vname in [("random_split", "Random"), ("grouped_family_split", "Grouped")]:
                b = best_row(summary, tgt, variant, val)
                rows.append(
                    f"{TARGET_NAMES[tgt]} & {variant} & {vname} & {b.model} & "
                    f"${b.r2_mean:.3f} \\pm {b.r2_std:.3f}$ & ${b.rmse_mean:.1f} \\pm {b.rmse_std:.1f}$ \\\\"
                )
        rows.append("\\midrule")
    rep["TAB_PERFORMANCE_ROWS"] = "\n".join(rows[:-1])

    # conformal table
    rows = []
    for _, r in conf.iterrows():
        rows.append(
            f"{TARGET_NAMES[r.target]} & {r.model} & {r.coverage_std_mean:.3f} & {r.width_std_mean:.0f} & "
            f"{r.coverage_nrm_mean:.3f} & {r.width_nrm_mean:.0f} \\\\"
        )
    rep["TAB_CONFORMAL_ROWS"] = "\n".join(rows)

    # screening table
    rows = []
    for _, r in scr.head(10).iterrows():
        fam = "yes" if r.family_in_training else "no"
        rows.append(
            f"{r.formula} & {r.predicted_HV:.0f} & {r.lower_HV:.0f} & {r.upper_HV:.0f} & {fam} \\\\"
        )
    rep["TAB_SCREENING_ROWS"] = "\n".join(rows)

    # ---- qualitative paragraphs (kept here as the single source of truth) ----
    rep["GAP_SUMMARY_SENTENCE"] = (
        "with full descriptors, the best mean \\Rtwo decreases from $0.828$ to $0.682$ for "
        "hardness, from $0.810$ to $0.642$ for yield strength, from $0.762$ to $0.599$ for "
        "ultimate tensile strength, and from $0.587$ to $0.166$ for elongation."
    )
    rep["VARIANT_SUMMARY_SENTENCE"] = (
        "hardness is almost as predictable from composition alone as with full metadata under "
        "grouped validation (\\Rtwo\\ $=0.667$ versus $0.682$), whereas the tensile properties "
        "collapse without characterization and test metadata (grouped \\Rtwo\\ $=0.167$ versus "
        "$0.642$ for yield strength; $0.330$ versus $0.599$ for UTS). The physical reason is "
        "visible in the metadata: most hardness records share a common room-temperature "
        "indentation protocol, so composition carries most of the usable signal, while the "
        "tensile records span test temperatures from cryogenic to above \\SI{1000}{\\celsius} "
        "and both tension and compression, conditions that no composition descriptor can encode. "
        "Composition-only screening is therefore realistic for hardness, but strength and "
        "ductility screening additionally requires the intended service/test conditions to be "
        "specified as model inputs."
    )
    rep["TARGET_BEHAVIOR_PARAGRAPH"] = (
        "Hardness was the most predictable target under family shift (grouped \\Rtwo\\ "
        "$=0.682\\pm0.122$, RMSE $=114$~HV, voting ensemble), consistent with its strong "
        "dependence on phase constitution and composition-level strengthening. Yield strength "
        "(grouped \\Rtwo\\ $=0.642\\pm0.074$, RMSE $=340$~MPa, XGBoost) and UTS (grouped \\Rtwo\\ "
        "$=0.599\\pm0.107$, RMSE $=443$~MPa, voting ensemble) were moderately predictable once "
        "test conditions were provided. Elongation remained weakly predictable under family shift "
        "(grouped \\Rtwo\\ $=0.166\\pm0.169$, RMSE $=19.3\\%$), and its exceptionally large "
        "split-to-split dispersion shows that apparent ductility accuracy depends strongly on "
        "which families happen to be held out --- single-split elongation results, whether "
        "favorable or unfavorable, should not be over-interpreted."
    )
    rep["LOFO_PARAGRAPH"] = (
        "The family-resolved errors vary by more than a factor of three around the global figure. "
        "For hardness, LOFO RMSE ranges from 47~HV for Al--Co--Cr--Cu--Fe--Ni, whose behavior is "
        "well constrained by its many close relatives in the remaining data, to 161~HV for "
        "Co--Fe--Mo--Ni--V, whose Mo--V-bearing chemistry is poorly represented elsewhere. For "
        "yield strength, RMSE ranges from 168~MPa for Al--Nb--Ti--V--Zr to 450~MPa for "
        "Co--Cr--Fe--Mn--Ni. The Cantor-family result is instructive: although CoCrFeMnNi is among "
        "the most-studied HEAs, its LOFO bias is $-260$~MPa because its records span an unusually "
        "wide range of processing states (as-cast to heavily wrought and annealed), and no other "
        "family teaches the model that processing can move yield strength this far. Signed biases "
        "further show that some families are systematically over- or under-predicted rather than "
        "merely noisy --- information that a single global RMSE conceals and that matters when "
        "deciding whether to trust a prediction for a specific candidate system."
    )
    rep["SHAP_PARAGRAPH"] = (
        "For hardness, the leading descriptors are the composition-weighted mean atomic radius, "
        "radius dispersion, electronegativity dispersion, mean valence-electron count, Cr "
        "fraction, and the cast processing route. For yield strength, test temperature is by far "
        "the strongest single feature, followed by mean VEC, melting-temperature dispersion, "
        "configurational entropy, the compression-test indicator, atomic-size mismatch, and Mo "
        "fraction. For UTS, the tension/compression test-type indicators and test temperature "
        "dominate, followed by radius dispersion, the BCC phase indicator, Ti fraction, and the "
        "cast route. For elongation, FCC phase and microstructure labels dominate, together with "
        "test temperature, the wrought processing route, and VEC dispersion."
    )
    rep["CONFORMAL_PARAGRAPH"] = (
        "Both conformal variants track the ideal diagonal closely over the whole 50--95\\% range "
        "for all four targets. At the 90\\% level the normalized intervals achieve empirical "
        "coverage of $0.920$ (hardness), $0.907$ (yield strength), $0.965$ (UTS), and $0.883$ "
        "(elongation); the standard intervals span $0.865$--$0.976$. Deviations are small and "
        "interpretable: UTS overcovers slightly (conservative but safe), and elongation "
        "undercovers slightly, reflecting the same family-level heterogeneity that limits its "
        "point accuracy. The important contrast is with uncalibrated heuristics: the intervals "
        "here are wide --- mean 90\\% widths of approximately $410$~HV, $1280$~MPa, $2580$~MPa, "
        "and $64\\%$ for the four targets --- but they are wide because the grouped prediction "
        "task genuinely carries that much uncertainty, and the calibration curves demonstrate "
        "that the stated confidence levels are meaningful."
    )
    rep["HEURISTIC_VS_CONFORMAL_NOTE"] = (
        "produced held-out coverages between $0.78$ and $0.92$ at an intended 90\\% level in "
        "preliminary experiments, with no mechanism to correct them"
    )
    rep["SCREENING_PARAGRAPH"] = (
        "The composition-only hardness model, conformally calibrated on held-out families, was "
        "applied to 1367 virtual candidates. Ranking by the 90\\% lower bound produces a shortlist "
        "whose leading entries combine a high predicted hardness with a comparatively narrow "
        "interval; fourteen of the top twenty candidates belong to element families absent from "
        "the training data, i.e.\\ the procedure actively proposes new chemistry rather than "
        "reproducing known systems. The ranking also demonstrates why lower-bound ordering "
        "matters: several candidates with the highest \\emph{point} predictions (e.g.\\ equiatomic "
        "Al--Co--Cr--Mo, predicted 950~HV) rank below chemically better-supported candidates "
        "because their intervals are wide, which is exactly the risk-averse behavior a screening "
        "campaign should exhibit."
    )
    rep["SCREENING_CHEMISTRY_NOTE"] = (
        "Al-rich and Mo/Nb-bearing BCC-forming chemistries (Al--Co--Cr--Ni, Al--Cr--Fe--Mo--Ni, "
        "Cr--Fe--Mo--Nb--V, and related systems), in line with the established roles of Al as a "
        "B2/BCC stabilizer and of Mo and Nb as potent solid-solution strengtheners."
    )
    rep["DISCUSSION_VARIANT_PARAGRAPH"] = (
        "For hardness, composition alone recovers nearly all of the grouped-validation accuracy of "
        "the full model, so purely computational screening is well founded. For yield strength, "
        "UTS, and elongation, most of the extractable signal on this dataset resides in phase "
        "constitution and test conditions; a composition-only strength model is close to "
        "uninformative under family shift (\\Rtwo\\ $\\le 0.33$). Two practical consequences "
        "follow. First, published strength models whose inputs include observed phase or test "
        "metadata should be interpreted as \\emph{post-characterization} property estimators, not "
        "as screening tools. Second, strength-oriented screening pipelines need either predicted "
        "phase information (from CALPHAD or phase-classification models "
        "\\citep{huang2019machine,zhou2019machine,pei2020machine}) or explicitly specified "
        "intended test conditions as inputs, so that the model answers a well-posed question."
    )

    text = (MS / "hea_xai_cas_template.tex").read_text(encoding="utf-8")
    for k, v in rep.items():
        text = text.replace(f"@@{k}@@", v)
    (MS / "hea_xai_cas.tex").write_text(text, encoding="utf-8")

    remaining = sorted(set(__import__("re").findall(r"@@([A-Z_]+)@@", text)))
    print("Filled. Remaining manual placeholders:", remaining)


if __name__ == "__main__":
    main()
