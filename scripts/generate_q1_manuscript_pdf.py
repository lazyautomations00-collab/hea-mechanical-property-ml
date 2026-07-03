from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    KeepTogether,
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"
TABLES = ROOT / "tables"
MANUSCRIPT = ROOT / "manuscript"
OUT = ROOT / "output" / "pdf"
Q1_FIGS = FIGURES / "q1"
Q1_FIGS.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
MANUSCRIPT.mkdir(parents=True, exist_ok=True)

PDF_PATH = OUT / "q1_level_uncertainty_aware_explainable_ml_hea_manuscript.pdf"
MD_PATH = MANUSCRIPT / "q1_level_manuscript.md"


def wrap(text: str) -> str:
    return " ".join(text.split())


def make_workflow_figure() -> Path:
    path = Q1_FIGS / "fig1_workflow.png"
    fig, ax = plt.subplots(figsize=(12.8, 5.6))
    ax.axis("off")
    steps = [
        ("Data ingestion", "Citrine MPEA dataset\n1545 alloy records\nproperties, phase, process"),
        ("Descriptor engineering", "Element fractions\nweighted atomic statistics\nphase/process/test descriptors"),
        ("Validation design", "Random split\nalloy-family grouped split\n8 repeated seeds"),
        ("Model training", "Ridge, RF, ExtraTrees\nHistGBR, Voting ensemble"),
        ("XAI + uncertainty", "SHAP feature attribution\ntree 5-95% intervals\ncoverage and width"),
        ("Materials insight", "reliable metrics\nphase/property drivers\nconfidence-aware screening"),
    ]
    x = np.linspace(0.06, 0.94, len(steps))
    y = 0.56
    box_w, box_h = 0.135, 0.36
    colors_fill = ["#E6F0FA", "#E8F5E9", "#FFF3E0", "#F3E5F5", "#E0F7FA", "#FBE9E7"]
    for i, ((title, body), xi, c) in enumerate(zip(steps, x, colors_fill)):
        rect = plt.Rectangle((xi - box_w / 2, y - box_h / 2), box_w, box_h, facecolor=c, edgecolor="#263238", lw=1.4)
        ax.add_patch(rect)
        ax.text(xi, y + 0.105, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color="#1f2933")
        ax.text(xi, y - 0.035, body, ha="center", va="center", fontsize=8.4, color="#263238", linespacing=1.25)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x[i + 1] - box_w / 2 - 0.008, y), xytext=(xi + box_w / 2 + 0.008, y),
                        arrowprops=dict(arrowstyle="->", lw=1.5, color="#263238"))
    ax.text(0.5, 0.93, "End-to-end uncertainty-aware XAI workflow for HEA mechanical-property prediction",
            ha="center", va="center", fontsize=14, fontweight="bold", color="#102A43")
    ax.text(0.5, 0.13, "Main design principle: evaluate model performance and explanations under alloy-family shifts, not only random splits.",
            ha="center", va="center", fontsize=10.5, color="#334E68")
    plt.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def make_validation_figure() -> Path:
    path = Q1_FIGS / "fig2_validation_concept.png"
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    families = ["Al-Co-Fe-Ni", "Co-Cr-Fe-Ni", "Al-Co-Cr-Fe-Ni", "Nb-Mo-Ta-W", "Al-Nb-Ti-V-Zr"]
    rng = np.random.default_rng(7)
    for ax, mode in zip(axes, ["Random split", "Grouped alloy-family split"]):
        ax.set_title(mode, fontsize=13, fontweight="bold")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, len(families) + 1)
        ax.set_yticks(range(1, len(families) + 1))
        ax.set_yticklabels(families, fontsize=9)
        ax.set_xlabel("Schematic record index")
        ax.grid(axis="x", alpha=0.15)
        for i, fam in enumerate(families, start=1):
            xs = np.linspace(1, 9, 12) + rng.normal(0, 0.08, 12)
            if mode.startswith("Random"):
                train = rng.choice([True, False], size=12, p=[0.75, 0.25])
            else:
                train = np.ones(12, dtype=bool)
                if fam in ["Nb-Mo-Ta-W", "Al-Nb-Ti-V-Zr"]:
                    train[:] = False
            ax.scatter(xs[train], np.full(train.sum(), i), s=50, color="#4C78A8", label="Train" if i == 1 else "")
            ax.scatter(xs[~train], np.full((~train).sum(), i), s=50, color="#E45756", label="Test" if i == 1 else "")
        ax.legend(loc="upper right", frameon=False)
    fig.suptitle("Why grouped validation is stricter for alloy discovery", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def make_performance_figure() -> Path:
    path = Q1_FIGS / "fig3_model_performance.png"
    df = pd.read_csv(TABLES / "model_performance_summary.csv")
    best = df.sort_values("rmse_mean").groupby(["target", "validation"], as_index=False).first()
    order = ["HV", "YS_MPa", "UTS_MPa", "Elongation_pct"]
    labels = {"HV": "Hardness", "YS_MPa": "Yield strength", "UTS_MPa": "UTS", "Elongation_pct": "Elongation"}
    fig, ax = plt.subplots(figsize=(9.6, 5.2))
    x = np.arange(len(order))
    width = 0.34
    random_vals = [best[(best.target == t) & (best.validation == "random_split")]["r2_mean"].iloc[0] for t in order]
    group_vals = [best[(best.target == t) & (best.validation == "grouped_family_split")]["r2_mean"].iloc[0] for t in order]
    ax.bar(x - width / 2, random_vals, width, label="Best random split", color="#4C78A8")
    ax.bar(x + width / 2, group_vals, width, label="Best grouped split", color="#F58518")
    for xi, rv, gv in zip(x, random_vals, group_vals):
        ax.plot([xi - width / 2, xi + width / 2], [rv, gv], color="#263238", lw=1, alpha=0.55)
        ax.text(xi, max(rv, gv) + 0.035, f"drop {rv-gv:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels([labels[t] for t in order])
    ax.set_ylabel("Best repeated-split mean R2")
    ax.set_ylim(-0.05, 0.92)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("Random validation overestimates alloy-family generalization", fontweight="bold")
    ax.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def make_image_grid(files: list[str], titles: list[str], out_name: str, ncols: int = 2) -> Path:
    path = Q1_FIGS / out_name
    imgs = [Image.open(FIGURES / f).convert("RGB") for f in files]
    nrows = int(np.ceil(len(imgs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 5.8 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, img, title in zip(axes, imgs, titles):
        ax.imshow(img)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.axis("off")
    for ax in axes[len(imgs):]:
        ax.axis("off")
    plt.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def make_shap_importance_figure() -> Path:
    path = Q1_FIGS / "fig6_shap_bar_grid.png"
    files = [
        ("Hardness", "top_shap_features_HV.csv"),
        ("Yield strength", "top_shap_features_YS_MPa.csv"),
        ("Ultimate tensile strength", "top_shap_features_UTS_MPa.csv"),
        ("Elongation", "top_shap_features_Elongation_pct.csv"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.2))
    axes = axes.ravel()
    for ax, (title, file_name) in zip(axes, files):
        df = pd.read_csv(TABLES / file_name).head(12).iloc[::-1]
        ax.barh(df["feature"], df["mean_abs_shap"], color="#1E88E5")
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Mean absolute SHAP value")
        ax.tick_params(axis="y", labelsize=8)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="x", alpha=0.2)
    fig.suptitle("Dominant model features from grouped held-out SHAP analysis", fontsize=15, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def make_all_figures() -> dict[str, Path]:
    figures = {
        "workflow": make_workflow_figure(),
        "validation": make_validation_figure(),
        "performance": make_performance_figure(),
        "data": make_image_grid(
            ["dataset_target_counts.png", "target_distributions.png"],
            ["Target availability", "Target distributions"],
            "fig4_dataset_overview.png",
            ncols=1,
        ),
        "pred": make_image_grid(
            ["predicted_vs_actual_HV.png", "predicted_vs_actual_YS_MPa.png", "predicted_vs_actual_UTS_MPa.png", "predicted_vs_actual_Elongation_pct.png"],
            ["Hardness", "Yield strength", "Ultimate tensile strength", "Elongation"],
            "fig5_predicted_vs_actual_grid.png",
            ncols=2,
        ),
        "shap": make_shap_importance_figure(),
        "uncertainty": make_image_grid(
            ["uncertainty_intervals_HV.png", "uncertainty_intervals_YS_MPa.png", "uncertainty_intervals_UTS_MPa.png", "uncertainty_intervals_Elongation_pct.png"],
            ["Hardness", "Yield strength", "Ultimate tensile strength", "Elongation"],
            "fig7_uncertainty_grid.png",
            ncols=2,
        ),
    }
    return figures


def fmt(x: float, ndigits: int = 3) -> str:
    return f"{x:.{ndigits}f}"


def para(text: str, style):
    return Paragraph(wrap(text), style)


def bullet_list(items: list[str], style):
    return ListFlowable([ListItem(para(item, style), leftIndent=12) for item in items], bulletType="bullet", start="circle", leftIndent=18)


def make_table(data: list[list[str]], col_widths=None, font_size=7.4) -> Table:
    header_style = ParagraphStyle(
        "TableHeader",
        fontName="Helvetica-Bold",
        fontSize=font_size,
        leading=font_size + 2,
        textColor=colors.HexColor("#102A43"),
        alignment=TA_LEFT,
    )
    cell_style = ParagraphStyle(
        "TableCell",
        fontName="Helvetica",
        fontSize=font_size,
        leading=font_size + 2,
        textColor=colors.black,
        alignment=TA_LEFT,
    )
    wrapped = []
    for r, row in enumerate(data):
        style = header_style if r == 0 else cell_style
        wrapped.append([Paragraph(str(cell), style) for cell in row])
    tbl = Table(wrapped, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D9EAF7")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#102A43")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("LEADING", (0, 0), (-1, -1), font_size + 2),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#9FB3C8")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    return tbl


def figure_flowable(path: Path, caption: str, styles, width: float = 6.55 * inch) -> list:
    img = RLImage(str(path))
    iw, ih = Image.open(path).size
    img.drawWidth = width
    img.drawHeight = width * ih / iw
    return [
        Spacer(1, 7),
        img,
        Paragraph(f"<b>{caption}</b>", styles["Caption"]),
        Spacer(1, 8),
    ]


def page_footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#52616B"))
    canvas.drawString(doc.leftMargin, 0.38 * inch, "Q1-level working draft - HEA explainable ML manuscript")
    canvas.drawRightString(A4[0] - doc.rightMargin, 0.38 * inch, f"Page {doc.page}")
    canvas.restoreState()


def build_markdown(perf_table: pd.DataFrame, uncertainty: pd.DataFrame) -> None:
    md = f"""# Uncertainty-Aware Explainable Machine Learning for Phase-Informed Prediction of Mechanical Properties in High-Entropy Alloys

This is the expanded Q1-style working manuscript. The PDF version embeds the figures, tables, diagrams, captions, and the cleaned Results section.

Important qualification: this is a strong computational manuscript draft, not a guarantee of Q1 acceptance. Submission quality still depends on final reference formatting, journal template compliance, novelty positioning, and ideally external experimental validation.

Generated PDF: `{PDF_PATH}`

Main result: random splits overestimate generalization compared with alloy-family grouped validation.

Key tables:

{perf_table.to_markdown(index=False)}

Uncertainty:

{uncertainty.to_markdown(index=False)}
"""
    MD_PATH.write_text(md, encoding="utf-8")


def build_pdf(figs: dict[str, Path]) -> None:
    perf = pd.read_csv(TABLES / "model_performance_summary.csv")
    best = perf.sort_values("rmse_mean").groupby(["target", "validation"], as_index=False).first()
    best_order = ["HV", "YS_MPa", "UTS_MPa", "Elongation_pct"]
    uncertainty = pd.read_csv(TABLES / "uncertainty_summary.csv")
    dataset = pd.read_csv(TABLES / "dataset_summary.csv")

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("TitleQ1", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=17, leading=21, alignment=TA_CENTER, spaceAfter=12))
    styles.add(ParagraphStyle("Author", parent=styles["BodyText"], fontSize=9.5, leading=12, alignment=TA_CENTER, textColor=colors.HexColor("#334E68"), spaceAfter=12))
    styles.add(ParagraphStyle("H1Q1", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=13.4, leading=16, spaceBefore=14, spaceAfter=7, textColor=colors.HexColor("#102A43")))
    styles.add(ParagraphStyle("H2Q1", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=11.3, leading=14, spaceBefore=10, spaceAfter=5, textColor=colors.HexColor("#243B53")))
    styles.add(ParagraphStyle("BodyQ1", parent=styles["BodyText"], fontSize=8.7, leading=11.5, alignment=TA_JUSTIFY, spaceAfter=5.5))
    styles.add(ParagraphStyle("BulletQ1", parent=styles["BodyText"], fontSize=8.5, leading=11, alignment=TA_LEFT, spaceAfter=3))
    styles.add(ParagraphStyle("Caption", parent=styles["BodyText"], fontSize=7.7, leading=9.4, alignment=TA_JUSTIFY, textColor=colors.HexColor("#334E68"), spaceBefore=3, spaceAfter=6))
    styles.add(ParagraphStyle("Small", parent=styles["BodyText"], fontSize=7.2, leading=9.0, alignment=TA_LEFT, spaceAfter=3))

    story = []
    story.append(Paragraph("Uncertainty-Aware Explainable Machine Learning for Phase-Informed Prediction of Mechanical Properties in High-Entropy Alloys", styles["TitleQ1"]))
    story.append(Paragraph("Working manuscript draft prepared for Journal of Alloys and Compounds style development", styles["Author"]))

    story.append(Paragraph("Highlights", styles["H1Q1"]))
    story.append(bullet_list([
        "A public 1545-record multi-principal-element alloy dataset was converted into a phase-aware mechanical-property prediction benchmark.",
        "Random validation and alloy-family grouped validation were compared directly for hardness, yield strength, ultimate tensile strength, and elongation.",
        "Random splits systematically overestimated performance; yield-strength R2 decreased from 0.794 to 0.584 under grouped validation.",
        "SHAP analysis linked predictions to phase state, test condition, processing route, atomic-size descriptors, configurational entropy, and FCC/BCC indicators.",
        "Tree-ensemble prediction intervals quantify when high-property predictions should be treated as low-confidence extrapolations.",
    ], styles["BulletQ1"]))

    story.append(Paragraph("Abstract", styles["H1Q1"]))
    story.append(para("High-entropy alloys (HEAs) provide a large compositional and processing design space for discovering metallic materials with exceptional strength, hardness, ductility, and thermal stability. Machine learning has become a major route for accelerating HEA design, yet many reported models rely on random validation splits that can place closely related alloy families in both training and test data. This practice can produce optimistic estimates of generalization and can encourage overconfident candidate selection. Here, an uncertainty-aware explainable machine-learning framework is developed for phase-informed prediction of HEA mechanical properties using the public Citrine multi-principal-element alloy dataset containing 1545 records. Composition-derived atomic, electronic, phase, processing, and test-condition descriptors were constructed from formula strings and metadata. Five regressors were evaluated for hardness, yield strength, ultimate tensile strength, and elongation under repeated random and alloy-family grouped validation. The best grouped-validation performance was obtained for hardness (R2 = 0.715, RMSE = 113.6 HV), followed by yield strength (R2 = 0.584, RMSE = 365.2 MPa), ultimate tensile strength (R2 = 0.556, RMSE = 437.6 MPa), and elongation (R2 = 0.171, RMSE = 19.0%). Random validation consistently gave higher apparent accuracy, especially for yield strength (R2 = 0.794 vs. 0.584) and elongation (R2 = 0.560 vs. 0.171). SHAP analysis identified phase state, test temperature, test type, FCC/BCC indicators, configurational entropy, atomic-size descriptors, Al fraction, and processing route as key predictors. Tree-ensemble intervals provided held-out coverage of 0.918 for hardness, 0.779 for yield strength, 0.799 for ultimate tensile strength, and 0.841 for elongation. The study shows that reliable HEA property prediction requires validation under alloy-family shifts and uncertainty-aware interpretation, not only high random-split accuracy.", styles["BodyQ1"]))
    story.append(Paragraph("<b>Keywords:</b> high-entropy alloys; multi-principal-element alloys; explainable machine learning; SHAP; uncertainty quantification; grouped validation; mechanical properties", styles["BodyQ1"]))

    story.extend(figure_flowable(figs["workflow"], "Figure 1. End-to-end workflow used in this study. The framework converts alloy formulas and metadata into phase-aware descriptors, compares random and alloy-family grouped validation, interprets the selected models using SHAP, and estimates uncertainty from tree-ensemble prediction intervals.", styles))

    story.append(Paragraph("1. Introduction", styles["H1Q1"]))
    intro_paragraphs = [
        "High-entropy alloys (HEAs), multi-principal-element alloys, and compositionally complex alloys have reshaped alloy design by replacing the conventional one-principal-element paradigm with multi-component chemical spaces. In these systems, phase stability and properties emerge from the coupled effects of configurational entropy, atomic-size mismatch, electronic structure, mixing enthalpy, local chemical order, processing history, and phase morphology. The resulting design space is scientifically attractive but practically difficult to explore because composition, phase constitution, heat treatment, and testing conditions all influence mechanical response.",
        "Mechanical-property design is particularly challenging. Hardness and yield strength can be influenced by solid-solution strengthening, precipitation, grain size, phase fraction, lattice distortion, and testing mode. Ductility is even more sensitive to microstructural details such as defect density, grain-boundary condition, strain-rate sensitivity, and crack-initiation mechanisms. A model trained only on composition may therefore learn useful correlations but miss mechanistic variables needed for reliable extrapolation.",
        "Machine learning has become a natural tool for HEA screening because it can map high-dimensional descriptor spaces to properties and can prioritize candidate alloys before experimental synthesis. Prior studies have reported successful prediction of phases, hardness, yield strength, elastic properties, corrosion resistance, and multi-objective performance. However, a persistent methodological concern remains: many studies report random train-test performance even when alloy records are compositionally related. In an alloy-discovery setting, the more difficult question is whether a model can extrapolate to families of element combinations not represented during training.",
        "This study is built around that stricter question. Instead of treating random-split accuracy as sufficient, the manuscript compares random validation with grouped validation by alloy family. A family is defined by the sorted set of elements in the formula, so grouped validation prevents the same element combination from appearing in both training and test subsets. This provides a more realistic test of the model's ability to guide exploration of unseen alloy systems.",
    ]
    for p in intro_paragraphs:
        story.append(para(p, styles["BodyQ1"]))

    story.append(Paragraph("2. Research Gap and Contribution", styles["H1Q1"]))
    story.append(para("Recent explainable ML studies have made important progress in HEA design. Interpretable stacking models, transformer attention maps, SHAP-based hardness models, and multi-objective refractory-alloy screening have all shown that ML can uncover useful composition-property relationships. The gap addressed here is not whether ML can fit HEA data. The gap is whether the fitted models remain reliable when tested against alloy-family shifts and whether their explanations can be connected to uncertainty-aware design decisions.", styles["BodyQ1"]))
    story.append(bullet_list([
        "Gap 1: Random validation can inflate reported accuracy when similar alloy families appear in both train and test sets.",
        "Gap 2: Many studies report SHAP or attention visualizations without pairing the explanation with extrapolation uncertainty.",
        "Gap 3: Mechanical-property prediction is often treated as a single-target problem, while alloy design requires comparing hardness, strength, and ductility behavior together.",
        "Gap 4: Phase, processing route, and test condition are often incomplete or underused, even though they can dominate mechanical response.",
    ], styles["BulletQ1"]))
    story.append(para("The contribution of this manuscript is a validation-centered, phase-informed, uncertainty-aware XAI workflow for HEA mechanical-property prediction. It is intended as a stronger benchmark style for Q1-level materials-informatics manuscripts because it emphasizes generalization, interpretability, and uncertainty rather than headline random-split accuracy alone.", styles["BodyQ1"]))

    story.append(Paragraph("3. Materials and Methods", styles["H1Q1"]))
    story.append(Paragraph("3.1 Dataset", styles["H2Q1"]))
    story.append(para("The experimental source was the public Citrine Informatics dataset of mechanical properties and observed phases of multi-principal-element alloys. The master file contains 1545 records with alloy formula, microstructure, processing method, BCC/FCC/other phase label, density, hardness, test type, test temperature, yield strength, ultimate tensile strength, elongation, Young's modulus, impurity contents, DOI, year, and article title. Four target properties were modeled independently: Vickers hardness, yield strength, ultimate tensile strength, and total elongation.", styles["BodyQ1"]))
    data_table = [["Target", "Records", "Alloy families"], *dataset.astype(str).values.tolist()]
    story.append(make_table(data_table, col_widths=[1.8 * inch, 1.3 * inch, 1.7 * inch], font_size=8))
    story.append(Paragraph("<b>Table 1.</b> Target-property availability after filtering non-numeric or missing target values.", styles["Caption"]))
    story.extend(figure_flowable(figs["data"], "Figure 2. Dataset overview. The dataset is substantially richer for yield strength than for other targets, while hardness, UTS, and elongation have fewer usable labels. The distributions are broad, reflecting heterogeneous literature sources, processing routes, and testing conditions.", styles))

    story.append(Paragraph("3.2 Descriptor Engineering", styles["H2Q1"]))
    story.append(para("Formula strings were parsed into normalized elemental fractions. For each alloy, the model used explicit elemental fractions and weighted statistics of atomic number, atomic weight, metallic radius, Pauling electronegativity, melting temperature, density, periodic-table group, period, and valence-electron count. Composition descriptors included the number of elements, maximum fraction, minimum fraction, fraction range, configurational entropy normalized by the gas constant, equiatomic deviation, and atomic-size mismatch. Phase descriptors were extracted from microstructure and phase labels using indicators for FCC, BCC, HCP, amorphous, secondary/intermetallic, and multiphase conditions. Categorical descriptors included microstructure text, BCC/FCC/other label, processing method, and test type. Numerical metadata included grain size, test temperature, calculated density, and calculated Young's modulus when available.", styles["BodyQ1"]))
    story.append(para("Missing numerical values were imputed using median imputation, while categorical descriptors were imputed using the most frequent category and one-hot encoded. This choice was intentionally conservative: it avoids removing many literature records while keeping the pipeline reproducible and interpretable. More advanced imputation could improve performance but would introduce another modeling layer requiring its own validation.", styles["BodyQ1"]))

    descriptor_rows = [
        ["Descriptor family", "Examples", "Materials interpretation"],
        ["Composition", "Element fractions, n elements, max/min fraction", "Encodes alloy chemistry and deviation from equiatomic design"],
        ["Thermodynamic/electronic proxies", "Configurational entropy, VEC statistics, melting-temperature statistics", "Captures phase tendency and bonding-related trends"],
        ["Atomic-size descriptors", "Radius mean/std/range, atomic-size mismatch", "Related to lattice distortion and solid-solution strengthening"],
        ["Phase descriptors", "FCC, BCC, multiphase, secondary phase indicators", "Represents structure-property dependence"],
        ["Processing/test metadata", "Cast/wrought route, test type, test temperature", "Controls microstructure and measured response"],
    ]
    story.append(make_table(descriptor_rows, col_widths=[1.45 * inch, 2.0 * inch, 3.0 * inch], font_size=7.6))
    story.append(Paragraph("<b>Table 2.</b> Descriptor families used for phase-informed property prediction.", styles["Caption"]))

    story.append(Paragraph("3.3 Models and Validation", styles["H2Q1"]))
    story.append(para("Five regressors were evaluated: ridge regression, random forest, extra trees, histogram gradient boosting, and a voting ensemble combining random forest, extra trees, and histogram gradient boosting. The tree-based models were selected because they handle nonlinear interactions, mixed descriptor types after preprocessing, and heterogeneous tabular datasets. Ridge regression was retained as a linear baseline.", styles["BodyQ1"]))
    story.append(para("Two validation schemes were compared over eight repeated splits. Random validation used a 75/25 random train-test split. Grouped validation used a 75/25 group split in which each alloy family was assigned entirely to either train or test. This prevents leakage from related compositions and approximates the more realistic problem of predicting properties for unseen element combinations.", styles["BodyQ1"]))
    story.extend(figure_flowable(figs["validation"], "Figure 3. Conceptual difference between random and grouped validation. Random splitting can place closely related alloy-family records in both train and test subsets. Grouped validation holds out entire element-family combinations, creating a stricter alloy-discovery benchmark.", styles))

    story.append(Paragraph("3.4 Explainability and Uncertainty", styles["H2Q1"]))
    story.append(para("For each target, the best grouped-validation tree-based model was retrained on a fixed grouped split. SHAP values were computed on held-out data to quantify the mean absolute contribution of each descriptor. For uncertainty, prediction intervals were estimated from the 5th and 95th percentiles of individual tree predictions. This interval is not a formal Bayesian posterior, but it provides a practical measure of ensemble disagreement under the same feature representation.", styles["BodyQ1"]))

    story.append(Paragraph("4. Results", styles["H1Q1"]))
    story.append(Paragraph("4.1 Model Performance and Generalization Gap", styles["H2Q1"]))
    story.append(para("The dominant result is the consistent gap between random validation and alloy-family grouped validation. Random splits gave higher apparent performance for every target. This gap was modest for hardness but severe for elongation, indicating that ductility prediction is especially sensitive to alloy-family extrapolation and missing microstructural variables.", styles["BodyQ1"]))

    perf_rows = [["Target", "Validation", "Best model", "R2", "RMSE", "MAE"]]
    for target in best_order:
        for validation in ["random_split", "grouped_family_split"]:
            row = best[(best.target == target) & (best.validation == validation)].iloc[0]
            perf_rows.append([target, validation.replace("_", " "), row["model"], fmt(row["r2_mean"], 3), fmt(row["rmse_mean"], 1), fmt(row["mae_mean"], 1)])
    story.append(make_table(perf_rows, col_widths=[1.05 * inch, 1.55 * inch, 1.55 * inch, 0.65 * inch, 0.85 * inch, 0.85 * inch], font_size=7.2))
    story.append(Paragraph("<b>Table 3.</b> Best model under each validation strategy. Metrics are means over eight repeated splits.", styles["Caption"]))
    story.extend(figure_flowable(figs["performance"], "Figure 4. Best random-split and grouped-family R2 values for each target. The consistent drop under grouped validation shows that random train-test splits overestimate alloy-family generalization.", styles))

    story.append(Paragraph("4.2 Target-Specific Behavior", styles["H2Q1"]))
    story.append(para("Hardness was the most predictable property under grouped validation. The voting ensemble achieved R2 = 0.715 and RMSE = 113.6 HV, while histogram gradient boosting achieved a similar R2 of 0.709. This suggests that hardness is strongly linked to phase constitution and composition-derived descriptors available in the dataset.", styles["BodyQ1"]))
    story.append(para("Yield strength and UTS showed moderate grouped-validation performance. Yield strength was best predicted by histogram gradient boosting (R2 = 0.584, RMSE = 365.2 MPa), whereas UTS was best predicted by the voting ensemble (R2 = 0.556, RMSE = 437.6 MPa). These errors are large in absolute terms, which is expected for a heterogeneous literature dataset combining different test types, processing routes, temperatures, and microstructures.", styles["BodyQ1"]))
    story.append(para("Elongation was the least reliable target under alloy-family extrapolation. Although random validation gave R2 = 0.560, grouped validation decreased to R2 = 0.171. This is a materials-science result, not merely a modeling failure: ductility is controlled by microstructural and defect-scale variables that are poorly captured in formula-level literature tables.", styles["BodyQ1"]))
    story.extend(figure_flowable(figs["pred"], "Figure 5. Grouped held-out measured versus predicted values for each target. Hardness shows the strongest family-level predictive behavior, while elongation exhibits broad scatter consistent with missing microstructural and testing-condition information.", styles))

    story.append(Paragraph("4.3 Explainable ML Findings", styles["H2Q1"]))
    story.append(para("SHAP analysis identified physically meaningful drivers. For hardness, leading features included FCC phase indicators, phase label, mean atomic radius, group-number dispersion, Al fraction, radius dispersion, and atomic-size mismatch. These descriptors are consistent with phase-controlled hardening, lattice distortion, and composition-driven strengthening. For yield strength, the top features included test temperature, test type, BCC/FCC indicators, multiphase labels, configurational entropy, and wrought processing. For UTS, test type and phase indicators were dominant, followed by test temperature, Fe fraction, casting/wrought route, and multiphase labels. For elongation, the dominant features were FCC phase label, FCC microstructure, test temperature, processing route, calculated Young's modulus, BCC indicator, atomic-size mismatch, and VEC dispersion.", styles["BodyQ1"]))
    story.extend(figure_flowable(figs["shap"], "Figure 6. SHAP feature-importance summaries for the grouped held-out models. The dominant features are not arbitrary statistical artifacts; they map to known materials variables including phase constitution, test condition, processing route, lattice-size effects, and electronic descriptors.", styles))

    shap_rows = [["Target", "Top SHAP features interpreted from held-out data"]]
    for target, file in [
        ("HV", "top_shap_features_HV.csv"),
        ("YS", "top_shap_features_YS_MPa.csv"),
        ("UTS", "top_shap_features_UTS_MPa.csv"),
        ("Elongation", "top_shap_features_Elongation_pct.csv"),
    ]:
        sh = pd.read_csv(TABLES / file).head(8)
        shap_rows.append([target, ", ".join(sh["feature"].tolist())])
    story.append(make_table(shap_rows, col_widths=[1.0 * inch, 5.45 * inch], font_size=6.7))
    story.append(Paragraph("<b>Table 4.</b> Highest-ranked SHAP features. Feature names follow the reproducible preprocessing pipeline.", styles["Caption"]))

    story.append(Paragraph("4.4 Uncertainty-Aware Interpretation", styles["H2Q1"]))
    story.append(para("The uncertainty analysis shows why point predictions alone are insufficient for alloy design. The 5-95% tree-ensemble intervals had coverage of 0.918 for hardness, 0.779 for yield strength, 0.799 for UTS, and 0.841 for elongation. The mean interval widths were 349.1 HV, 1073.1 MPa, 1283.7 MPa, and 48.4%, respectively. These widths are large, especially for strength and ductility, but they are informative: they indicate when the model is extrapolating with limited confidence.", styles["BodyQ1"]))
    unc_rows = [["Target", "Coverage", "Mean interval width", "Held-out records", "Model"]]
    for _, row in uncertainty.iterrows():
        unc_rows.append([row["target"], fmt(row["coverage"], 3), fmt(row["mean_interval_width"], 1), str(int(row["n_test"])), row["model"]])
    story.append(make_table(unc_rows, col_widths=[1.35 * inch, 0.9 * inch, 1.45 * inch, 1.05 * inch, 1.45 * inch], font_size=7.4))
    story.append(Paragraph("<b>Table 5.</b> Tree-ensemble prediction-interval coverage on grouped held-out data.", styles["Caption"]))
    story.extend(figure_flowable(figs["uncertainty"], "Figure 7. Prediction intervals for grouped held-out samples. Wide intervals in strength and elongation indicate that candidate screening should combine predicted property value with uncertainty and descriptor-domain checks.", styles))

    story.append(Paragraph("5. Discussion", styles["H1Q1"]))
    discussion = [
        "The results support a stricter standard for HEA ML papers. A random split answers the question: can the model interpolate among records sampled from the same literature distribution? A grouped split asks a more useful alloy-design question: can the model generalize to element families it has not seen? The answer differs substantially, especially for yield strength and elongation.",
        "The hardness model retained useful predictive power under grouped validation, suggesting that the available descriptors capture important hardness-controlling variables. In contrast, elongation remained weakly predictable because ductility is strongly controlled by microstructure, defects, testing geometry, and failure mechanisms that are not fully captured by formula, phase label, and processing route.",
        "The SHAP results should be interpreted as model-based evidence rather than direct proof of mechanism. Nevertheless, the dominant features are physically plausible. FCC and BCC indicators represent phase-dependent slip behavior and strengthening; atomic-size mismatch and radius dispersion are linked to lattice distortion; Al fraction is associated with BCC/B2 tendency and strengthening in several HEA families; test temperature and test type reflect measurement conditions that strongly affect reported strength.",
        "The uncertainty intervals expose a practical issue for candidate design. A high predicted yield strength with a 1000 MPa interval width should not be treated as a confident discovery. Candidate selection should therefore use a multi-criterion ranking: high predicted performance, narrow uncertainty, desired phase, realistic descriptor range, and distance from training-domain boundaries.",
    ]
    for p in discussion:
        story.append(para(p, styles["BodyQ1"]))

    story.append(Paragraph("6. Limitations and Future Work", styles["H1Q1"]))
    story.append(bullet_list([
        "The dataset is literature-derived and heterogeneous; processing and testing metadata are incomplete compared with controlled experimental campaigns.",
        "Phase labels are simplified text categories and do not provide phase fractions, precipitate morphology, grain-boundary character, or defect information.",
        "The uncertainty intervals are ensemble-disagreement intervals, not fully calibrated Bayesian predictive distributions.",
        "The study does not yet experimentally validate new candidate alloys. For a stronger Q1 submission, experimental synthesis and validation of top uncertainty-filtered candidates would be the most valuable next step.",
        "Future work should integrate CALPHAD features, microstructure image descriptors, strain-rate metadata, active learning, and candidate screening constrained by density, cost, criticality, and manufacturability.",
    ], styles["BulletQ1"]))

    story.append(Paragraph("7. Conclusions", styles["H1Q1"]))
    story.append(bullet_list([
        "A phase-informed, uncertainty-aware XAI framework was developed for HEA mechanical-property prediction using 1545 public MPEA records.",
        "Grouped alloy-family validation is substantially stricter than random validation and should be reported when ML models are used for alloy discovery.",
        "Hardness was predicted most reliably under grouped validation (R2 = 0.715), while elongation remained difficult (R2 = 0.171).",
        "SHAP analysis linked model predictions to phase state, test condition, processing route, atomic-size descriptors, configurational entropy, and FCC/BCC indicators.",
        "Uncertainty intervals reveal that candidate alloys should be ranked by predicted performance and confidence, not by point prediction alone.",
    ], styles["BulletQ1"]))

    story.append(Paragraph("Data and Code Availability", styles["H1Q1"]))
    story.append(para("The raw dataset was obtained from the public Citrine Informatics MPEA dataset repository. The local experiment script is provided as scripts/run_ml_experiments.py. Generated features, result tables, figures, saved models, and reproducibility notes are stored in the project folders data/processed, tables, figures, experiments, and manuscript.", styles["BodyQ1"]))

    story.append(Paragraph("References", styles["H1Q1"]))
    refs = [
        "Borg, C. K. H., Frey, C., Moh, J., et al. Expanded dataset of mechanical properties and observed phases of multi-principal element alloys. Scientific Data, 2020.",
        "Bajpai, A., Rao, Z., Dixit, A., Biswas, K., and Raabe, D. Interpretable Machine Learning for High-Strength High-Entropy Alloy Design. arXiv:2409.14905, 2024.",
        "Zhao, S., Li, Z., Yin, C., Zhang, Z., Long, T., Yang, J., Cao, R., and Guo, Y. An interpretable stacking ensemble model for high-entropy alloy mechanical property prediction. Frontiers in Materials, 2025.",
        "Ibarra-Hoyos, D., Simmons, Q., and Poon, S. J. Comparing Machine Learning Models for Strength and Ductility in High-Entropy Alloys. High Entropy Alloys and Materials, 2024/2025.",
        "Kamnis, S., and Delibasis, K. High entropy alloy property predictions using a transformer-based language model. Scientific Reports, 2025.",
        "Gao, T., Gao, J., Yang, S., and Zhang, L. Data-driven design of novel lightweight refractory high-entropy alloys with superb hardness and corrosion resistance. npj Computational Materials, 2024.",
        "Poonia, A., Kishor, M., and Ayyagari, K. P. R. Designing of high entropy alloys with high hardness: a metaheuristic approach. Scientific Reports, 2024.",
        "Vazquez, G., Singh, P., Sauceda, D., Couperthwaite, R., Britt, N., Youssef, K., Johnson, D. D., and Arroyave, R. Efficient machine-learning model for fast assessment of elastic properties of high-entropy alloys. Acta Materialia, 2022.",
        "Lundberg, S. M., and Lee, S. I. A unified approach to interpreting model predictions. Advances in Neural Information Processing Systems, 2017.",
        "Breiman, L. Random forests. Machine Learning, 2001.",
    ]
    for i, ref in enumerate(refs, 1):
        story.append(Paragraph(f"{i}. {ref}", styles["Small"]))

    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=A4,
        leftMargin=0.62 * inch,
        rightMargin=0.62 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.62 * inch,
        title="Q1-level working draft - HEA explainable ML manuscript",
    )
    doc.build(story, onFirstPage=page_footer, onLaterPages=page_footer)
    build_markdown(best[["target", "validation", "model", "r2_mean", "rmse_mean", "mae_mean"]].round(4), uncertainty.round(4))


def main() -> None:
    figs = make_all_figures()
    build_pdf(figs)
    print(PDF_PATH)
    print(MD_PATH)


if __name__ == "__main__":
    main()
