"""Miedema-model mixing enthalpy for HEA compositions.

Elemental parameters (phi = phi* in V; nws = n_ws^{1/3}; V = V_m^{2/3}) from
de Boer et al., Cohesion in Metals (1988), as tabulated in Takeuchi & Inoue
(Mater. Trans. 2005) and the matminer Miedema dataset. Non-transition and
rare-earth elements (B, C, Ca, Li, Nd, Sc, Y) carry larger uncertainty.
"""
from __future__ import annotations

import itertools

import numpy as np

ELEM = {
    "Ag": {"phi": 4.45, "nws": 1.39, "V": 4.72},
    "Al": {"phi": 4.20, "nws": 1.39, "V": 4.64},
    "B":  {"phi": 4.75, "nws": 1.55, "V": 2.80},
    "C":  {"phi": 6.24, "nws": 1.90, "V": 1.80},
    "Ca": {"phi": 2.55, "nws": 0.91, "V": 8.80},
    "Co": {"phi": 5.10, "nws": 1.75, "V": 3.55},
    "Cr": {"phi": 4.65, "nws": 1.73, "V": 3.70},
    "Cu": {"phi": 4.45, "nws": 1.47, "V": 3.70},
    "Fe": {"phi": 4.93, "nws": 1.77, "V": 3.69},
    "Ga": {"phi": 4.10, "nws": 1.31, "V": 5.20},
    "Hf": {"phi": 3.55, "nws": 1.43, "V": 5.60},
    "Li": {"phi": 2.85, "nws": 0.98, "V": 5.50},
    "Mg": {"phi": 3.45, "nws": 1.17, "V": 5.80},
    "Mn": {"phi": 4.45, "nws": 1.61, "V": 3.78},
    "Mo": {"phi": 4.65, "nws": 1.77, "V": 4.45},
    "Nb": {"phi": 4.00, "nws": 1.62, "V": 4.89},
    "Nd": {"phi": 3.19, "nws": 1.06, "V": 7.05},
    "Ni": {"phi": 5.20, "nws": 1.75, "V": 3.52},
    "Pd": {"phi": 5.45, "nws": 1.67, "V": 4.28},
    "Re": {"phi": 5.40, "nws": 1.86, "V": 4.36},
    "Sc": {"phi": 3.25, "nws": 1.27, "V": 6.10},
    "Si": {"phi": 4.70, "nws": 1.50, "V": 4.20},
    "Sn": {"phi": 4.15, "nws": 1.24, "V": 6.40},
    "Ta": {"phi": 4.05, "nws": 1.63, "V": 4.89},
    "Ti": {"phi": 3.65, "nws": 1.47, "V": 4.82},
    "V":  {"phi": 4.25, "nws": 1.64, "V": 4.12},
    "W":  {"phi": 4.80, "nws": 1.81, "V": 4.50},
    "Y":  {"phi": 3.20, "nws": 1.21, "V": 7.34},
    "Zn": {"phi": 4.10, "nws": 1.32, "V": 4.40},
    "Zr": {"phi": 3.40, "nws": 1.39, "V": 5.80},
}

# transition metals (for P and R selection)
TRANSITION = {"Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
              "Y", "Zr", "Nb", "Mo", "Pd", "Ag", "Hf", "Ta", "W", "Re"}
QP = 9.4          # Q/P
# R/P for transition-metal / p-metal pairs (empirical, valence-dependent)
RP = {"Al": 1.9, "Ga": 1.9, "Si": 3.2, "Sn": 2.1, "Zn": 1.0, "B": 2.1,
      "C": 2.1, "Mg": 0.4}


def _pair_enthalpy(a: str, b: str) -> float:
    """Equiatomic binary mixing enthalpy (kJ/mol) via the regular Miedema model."""
    pa, pb = ELEM[a], ELEM[b]
    a_tm, b_tm = a in TRANSITION, b in TRANSITION
    if a_tm and b_tm:
        P = 14.2
    elif (not a_tm) and (not b_tm):
        P = 10.7
    else:
        P = 12.35
    # R/P nonzero only for TM + p-metal pair
    rp = 0.0
    if a_tm ^ b_tm:
        p_metal = b if a_tm else a
        rp = RP.get(p_metal, 0.0)
    dphi = pa["phi"] - pb["phi"]
    dnws = pa["nws"] - pb["nws"]
    bracket = -(dphi ** 2) + QP * (dnws ** 2) - rp
    inv = pa["nws"] ** -1 + pb["nws"] ** -1  # n_ws^{-1/3} sum (nws already ^1/3)
    # infinite-dilution interfacial enthalpies (A in B and B in A)
    dH_a_in_b = 2 * P * pa["V"] / inv * bracket
    dH_b_in_a = 2 * P * pb["V"] / inv * bracket
    # regular-solution equiatomic value
    return 0.125 * (dH_a_in_b + dH_b_in_a)


def enthalpy_of_mixing(fractions: dict[str, float]) -> float:
    """Regular-solution HEA mixing enthalpy: sum 4 dH_ij c_i c_j."""
    els = [e for e in fractions if e in ELEM and fractions[e] > 0]
    tot = sum(fractions[e] for e in els)
    c = {e: fractions[e] / tot for e in els}
    H = 0.0
    for i, j in itertools.combinations(els, 2):
        H += 4.0 * _pair_enthalpy(i, j) * c[i] * c[j]
    return H


if __name__ == "__main__":
    checks = {
        "CoCrFeMnNi": {e: 1 for e in ["Co", "Cr", "Fe", "Mn", "Ni"]},
        "AlCoCrFeNi": {e: 1 for e in ["Al", "Co", "Cr", "Fe", "Ni"]},
        "CoCrFeNi": {e: 1 for e in ["Co", "Cr", "Fe", "Ni"]},
        "NbMoTaW": {e: 1 for e in ["Nb", "Mo", "Ta", "W"]},
    }
    ref = {"CoCrFeMnNi": -4.2, "AlCoCrFeNi": -12.3, "CoCrFeNi": -3.8, "NbMoTaW": -6.5}
    for name, comp in checks.items():
        h = enthalpy_of_mixing(comp)
        print(f"{name:12s} Miedema={h:6.2f}  ref={ref[name]:6.1f}  kJ/mol")
