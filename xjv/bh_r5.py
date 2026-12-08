"""Check the current Benjamini–Hochberg vectors against R stats::p.adjust.

The families are the finite p-values actually used: reference pixels for the two
primary NDVI schemes. Carbon families are added when their p-maps are present.
"""

from __future__ import annotations

import json
import subprocess

import numpy as np

import config as C
from xjv.stats_core import benjamini_hochberg, gaussian_ar1_kendall_variance

AUDIT = C.OUTPUT_DIR / "audit_r5"
R_SCRIPT = r"""
args <- commandArgs(trailingOnly=TRUE)
p <- scan(args[1], quiet=TRUE)
q <- p.adjust(p, method="BH")
cat(sprintf("n %d\n", length(p)))
cat(sprintf("min_p %.16e\n", min(p)))
cat(sprintf("min_q %.16e\n", min(q)))
cat(sprintf("reject %d\n", sum(q <= 0.05)))
write(format(q, digits=17, scientific=TRUE), file=args[2], ncolumns=1)
"""


def adjusted_p(values: np.ndarray) -> np.ndarray:
    """BH adjusted p-values. NaN stays NaN and is outside the family."""
    values = np.asarray(values, dtype=np.float64)
    adjusted = np.full(values.shape, np.nan, dtype=np.float64)
    finite = np.isfinite(values)
    observed = values[finite]
    count = int(observed.size)
    if count == 0:
        return adjusted
    order = np.argsort(observed, kind="mergesort")
    ranked = observed[order]
    ratio = ranked * count / np.arange(1, count + 1, dtype=np.float64)
    monotone = np.minimum.accumulate(ratio[::-1])[::-1]
    monotone = np.minimum(monotone, 1.0)
    result = np.empty(count, dtype=np.float64)
    result[order] = monotone
    adjusted[finite] = result
    return adjusted


def _family_summary(name: str, p_map: np.ndarray, family: np.ndarray) -> dict:
    selected = family & np.isfinite(p_map)
    values = np.asarray(p_map[selected], dtype=np.float64)
    python_q = adjusted_p(values)
    python_reject = benjamini_hochberg(values, C.FDR_ALPHA)
    folder = AUDIT / "bh_vectors"
    folder.mkdir(parents=True, exist_ok=True)
    p_path = folder / f"{name}_p.txt"
    q_path = folder / f"{name}_q_r.txt"
    np.savetxt(p_path, values, fmt="%.16e")
    completed = subprocess.run(
        ["Rscript", "-e", R_SCRIPT, str(p_path), str(q_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    r_lines = dict(line.split(" ", 1) for line in completed.stdout.splitlines() if line.strip())
    r_q = np.loadtxt(q_path, dtype=np.float64)
    difference = np.max(np.abs(python_q - r_q)) if values.size else 0.0
    summary = {
        "family": name,
        "family_cells": int(values.size),
        "min_p": None if values.size == 0 else float(values.min()),
        "min_adjusted_p_python": None if values.size == 0 else float(python_q.min()),
        "min_adjusted_p_r": None if values.size == 0 else float(r_q.min()),
        "max_abs_adjusted_p_difference": float(difference),
        "python_rejections": int(python_reject.sum()),
        "r_rejections": int(np.sum(r_q <= C.FDR_ALPHA)),
        "rejection_sets_equal": bool(np.array_equal(python_reject, r_q <= C.FDR_ALPHA)),
        "r_stdout": r_lines,
    }
    if difference > 1e-10 or not summary["rejection_sets_equal"]:
        raise RuntimeError(f"BH mismatch for {name}: {summary}")
    print(name, summary["family_cells"], "min_q", summary["min_adjusted_p_r"], "reject", summary["r_rejections"], flush=True)
    return summary


def _variance_check() -> dict:
    years = np.arange(2001, 2025)
    rho0 = gaussian_ar1_kendall_variance(years, 0.0)
    rho06 = gaussian_ar1_kendall_variance(years, 0.6)
    classical = 24 * 23 * (48 + 5) / 18.0
    return {
        "setting": "24 consecutive years, unit-variance Gaussian AR(1), no ties",
        "var_s_rho0": rho0,
        "classical_mk": classical,
        "var_s_rho0.6": rho06,
        "rho0_matches_classical": abs(rho0 - classical) < 1e-6,
        "reviewer_rho0.6_reference": 5017.7836,
        "abs_diff_from_reviewer_rho0.6": abs(rho06 - 5017.7836),
    }


def main() -> None:
    AUDIT.mkdir(parents=True, exist_ok=True)
    reference = np.load(C.OUTPUT_DIR / "analysis_pack.npz")["reference"].astype(bool)
    primary = np.load(AUDIT.parent / "audit_r4" / "primary_p.npz")
    summaries = [
        _family_summary("mcd43_primary_reference", primary["mcd43"], reference),
        _family_summary("mod13_primary_reference", primary["mod13"], reference),
    ]
    carbon_path = AUDIT / "carbon_p.npz"
    if carbon_path.exists():
        carbon = np.load(carbon_path)
        family = carbon["family"].astype(bool)
        for name in ("pml_gpp", "pml_et", "mod17", "mod16"):
            summaries.append(_family_summary(f"carbon_{name}", carbon[name], family))
    payload = {"ndvi_and_any_saved_carbon": summaries, "variance_check": _variance_check()}
    (AUDIT / "bh_r5.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload["variance_check"], indent=2), flush=True)


if __name__ == "__main__":
    main()
