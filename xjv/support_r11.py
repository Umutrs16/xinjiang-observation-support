"""Correct the vegetation domain, the common water-use support, and the joint NDVI years.

Writes outputs/audit_r11. Does not rewrite audit_r9, audit_r10, or results.json.
"""

from __future__ import annotations

import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

import config as C
from xjv.analyze import apply_validity, load_band, load_grid
from xjv.support_r9 import _clean
import xjv.support_r10 as r10

OUT = C.OUTPUT_DIR / "audit_r11"
YEARS = r10.YEARS


def _standardized_ipw(stack, reference, area, features):
    design = r10._design(stack, reference, area, features)
    continuous = {"year", "elevation_km", "aridity", "irrigation_percent", "latitude"}
    x = design["x"].copy()
    for index, name in enumerate(design["names"]):
        if name not in continuous:
            continue
        column = x[:, index]
        finite = np.isfinite(column)
        center = float(np.mean(column[finite]))
        scale = float(np.std(column[finite]))
        x[:, index] = (column - center) / scale if scale else 0.0
    squares = [x[:, index] ** 2 for index, name in enumerate(design["names"]) if name in continuous]
    quadratic = np.column_stack([x, *squares])
    y = design["y"]
    good = np.isfinite(x).all(axis=1) & np.isfinite(quadratic).all(axis=1)

    def cv(matrix):
        unique = np.unique(design["block"])
        fold_id = np.random.default_rng(20261211).integers(0, 5, size=unique.size)
        fold_of = {int(block): int(fold) for block, fold in zip(unique, fold_id)}
        pixel_fold = np.array([fold_of[int(block)] for block in design["block"]])
        fold_row = np.tile(pixel_fold, design["observed"].shape[0])
        held_y, held_p = [], []
        for fold in range(5):
            train = good & (fold_row != fold)
            test = good & (fold_row == fold)
            model = LogisticRegression(max_iter=500, solver="lbfgs")
            model.fit(matrix[train], y[train].astype(int))
            held_y.append(y[test])
            held_p.append(model.predict_proba(matrix[test])[:, 1])
        held_y = np.concatenate(held_y)
        held_p = np.concatenate(held_p)
        return {"auc": float(roc_auc_score(held_y, held_p)), "brier": float(brier_score_loss(held_y, held_p))}

    model = LogisticRegression(max_iter=500, solver="lbfgs")
    model.fit(x[good], y[good].astype(int))
    probability = np.full(y.shape, np.nan)
    probability[good] = model.predict_proba(x[good])[:, 1]
    shaped = probability.reshape(design["observed"].shape)
    linear = r10._ipw_series(stack, area, design["rows"], design["cols"], design["observed"], shaped, None)
    return {
        "note": "Continuous covariates are centered and scaled inside this sensitivity. The primary reweighted slope remains the unstandardized linear fit.",
        "standardized_linear_spatial_cv": cv(x),
        "standardized_linear_slope_per_decade": linear["slope_per_decade"],
        "standardized_quadratic_spatial_cv": cv(quadratic),
    }


def _year_balance(stack, reference, area, features):
    design = r10._design(stack, reference, area, features)
    observed = design["observed"]
    rows = []
    for year_index, year in enumerate(C.YEARS):
        if int(year) not in (2001, 2002, 2004, 2024):
            continue
        seen = observed[year_index]
        weights = design["area"]
        for index, name in enumerate(design["pixel_names"]):
            column = design["pixel"][:, index]
            finite = np.isfinite(column)
            population = column[finite]
            scale = float(np.std(population))
            if scale == 0 or not np.any(seen & finite):
                continue
            reference_mean = float(np.sum(weights[finite] * population) / np.sum(weights[finite]))
            before = column[seen & finite]
            before_w = weights[seen & finite]
            before_mean = float(np.sum(before_w * before) / np.sum(before_w))
            rows.append({
                "year": int(year),
                "covariate": name,
                "area_weighted_difference": (before_mean - reference_mean) / scale,
            })
    return rows


def _power_key(stack, reference):
    enough = reference & (np.isfinite(stack).sum(axis=0) >= C.MIN_VALID_YEARS)
    masks = np.transpose(np.isfinite(stack[:, enough]), (1, 0))
    rng = np.random.default_rng(20261217)
    plan = (
        (0.6, 0.6, 0.0, 0.0, False),
        (0.8, 0.6, 0.0, 0.0, False),
        (0.6, 0.6, 0.2, 0.25, False),
        (0.6, 0.6, 0.2, 0.5, False),
        (0.6, 0.6, 0.2, 0.5, True),
    )
    rows = []
    for true_rho, test_rho, beta, pi, gaps in plan:
        reps = [
            r10._power_case(rng, 2000, true_rho, test_rho, beta, pi, masks if gaps else None, False)
            for _ in range(100)
        ]
        def collect(name):
            values = np.array([row[name] for row in reps if row[name] is not None], dtype=np.float64)
            return {
                "mean": float(values.mean()),
                "sd": float(values.std(ddof=1)),
            }
        rows.append({
            "true_rho": true_rho,
            "test_rho": test_rho,
            "beta_sd_per_year": beta,
            "pi": pi,
            "realistic_missingness": gaps,
            "series": 2000,
            "replicates": 100,
            "raw_false_positive": collect("raw_false_positive"),
            "false_discovery_proportion": collect("fdp"),
            "detection": collect("detection"),
        })
        print("power key", true_rho, test_rho, beta, pi, gaps, rows[-1]["raw_false_positive"]["mean"], flush=True)
    return {
        "seed": 20261217,
        "note": "One hundred replicates of 2,000 series. This does not replace the calibration of 8,000 series. The shared spatial factor used elsewhere is a sensitivity, not a fitted covariance.",
        "scenarios": rows,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    r10.OUT = OUT
    grid, _points, _summary = load_grid()
    area = grid["area_km2"].astype(np.float64)
    xinjiang = grid["mask"] == 1
    reference = np.load(C.OUTPUT_DIR / "analysis_pack.npz")["reference"].astype(bool)
    pack = np.load(C.OUTPUT_DIR / "analysis_pack.npz")
    aux = np.load(C.OUTPUT_DIR / "aux_pack.npz")
    stack = apply_validity(
        load_band("mcd43_metrics", "strict_NDVI_mean"),
        load_band("mcd43_metrics", "strict_count"),
        float(C.NOMINAL_MCD43_ANCHORS),
        C.VALID_FRAC,
    )
    from xjv.support_r10 import _region_features

    region, north, east = _region_features(stack.shape[1:])
    latitude = np.broadcast_to((C.LAT_MAX - (np.arange(stack.shape[1]) + 0.5) * C.RES)[:, None], stack.shape[1:]).copy()
    features = {
        "elevation_km": pack["elevation"] / 1000.0,
        "aridity": aux["ai"],
        "irrigation_percent": aux["irrigation_mean"],
        "latitude": latitude,
        "north": north,
        "east": east,
    }
    print("flux", flush=True)
    flux = r10._flux(
        area, xinjiang, stack, reference,
        aux["ai_class"].astype(np.int16), aux["irrigation_mean"], pack["cohort"].astype(np.int16),
    )
    print("ipw sensitivity", flush=True)
    ipw = {
        "standardized": _standardized_ipw(stack, reference, area, features),
        "area_weighted_year_balance": _year_balance(stack, reference, area, features),
    }
    print("ipw refit 500", flush=True)
    design = r10._design(stack, reference, area, features)
    slopes = r10._refit_bootstrap(design, stack, 500)
    finite = slopes[np.isfinite(slopes)]
    low, high = np.quantile(finite, [0.025, 0.975])
    ipw["refit_interval_500"] = {
        "seed": r10.SEED_IPW,
        "draws": 500,
        "interval95": [float(low), float(high)],
        "finite_draws": int(finite.size),
        "note": "Same unstandardized logistic model and seed as the 80-draw interval. The percentile uses 500 draws.",
    }
    print("power key", flush=True)
    payload = {"flux": flux, "ipw_sensitivity": ipw, "power_key": _power_key(stack, reference)}
    (OUT / "r11.json").write_text(json.dumps(_clean(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", OUT / "r11.json", flush=True)


if __name__ == "__main__":
    main()
