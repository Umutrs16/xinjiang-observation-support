"""Round-4 checks. Writes outputs/audit_r12 and does not rewrite r10 or r11.

The primary inverse-probability model is a linear logistic regression with
continuous covariates centered and scaled inside the fitted sample. Binary
covariates stay in their original coding. The unstandardized fit is retained
as a sensitivity.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

import config as C
from xjv.analyze import apply_validity, load_band, load_grid, to_coarse
from xjv.stats_core import theil_sen_slope
from xjv.support_r9 import _clean, _ipw_series
import xjv.support_r10 as r10

OUT = C.OUTPUT_DIR / "audit_r12"
ARCHIVE = None
SEED_IPW = 20261218
SEED_DISJOINT = 20261219
CONTINUOUS = {"year", "elevation_km", "aridity", "irrigation_percent", "latitude"}
MAX_ITER = 2000


def _scale_from(matrix: np.ndarray, continuous_index: list[int]) -> tuple[np.ndarray, np.ndarray]:
    center = np.zeros(matrix.shape[1], dtype=np.float64)
    scale = np.ones(matrix.shape[1], dtype=np.float64)
    for index in continuous_index:
        column = matrix[:, index]
        finite = np.isfinite(column)
        center[index] = float(np.mean(column[finite]))
        width = float(np.std(column[finite]))
        scale[index] = width if width > 0 else 1.0
    return center, scale


def _apply_scale(matrix, center, scale):
    return (matrix - center) / scale


def _fit(x, y):
    model = LogisticRegression(solver="lbfgs", max_iter=MAX_ITER)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(x, y.astype(np.int8))
    iterations = int(np.max(model.n_iter_))
    return model, iterations, iterations < MAX_ITER


def _metrics(y, probability) -> dict:
    finite = np.isfinite(probability)
    return {
        "auc": float(roc_auc_score(y[finite], probability[finite])),
        "brier": float(brier_score_loss(y[finite], probability[finite])),
    }


def _features(stack, pack, aux):
    region, north, east = r10._region_features(stack.shape[1:])
    latitude = np.broadcast_to(
        (C.LAT_MAX - (np.arange(stack.shape[1]) + 0.5) * C.RES)[:, None],
        stack.shape[1:],
    ).copy()
    return {
        "elevation_km": pack["elevation"] / 1000.0,
        "aridity": aux["ai"],
        "irrigation_percent": aux["irrigation_mean"],
        "latitude": latitude,
        "north": north,
        "east": east,
    }


def _ipw(stack, reference, area, features) -> dict:
    design = r10._design(stack, reference, area, features)
    continuous_index = [index for index, name in enumerate(design["names"]) if name in CONTINUOUS]
    y = design["y"]
    good = design["good"]
    raw = design["x"]
    raw_model, raw_iterations, raw_converged = _fit(raw[good], y[good])
    raw_probability = np.full(y.shape, np.nan)
    raw_probability[good] = raw_model.predict_proba(raw[good])[:, 1]
    raw_shaped = raw_probability.reshape(design["observed"].shape)
    raw_series = _ipw_series(stack, area, design["rows"], design["cols"], design["observed"], raw_shaped, None)

    center, scale = _scale_from(raw[good], continuous_index)
    scaled = _apply_scale(raw, center, scale)
    model, iterations, converged = _fit(scaled[good], y[good])
    probability = np.full(y.shape, np.nan)
    probability[good] = model.predict_proba(scaled[good])[:, 1]
    shaped = probability.reshape(design["observed"].shape)
    series = _ipw_series(stack, area, design["rows"], design["cols"], design["observed"], shaped, None)
    caps = {}
    for cap in (10.0, 20.0, 50.0, None):
        fitted = _ipw_series(stack, area, design["rows"], design["cols"], design["observed"], shaped, cap)
        caps["uncapped" if cap is None else f"cap_{int(cap)}"] = fitted["slope_per_decade"]

    weights = np.divide(1.0, probability, out=np.zeros_like(probability), where=np.isfinite(probability) & (probability > 0))
    observed_weights = weights[y == 1]
    quantiles = {
        str(prob): float(np.quantile(observed_weights[np.isfinite(observed_weights)], prob))
        for prob in (0.5, 0.9, 0.95, 0.99, 1.0)
    }
    smd = []
    for index, name in enumerate(design["names"]):
        column = raw[:, index]
        finite = good & np.isfinite(column)
        population = column[finite]
        width = float(np.std(population))
        if width == 0:
            continue
        before = column[finite & (y == 1)]
        after_w = weights[finite & (y == 1)]
        smd.append({
            "covariate": name,
            "before": float((before.mean() - population.mean()) / width),
            "after": float((np.sum(after_w * before) / np.sum(after_w) - population.mean()) / width),
        })

    unique = np.unique(design["block"])
    fold_id = np.random.default_rng(SEED_IPW).integers(0, 5, size=unique.size)
    fold_of = {int(block): int(fold) for block, fold in zip(unique, fold_id)}
    pixel_fold = np.array([fold_of[int(block)] for block in design["block"]])
    fold_row = np.tile(pixel_fold, design["observed"].shape[0])
    held_y, held_p = [], []
    fold_iterations = []
    for fold in range(5):
        train = good & (fold_row != fold)
        test = good & (fold_row == fold)
        fold_center, fold_scale = _scale_from(raw[train], continuous_index)
        fold_model, fold_iter, _ok = _fit(_apply_scale(raw[train], fold_center, fold_scale), y[train])
        fold_iterations.append(fold_iter)
        held_y.append(y[test])
        held_p.append(fold_model.predict_proba(_apply_scale(raw[test], fold_center, fold_scale))[:, 1])
    spatial = _metrics(np.concatenate(held_y), np.concatenate(held_p))

    year_rows = []
    pixel_weights = design["area"]
    for year_index, year in enumerate(C.YEARS):
        seen = design["observed"][year_index]
        for index, name in enumerate(design["pixel_names"]):
            if name not in {"elevation_km", "latitude", "aridity", "irrigation_percent"}:
                continue
            column = design["pixel"][:, index]
            finite = np.isfinite(column)
            width = float(np.std(column[finite]))
            if width == 0 or not np.any(seen & finite):
                continue
            reference_mean = float(np.sum(pixel_weights[finite] * column[finite]) / np.sum(pixel_weights[finite]))
            before_take = seen & finite
            before_mean = float(np.sum(pixel_weights[before_take] * column[before_take]) / np.sum(pixel_weights[before_take]))
            after_take = before_take & np.isfinite(shaped[year_index]) & (shaped[year_index] > 0)
            after_weight = pixel_weights[after_take] / shaped[year_index, after_take]
            after_mean = float(np.sum(after_weight * column[after_take]) / np.sum(after_weight))
            year_rows.append({
                "year": int(year),
                "covariate": name,
                "before": (before_mean - reference_mean) / width,
                "after": (after_mean - reference_mean) / width,
            })
    print("ipw point", series["slope_per_decade"], "iterations", iterations, flush=True)
    return {
        "design": design,
        "continuous_index": continuous_index,
        "shaped": shaped,
        "summary": {
            "primary": "standardized linear logistic",
            "continuous_covariates_scaled": sorted(CONTINUOUS),
            "binary_covariates_unscaled": ["terra_only_calendar_year", "north", "east"],
            "solver": "lbfgs",
            "max_iter": MAX_ITER,
            "penalty": "l2",
            "full_sample_iterations": iterations,
            "full_sample_converged": converged,
            "in_sample": _metrics(y[good], probability[good]),
            "spatial_block_cv": spatial,
            "spatial_cv_iterations": fold_iterations,
            "spatial_cv_note": "The scaler is fit on the training blocks of each fold and applied to the held-out blocks.",
            "slope_per_decade": series["slope_per_decade"],
            "effective_sample_size_min": series["effective_sample_size_min"],
            "max_inverse_probability": series["max_inverse_probability"],
            "caps": caps,
            "weight_quantiles_among_observed": quantiles,
            "standardized_mean_differences": smd,
            "year_balance": year_rows,
            "unstandardized_sensitivity": {
                "slope_per_decade": raw_series["slope_per_decade"],
                "iterations": raw_iterations,
                "converged": raw_converged,
                "in_sample": _metrics(y[good], raw_probability[good]),
                "note": "Same covariates and penalty, without centering or scaling. Not the primary estimator.",
            },
        },
    }


def _bootstrap(stack, area, prepared, draws: int = 500) -> dict:
    design = prepared["design"]
    continuous_index = prepared["continuous_index"]
    rng = np.random.default_rng(SEED_IPW)
    unique, inverse = np.unique(design["block"], return_inverse=True)
    groups = [np.flatnonzero(inverse == index) for index in range(unique.size)]
    slopes = np.empty(draws)
    iterations = np.empty(draws, dtype=np.int32)
    converged = np.empty(draws, dtype=bool)
    for draw in range(draws):
        chosen = rng.integers(0, unique.size, size=unique.size)
        index = np.concatenate([groups[int(block)] for block in chosen])
        rows, cols = design["rows"][index], design["cols"][index]
        observed = np.isfinite(stack[:, rows, cols])
        n_pix = index.size
        year = np.repeat(r10.YEARS, n_pix)
        columns = [year, (year <= 2002).astype(np.float64)]
        for column in design["pixel"][index].T:
            columns.append(np.tile(column, observed.shape[0]))
        x = np.column_stack(columns)
        y = observed.ravel(order="C")
        good = np.isfinite(x).all(axis=1)
        center, scale = _scale_from(x[good], continuous_index)
        model, used, ok = _fit(_apply_scale(x[good], center, scale), y[good])
        probability = np.full(y.shape, np.nan)
        probability[good] = model.predict_proba(_apply_scale(x[good], center, scale))[:, 1]
        shaped = probability.reshape(observed.shape)
        pixel_area = design["area"][index]
        series = np.empty(observed.shape[0])
        for time in range(observed.shape[0]):
            use = observed[time] & np.isfinite(shaped[time]) & (shaped[time] > 0)
            if not np.any(use):
                series[time] = np.nan
                continue
            weight = pixel_area[use] / shaped[time, use]
            series[time] = float(np.sum(weight * stack[time, rows[use], cols[use]]) / np.sum(weight))
        slopes[draw] = float(theil_sen_slope(r10.YEARS, series[None, :])[0] * 10.0)
        iterations[draw] = used
        converged[draw] = ok
        if draw % 25 == 0:
            print("ipw draw", draw, slopes[draw], used, ok, flush=True)
    finite = slopes[np.isfinite(slopes)]
    low, high = np.quantile(finite, [0.025, 0.975])
    np.savez_compressed(OUT / "ipw_bootstrap.npz", slopes=slopes, iterations=iterations, converged=converged)
    return {
        "seed": SEED_IPW,
        "draws": draws,
        "estimate": prepared["summary"]["slope_per_decade"],
        "interval95": [float(low), float(high)],
        "finite_draws": int(finite.size),
        "converged_draws": int(converged.sum()),
        "convergence_proportion": float(converged.mean()),
        "iteration_median": float(np.median(iterations)),
        "iteration_max": int(iterations.max()),
        "note": "Each draw resamples 0.5° blocks, refits the scaler on that draw, and refits the linear logistic model with a 2,000-iteration limit.",
    }


def _regional_slope(values, weights, years) -> float:
    series = np.empty(len(years))
    for index, year in enumerate(years):
        finite = np.isfinite(values[:, year])
        if not np.any(finite):
            series[index] = np.nan
            continue
        series[index] = float(np.sum(weights[finite] * values[finite, year]) / np.sum(weights[finite]))
    return float(theil_sen_slope(np.asarray(years, dtype=np.float64) + 2001, series[None, :])[0] * 10.0)


def _disjoint(values, weights, blocks) -> dict:
    finite = np.isfinite(values)
    complete_24 = finite.all(axis=1)
    complete_late = finite[:, 3:].all(axis=1)
    added = complete_late & ~complete_24
    late_years = list(range(3, 24))
    reference_area = float(weights.sum())
    rows = {
        "complete_2001_2024": complete_24,
        "added_2004_2024": added,
        "complete_2004_2024": complete_late,
    }
    summary = {}
    for name, mask in rows.items():
        summary[name] = {
            "pixels": int(mask.sum()),
            "area_km2": float(weights[mask].sum()),
            "fraction_of_reference": float(weights[mask].sum() / reference_area),
            "slope_2004_2024": _regional_slope(values[mask], weights[mask], late_years),
        }
    unique = np.unique(blocks)
    groups = {int(code): np.flatnonzero(blocks == code) for code in unique}
    codes = np.array(sorted(groups))
    rng = np.random.default_rng(SEED_DISJOINT)
    difference = np.empty(1000)
    for draw in range(1000):
        chosen = rng.choice(codes, size=codes.size, replace=True)
        index = np.concatenate([groups[int(code)] for code in chosen])
        left = added[index]
        right = complete_24[index]
        if left.sum() < 10 or right.sum() < 10:
            difference[draw] = np.nan
            continue
        difference[draw] = (
            _regional_slope(values[index][left], weights[index][left], late_years)
            - _regional_slope(values[index][right], weights[index][right], late_years)
        )
    finite_draws = difference[np.isfinite(difference)]
    point = summary["added_2004_2024"]["slope_2004_2024"] - summary["complete_2001_2024"]["slope_2004_2024"]
    np.savez_compressed(OUT / "disjoint_bootstrap.npz", difference=difference)
    return {
        "window": "2004-2024",
        "note": "The 2004–2024 complete set contains the 24-year set. The added pixels are the remainder. The interval resamples 0.5° blocks and is the added-set slope minus the 24-year-set slope.",
        "sets": summary,
        "paired_difference": {
            "seed": SEED_DISJOINT,
            "draws": 1000,
            "estimate": point,
            "interval95": [float(x) for x in np.quantile(finite_draws, [0.025, 0.975])],
            "finite_draws": int(finite_draws.size),
        },
    }


def _coverage(ndvi, row, col, area) -> list[dict]:
    flux = np.load(ARCHIVE / "flux_support.npz")
    tested = flux["tested"].astype(bool)
    original = (
        np.isfinite(flux["pml_gpp"])
        & np.isfinite(flux["pml_et"])
        & np.isfinite(flux["mod17"])
        & np.isfinite(flux["mod16"])
    )
    coarse_row = row // 2
    coarse_col = col // 2
    height, width = tested.shape
    reference_area = np.zeros((height, width), dtype=np.float64)
    np.add.at(reference_area, (coarse_row, coarse_col), area)
    means = np.full((24, height, width), np.nan)
    fractions = np.zeros((24, height, width))
    for time in range(24):
        valid = np.isfinite(ndvi[time])
        numerator = np.zeros((height, width))
        denominator = np.zeros((height, width))
        np.add.at(numerator, (coarse_row[valid], coarse_col[valid]), area[valid] * ndvi[time, valid])
        np.add.at(denominator, (coarse_row[valid], coarse_col[valid]), area[valid])
        good = denominator > 0
        means[time, good] = numerator[good] / denominator[good]
        base = reference_area > 0
        fractions[time, base] = denominator[base] / reference_area[base]
    cubes = {name: flux[name] for name in ("pml_gpp", "mod17", "pml_et", "mod16")}
    rows = []
    for label, threshold in (("any valid reference pixel", 0.0), (">=50% of reference area", 0.5), (">=70% of reference area", 0.7), ("100% of reference area", 1.0)):
        allowed = original & np.isfinite(means) & (fractions >= threshold) & tested
        ndvi_slope = r10._cell_slopes(means, allowed)
        record = {"rule": label, "cells": 0}
        for name, cube in cubes.items():
            flux_slope = r10._cell_slopes(cube, allowed)
            both = tested & np.isfinite(ndvi_slope) & np.isfinite(flux_slope)
            record["cells"] = int(both.sum())
            record[name] = float(spearmanr(ndvi_slope[both], flux_slope[both]).statistic)
        rows.append(record)
        print("coverage", label, record["cells"], record["pml_gpp"], flush=True)
    return rows


def _identical_years() -> dict:
    flux = np.load(ARCHIVE / "flux_support.npz")
    tested = flux["tested"].astype(bool)
    vegetation = flux["vegetation"].astype(bool)
    old_valid = flux["old_valid"].astype(bool)
    original = (
        np.isfinite(flux["pml_gpp"])
        & np.isfinite(flux["pml_et"])
        & np.isfinite(flux["mod17"])
        & np.isfinite(flux["mod16"])
    )
    retained = vegetation & tested & (old_valid.sum(axis=0) >= 20)
    removed = retained & original & ~old_valid
    return {
        "retained_cells": int(retained.sum()),
        "cell_years_removed_by_calendar_restriction": int(removed.sum()),
        "identical_year_sets": bool(removed.sum() == 0),
    }


def _barren(area, xinjiang, reference, cohort) -> dict:
    dominant = r10._coarse_class(cohort.astype(np.int16), area)
    flux = np.load(ARCHIVE / "flux_support.npz")
    inside = to_coarse(xinjiang.astype(np.float32), area, how="sum")
    reference_area = to_coarse(reference.astype(np.float32), area, how="sum")
    barren = dominant == 6
    candidates = flux["vegetation"].astype(bool)
    share = reference_area / np.where(inside > 0, inside, np.nan)
    return {
        "definition": "Reference vegetation requires a median early NDVI above 0.10 and is not a dominant-class land-cover rule. The stable-barren label is the area-dominant MCD12Q1 cohort. A cell can meet both.",
        "vegetation_candidates_with_dominant_barren": int((candidates & barren).sum()),
        "median_reference_fraction_in_those_candidates": float(np.nanmedian(share[candidates & barren])),
        "minimum_reference_fraction_in_those_candidates": float(np.nanmin(share[candidates & barren])),
    }


def _save(payload) -> None:
    (OUT / "r12.json").write_text(json.dumps(_clean(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pixels = np.load(ARCHIVE / "ndvi_reference_pixels_0.05deg.npz")
    ndvi = pixels["ndvi_mcd43_strict"]
    if ndvi.shape[0] != 24:
        ndvi = ndvi.T
    values = np.transpose(ndvi)
    weights = pixels["area_km2"].astype(np.float64)
    print("disjoint", flush=True)
    disjoint = _disjoint(values, weights, pixels["block_id"])
    print(disjoint["sets"], disjoint["paired_difference"], flush=True)
    print("coverage", flush=True)
    coverage = _coverage(ndvi, pixels["row"], pixels["col"], weights)
    print("years", flush=True)
    years = _identical_years()
    print(years, flush=True)
    grid, _points, _summary = load_grid()
    area = grid["area_km2"].astype(np.float64)
    pack = np.load(C.OUTPUT_DIR / "analysis_pack.npz")
    reference = pack["reference"].astype(bool)
    barren = _barren(area, grid["mask"] == 1, reference, pack["cohort"])
    print(barren, flush=True)
    coarse_area = to_coarse(area, np.ones_like(area), how="sum")
    np.savez_compressed(OUT / "grid_cell_area.npz", coarse_area_km2=coarse_area.astype(np.float64))
    payload = {
        "disjoint": disjoint,
        "ndvi_coverage_sensitivity": coverage,
        "calendar_years_on_retained_cells": years,
        "stable_barren": barren,
    }
    _save(payload)
    print("ipw", flush=True)
    stack = apply_validity(
        load_band("mcd43_metrics", "strict_NDVI_mean"),
        load_band("mcd43_metrics", "strict_count"),
        float(C.NOMINAL_MCD43_ANCHORS),
        C.VALID_FRAC,
    )
    aux = np.load(C.OUTPUT_DIR / "aux_pack.npz")
    prepared = _ipw(stack, reference, area, _features(stack, pack, aux))
    payload["ipw"] = prepared["summary"]
    _save(payload)
    print("bootstrap", flush=True)
    payload["ipw_bootstrap"] = _bootstrap(stack, area, prepared, 500)
    _save(payload)
    print("wrote", OUT / "r12.json", flush=True)


if __name__ == "__main__":
    main()
