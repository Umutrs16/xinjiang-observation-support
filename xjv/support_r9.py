"""Observation-support checks requested after the Journal of Arid Land rejection.

Reads stored grids and writes outputs/audit_r9. Does not call analyze.main,
does not rewrite results.json, and does not replace the published bootstrap.
The 2001–2024 paired draws reuse seed 20261112 so the dynamic margin can be
checked against the published interval. The 2004–2024 interval uses seed
20261207 and is a sensitivity, not a second published interval.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

import config as C
from xjv.analyze import apply_validity, block_codes, load_band, load_grid, weighted_mean
from xjv.stats_core import benjamini_hochberg, mann_kendall_gaussian_ar1, mann_kendall_hamed_rao, theil_sen_slope

OUT = C.OUTPUT_DIR / "audit_r9"
YEARS = np.asarray(C.YEARS, dtype=np.float64)
WINDOWS = (
    (2001, 2024),
    (2002, 2024),
    (2003, 2024),
    (2004, 2024),
    (2005, 2024),
    (2001, 2023),
    (2003, 2023),
)
AI_NAMES = ("hyper-arid", "arid", "semi-arid", "dry sub-humid", "humid")
COHORT_NAMES = {
    1: "stable natural vegetation",
    2: "stable cropland",
    3: "natural vegetation to cropland",
    4: "barren to cropland",
    6: "stable barren",
    7: "other or mixed",
}
IRRIGATION = ((0.0, 0.0, "0"), (0.0, 10.0, "0–10"), (10.0, 50.0, "10–50"), (50.0, 100.0, ">50"))


def _clean(value):
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def _years(start: int, end: int) -> np.ndarray:
    return np.flatnonzero((YEARS >= start) & (YEARS <= end))


def _sen(index: np.ndarray, series: np.ndarray) -> float:
    slope = theil_sen_slope(YEARS[index], np.asarray(series, dtype=np.float64)[None, :])[0]
    return float(slope * 10.0)


def _dynamic(stack, mask, area, index) -> np.ndarray:
    return np.array([weighted_mean(stack[time], np.where(mask, area, 0.0)) for time in index])


def _keep(stack, mask, index, minimum: float) -> np.ndarray:
    count = np.isfinite(stack[index]).sum(axis=0)
    return mask & (count >= minimum * len(index))


def _fixed_series(stack, area, keep, index) -> np.ndarray:
    weights = np.where(keep, area, 0.0)
    return np.array([weighted_mean(stack[time], weights) for time in index])


def _area(mask, area) -> float:
    return float(area[mask].sum())


def _window_row(stack, reference, area, start: int, end: int) -> dict:
    index = _years(start, end)
    dynamic = _dynamic(stack, reference, area, index)
    complete = _keep(stack, reference, index, 1.0)
    fixed = _fixed_series(stack, area, complete, index)
    reference_area = _area(reference, area)
    return {
        "start": start,
        "end": end,
        "dynamic_per_decade": _sen(index, dynamic),
        "fixed_per_decade": _sen(index, fixed),
        "difference_dynamic_minus_fixed": _sen(index, dynamic) - _sen(index, fixed),
        "fixed_area_km2": _area(complete, area),
        "fixed_fraction_of_reference": _area(complete, area) / reference_area,
        "first_year_valid_fraction": _area(reference & np.isfinite(stack[index[0]]), area) / reference_area,
        "last_year_valid_fraction": _area(reference & np.isfinite(stack[index[-1]]), area) / reference_area,
    }


def _coverage_thresholds(stack, reference, area) -> list[dict]:
    index = _years(2001, 2024)
    reference_area = _area(reference, area)
    rows = []
    for threshold in (1.0, 0.9, 0.8, 0.7):
        keep = _keep(stack, reference, index, threshold)
        series = _fixed_series(stack, area, keep, index)
        rows.append({
            "minimum_fraction_of_years": threshold,
            "minimum_years": int(np.ceil(threshold * len(index) - 1e-9)),
            "area_km2": _area(keep, area),
            "fraction_of_reference": _area(keep, area) / reference_area,
            "slope_per_decade": _sen(index, series),
        })
    return rows


def _block_sums(stack, pixel_ok, area, block_mask):
    lat = C.LAT_MAX - (np.arange(stack.shape[1]) + 0.5) * C.RES
    lon = C.LON0 + (np.arange(stack.shape[2]) + 0.5) * C.RES
    codes = block_codes(lat, lon, C.AREA_BLOCK_DEG, block_mask)
    flat_codes = codes.ravel()
    valid_code = flat_codes >= 0
    unique, inverse = np.unique(flat_codes[valid_code], return_inverse=True)
    positions = np.flatnonzero(valid_code)
    flat_area = area.ravel()
    flat_ok = pixel_ok.ravel()
    sum_wy = np.zeros((unique.size, stack.shape[0]), dtype=np.float64)
    sum_w = np.zeros((unique.size, stack.shape[0]), dtype=np.float64)
    for time in range(stack.shape[0]):
        values = stack[time].ravel()[positions]
        good = flat_ok[positions] & np.isfinite(values)
        np.add.at(sum_wy[:, time], inverse[good], flat_area[positions][good] * values[good])
        np.add.at(sum_w[:, time], inverse[good], flat_area[positions][good])
    return sum_wy, sum_w


def _draw_slopes(sum_wy, sum_w, draws, index) -> np.ndarray:
    number = sum_wy[:, index][draws].sum(axis=1)
    denominator = sum_w[:, index][draws].sum(axis=1)
    series = np.divide(number, denominator, out=np.full(number.shape, np.nan), where=denominator > 0)
    return theil_sen_slope(YEARS[index], series) * 10.0


def _interval(samples: np.ndarray) -> list[float]:
    finite = samples[np.isfinite(samples)]
    low, high = np.quantile(finite, [0.025, 0.975])
    return [float(low), float(high)]


def _paired(stack, reference, area, index, seed: int) -> dict:
    complete = _keep(stack, reference, index, 1.0)
    dynamic_y, dynamic_w = _block_sums(stack, reference, area, reference)
    fixed_y, fixed_w = _block_sums(stack, complete, area, reference)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, dynamic_y.shape[0], size=(C.BOOTSTRAP_DRAWS, dynamic_y.shape[0]))
    dynamic = _draw_slopes(dynamic_y, dynamic_w, draws, index)
    fixed = _draw_slopes(fixed_y, fixed_w, draws, index)
    difference = dynamic - fixed
    ratio = np.divide(dynamic, fixed, out=np.full_like(dynamic, np.nan), where=np.abs(fixed) > 1e-8)
    point_dynamic = _sen(index, _dynamic(stack, reference, area, index))
    point_fixed = _sen(index, _fixed_series(stack, area, complete, index))
    return {
        "seed": seed,
        "draws": C.BOOTSTRAP_DRAWS,
        "block_degrees": C.AREA_BLOCK_DEG,
        "blocks": int(dynamic_y.shape[0]),
        "finite_draws": int(np.isfinite(difference).sum()),
        "dynamic": {"estimate": point_dynamic, "interval95": _interval(dynamic)},
        "fixed": {"estimate": point_fixed, "interval95": _interval(fixed)},
        "dynamic_minus_fixed": {
            "estimate": point_dynamic - point_fixed,
            "interval95": _interval(difference),
        },
        "dynamic_over_fixed": {
            "estimate": point_dynamic / point_fixed,
            "interval95": _interval(ratio),
        },
        "samples": {
            "dynamic": dynamic,
            "fixed": fixed,
        },
    }


def _labels(codes: np.ndarray, names: dict[int, str]) -> list[tuple[int, str]]:
    present = [int(code) for code in np.unique(codes) if int(code) in names]
    return [(code, names[code]) for code in present]


def _kitagawa(stack, reference, area, codes, names, early, late) -> dict:
    keys = _labels(codes, names)
    def pooled(index):
        weights = {}
        means = {}
        for code, _name in keys:
            selected = reference & (codes == code)
            value_area = 0.0
            value_sum = 0.0
            for time in index:
                good = selected & np.isfinite(stack[time])
                value_area += float(area[good].sum())
                value_sum += float(np.sum(stack[time][good] * area[good]))
            weights[code] = value_area
            means[code] = value_sum / value_area if value_area > 0 else np.nan
        total = sum(weights.values())
        shares = {code: (weights[code] / total if total else np.nan) for code, _name in keys}
        regional = sum(shares[code] * means[code] for code, _name in keys if weights[code] > 0)
        return shares, means, regional

    # The any() line above is overwritten; keep the pixel-year definition only.
    share_early, mean_early, regional_early = pooled(early)
    share_late, mean_late, regional_late = pooled(late)
    within = 0.0
    composition = 0.0
    rows = []
    for code, name in keys:
        w_bar = 0.5 * (share_early[code] + share_late[code])
        v_bar = 0.5 * (mean_early[code] + mean_late[code])
        d_v = mean_late[code] - mean_early[code]
        d_w = share_late[code] - share_early[code]
        if not np.isfinite([w_bar, v_bar, d_v, d_w]).all():
            part_within = part_composition = None
        else:
            part_within = w_bar * d_v
            part_composition = v_bar * d_w
            within += part_within
            composition += part_composition
        rows.append({
            "class": name,
            "share_early": share_early[code],
            "share_late": share_late[code],
            "mean_early": mean_early[code],
            "mean_late": mean_late[code],
            "within": part_within,
            "composition": part_composition,
        })
    delta = regional_late - regional_early
    return {
        "early_years": [int(YEARS[early[0]]), int(YEARS[early[-1]])],
        "late_years": [int(YEARS[late[0]]), int(YEARS[late[-1]])],
        "pooled_mean_early": regional_early,
        "pooled_mean_late": regional_late,
        "delta": delta,
        "within": within,
        "composition": composition,
        "identity_residual": delta - within - composition,
        "classes": rows,
    }


def _fixed_weight_slope(stack, reference, area, codes, names, index) -> dict:
    keys = _labels(codes, names)
    weights = {}
    for code, _name in keys:
        weights[code] = _area(reference & (codes == code), area)
    total = sum(weights.values())
    shares = {code: weights[code] / total for code, _name in keys}
    series = []
    covered = []
    for time in index:
        numerator = 0.0
        denominator = 0.0
        for code, _name in keys:
            good = reference & (codes == code) & np.isfinite(stack[time])
            if not np.any(good):
                continue
            numerator += shares[code] * float(np.average(stack[time][good], weights=area[good]))
            denominator += shares[code]
        series.append(numerator / denominator if denominator else np.nan)
        covered.append(denominator)
    return {
        "slope_per_decade": _sen(index, np.array(series)),
        "minimum_reference_weight_covered": float(np.min(covered)),
        "note": "Stratum weights are the reference-area shares. A year with an empty stratum is renormalized over the strata that have a valid pixel, and that covered weight is reported.",
    }


def _static_mask(stack, reference, area, mask_year: int, start: int, end: int) -> dict:
    index = _years(start, end)
    pattern = reference & np.isfinite(stack[int(mask_year - C.YEAR_START)])
    unmasked = _dynamic(stack, reference, area, index)
    masked_stack = stack.copy()
    for time in index:
        masked_stack[time] = np.where(pattern, masked_stack[time], np.nan)
    masked = _dynamic(masked_stack, reference, area, index)
    annual_gap = masked - unmasked
    return {
        "mask_year": mask_year,
        "analysis_window": [start, end],
        "mask_area_km2": _area(pattern, area),
        "mask_fraction_of_reference": _area(pattern, area) / _area(reference, area),
        "unmasked_slope_per_decade": _sen(index, unmasked),
        "masked_slope_per_decade": _sen(index, masked),
        "masked_minus_unmasked": _sen(index, masked) - _sen(index, unmasked),
        "annual_mean_difference_median": float(np.nanmedian(annual_gap)),
        "annual_mean_difference_max_abs": float(np.nanmax(np.abs(annual_gap))),
    }


def _ipw(stack, reference, area, features: dict[str, np.ndarray]) -> dict:
    rows, cols = np.nonzero(reference)
    observed = np.isfinite(stack[:, rows, cols])
    n_pixels = rows.size
    n_time = observed.shape[0]
    y = observed.ravel(order="C")
    year = np.repeat(YEARS, n_pixels)
    early = (year <= 2002).astype(np.float64)
    names = ["year", "terra_only_calendar_year"]
    columns = [year, early]
    for name, grid in features.items():
        columns.append(np.tile(grid[rows, cols].astype(np.float64), n_time))
        names.append(name)
    x = np.column_stack(columns)
    good = np.isfinite(x).all(axis=1)
    model = LogisticRegression(max_iter=400, solver="lbfgs")
    model.fit(x[good], y[good].astype(int))
    probability = np.full(y.shape, np.nan)
    probability[good] = model.predict_proba(x[good])[:, 1]
    probability = probability.reshape(n_time, n_pixels)
    raw = _ipw_series(stack, area, rows, cols, observed, probability, cap=None)
    capped = _ipw_series(stack, area, rows, cols, observed, probability, cap=20.0)
    return {
        "covariates": names,
        "omitted": "Slope, aspect, and snow cover were not on the stored grid, so they are not in the model.",
        "pixel_years": int(good.sum()),
        "coefficients": {name: float(value) for name, value in zip(names, model.coef_[0])},
        "intercept": float(model.intercept_[0]),
        "uncapped": raw,
        "weight_capped_at_20": capped,
        "warning": "IPW removes bias only if the missingness is explained by these covariates. A capped-weight result is a sensitivity, not a proof of unbiasedness.",
    }


def _ipw_series(stack, area, rows, cols, observed, probability, cap) -> dict:
    series = []
    ess = []
    max_weight = []
    for time in range(observed.shape[0]):
        use = observed[time] & np.isfinite(probability[time]) & (probability[time] > 0)
        if not np.any(use):
            series.append(np.nan)
            ess.append(0.0)
            max_weight.append(None)
            continue
        weight = area[rows[use], cols[use]] / probability[time, use]
        if cap is not None:
            weight = np.minimum(weight, cap * area[rows[use], cols[use]])
        values = stack[time, rows[use], cols[use]]
        series.append(float(np.sum(weight * values) / np.sum(weight)))
        ess.append(float(np.sum(weight) ** 2 / np.sum(weight ** 2)))
        max_weight.append(float(np.max(weight / area[rows[use], cols[use]])))
    index = _years(2001, 2024)
    return {
        "slope_per_decade": _sen(index, np.array(series)),
        "effective_sample_size_min": float(np.min(ess)),
        "effective_sample_size_median": float(np.median(ess)),
        "max_inverse_probability": None if cap is not None else float(np.nanmax(max_weight)),
    }


def _elevation_codes(elevation: np.ndarray) -> np.ndarray:
    codes = np.full(elevation.shape, -1, dtype=np.int16)
    finite = np.isfinite(elevation)
    codes[finite & (elevation < 1000)] = 0
    codes[finite & (elevation >= 1000) & (elevation < 2000)] = 1
    codes[finite & (elevation >= 2000) & (elevation < 3500)] = 2
    codes[finite & (elevation >= 3500)] = 3
    return codes


def _irrigation_codes(values: np.ndarray) -> np.ndarray:
    codes = np.full(values.shape, -1, dtype=np.int16)
    finite = np.isfinite(values)
    codes[finite & (values <= 0)] = 0
    codes[finite & (values > 0) & (values <= 10)] = 1
    codes[finite & (values > 10) & (values <= 50)] = 2
    codes[finite & (values > 50)] = 3
    return codes


def _completeness_codes(stack, reference) -> np.ndarray:
    fraction = np.isfinite(stack).sum(axis=0) / stack.shape[0]
    codes = np.full(fraction.shape, -1, dtype=np.int16)
    codes[reference & (fraction < 0.8)] = 0
    codes[reference & (fraction >= 0.8) & (fraction < 1.0)] = 1
    codes[reference & (fraction >= 1.0)] = 2
    return codes


def _chain_support(mcd, mod, reference, area) -> dict:
    both = np.isfinite(mcd) & np.isfinite(mod)
    index = _years(2001, 2024)
    own = _dynamic(mcd, reference, area, index)
    common = _dynamic(np.where(both, mcd, np.nan), reference, area, index)
    late = _years(2004, 2024)
    own_late = _dynamic(mcd, reference, area, late)
    common_late = _dynamic(np.where(both, mcd, np.nan), reference, area, late)
    reference_area = _area(reference, area)
    return {
        "rule": "A MOD13 year is valid when strict composites reach 70% of 13, or 14 in a leap year. MCD43 uses 70% of 26 anchors.",
        "slopes_per_decade": {
            "mcd43_own_support_2001_2024": _sen(index, own),
            "mcd43_on_common_support_2001_2024": _sen(index, common),
            "mcd43_own_support_2004_2024": _sen(late, own_late),
            "mcd43_on_common_support_2004_2024": _sen(late, common_late),
        },
        "common_valid_fraction_by_year": [
            _area(reference & both[time], area) / reference_area for time in range(len(C.YEARS))
        ],
    }


def _detectability(stack, reference, stored_p) -> dict:
    enough = reference & (np.isfinite(stack).sum(axis=0) >= C.MIN_VALID_YEARS)
    complete = reference & np.isfinite(stack).all(axis=0)
    rows, cols = np.nonzero(enough)
    values = stack[:, rows, cols].T
    stored = stored_p[rows, cols].astype(np.float64)
    out = {"family_pixels": int(rows.size), "minimum_valid_years": C.MIN_VALID_YEARS, "rho": {}}
    for rho in (0.2, 0.4, 0.6):
        p_values = mann_kendall_gaussian_ar1(YEARS, values, rho)
        reject = benjamini_hochberg(p_values, C.FDR_ALPHA)
        record = {
            "raw_rejections": int(np.sum(p_values <= C.FDR_ALPHA)),
            "bh_rejections": int(reject.sum()),
            "min_p": float(np.nanmin(p_values)),
        }
        if rho == 0.6:
            both = np.isfinite(p_values) & np.isfinite(stored)
            record["max_abs_gap_versus_stored_p"] = float(np.max(np.abs(p_values[both] - stored[both])))
            record["stored_finite"] = int(both.sum())
        out["rho"][str(rho)] = record
    complete_rows, complete_cols = np.nonzero(complete)
    dense = stack[:, complete_rows, complete_cols].T.astype(np.float64)
    hamed_p = mann_kendall_hamed_rao(dense)[1]
    hamed_reject = benjamini_hochberg(hamed_p, C.FDR_ALPHA)
    classical = mann_kendall_gaussian_ar1(YEARS, dense, 0.0)
    classical_reject = benjamini_hochberg(classical, C.FDR_ALPHA)
    out["complete_24_year_pixels"] = int(complete_rows.size)
    out["complete_case_tests"] = {
        "classical_mk_raw_rejections": int(np.sum(classical <= C.FDR_ALPHA)),
        "classical_mk_bh_rejections": int(classical_reject.sum()),
        "hamed_rao_raw_rejections": int(np.sum(hamed_p <= C.FDR_ALPHA)),
        "hamed_rao_bh_rejections": int(hamed_reject.sum()),
        "note": "Hamed–Rao and classical MK are reported for pixels observed in all 24 years. They are sensitivities. The pre-specified pixel decision remains the Gaussian AR(1) test at correlation 0.6 with BH correction.",
    }
    return out


def _effect_counts(left: np.ndarray, right: np.ndarray, thresholds: list[float]) -> list[dict]:
    opposite = np.isfinite(left) & np.isfinite(right) & (left * right < 0)
    rows = [{"threshold": 0.0, "cells": int(opposite.sum())}]
    for threshold in thresholds:
        both = opposite & (np.abs(left) >= threshold) & (np.abs(right) >= threshold)
        rows.append({"threshold": threshold, "cells": int(both.sum())})
    return rows


def _carbon(area, xinjiang) -> dict:
    from xjv.analyze import to_coarse
    from xjv.carbon_r4 import _coarse_complete, _load_stack, load_mod17_corrected

    reference = np.load(C.OUTPUT_DIR / "analysis_pack.npz")["reference"].astype(bool)
    mod16_et = _load_stack("mod16_complete", "et")
    mod16_days = _load_stack("mod16_complete", "days")
    pml_gpp = _load_stack("pml_calendar", "gpp")
    pml_et = _load_stack("pml_calendar", "et")
    pml_gpp_days = _load_stack("pml_calendar", "gpp_days")
    pml_et_days = _load_stack("pml_calendar", "et_days")
    mod17, mod17_fraction = load_mod17_corrected()
    mod16_complete = np.zeros(mod16_days.shape, dtype=bool)
    pml_gpp_complete = np.zeros(pml_gpp_days.shape, dtype=bool)
    pml_et_complete = np.zeros(pml_et_days.shape, dtype=bool)
    for index, year in enumerate(C.YEARS):
        year_days = 366 if year % 4 == 0 else 365
        mod16_complete[index] = np.isfinite(mod16_days[index]) & (mod16_days[index] >= year_days - 0.5)
        pml_gpp_complete[index] = np.isfinite(pml_gpp_days[index]) & (pml_gpp_days[index] >= year_days - 0.5)
        pml_et_complete[index] = np.isfinite(pml_et_days[index]) & (pml_et_days[index] >= year_days - 0.5)
    level2 = {
        "pml_gpp": _coarse_complete(pml_gpp, pml_gpp_complete, xinjiang, area)[0],
        "pml_et": _coarse_complete(pml_et, pml_et_complete, xinjiang, area)[0],
        "mod16": _coarse_complete(mod16_et, mod16_complete, xinjiang, area)[0],
        "mod17": _coarse_complete(mod17, np.isfinite(mod17), xinjiang, area)[0],
    }
    joint = (
        (mod17_fraction >= C.VALID_FRAC)
        & np.isfinite(mod17)
        & pml_gpp_complete
        & pml_et_complete
        & mod16_complete
    )
    level3 = {
        "pml_gpp": _coarse_complete(pml_gpp, joint, xinjiang, area)[0],
        "pml_et": _coarse_complete(pml_et, joint, xinjiang, area)[0],
        "mod16": _coarse_complete(mod16_et, joint, xinjiang, area)[0],
        "mod17": _coarse_complete(mod17, joint, xinjiang, area)[0],
    }
    cells = np.load(C.OUTPUT_DIR / "audit_r4" / "vegetation_cells.npz")
    tested = cells["tested"].astype(bool)
    published = {
        "tested_cells": int(tested.sum()),
        "gpp": _effect_counts(cells["pml_gpp_slope"][tested], cells["mod17_slope"][tested], [0.25, 0.5, 1.0]),
        "et": _effect_counts(cells["pml_et_slope"][tested], cells["mod16_slope"][tested], [0.5, 1.0, 2.0]),
        "definition": "Opposite signs on the published common-year slopes. A threshold keeps a cell only when both absolute slopes reach it. Thresholds are exploratory, not ecological constants.",
    }
    matched = _matched_slopes(level3)
    wue = _wue(level2)
    return {
        "level3_rule": "A 0.05° pixel-year enters only when MOD17 native valid fraction is at least 0.70 and PML GPP, PML ET, and MOD16 each cover the calendar year. The 0.1° cell-year then requires those pixels on at least 70% of its Xinjiang area.",
        "published_effect_size": published,
        "level3_sign_counts": matched,
        "wue": wue,
    }


def _pixel_slopes(cube: np.ndarray, minimum_years: int = 20) -> np.ndarray:
    finite = np.isfinite(cube).sum(axis=0)
    slope = np.full(cube.shape[1:], np.nan, dtype=np.float64)
    rows, cols = np.nonzero(finite >= minimum_years)
    if rows.size == 0:
        return slope
    values = np.transpose(cube[:, rows, cols], (1, 0))
    slope[rows, cols] = theil_sen_slope(YEARS, values)
    return slope


def _matched_slopes(level3: dict) -> dict:
    gpp_a = _pixel_slopes(level3["pml_gpp"])
    gpp_b = _pixel_slopes(level3["mod17"])
    et_a = _pixel_slopes(level3["pml_et"])
    et_b = _pixel_slopes(level3["mod16"])
    # Compare only cells with a slope from both products. The slope function
    # already requires 20 finite years of that product; the intersection is
    # the common matched-support family.
    return {
        "gpp_cells_with_both_slopes": int(np.sum(np.isfinite(gpp_a) & np.isfinite(gpp_b))),
        "et_cells_with_both_slopes": int(np.sum(np.isfinite(et_a) & np.isfinite(et_b))),
        "gpp": _effect_counts(gpp_a, gpp_b, [0.25, 0.5, 1.0]),
        "et": _effect_counts(et_a, et_b, [0.5, 1.0, 2.0]),
    }


def _tested_mask() -> np.ndarray:
    cells = np.load(C.OUTPUT_DIR / "audit_r4" / "vegetation_cells.npz")
    mask = np.zeros((C.HEIGHT_COARSE, C.WIDTH_COARSE), dtype=bool)
    tested = cells["tested"].astype(bool)
    mask[cells["row"][tested], cells["col"][tested]] = True
    return mask


def _wue(level2: dict) -> dict:
    gpp = {"pml": level2["pml_gpp"], "mod17": level2["mod17"]}
    et = {"pml": level2["pml_et"], "mod16": level2["mod16"]}
    common = np.isfinite(level2["pml_gpp"]) & np.isfinite(level2["pml_et"]) & np.isfinite(level2["mod17"]) & np.isfinite(level2["mod16"])
    gpp = {name: np.where(common, cube, np.nan) for name, cube in gpp.items()}
    et = {name: np.where(common, cube, np.nan) for name, cube in et.items()}
    coarse_area = _coarse_area_from_fine()
    pairings = (
        ("PML GPP / PML ET", gpp["pml"], et["pml"]),
        ("PML GPP / MOD16 ET", gpp["pml"], et["mod16"]),
        ("MOD17 GPP / PML ET", gpp["mod17"], et["pml"]),
        ("MOD17 GPP / MOD16 ET", gpp["mod17"], et["mod16"]),
    )
    base = _tested_mask()
    thresholds = {}
    for minimum in (25.0, 50.0, 100.0):
        thresholds[str(int(minimum))] = _wue_endpoint(pairings, coarse_area, minimum, base)
    annual = _wue_annual(pairings, coarse_area, thresholds["50"]["cells_mask"])
    return {
        "sample": "The 5115 common-year vegetation cells. The 50 mm rule is the pre-specified gate; 25 mm and 100 mm are sensitivities.",
        "endpoint_by_et_threshold_mm": thresholds,
        "annual_on_50mm_cells": annual,
    }


def _coarse_area_from_fine() -> np.ndarray:
    from xjv.analyze import to_coarse

    area = np.load(C.INTERIM_DIR / "grid_meta.npz")["area_km2"].astype(np.float64)
    return to_coarse(area, np.ones_like(area), how="sum")


def _wue_endpoint(pairings, coarse_area, minimum: float, base: np.ndarray) -> dict:
    early, late = slice(0, 5), slice(19, 24)
    et_gate = base
    deltas = {}
    for label, gpp, et in pairings:
        with np.errstate(all="ignore"):
            et_early = np.nanmean(et[early], axis=0)
            et_late = np.nanmean(et[late], axis=0)
            ratio_early = np.nanmean(gpp[early], axis=0) / et_early
            ratio_late = np.nanmean(gpp[late], axis=0) / et_late
        gate = np.isfinite(et_early) & np.isfinite(et_late) & (et_early >= minimum) & (et_late >= minimum)
        et_gate = gate if et_gate is None else et_gate & gate
        deltas[label] = (ratio_late - ratio_early, ratio_early, ratio_late, np.nanmean(gpp[early], axis=0), np.nanmean(gpp[late], axis=0), et_early, et_late)
    shared = et_gate & np.all([np.isfinite(deltas[label][0]) for label, _g, _e in pairings], axis=0)
    rows = []
    for label, parts in deltas.items():
        change, early_ratio, late_ratio, gpp_early, gpp_late, et_early, et_late = parts
        if not np.any(shared):
            rows.append({"pairing": label})
            continue
        weights = coarse_area[shared]
        regional_early = float(np.sum(weights * gpp_early[shared]) / np.sum(weights * et_early[shared]))
        regional_late = float(np.sum(weights * gpp_late[shared]) / np.sum(weights * et_late[shared]))
        rows.append({
            "pairing": label,
            "mean_of_pixel_ratios_early": float(np.average(early_ratio[shared], weights=weights)),
            "mean_of_pixel_ratios_late": float(np.average(late_ratio[shared], weights=weights)),
            "mean_of_pixel_ratios_delta": float(np.average(change[shared], weights=weights)),
            "regional_ratio_early": regional_early,
            "regional_ratio_late": regional_late,
            "regional_ratio_delta": regional_late - regional_early,
            "log_contribution_gpp": float(np.log(regional_late) - np.log(regional_early) + np.log(np.sum(weights * et_late[shared]) / np.sum(weights * et_early[shared]))),
            "log_contribution_et": float(np.log(np.sum(weights * et_late[shared]) / np.sum(weights * et_early[shared]))),
        })
    # The log split is ln(GPP_late/GPP_early) - ln(ET_late/ET_early) = ln(regional_late/regional_early).
    for row in rows:
        if "regional_ratio_early" not in row or row["regional_ratio_early"] <= 0 or row["regional_ratio_late"] <= 0:
            continue
        row["delta_ln_regional_wue"] = float(np.log(row["regional_ratio_late"]) - np.log(row["regional_ratio_early"]))
        row["delta_ln_et"] = row["log_contribution_et"]
        row["delta_ln_gpp"] = row["delta_ln_regional_wue"] + row["delta_ln_et"]
    return {"cells": int(shared.sum()), "pairings": rows, "cells_mask": shared}


def _wue_annual(pairings, coarse_area, mask) -> dict:
    rows = []
    if mask is None or not np.any(mask):
        return {"cells": 0, "pairings": rows}
    weights = coarse_area[mask]
    for label, gpp, et in pairings:
        pixel_mean = []
        regional = []
        for time in range(len(C.YEARS)):
            good = mask & np.isfinite(gpp[time]) & np.isfinite(et[time]) & (et[time] >= C.WUE_MIN_ET_MM)
            if not np.any(good):
                pixel_mean.append(np.nan)
                regional.append(np.nan)
                continue
            pixel_mean.append(float(np.average(gpp[time][good] / et[time][good], weights=coarse_area[good])))
            regional.append(float(np.sum(coarse_area[good] * gpp[time][good]) / np.sum(coarse_area[good] * et[time][good])))
        index = _years(2001, 2024)
        rows.append({
            "pairing": label,
            "pixel_mean_slope_per_decade": _sen(index, np.array(pixel_mean)),
            "regional_ratio_slope_per_decade": _sen(index, np.array(regional)),
            "pixel_mean_series": pixel_mean,
            "regional_ratio_series": regional,
            "years_with_a_value": int(np.isfinite(pixel_mean).sum()),
        })
    return {
        "cells": int(mask.sum()),
        "et_rule": "The cell set is the 50 mm early-and-late gate. A year still drops a cell when that year's ET is below 50 mm.",
        "pairings": rows,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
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
    reference_area = _area(reference, area)
    print("reference area", reference_area, flush=True)
    windows = [_window_row(stack, reference, area, start, end) for start, end in WINDOWS]
    print("windows", [(row["start"], row["dynamic_per_decade"], row["fixed_per_decade"]) for row in windows], flush=True)
    thresholds = _coverage_thresholds(stack, reference, area)
    print("paired 2001", flush=True)
    paired_full = _paired(stack, reference, area, _years(2001, 2024), C.SEED)
    print("paired 2004", flush=True)
    paired_late = _paired(stack, reference, area, _years(2004, 2024), 20261207)
    full_samples = paired_full.pop("samples")
    late_samples = paired_late.pop("samples")

    early, late = _years(2001, 2005), _years(2020, 2024)
    cohort = pack["cohort"].astype(np.int16)
    strata = {
        "aridity": (aux["ai_class"].astype(np.int16), {i: name for i, name in enumerate(AI_NAMES)}),
        "elevation": (_elevation_codes(pack["elevation"]), {0: "<1000 m", 1: "1000–2000 m", 2: "2000–3500 m", 3: ">=3500 m"}),
        "irrigation": (_irrigation_codes(aux["irrigation_mean"]), {0: "0", 1: "0–10", 2: "10–50", 3: ">50"}),
        "land_cover_cohort": (cohort, COHORT_NAMES),
        "completeness": (_completeness_codes(stack, reference), {0: "<80% of years", 1: "80–99% of years", 2: "all 24 years"}),
    }
    try:
        from xjv.boundary import region_codes, xinjiang_prefectures, rasterize
        prefs = xinjiang_prefectures()
        prefs = prefs.copy()
        prefs["region_code"] = prefs["name"].map(region_codes(prefs)).astype(int)
        region = rasterize(prefs, value_column="region_code").astype(np.int16)
        strata["region"] = (region, {1: "south", 2: "north", 3: "east"})
    except Exception as exc:
        region = None
        region_error = f"{type(exc).__name__}: {exc}"
    else:
        region_error = None
    decomposition = {}
    fixed_weights = {}
    index = _years(2001, 2024)
    for name, (codes, labels) in strata.items():
        print("stratum", name, flush=True)
        decomposition[name] = _kitagawa(stack, reference, area, codes, labels, early, late)
        fixed_weights[name] = _fixed_weight_slope(stack, reference, area, codes, labels, index)
    masks = {
        "mask_2001_on_2004_2024": _static_mask(stack, reference, area, 2001, 2004, 2024),
        "mask_2002_on_2004_2024": _static_mask(stack, reference, area, 2002, 2004, 2024),
    }
    print("ipw", flush=True)
    features = {
        "elevation_km": pack["elevation"] / 1000.0,
        "aridity": aux["ai"],
        "irrigation_percent": aux["irrigation_mean"],
        "latitude": np.broadcast_to(
            (C.LAT_MAX - (np.arange(stack.shape[1]) + 0.5) * C.RES)[:, None],
            stack.shape[1:],
        ).copy(),
    }
    if region is not None:
        features["north"] = (region == 2).astype(np.float64)
        features["east"] = (region == 3).astype(np.float64)
    ipw = _ipw(stack, reference, area, features)
    print("mod13", flush=True)
    mod_count = load_band("mod13_metrics", "strict_count")
    mod_mean = load_band("mod13_metrics", "strict_NDVI_mean")
    mod = np.full_like(mod_mean, np.nan)
    for time, year in enumerate(C.YEARS):
        nominal = 14.0 if int(year) % 4 == 0 else 13.0
        mod[time] = np.where(np.isfinite(mod_count[time]) & (mod_count[time] >= C.VALID_FRAC * nominal), mod_mean[time], np.nan)
    chains = _chain_support(stack, mod, reference, area)
    print("detectability", flush=True)
    stored = np.load(C.OUTPUT_DIR / "audit_r4" / "primary_p.npz")["mcd43"]
    detectability = _detectability(stack, reference, stored)
    print("carbon", flush=True)
    carbon = _carbon(area, xinjiang)
    annual_dynamic = _dynamic(stack, reference, area, _years(2001, 2024))
    annual_fixed = _fixed_series(stack, area, _keep(stack, reference, _years(2001, 2024), 1.0), _years(2001, 2024))
    payload = {
        "reference_area_km2": reference_area,
        "published_dynamic_interval_check": paired_full["dynamic"],
        "windows": windows,
        "completeness_thresholds": thresholds,
        "paired_2001_2024_seed_20261112": paired_full,
        "paired_2004_2024_seed_20261207": paired_late,
        "decomposition_2001_2005_versus_2020_2024": decomposition,
        "fixed_stratum_weights": fixed_weights,
        "artificial_masks": masks,
        "ipw": ipw,
        "chain_support": chains,
        "detectability": detectability,
        "carbon": _carbon_public(carbon),
        "region_error": region_error,
        "dynamic_annual_mean": annual_dynamic.tolist(),
        "fixed_annual_mean": annual_fixed.tolist(),
        "valid_fraction_of_reference": [
            _area(reference & np.isfinite(stack[time]), area) / reference_area for time in range(len(C.YEARS))
        ],
    }
    # Remove the cell mask before JSON.
    (OUT / "support.json").write_text(json.dumps(_clean(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(
        OUT / "bootstrap_samples.npz",
        full_dynamic=full_samples["dynamic"],
        full_fixed=full_samples["fixed"],
        late_dynamic=late_samples["dynamic"],
        late_fixed=late_samples["fixed"],
    )
    print("wrote", OUT / "support.json", flush=True)


def _carbon_public(carbon: dict) -> dict:
    wue = carbon["wue"]
    endpoints = {}
    for key, value in wue["endpoint_by_et_threshold_mm"].items():
        endpoints[key] = {"cells": value["cells"], "pairings": value["pairings"]}
    annual = wue["annual_on_50mm_cells"]
    annual_public = {
        "cells": annual["cells"],
        "et_rule": annual["et_rule"],
        "pairings": [
            {key: item[key] for key in item if key not in {"pixel_mean_series", "regional_ratio_series"}}
            | {"pixel_mean_series": item["pixel_mean_series"], "regional_ratio_series": item["regional_ratio_series"]}
            for item in annual["pairings"]
        ],
    }
    return {
        "level3_rule": carbon["level3_rule"],
        "published_effect_size": carbon["published_effect_size"],
        "level3_sign_counts": carbon["level3_sign_counts"],
        "wue_endpoints": endpoints,
        "wue_annual": annual_public,
    }


if __name__ == "__main__":
    main()
