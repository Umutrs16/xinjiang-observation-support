"""Second-round checks: MOD13 calendar denominator, nested tests, and product pairing."""

from __future__ import annotations

import json

import numpy as np
from scipy.stats import norm

import config as C
from xjv.analyze import (
    apply_validity,
    area_fraction,
    classify_robustness,
    fdr_mask,
    load_band,
    load_grid,
    map_trends,
    scheme_table,
    to_coarse,
    weighted_mean,
)
from xjv.stats_core import mann_kendall_hamed_rao, theil_sen_slope

GEE = C.INTERIM_DIR / "gee"


def nominal_mod13(year: int) -> int:
    """Composites with start dates in [1 Apr, 1 Nov). Leap years include 31 Oct."""
    return 14 if year % 4 == 0 else 13


def _apply_yearly(values: np.ndarray, count: np.ndarray, threshold: float) -> np.ndarray:
    out = np.full_like(values, np.nan)
    for index, year in enumerate(C.YEARS):
        valid = np.isfinite(count[index]) & (count[index] >= threshold * nominal_mod13(year))
        out[index] = np.where(valid, values[index], np.nan)
    return out.astype(np.float32)


def _chain_direction(slope_cube, schemes, chain_name):
    members = [i for i, scheme in enumerate(schemes) if scheme[0] == chain_name]
    finite = np.isfinite(slope_cube[members])
    count = np.sum(finite, axis=0)
    positive = np.sum((slope_cube[members] > 0) & finite, axis=0)
    fraction = positive / np.where(count > 0, count, np.nan)
    median = np.nanmedian(slope_cube[members], axis=0)
    return fraction, count, median


def _robust_from(slope_cube, p_cube, schemes, reference):
    fdr = np.stack([fdr_mask(p_cube[i], reference) for i in range(len(schemes))])
    primary = {}
    raw = {}
    for scheme_i, scheme in enumerate(schemes):
        if scheme[1:] == ("strict", "NDVI", "mean"):
            primary[scheme[0]] = (
                fdr[scheme_i] & (slope_cube[scheme_i] > 0),
                fdr[scheme_i] & (slope_cube[scheme_i] < 0),
            )
            raw[scheme[0]] = (p_cube[scheme_i] <= C.FDR_ALPHA) & (slope_cube[scheme_i] > 0)
    pos_a, n_a, med_a = _chain_direction(slope_cube, schemes, "MCD43")
    pos_b, n_b, med_b = _chain_direction(slope_cube, schemes, "MOD13")
    robust = classify_robustness(
        reference, pos_a, pos_b, n_a, n_b,
        primary["MCD43"][0], primary["MOD13"][0], primary["MCD43"][1], primary["MOD13"][1],
        med_a, med_b, C.ROBUST_POSITIVE_FRACTION,
    )
    covered = reference & (n_a >= C.MIN_SCHEMES_PER_CHAIN) & (n_b >= C.MIN_SCHEMES_PER_CHAIN)
    direction = covered & (pos_a >= C.ROBUST_POSITIVE_FRACTION) & (pos_b >= C.ROBUST_POSITIVE_FRACTION)
    both_positive = direction & (slope_cube[_primary_index(schemes, "MCD43")] > 0) & (slope_cube[_primary_index(schemes, "MOD13")] > 0)
    both_raw = both_positive & raw["MCD43"] & raw["MOD13"]
    both_fdr = direction & primary["MCD43"][0] & primary["MOD13"][0]
    return {
        "robust": robust,
        "steps": {
            "covered": covered,
            "direction": direction,
            "both_primary_positive": both_positive,
            "both_primary_raw_p": both_raw,
            "both_primary_fdr": both_fdr,
            "final_green": reference & (robust == 1),
        },
    }


def _primary_index(schemes, chain_name) -> int:
    for index, scheme in enumerate(schemes):
        if scheme == (chain_name, "strict", "NDVI", "mean"):
            return index
    raise KeyError(chain_name)


def _step_table(steps, area, reference) -> dict:
    return {name: area_fraction(mask, area, reference) for name, mask in steps.items()}


def _calendar_p(years: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Mann–Kendall p with Hamed–Rao ACF at calendar-year lags."""
    values = np.asarray(values, dtype=np.float64)
    years = np.asarray(years, dtype=np.float64)
    n_obs, n_time = values.shape
    sign_sum = np.zeros(n_obs)
    for i in range(n_time - 1):
        diff = values[:, i + 1 :] - values[:, i : i + 1]
        sign_sum += np.sign(diff).sum(axis=1)
    slope = theil_sen_slope(years, values)
    center = float(np.mean(years))
    detrended = values - slope[:, None] * (years[None, :] - center)
    ranks = np.argsort(np.argsort(detrended, axis=1), axis=1).astype(np.float64) + 1.0
    # Average ranks for exact ties are unnecessary for the complete-series check;
    # the production path below uses scipy via a grouped call when needed.
    x = ranks - np.mean(ranks, axis=1, keepdims=True)
    denom = np.sum(x * x, axis=1)
    max_lag = min(C.ACF_LAGS, n_time - 3)
    acf = np.zeros((n_obs, max_lag))
    for lag in range(1, max_lag + 1):
        left = []
        right = []
        for i in range(n_time):
            for j in range(i + 1, n_time):
                if years[j] - years[i] == lag:
                    left.append(i)
                    right.append(j)
        if not left:
            continue
        num = np.sum(x[:, left] * x[:, right], axis=1)
        acf[:, lag - 1] = np.where(denom > 0, num / denom, 0.0)
    n = float(n_time)
    var_s = n * (n - 1.0) * (2.0 * n + 5.0) / 18.0
    flat = np.nanstd(detrended, axis=1) < 1e-8
    acf[flat] = 0.0
    threshold = norm.ppf(1.0 - 0.05 / 2.0) / np.sqrt(n)
    acf = np.where(np.abs(acf) >= threshold, acf, 0.0)
    accum = np.zeros(n_obs)
    for lag in range(1, max_lag + 1):
        weight = (n - lag) * (n - lag - 1.0) * (n - lag - 2.0)
        if weight <= 0:
            continue
        accum += weight * acf[:, lag - 1]
    factor = 1.0 + (2.0 / (n * (n - 1.0) * (n - 2.0))) * accum
    correction = np.where(factor > 0.05, factor, 1.0)
    std = np.sqrt(var_s * correction)
    z = np.zeros(n_obs)
    z[sign_sum > 0] = (sign_sum[sign_sum > 0] - 1.0) / std[sign_sum > 0]
    z[sign_sum < 0] = (sign_sum[sign_sum < 0] + 1.0) / std[sign_sum < 0]
    return 2.0 * norm.sf(np.abs(z))


def _calendar_p_map(stack: np.ndarray, universe: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata

    years = np.asarray(C.YEARS, dtype=np.float64)
    flat = universe.reshape(-1)
    values = stack.reshape(len(C.YEARS), -1).T
    p_map = np.full(flat.shape, np.nan, dtype=np.float32)
    chosen = values[flat]
    finite = np.isfinite(chosen)
    eligible = finite.sum(axis=1) >= C.MIN_VALID_YEARS
    if not np.any(eligible):
        return p_map.reshape(universe.shape)
    subset = chosen[eligible]
    patterns = np.packbits(np.isfinite(subset), axis=1, bitorder="little")
    pattern_view = patterns.view(np.dtype((np.void, patterns.shape[1]))).ravel()
    p_out = np.full(subset.shape[0], np.nan)
    for pattern in np.unique(pattern_view):
        member = pattern_view == pattern
        row = np.flatnonzero(member)[0]
        keep = np.isfinite(subset[row])
        if keep.sum() < C.MIN_VALID_YEARS:
            continue
        series = subset[member][:, keep]
        kept_years = years[keep]
        # Ranks with average ties, then the same Hamed–Rao steps as the main test.
        sign_sum = np.zeros(series.shape[0])
        for i in range(series.shape[1] - 1):
            sign_sum += np.sign(series[:, i + 1 :] - series[:, i : i + 1]).sum(axis=1)
        slope = theil_sen_slope(kept_years, series)
        detrended = series - slope[:, None] * (kept_years[None, :] - kept_years.mean())
        ranks = rankdata(detrended, method="average", axis=1)
        x = ranks - np.mean(ranks, axis=1, keepdims=True)
        denom = np.sum(x * x, axis=1)
        n_time = series.shape[1]
        max_lag = min(C.ACF_LAGS, n_time - 3)
        acf = np.zeros((series.shape[0], max_lag))
        for lag in range(1, max_lag + 1):
            pairs = np.where(np.abs((kept_years[:, None] - kept_years[None, :]) - lag) < 1e-6)
            # pairs includes both triangles; keep the upper one.
            upper = pairs[0] < pairs[1]
            left = pairs[0][upper]
            right = pairs[1][upper]
            if left.size == 0:
                continue
            num = np.sum(x[:, left] * x[:, right], axis=1)
            acf[:, lag - 1] = np.where(denom > 0, num / denom, 0.0)
        n = float(n_time)
        var_s = n * (n - 1.0) * (2.0 * n + 5.0) / 18.0
        flat_row = np.nanstd(detrended, axis=1) < 1e-8
        acf[flat_row] = 0.0
        threshold = norm.ppf(1.0 - 0.05 / 2.0) / np.sqrt(n)
        acf = np.where(np.abs(acf) >= threshold, acf, 0.0)
        accum = np.zeros(series.shape[0])
        for lag in range(1, max_lag + 1):
            weight = (n - lag) * (n - lag - 1.0) * (n - lag - 2.0)
            if weight > 0:
                accum += weight * acf[:, lag - 1]
        factor = 1.0 + (2.0 / (n * (n - 1.0) * (n - 2.0))) * accum
        correction = np.where(factor > 0.05, factor, 1.0)
        std = np.sqrt(var_s * correction)
        z = np.zeros(series.shape[0])
        z[sign_sum > 0] = (sign_sum[sign_sum > 0] - 1.0) / std[sign_sum > 0]
        z[sign_sum < 0] = (sign_sum[sign_sum < 0] + 1.0) / std[sign_sum < 0]
        p_out[member] = 2.0 * norm.sf(np.abs(z))
    p_map[np.flatnonzero(flat)[eligible]] = p_out.astype(np.float32)
    return p_map.reshape(universe.shape)


def _state(slope, reject) -> np.ndarray:
    state = np.zeros(slope.shape, dtype=np.int8)
    state[reject & (slope > 0)] = 1
    state[reject & (slope < 0)] = -1
    return state


def _pair_table(left, right, mask, weights) -> dict:
    names = {1: "increase", 0: "uncertain", -1: "decrease"}
    table = {}
    for left_code, left_name in names.items():
        for right_code, right_name in names.items():
            selected = mask & (left == left_code) & (right == right_code)
            table[f"{left_name}_vs_{right_name}"] = {
                **area_fraction(selected, weights, mask),
                "cells": int(np.sum(selected)),
            }
    return table


def main() -> None:
    rng = np.random.default_rng(0)
    dense_years = np.arange(2001, 2025, dtype=np.float64)
    dense = rng.normal(size=(40, 24))
    order_p = mann_kendall_hamed_rao(dense)[1]
    calendar_p = _calendar_p(dense_years, dense)
    if not np.allclose(order_p, calendar_p, rtol=1e-5, atol=1e-6):
        raise RuntimeError(f"calendar lag does not match on complete series: max {np.nanmax(np.abs(order_p - calendar_p))}")
    print("calendar lag matches complete series", flush=True)

    grid, _points, _summary = load_grid()
    area = grid["area_km2"].astype(np.float64)
    xinjiang = grid["mask"] == 1
    reference = np.load(C.OUTPUT_DIR / "analysis_pack.npz")["reference"].astype(bool)
    schemes = scheme_table()
    archive = np.load(C.OUTPUT_DIR / "revision_slopes.npz")
    slope_cube = archive["slope"].astype(np.float32)
    p_cube = archive["p"].astype(np.float32)
    scale_cube = archive["scale"].astype(np.float32)

    strict_count = load_band("mod13_metrics", "strict_count")
    loose_count = load_band("mod13_metrics", "loose_count")
    fixed = strict_count >= 0.70 * 13
    yearly = np.zeros_like(fixed)
    for index, year in enumerate(C.YEARS):
        yearly[index] = strict_count[index] >= 0.70 * nominal_mod13(year)
    flip = fixed != yearly
    print("validity flips", int(np.sum(flip[:, xinjiang])), "of", int(24 * xinjiang.sum()), flush=True)

    updated_slope = slope_cube.copy()
    updated_p = p_cube.copy()
    for scheme_i, (chain, qa_name, index, time_def) in enumerate(schemes):
        if chain != "MOD13" or time_def == "pheno":
            continue
        print("mod13", qa_name, index, time_def, flush=True)
        values = load_band("mod13_metrics", f"{qa_name}_{index}_{time_def}")
        count = strict_count if qa_name == "strict" else loose_count
        stack = _apply_yearly(values, count, C.VALID_FRAC)
        slope, p_value = map_trends(stack, xinjiang)
        updated_slope[scheme_i] = slope
        updated_p[scheme_i] = p_value

    current = _robust_from(slope_cube, p_cube, schemes, reference)
    revised = _robust_from(updated_slope, updated_p, schemes, reference)
    changed = reference & (current["robust"] != revised["robust"])
    mod13 = {
        "rule": "Nominal MOD13 count is 14 when the year is a leap year and 13 otherwise, because the export window is 1 April inclusive to 1 November exclusive.",
        "leap_years": [year for year in C.YEARS if nominal_mod13(year) == 14],
        "strict_pixel_years_flipping_validity": int(np.sum(flip[:, xinjiang])),
        "strict_pixel_years": int(24 * xinjiang.sum()),
        "reference_class_change": area_fraction(changed, area, reference),
        "current_steps": _step_table(current["steps"], area, reference),
        "calendar_denominator_steps": _step_table(revised["steps"], area, reference),
        "phenology_rule": "Phenology-window means are not divided by the annual composite count. A year is kept when the observed days inside that pixel's window are at least 70 percent of the window length.",
    }
    print("class change", mod13["reference_class_change"], flush=True)

    primary_stack = apply_validity(
        load_band("mcd43_metrics", "strict_NDVI_mean"),
        load_band("mcd43_metrics", "strict_count"),
        float(C.NOMINAL_MCD43_ANCHORS),
        C.VALID_FRAC,
    )
    n_years = np.sum(np.isfinite(primary_stack), axis=0)
    gaps = {
        "complete_24": area_fraction(reference & (n_years == 24), area, reference),
        "gapped_but_eligible": area_fraction(reference & (n_years >= C.MIN_VALID_YEARS) & (n_years < 24), area, reference),
        "acf_threshold": 0.05,
        "acf_threshold_meaning": "Two-sided normal critical value 1.96/sqrt(n) on the rank autocorrelation. Lags that do not pass are set to zero.",
        "max_lag": C.ACF_LAGS,
        "negative_factor_rule": "If the Hamed–Rao factor is not greater than 0.05, it is reset to 1.",
        "reported_lag_definition": "The reported p-values estimate autocorrelation on the retained observations in time order, not on calendar spacing.",
    }
    print("calendar primary", flush=True)
    calendar_maps = {}
    for chain, loader in (
        ("MCD43", primary_stack),
        ("MOD13", _apply_yearly(load_band("mod13_metrics", "strict_NDVI_mean"), strict_count, C.VALID_FRAC)),
    ):
        calendar_maps[chain] = _calendar_p_map(loader, reference)
    calendar_p_cube = p_cube.copy()
    for chain, p_map in calendar_maps.items():
        calendar_p_cube[_primary_index(schemes, chain)] = p_map
    calendar_class = _robust_from(slope_cube, calendar_p_cube, schemes, reference)
    gaps["calendar_lag_steps"] = _step_table(calendar_class["steps"], area, reference)
    gaps["calendar_class_change_vs_reported"] = area_fraction(reference & (calendar_class["robust"] != current["robust"]), area, reference)
    order_fdr = fdr_mask(p_cube[_primary_index(schemes, "MCD43")], reference)
    calendar_fdr = fdr_mask(calendar_maps["MCD43"], reference)
    gaps["mcd43_primary_fdr_change"] = area_fraction(reference & (order_fdr != calendar_fdr), area, reference)
    print("calendar class change", gaps["calendar_class_change_vs_reported"], flush=True)

    # Carbon pairing on the reported robust fraction, which is the classification in the current paper.
    pack = np.load(C.OUTPUT_DIR / "analysis_pack.npz")
    robust_fraction = pack["robust_coarse_fraction"]
    coarse_area = to_coarse(area, np.ones_like(area), how="sum")
    inside = to_coarse(xinjiang.astype(np.float32), area, how="sum")
    inside_fraction = np.divide(inside, coarse_area, out=np.zeros_like(coarse_area), where=coarse_area > 0)
    universe = inside_fraction >= 0.5

    def annual_counted(product, band, nominal):
        values, counts = [], []
        for year in C.YEARS:
            with np.load(GEE / product / f"{year}.npz") as src:
                values.append(src[band])
                counts.append(src["n"])
        stack = np.stack(values).astype(np.float32)
        count = np.stack(counts).astype(np.float32)
        stack = np.where(np.isfinite(count) & (count >= C.VALID_FRAC * nominal), stack, np.nan)
        return to_coarse(stack, area)

    pml_gpp = annual_counted("pml_annual", "gpp", 46)
    pml_et = annual_counted("pml_annual", "et", 46)
    mod16 = annual_counted("mod16_annual", "et", 40)
    mod17_archive = np.load(GEE / "mod17.npz")
    mod17 = to_coarse(np.stack([mod17_archive[f"y{year}"] for year in C.YEARS]).astype(np.float32), area)
    pairs = {}
    for name, cube in (("pml_gpp", pml_gpp), ("pml_et", pml_et), ("mod17", mod17), ("mod16", mod16)):
        print("carbon trend", name, flush=True)
        slope, p_value = map_trends(cube, universe)
        family = universe & np.isfinite(slope)
        pairs[name] = {"slope": slope, "state": _state(slope, fdr_mask(p_value, family)), "n_family": int(family.sum())}
    mask = universe & (robust_fraction >= 0.5)
    gpp_only = mask & (pairs["pml_gpp"]["state"] != pairs["mod17"]["state"]) & (pairs["pml_et"]["state"] == pairs["mod16"]["state"])
    et_only = mask & (pairs["pml_gpp"]["state"] == pairs["mod17"]["state"]) & (pairs["pml_et"]["state"] != pairs["mod16"]["state"])
    both_diff = mask & (pairs["pml_gpp"]["state"] != pairs["mod17"]["state"]) & (pairs["pml_et"]["state"] != pairs["mod16"]["state"])
    agree = mask & (pairs["pml_gpp"]["state"] == pairs["mod17"]["state"]) & (pairs["pml_et"]["state"] == pairs["mod16"]["state"])

    def opposite(left, right):
        return mask & (left * right < 0)

    carbon = {
        "qa": "PML keeps a year when the stored count is at least 70 percent of 46. MOD16 keeps a year when the stored count is at least 70 percent of 40. MOD17 has no count layer; its exported annual total is used. A slope is estimated only with at least 20 finite years.",
        "fdr_family": "Each of the four variables has its own Benjamini–Hochberg family: 0.1° cells with at least half their area inside Xinjiang and a finite slope. The 0.25/0.50/0.75 masks reuse those q decisions.",
        "n_family": {name: pairs[name]["n_family"] for name in pairs},
        "cells": int(mask.sum()),
        "agree": {**area_fraction(agree, coarse_area, mask), "cells": int(agree.sum())},
        "only_gpp": {**area_fraction(gpp_only, coarse_area, mask), "cells": int(gpp_only.sum())},
        "only_et": {**area_fraction(et_only, coarse_area, mask), "cells": int(et_only.sum())},
        "both_variables": {**area_fraction(both_diff, coarse_area, mask), "cells": int(both_diff.sum())},
        "gpp_pairing": _pair_table(pairs["pml_gpp"]["state"], pairs["mod17"]["state"], mask, coarse_area),
        "et_pairing": _pair_table(pairs["pml_et"]["state"], pairs["mod16"]["state"], mask, coarse_area),
        "opposite_gpp_cells": int(opposite(pairs["pml_gpp"]["state"], pairs["mod17"]["state"]).sum()),
        "opposite_et_cells": int(opposite(pairs["pml_et"]["state"], pairs["mod16"]["state"]).sum()),
        "et_decrease_pml_cells": int((mask & (pairs["pml_et"]["state"] == -1)).sum()),
        "et_decrease_and_gpp_increase_pml_cells": int((mask & (pairs["pml_et"]["state"] == -1) & (pairs["pml_gpp"]["state"] == 1)).sum()),
    }
    display = np.zeros(mask.shape, dtype=np.int8)
    display[agree & (pairs["pml_gpp"]["state"] == 1) & (pairs["pml_et"]["state"] == 1)] = 1
    display[agree & ~((pairs["pml_gpp"]["state"] == 1) & (pairs["pml_et"]["state"] == 1))] = 2
    display[et_only] = 3
    display[gpp_only] = 4
    display[both_diff] = 5
    carbon["display_counts"] = {str(code): int(np.sum(display == code)) for code in range(1, 6)}
    print("display", carbon["display_counts"], "sum", int(mask.sum()), flush=True)

    early = slice(0, 5)
    late = slice(19, 24)

    def period_ok(et):
        early_mean = np.nanmean(et[early], axis=0)
        late_mean = np.nanmean(et[late], axis=0)
        return mask & np.isfinite(early_mean) & np.isfinite(late_mean) & (early_mean >= C.WUE_MIN_ET_MM) & (late_mean >= C.WUE_MIN_ET_MM), early_mean, late_mean

    pml_ok, pml_early_et, pml_late_et = period_ok(pml_et)
    mod_ok, mod_early_et, mod_late_et = period_ok(mod16)
    shared = pml_ok & mod_ok
    carbon["wue_exclusion"] = {
        "robust_cells": int(mask.sum()),
        "shared_cells": int(shared.sum()),
        "fail_pml_only": int((mask & ~pml_ok & mod_ok).sum()),
        "fail_mod16_only": int((mask & pml_ok & ~mod_ok).sum()),
        "fail_both": int((mask & ~pml_ok & ~mod_ok).sum()),
        "rule": "A cell leaves the WUE table when either ET product has a period-mean below 50 mm in 2001–2005 or in 2020–2024.",
    }
    lat = C.LAT_MAX - (np.arange(shared.shape[0]) + 0.5) * C.RES_COARSE
    lon = C.LON0 + (np.arange(shared.shape[1]) + 0.5) * C.RES_COARSE
    block = (np.floor(lat)[:, None] * 1000 + np.floor(lon)[None, :]).astype(np.int32)
    wue_rows = {}
    for name, gpp, et_early, et_late in (
        ("pml_gpp_pml_et", pml_gpp, pml_early_et, pml_late_et),
        ("pml_gpp_mod16_et", pml_gpp, mod_early_et, mod_late_et),
        ("mod17_gpp_pml_et", mod17, pml_early_et, pml_late_et),
        ("mod17_gpp_mod16_et", mod17, mod_early_et, mod_late_et),
    ):
        early_ratio = np.nanmean(gpp[early], axis=0) / et_early
        late_ratio = np.nanmean(gpp[late], axis=0) / et_late
        delta = late_ratio - early_ratio
        wue_rows[name] = {
            "early": weighted_mean(early_ratio, np.where(shared, coarse_area, 0)),
            "late": weighted_mean(late_ratio, np.where(shared, coarse_area, 0)),
            "late_minus_early": weighted_mean(delta, np.where(shared, coarse_area, 0)),
            "interval95": _block_interval(delta, coarse_area, block, shared),
        }
    carbon["wue_shared"] = {"n_cells": int(shared.sum()), "ratios": wue_rows, "definition": "Late minus early period ratio on one shared set of cells. This is not a 2001–2024 trend."}

    # ANOVA sample.
    relative = slope_cube / np.where(scale_cube > 1e-4, scale_cube, np.nan)
    candidates = np.argwhere(reference)
    draw = np.random.default_rng(C.SEED).choice(candidates.shape[0], size=min(8000, candidates.shape[0]), replace=False)
    sampled = candidates[draw]
    finite_rows = np.sum(np.isfinite(relative[:, sampled[:, 0], sampled[:, 1]]), axis=0)
    anova = {
        "reference_pixels": int(reference.sum()),
        "sampled_pixels": int(sampled.shape[0]),
        "pixels_with_all_36_finite_standardized_slopes": int(np.sum(finite_rows == len(schemes))),
        "sampling": "Random sample of reference pixels using seed 20261112, then pixels that lack any of the 36 standardized slopes are dropped.",
        "standard_deviation": "For each scheme and pixel, the standard deviation of that scheme's annual values over 2001–2010.",
        "model": "Extra sum of squares from a main-effects model without interactions. The residual includes interactions and remaining variation. The shares are not a unique physical error budget.",
    }
    print("anova retained", anova["pixels_with_all_36_finite_standardized_slopes"], flush=True)

    noise_counts = []
    noise_rng = np.random.default_rng(C.SEED)
    chosen = np.argwhere(reference)
    take = noise_rng.choice(chosen.shape[0], size=min(3000, chosen.shape[0]), replace=False)
    sample = chosen[take]
    noise_mask = np.zeros(reference.shape, dtype=bool)
    noise_mask[sample[:, 0], sample[:, 1]] = True
    for _ in range(20):
        noise = noise_rng.normal(size=(len(C.YEARS),) + reference.shape).astype(np.float32)
        _slope, p_value = map_trends(noise, noise_mask)
        family = noise_mask & np.isfinite(p_value)
        rejected = int(np.sum(fdr_mask(p_value, family)))
        noise_counts.append(rejected)
    noise = {
        "pixels": int(noise_mask.sum()),
        "replicates": noise_counts,
        "mean_rejection_proportion": float(np.mean(noise_counts) / noise_mask.sum()),
        "replicates_with_any_rejection": int(np.sum(np.array(noise_counts) > 0)),
        "meaning": "The proportion is the number of rejected tests divided by the number of tests. It is not the false-discovery rate, whose denominator is the number of rejections.",
    }
    print("noise", noise["mean_rejection_proportion"], noise["replicates_with_any_rejection"], flush=True)

    thresholds = {}
    for threshold in (0.25, 0.50, 0.75):
        tmask = universe & (robust_fraction >= threshold)
        agree_t = tmask & (pairs["pml_gpp"]["state"] == pairs["mod17"]["state"]) & (pairs["pml_et"]["state"] == pairs["mod16"]["state"])
        names = (("increase", 1), ("uncertain", 0), ("decrease", -1))
        thresholds[str(threshold)] = {
            "cells": int(tmask.sum()),
            "pml": {
                f"pml_{gpp_name}_{et_name}": {**area_fraction(tmask & (pairs["pml_gpp"]["state"] == gpp_code) & (pairs["pml_et"]["state"] == et_code), coarse_area, tmask), "cells": int(np.sum(tmask & (pairs["pml_gpp"]["state"] == gpp_code) & (pairs["pml_et"]["state"] == et_code)))}
                for gpp_name, gpp_code in names
                for et_name, et_code in names
            },
            "modis_same_layout": {
                f"mod_{gpp_name}_{et_name}": {**area_fraction(tmask & (pairs["mod17"]["state"] == gpp_code) & (pairs["mod16"]["state"] == et_code), coarse_area, tmask), "cells": int(np.sum(tmask & (pairs["mod17"]["state"] == gpp_code) & (pairs["mod16"]["state"] == et_code)))}
                for gpp_name, gpp_code in names
                for et_name, et_code in names
            },
            "pairs_agree": {**area_fraction(agree_t, coarse_area, tmask), "cells": int(agree_t.sum())},
            "pairs_disagree": {**area_fraction(tmask & ~agree_t, coarse_area, tmask), "cells": int((tmask & ~agree_t).sum())},
        }
    carbon["thresholds"] = thresholds
    payload = {"mod13": mod13, "gaps": gaps, "carbon": carbon, "anova": anova, "white_noise": noise}
    path = C.OUTPUT_DIR / "results.json"
    results = json.loads(path.read_text(encoding="utf-8"))
    results["revision"]["r2"] = _clean(payload)
    if "thresholds" in carbon:
        results["revision"]["carbon"]["thresholds"] = _clean(carbon["thresholds"])
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(C.OUTPUT_DIR / "carbon_r2.npz", display=display, shared=shared)
    print("R2_DONE", flush=True)


def _block_interval(values, weights, block, mask) -> list[float]:
    selected = mask & np.isfinite(values) & (weights > 0)
    codes = block[selected]
    vals = values[selected]
    wts = weights[selected]
    unique, inverse = np.unique(codes, return_inverse=True)
    block_sum = np.bincount(inverse, weights=vals * wts)
    block_weight = np.bincount(inverse, weights=wts)
    rng = np.random.default_rng(C.SEED)
    draws = rng.integers(0, unique.size, size=(C.BOOTSTRAP_DRAWS, unique.size))
    total = block_sum[draws].sum(axis=1)
    weight = block_weight[draws].sum(axis=1)
    means = total / np.where(weight > 0, weight, np.nan)
    return [float(np.nanquantile(means, 0.025)), float(np.nanquantile(means, 0.975))]


def _clean(value):
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return None if not np.isfinite(number) else number
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


if __name__ == "__main__":
    main()
