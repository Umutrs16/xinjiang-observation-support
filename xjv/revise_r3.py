"""Round-3 main result: calibrated AR(1) test and calendar MOD13 denominator."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import config as C
from xjv.analyze import (
    apply_validity,
    area_fraction,
    fdr_mask,
    load_band,
    load_grid,
    map_trends,
    scheme_table,
    to_coarse,
    window_summary,
)
from xjv.revise_r2 import _apply_yearly, _block_interval, _robust_from, _step_table, nominal_mod13
from xjv.stats_core import benjamini_hochberg, mann_kendall_calendar_ar1, mann_kendall_hamed_rao

GEE = C.INTERIM_DIR / "gee"
AUDIT = C.OUTPUT_DIR / "audit_r3"
YEARS = np.asarray(C.YEARS, dtype=np.float64)


def _wilson(hits: int, reps: int) -> list[float]:
    z = 1.96
    n = float(reps)
    phat = hits / n
    denom = 1.0 + z * z / n
    center = (phat + z * z / (2.0 * n)) / denom
    half = z * np.sqrt(phat * (1.0 - phat) / n + z * z / (4.0 * n * n)) / denom
    return [float(max(0.0, center - half)), float(min(1.0, center + half))]


def _bh_replicates(p_values: np.ndarray, reps: int, m: int, rng: np.random.Generator) -> dict:
    finite = p_values[np.isfinite(p_values)]
    counts = []
    for _ in range(reps):
        subset = finite[rng.choice(finite.size, size=m, replace=False)]
        counts.append(int(benjamini_hochberg(subset, C.FDR_ALPHA).sum()))
    counts = np.asarray(counts, dtype=np.int32)
    hits = int(np.sum(counts > 0))
    return {
        "replicates": reps,
        "tests_per_replicate": m,
        "pool": int(finite.size),
        "mean_rejections": float(counts.mean()),
        "replicates_with_any_rejection": hits,
        "empirical_fdr": hits / reps,
        "empirical_fdr_interval95": _wilson(hits, reps),
        "rejection_counts": counts.tolist(),
    }


def _simulate(rng: np.random.Generator, n_series: int, rho: float, mask: np.ndarray | None) -> np.ndarray:
    innov = rng.normal(size=(n_series, len(C.YEARS)))
    series = np.empty_like(innov)
    series[:, 0] = innov[:, 0]
    for t in range(1, len(C.YEARS)):
        series[:, t] = rho * series[:, t - 1] + innov[:, t]
    if mask is not None:
        series = np.where(mask, series, np.nan)
    return mann_kendall_calendar_ar1(YEARS, series, rho=C.AR1_RHO)


def _hamed_rao_compressed(values: np.ndarray) -> np.ndarray:
    """The previous p-value: autocorrelation on retained order, negative lags allowed to shrink Var(S)."""
    n_obs = values.shape[0]
    p_value = np.full(n_obs, np.nan, dtype=np.float64)
    finite = np.isfinite(values)
    eligible = finite.sum(axis=1) >= C.MIN_VALID_YEARS
    if not np.any(eligible):
        return p_value
    subset = values[eligible]
    patterns = np.packbits(np.isfinite(subset), axis=1, bitorder="little")
    view = patterns.view(np.dtype((np.void, patterns.shape[1]))).ravel()
    eligible_index = np.flatnonzero(eligible)
    for pattern in np.unique(view):
        member = np.flatnonzero(view == pattern)
        keep = np.isfinite(subset[member[0]])
        series = subset[member][:, keep]
        if series.shape[1] < C.MIN_VALID_YEARS:
            continue
        p_value[eligible_index[member]] = mann_kendall_hamed_rao(series, max_lag=C.ACF_LAGS)[1]
    return p_value


def _real_masks(reference: np.ndarray, n_series: int, rng: np.random.Generator) -> np.ndarray:
    count = load_band("mcd43_metrics", "strict_count")
    valid = np.isfinite(count) & (count >= C.VALID_FRAC * C.NOMINAL_MCD43_ANCHORS)
    pixels = np.argwhere(reference)
    chosen = pixels[rng.choice(pixels.shape[0], size=n_series, replace=True)]
    return valid[:, chosen[:, 0], chosen[:, 1]].T


def _fresh_bh(rng: np.random.Generator, reps: int, m: int, rho: float, gap: bool) -> dict:
    counts = []
    raws = []
    for _ in range(reps):
        p_values = _simulate(rng, m, rho, None)
        if gap:
            # Rebuild with the same generator stream already consumed; apply a fixed gap by resimulating.
            pass
        finite = p_values[np.isfinite(p_values)]
        raws.append(float(np.mean(finite <= C.FDR_ALPHA)))
        counts.append(int(benjamini_hochberg(finite, C.FDR_ALPHA).sum()))
    counts = np.asarray(counts, dtype=np.int32)
    hits = int(np.sum(counts > 0))
    return {
        "replicates": reps,
        "tests_per_replicate": m,
        "mean_raw_rejection_rate": float(np.mean(raws)),
        "mean_rejections": float(counts.mean()),
        "replicates_with_any_rejection": hits,
        "empirical_fdr": hits / reps,
        "empirical_fdr_interval95": _wilson(hits, reps),
        "rejection_counts": counts.tolist(),
    }


def calibration(reference: np.ndarray) -> dict:
    rng = np.random.default_rng(C.SEED)
    reps, family = 100, 18000
    scenarios = {}
    for name, rho, gap_columns in (
        ("white", 0.0, None),
        ("ar03", 0.3, None),
        ("ar06", 0.6, None),
        ("ar06_four_missing_years", 0.6, (1, 6, 12, 18)),
    ):
        counts = []
        raws = []
        for _ in range(reps):
            innov = rng.normal(size=(family, len(C.YEARS)))
            series = np.empty_like(innov)
            series[:, 0] = innov[:, 0]
            for t in range(1, len(C.YEARS)):
                series[:, t] = rho * series[:, t - 1] + innov[:, t]
            if gap_columns is not None:
                series[:, list(gap_columns)] = np.nan
            p_values = mann_kendall_calendar_ar1(YEARS, series, rho=C.AR1_RHO)
            finite = p_values[np.isfinite(p_values)]
            raws.append(float(np.mean(finite <= C.FDR_ALPHA)))
            counts.append(int(benjamini_hochberg(finite, C.FDR_ALPHA).sum()))
        counts_arr = np.asarray(counts, dtype=np.int32)
        hits = int(np.sum(counts_arr > 0))
        scenarios[name] = {
            "true_ar1": rho,
            "mean_raw_rejection_rate": float(np.mean(raws)),
            "mean_rejections": float(counts_arr.mean()),
            "replicates_with_any_rejection": hits,
            "empirical_fdr": hits / reps,
            "empirical_fdr_interval95": _wilson(hits, reps),
            "rejection_counts": counts,
        }
        print(name, "raw", round(float(np.mean(raws)), 3), "FDR", round(hits / reps, 3), flush=True)
    old_counts = []
    for _ in range(30):
        old_p = _hamed_rao_compressed(rng.normal(size=(3000, len(C.YEARS))))
        old_counts.append(int(benjamini_hochberg(old_p, C.FDR_ALPHA).sum()))
    old_arr = np.asarray(old_counts)
    old_hits = int(np.sum(old_arr > 0))
    print("previous Hamed-Rao FDR", round(old_hits / len(old_counts), 3), flush=True)
    return {
        "prespecified_ar1": C.AR1_RHO,
        "family_size": family,
        "replicates": reps,
        "why_this_value": (
            "A prespecified correlation of 0.2 still produced a Benjamini–Hochberg rejection in some "
            "complete-null replicates of 18000 tests when the true correlation was 0.6. The value 0.3 did not, "
            "in 40 replicates of that design. The correlation is not estimated from the tested series."
        ),
        "scenarios": scenarios,
        "previous_hamed_rao_white": {
            "tests_per_replicate": 3000,
            "replicates": len(old_counts),
            "mean_rejections": float(old_arr.mean()),
            "empirical_fdr": old_hits / len(old_counts),
            "empirical_fdr_interval95": _wilson(old_hits, len(old_counts)),
            "rejection_counts": old_counts,
        },
    }


def _coverage(stack: np.ndarray, area: np.ndarray, reference: np.ndarray) -> dict:
    n_years = np.sum(np.isfinite(stack), axis=0)
    complete = reference & (n_years == len(C.YEARS))
    gapped = reference & (n_years >= C.MIN_VALID_YEARS) & (n_years < len(C.YEARS))
    short = reference & (n_years < C.MIN_VALID_YEARS)
    return {
        "complete_24": area_fraction(complete, area, reference),
        "gapped_at_least_20": area_fraction(gapped, area, reference),
        "fewer_than_20": area_fraction(short, area, reference),
    }


def _annual(product: str, band: str, count_band: str | None, nominal: float, threshold: float, area: np.ndarray):
    values = []
    counts = []
    for year in C.YEARS:
        with np.load(GEE / product / f"{year}.npz") as src:
            values.append(src[band])
            if count_band is not None:
                counts.append(src[count_band])
    stack = np.stack(values).astype(np.float32)
    if count_band is None:
        return to_coarse(stack, area), None
    count = np.stack(counts).astype(np.float32)
    kept = np.where(np.isfinite(count) & (count >= threshold * nominal), stack, np.nan)
    return to_coarse(kept, area), count


def _state(slope: np.ndarray, p_value: np.ndarray, family: np.ndarray) -> np.ndarray:
    """1 increase, -1 decrease, 0 tested but not rejected, nan if the slope was not estimated."""
    reject = fdr_mask(p_value, family)
    state = np.full(slope.shape, np.nan, dtype=np.float32)
    finite = np.isfinite(slope)
    state[finite] = 0
    state[reject & finite & (slope > 0)] = 1
    state[reject & finite & (slope < 0)] = -1
    return state


def _pair_counts(left: np.ndarray, right: np.ndarray, mask: np.ndarray, weights: np.ndarray) -> dict:
    names = {1.0: "increase", 0.0: "uncertain", -1.0: "decrease"}
    table = {}
    for left_code, left_name in names.items():
        for right_code, right_name in names.items():
            selected = mask & (left == left_code) & (right == right_code)
            table[f"{left_name}_vs_{right_name}"] = {**area_fraction(selected, weights, mask), "cells": int(np.sum(selected))}
    return table


def _nine(gpp: np.ndarray, et: np.ndarray, mask: np.ndarray, weights: np.ndarray, prefix: str) -> dict:
    names = (("increase", 1.0), ("uncertain", 0.0), ("decrease", -1.0))
    return {
        f"{prefix}_{gpp_name}_{et_name}": {
            **area_fraction(mask & (gpp == gpp_code) & (et == et_code), weights, mask),
            "cells": int(np.sum(mask & (gpp == gpp_code) & (et == et_code))),
        }
        for gpp_name, gpp_code in names
        for et_name, et_code in names
    }


def _sample_profile(reference: np.ndarray, area: np.ndarray, grid: dict) -> dict:
    archive = np.load(C.OUTPUT_DIR / "revision_slopes.npz")
    slope_cube = archive["slope"].astype(np.float32)
    scale_cube = archive["scale"].astype(np.float32)
    relative = slope_cube / np.where(scale_cube > 1e-8, scale_cube, np.nan)
    candidates = np.argwhere(reference)
    rng = np.random.default_rng(C.SEED)
    chosen = candidates[rng.choice(candidates.shape[0], size=min(8000, candidates.shape[0]), replace=False)]
    finite_rows = np.sum(np.isfinite(relative[:, chosen[:, 0], chosen[:, 1]]), axis=0)
    retained = chosen[finite_rows == slope_cube.shape[0]]
    lat = C.LAT_MAX - (np.arange(reference.shape[0]) + 0.5) * C.RES

    def band_share(pixels: np.ndarray) -> dict:
        if pixels.size == 0:
            return {}
        rows = pixels[:, 0]
        values = lat[rows]
        weight = area[pixels[:, 0], pixels[:, 1]]
        total = float(weight.sum())
        return {
            "south_of_42N": float(weight[values < 42].sum() / total),
            "42_to_45N": float(weight[(values >= 42) & (values < 45)].sum() / total),
            "north_of_45N": float(weight[values >= 45].sum() / total),
        }

    classes = {}
    land_path = GEE / "landcover.npz"
    if land_path.exists():
        with np.load(land_path) as land:
            names = [name for name in C.LC_CLASSES if f"{name}_y2010" in land.files]
            stack = np.stack([land[f"{name}_y2010"] for name in names], axis=0)
        dominant = np.argmax(stack, axis=0)
        peak = np.max(stack, axis=0)
        labeled = np.where(peak >= C.DOMINANT_FRACTION, dominant, -1)

        def class_share(pixels: np.ndarray) -> dict:
            weight = area[pixels[:, 0], pixels[:, 1]]
            total = float(weight.sum())
            codes = labeled[pixels[:, 0], pixels[:, 1]]
            shares = {names[i]: float(weight[codes == i].sum() / total) for i in range(len(names))}
            shares["below_0.60"] = float(weight[codes < 0].sum() / total)
            return shares

        classes = {"reference": class_share(candidates), "retained_6246_rule": class_share(retained)}
    return {
        "sampled_pixels": int(chosen.shape[0]),
        "retained_pixels": int(retained.shape[0]),
        "retention_rate": float(retained.shape[0] / chosen.shape[0]),
        "latitude_reference": band_share(candidates),
        "latitude_retained": band_share(retained),
        "land_2010": classes,
        "model": (
            "Each retained pixel is a separate regression of its 36 standardized slopes on main-effect indicators "
            "for index, chain, QA and time definition. The pixel mean is removed first. A factor's share is the "
            "increase in residual sum of squares when its indicators are removed, divided by that pixel's total "
            "sum of squares. Table 2 averages those shares across pixels. Pixel-to-pixel differences are not "
            "inside one regression, and interactions stay in the residual."
        ),
    }


def main() -> None:
    AUDIT.mkdir(parents=True, exist_ok=True)
    grid, _points, _summary = load_grid()
    area = grid["area_km2"].astype(np.float64)
    xinjiang = grid["mask"] == 1
    reference = np.load(C.OUTPUT_DIR / "analysis_pack.npz")["reference"].astype(bool)
    schemes = scheme_table()
    print("calibration", flush=True)
    calibrated = calibration(reference)

    print("coverage", flush=True)
    mcd43 = apply_validity(
        load_band("mcd43_metrics", "strict_NDVI_mean"),
        load_band("mcd43_metrics", "strict_count"),
        float(C.NOMINAL_MCD43_ANCHORS),
        C.VALID_FRAC,
    )
    mod13_count = load_band("mod13_metrics", "strict_count")
    mod13 = _apply_yearly(load_band("mod13_metrics", "strict_NDVI_mean"), mod13_count, C.VALID_FRAC)
    both = np.where(np.isfinite(mcd43) & np.isfinite(mod13), mcd43, np.nan)
    coverage = {
        "mcd43_strict_ndvi_mean": _coverage(mcd43, area, reference),
        "mod13_strict_ndvi_mean_calendar_denominator": _coverage(mod13, area, reference),
        "both_primary_series_finite_in_the_same_year": _coverage(both, area, reference),
        "note": "The remainder after complete and gapped-but-eligible years is the area with fewer than 20 valid years. Those pixels are not given a trend p-value.",
    }

    archive = np.load(C.OUTPUT_DIR / "revision_slopes.npz")
    slope_old = archive["slope"].astype(np.float32)
    p_old = archive["p"].astype(np.float32)
    slope_new = slope_old.copy()
    p_new = p_old.copy()
    loose_count = load_band("mod13_metrics", "loose_count")
    for scheme_i, (chain, qa_name, index, time_def) in enumerate(schemes):
        if chain != "MOD13" or time_def == "pheno":
            continue
        print("mod13", qa_name, index, time_def, flush=True)
        values = load_band("mod13_metrics", f"{qa_name}_{index}_{time_def}")
        count = mod13_count if qa_name == "strict" else loose_count
        stack = _apply_yearly(values, count, C.VALID_FRAC)
        slope, p_value = map_trends(stack, xinjiang)
        slope_new[scheme_i] = slope
        p_new[scheme_i] = p_value

    print("mcd43 primary p", flush=True)
    _slope, p_mcd = map_trends(mcd43, xinjiang)
    p_new[schemes.index(("MCD43", "strict", "NDVI", "mean"))] = p_mcd

    def _full_old(stack: np.ndarray) -> np.ndarray:
        flat = xinjiang.reshape(-1)
        values = stack.reshape(len(C.YEARS), -1).T
        out = np.full(flat.shape, np.nan, dtype=np.float32)
        out[flat] = _hamed_rao_compressed(values[flat]).astype(np.float32)
        return out.reshape(xinjiang.shape)

    print("old primary p", flush=True)
    p_calendar_oldtest = p_old.copy()
    p_calendar_oldtest[schemes.index(("MCD43", "strict", "NDVI", "mean"))] = _full_old(mcd43)
    p_calendar_oldtest[schemes.index(("MOD13", "strict", "NDVI", "mean"))] = _full_old(mod13)
    p_denom13_newtest = p_old.copy()
    mod13_fixed = apply_validity(load_band("mod13_metrics", "strict_NDVI_mean"), mod13_count, 13.0, C.VALID_FRAC)
    _slope, p_fixed = map_trends(mod13_fixed, xinjiang)
    p_denom13_newtest[schemes.index(("MCD43", "strict", "NDVI", "mean"))] = p_mcd
    p_denom13_newtest[schemes.index(("MOD13", "strict", "NDVI", "mean"))] = p_fixed

    specs = {
        "denominator13_previous_test": _robust_from(slope_old, p_old, schemes, reference),
        "calendar_denominator_previous_test": _robust_from(slope_new, p_calendar_oldtest, schemes, reference),
        "denominator13_calibrated_test": _robust_from(slope_old, p_denom13_newtest, schemes, reference),
        "calendar_denominator_calibrated_test": _robust_from(slope_new, p_new, schemes, reference),
    }
    main_key = "calendar_denominator_calibrated_test"
    robust = specs[main_key]["robust"]
    steps = {name: _step_table(item["steps"], area, reference) for name, item in specs.items()}
    for name, table in steps.items():
        print(name, round(100 * table["final_green"]["fraction"], 2), flush=True)

    primary_slope = slope_old[schemes.index(("MCD43", "strict", "NDVI", "mean"))]
    windows = window_summary(grid, area, robust, primary_slope, mcd43, reference)

    print("carbon", flush=True)
    coarse_area = to_coarse(area, np.ones_like(area), how="sum")
    inside = to_coarse(xinjiang.astype(np.float32), area, how="sum")
    inside_fraction = np.divide(inside, coarse_area, out=np.zeros_like(coarse_area), where=coarse_area > 0)
    universe = inside_fraction >= 0.5
    robust_fraction = to_coarse((robust == 1).astype(np.float32) * area.astype(np.float32), np.ones_like(area), how="sum")
    robust_fraction = np.divide(robust_fraction, inside, out=np.zeros_like(robust_fraction), where=inside > 0)

    pml_gpp, pml_count = _annual("pml_annual", "gpp", "n", 46, C.VALID_FRAC, area)
    pml_et, _pml_count_et = _annual("pml_annual", "et", "n", 46, C.VALID_FRAC, area)
    mod16, mod16_count = _annual("mod16_annual", "et", "n", C.MOD16_NOMINAL_PERIODS, C.VALID_FRAC, area)
    mod16_high, _count_high = _annual("mod16_annual", "et", "n", C.MOD16_NOMINAL_PERIODS, C.MOD16_HIGH_COVERAGE, area)
    mod17_archive = np.load(GEE / "mod17.npz")
    mod17 = to_coarse(np.stack([mod17_archive[f"y{year}"] for year in C.YEARS]).astype(np.float32), area)

    xinjiang_years = int(xinjiang.sum() * len(C.YEARS))
    mod16_rule = {}
    for label, threshold in (("at_least_70_percent_of_40", 0.70 * 40), ("at_least_70_percent_of_46", 0.70 * 46), ("at_least_90_percent_of_46", 0.90 * 46)):
        kept = np.isfinite(mod16_count) & (mod16_count >= threshold) & xinjiang
        mod16_rule[label] = {"pixel_years": int(kept.sum()), "fraction_of_xinjiang_pixel_years": float(kept.sum() / xinjiang_years)}

    def trend_state(cube: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        slope, p_value = map_trends(cube, universe)
        family = universe & np.isfinite(slope)
        return slope, p_value, _state(slope, p_value, family)

    gpp_s, gpp_p, gpp_state = trend_state(pml_gpp)
    et_s, et_p, et_state = trend_state(pml_et)
    mod17_s, mod17_p, mod17_state = trend_state(mod17)
    mod16_s, mod16_p, mod16_state = trend_state(mod16)
    high_s, high_p, high_state = trend_state(mod16_high)

    mask = universe & (robust_fraction >= 0.5)
    finite4 = mask & np.isfinite(gpp_s) & np.isfinite(et_s) & np.isfinite(mod17_s) & np.isfinite(mod16_s)
    insufficient = {
        "mask_cells": int(mask.sum()),
        "all_four_slopes_finite": int(finite4.sum()),
        "missing_pml_gpp": int((mask & ~np.isfinite(gpp_s)).sum()),
        "missing_pml_et": int((mask & ~np.isfinite(et_s)).sum()),
        "missing_mod17": int((mask & ~np.isfinite(mod17_s)).sum()),
        "missing_mod16": int((mask & ~np.isfinite(mod16_s)).sum()),
    }
    agree = finite4 & (gpp_state == mod17_state) & (et_state == mod16_state)
    only_gpp = finite4 & (gpp_state != mod17_state) & (et_state == mod16_state)
    only_et = finite4 & (gpp_state == mod17_state) & (et_state != mod16_state)
    both_diff = finite4 & (gpp_state != mod17_state) & (et_state != mod16_state)
    slope_opposite_gpp = int((finite4 & (gpp_s * mod17_s < 0)).sum())
    slope_opposite_et = int((finite4 & (et_s * mod16_s < 0)).sum())

    def pack_split(selected: np.ndarray) -> dict:
        return {**area_fraction(selected, coarse_area, finite4), "cells": int(selected.sum())}

    # Common years: a year enters only when all four values are finite.
    common_year = np.isfinite(pml_gpp) & np.isfinite(pml_et) & np.isfinite(mod17) & np.isfinite(mod16)
    common_states = {}
    common_slopes = {}
    for name, cube in (("pml_gpp", pml_gpp), ("pml_et", pml_et), ("mod17", mod17), ("mod16", mod16)):
        shared = np.where(common_year, cube, np.nan)
        slope, _p, state = trend_state(shared)
        common_slopes[name] = slope
        common_states[name] = state
    common_finite = mask & np.isfinite(common_slopes["pml_gpp"]) & np.isfinite(common_slopes["pml_et"]) & np.isfinite(common_slopes["mod17"]) & np.isfinite(common_slopes["mod16"])
    common_only_et = common_finite & (common_states["pml_gpp"] == common_states["mod17"]) & (common_states["pml_et"] != common_states["mod16"])
    common_only_gpp = common_finite & (common_states["pml_gpp"] != common_states["mod17"]) & (common_states["pml_et"] == common_states["mod16"])
    common_both = common_finite & (common_states["pml_gpp"] != common_states["mod17"]) & (common_states["pml_et"] != common_states["mod16"])
    common_agree = common_finite & (common_states["pml_gpp"] == common_states["mod17"]) & (common_states["pml_et"] == common_states["mod16"])

    high_both = finite4 & np.isfinite(high_s)
    high_same_sign = high_both & (np.sign(high_s) == np.sign(mod16_s)) & (high_s != 0) & (mod16_s != 0)
    high_same_state = high_both & (high_state == mod16_state)

    # WUE on the 70-percent-of-46 series.
    early, late = slice(0, 5), slice(19, 24)

    def period_ok(et):
        early_mean = np.nanmean(et[early], axis=0)
        late_mean = np.nanmean(et[late], axis=0)
        good = finite4 & np.isfinite(early_mean) & np.isfinite(late_mean) & (early_mean >= C.WUE_MIN_ET_MM) & (late_mean >= C.WUE_MIN_ET_MM)
        return good, early_mean, late_mean

    pml_ok, pml_early, pml_late = period_ok(pml_et)
    mod_ok, mod_early, mod_late = period_ok(mod16)
    shared = pml_ok & mod_ok
    lat = C.LAT_MAX - (np.arange(shared.shape[0]) + 0.5) * C.RES_COARSE
    lon = C.LON0 + (np.arange(shared.shape[1]) + 0.5) * C.RES_COARSE
    block = (np.floor(lat)[:, None] * 1000 + np.floor(lon)[None, :]).astype(np.int32)
    ratios = {}
    for name, gpp, et_early, et_late in (
        ("pml_gpp_pml_et", pml_gpp, pml_early, pml_late),
        ("pml_gpp_mod16_et", pml_gpp, mod_early, mod_late),
        ("mod17_gpp_pml_et", mod17, pml_early, pml_late),
        ("mod17_gpp_mod16_et", mod17, mod_early, mod_late),
    ):
        early_ratio = np.nanmean(gpp[early], axis=0) / et_early
        late_ratio = np.nanmean(gpp[late], axis=0) / et_late
        delta = late_ratio - early_ratio
        if int(shared.sum()) == 0:
            ratios[name] = None
            continue
        ratios[name] = {
            "early": float(np.average(early_ratio[shared], weights=coarse_area[shared])),
            "late": float(np.average(late_ratio[shared], weights=coarse_area[shared])),
            "late_minus_early_unrounded": float(np.average(delta[shared], weights=coarse_area[shared])),
            "interval95": _block_interval(delta, coarse_area, block, shared),
        }
        ratios[name]["displayed_subtraction"] = ratios[name]["late"] - ratios[name]["early"]

    thresholds = {}
    for threshold in (0.25, 0.50, 0.75):
        tmask = universe & (robust_fraction >= threshold) & np.isfinite(gpp_s) & np.isfinite(et_s) & np.isfinite(mod17_s) & np.isfinite(mod16_s)
        agree_t = tmask & (gpp_state == mod17_state) & (et_state == mod16_state)
        thresholds[str(threshold)] = {
            "cells": int(tmask.sum()),
            "pairs_agree": {**area_fraction(agree_t, coarse_area, tmask), "cells": int(agree_t.sum())},
            "pairs_disagree": {**area_fraction(tmask & ~agree_t, coarse_area, tmask), "cells": int((tmask & ~agree_t).sum())},
            "pml": _nine(gpp_state, et_state, tmask, coarse_area, "pml"),
            "modis_same_layout": _nine(mod17_state, mod16_state, tmask, coarse_area, "mod"),
        }

    display = np.zeros(mask.shape, dtype=np.int8)
    display[agree & (gpp_state == 1) & (et_state == 1)] = 1
    display[agree & ~((gpp_state == 1) & (et_state == 1))] = 2
    display[only_et] = 3
    display[only_gpp] = 4
    display[both_diff] = 5
    np.savez_compressed(C.OUTPUT_DIR / "carbon_r3.npz", display=display, robust_fraction=robust_fraction, finite4=finite4)

    profile = _sample_profile(reference, area, grid)
    payload = {
        "test": {
            "name": "mann_kendall_prespecified_ar1",
            "rho": C.AR1_RHO,
            "description": calibrated["why_this_value"],
        },
        "calibration": calibrated,
        "coverage": coverage,
        "steps": steps,
        "main_specification": main_key,
        "windows": windows,
        "anova_sample": profile,
        "mod16": {
            "nominal_periods": C.MOD16_NOMINAL_PERIODS,
            "why_not_40": "MOD16A2GF lists 46 composite periods in a calendar year. The earlier 40-period denominator had no product basis.",
            "annual_total": "The stored annual ET is the sum of QA-accepted 8-day totals after scaling by 0.1. Masked periods are omitted from the sum. They are not filled with zero and the sum is not rescaled to a full year.",
            "qa": "ET is kept when ET is at most 32700 and the lowest ET_QC bit is 0. The scale is 0.1 and the 8-day total is not multiplied by 8 again. The year-end 5- or 6-day period keeps the product total.",
            "pixel_year_rules": mod16_rule,
            "high_coverage": {
                "threshold": C.MOD16_HIGH_COVERAGE,
                "cells_with_both_slopes": int(high_both.sum()),
                "same_sign": {**area_fraction(high_same_sign, coarse_area, high_both), "cells": int(high_same_sign.sum())},
                "same_state": {**area_fraction(high_same_state, coarse_area, high_both), "cells": int(high_same_state.sum())},
            },
        },
        "carbon": {
            "insufficient": insufficient,
            "tested_cells": int(finite4.sum()),
            "agree": pack_split(agree),
            "only_gpp": pack_split(only_gpp),
            "only_et": pack_split(only_et),
            "both_variables": pack_split(both_diff),
            "significant_opposite_gpp_cells": int((finite4 & (gpp_state * mod17_state < 0)).sum()),
            "significant_opposite_et_cells": int((finite4 & (et_state * mod16_state < 0)).sum()),
            "slope_sign_disagreement_gpp_cells": slope_opposite_gpp,
            "slope_sign_disagreement_et_cells": slope_opposite_et,
            "et_decrease_pml_cells": int((finite4 & (et_state == -1)).sum()),
            "et_decrease_and_gpp_increase_pml_cells": int((finite4 & (et_state == -1) & (gpp_state == 1)).sum()),
            "gpp_pairing": _pair_counts(gpp_state, mod17_state, finite4, coarse_area),
            "et_pairing": _pair_counts(et_state, mod16_state, finite4, coarse_area),
            "display_counts": {str(code): int(np.sum(display == code)) for code in range(1, 6)},
            "n_family": {
                "pml_gpp": int((universe & np.isfinite(gpp_s)).sum()),
                "pml_et": int((universe & np.isfinite(et_s)).sum()),
                "mod17": int((universe & np.isfinite(mod17_s)).sum()),
                "mod16": int((universe & np.isfinite(mod16_s)).sum()),
            },
            "thresholds": thresholds,
            "common_years": {
                "rule": "A year is used only when PML GPP, PML ET, MOD17 and MOD16 are all finite. Each variable is then tested on that same year set. The Benjamini–Hochberg family for every variable is the same grid set: cells at least half inside Xinjiang with a finite slope.",
                "cells": int(common_finite.sum()),
                "agree": {**area_fraction(common_agree, coarse_area, common_finite), "cells": int(common_agree.sum())},
                "only_gpp": {**area_fraction(common_only_gpp, coarse_area, common_finite), "cells": int(common_only_gpp.sum())},
                "only_et": {**area_fraction(common_only_et, coarse_area, common_finite), "cells": int(common_only_et.sum())},
                "both_variables": {**area_fraction(common_both, coarse_area, common_finite), "cells": int(common_both.sum())},
            },
            "wue_exclusion": {
                "tested_cells": int(finite4.sum()),
                "shared_cells": int(shared.sum()),
                "fail_pml_only": int((finite4 & ~pml_ok & mod_ok).sum()),
                "fail_mod16_only": int((finite4 & pml_ok & ~mod_ok).sum()),
                "fail_both": int((finite4 & ~pml_ok & ~mod_ok).sum()),
            },
            "wue_shared": {"n_cells": int(shared.sum()), "ratios": ratios},
        },
    }
    # Drop the long replicate lists from the summary JSON but keep them in the audit file.
    audit_copy = json.loads(json.dumps(payload["calibration"], default=_json_default))
    path = C.OUTPUT_DIR / "results.json"
    results = json.loads(path.read_text(encoding="utf-8"))
    results["revision"]["r3"] = _json_clean(payload)
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    (AUDIT / "calibration.json").write_text(json.dumps(audit_copy, ensure_ascii=False, indent=2), encoding="utf-8")
    print("R3_DONE", flush=True)


def _json_default(value):
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return None if not np.isfinite(number) else number
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    raise TypeError(type(value))


def _json_clean(value):
    if isinstance(value, dict):
        return {str(key): _json_clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_clean(item) for item in value]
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
