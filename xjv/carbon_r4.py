"""Carbon–water comparison on complete years and one prespecified vegetation set.

The set is fixed before the state counts are read: a 0.1° cell is included when at
least half its area is inside Xinjiang and at least half of that Xinjiang area is
reference vegetation. Benjamini–Hochberg is run separately for each variable inside
this set. MOD16 enters only where the gap-filled 8-day valid-range sum covers the
calendar year. Partial sums are not rescaled and are not called annual ET.
"""

from __future__ import annotations

import json

import numpy as np

import config as C
from xjv.analyze import area_fraction, load_band, load_grid, map_trends_coarse, to_coarse
from xjv.bh_r5 import adjusted_p
from xjv.revise_r3 import _nine, _pair_counts, _state

GEE = C.INTERIM_DIR / "gee"
AUDIT = C.OUTPUT_DIR / "audit_r4"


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


def load_mod17_corrected() -> tuple[np.ndarray, np.ndarray]:
    """Return annual GPP and the native valid fraction.

    The previously stored grid is the mean of values below 32760. In Xinjiang
    that mask matches the official 0–65500 range, but a coarse cell with no
    valid native pixel was written as zero. Those cells become missing.
    """
    archive = np.load(GEE / "mod17.npz")
    values = []
    fractions = []
    for year in C.YEARS:
        stored = archive[f"y{year}"].astype(np.float32)
        with np.load(GEE / "mod17_valid" / f"{year}.npz") as fresh:
            fraction = fresh["valid_fraction"].astype(np.float32)
        corrected = np.where(np.isfinite(fraction) & (fraction > 0), stored, np.nan).astype(np.float32)
        values.append(corrected)
        fractions.append(fraction)
    return np.stack(values), np.stack(fractions)


def _load_stack(folder: str, band: str) -> np.ndarray:
    layers = []
    for year in C.YEARS:
        path = GEE / folder / f"{year}.npz"
        if not path.exists():
            raise FileNotFoundError(path)
        with np.load(path) as archive:
            layers.append(archive[band])
    return np.stack(layers).astype(np.float32)


def _coarse_complete(values: np.ndarray, complete: np.ndarray, xinjiang: np.ndarray, area: np.ndarray):
    """Area-weighted mean of complete 0.05° cells. A coarse year needs 70% of the Xinjiang area."""
    inside = to_coarse(xinjiang.astype(np.float32), area, how="sum")
    covered = to_coarse((complete & xinjiang).astype(np.float32), area, how="sum")
    fraction = np.divide(covered, inside, out=np.zeros_like(covered), where=inside > 0)
    mean = to_coarse(np.where(complete, values, np.nan), area)
    return np.where(fraction >= C.VALID_FRAC, mean, np.nan).astype(np.float32), fraction


def _quantile_summary(values: np.ndarray) -> dict:
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"cells": 0, "min": None, "p10": None, "p50": None, "p90": None, "max": None, "share_at_least_20": None}
    return {
        "cells": int(values.size),
        "min": float(np.min(values)),
        "p10": float(np.quantile(values, 0.10)),
        "p50": float(np.quantile(values, 0.50)),
        "p90": float(np.quantile(values, 0.90)),
        "max": float(np.max(values)),
        "share_at_least_20": float(np.mean(values >= C.MIN_VALID_YEARS)),
    }


def _joint_block(columns: dict[str, np.ndarray], weights: np.ndarray, block: np.ndarray, mask: np.ndarray):
    """One block bootstrap for several maps. Every column uses the same draws."""
    selected = mask & (weights > 0)
    for values in columns.values():
        selected = selected & np.isfinite(values)
    codes = block[selected]
    unique, inverse = np.unique(codes, return_inverse=True)
    wts = weights[selected]
    rng = np.random.default_rng(C.SEED)
    draws = rng.integers(0, unique.size, size=(C.BOOTSTRAP_DRAWS, unique.size))
    sampled = {}
    points = {}
    for name, values in columns.items():
        block_sum = np.bincount(inverse, weights=values[selected] * wts)
        block_weight = np.bincount(inverse, weights=wts)
        means = block_sum[draws].sum(axis=1) / np.where(block_weight[draws].sum(axis=1) > 0, block_weight[draws].sum(axis=1), np.nan)
        sampled[name] = means
        points[name] = float(np.average(values[selected], weights=wts))
    return selected, points, sampled


def _interval(samples: np.ndarray) -> list[float]:
    return [float(np.nanquantile(samples, 0.025)), float(np.nanquantile(samples, 0.975))]


def _profile(mask: np.ndarray, weights: np.ndarray, early: np.ndarray, irrigation: np.ndarray, lat: np.ndarray) -> dict:
    selected = mask & np.isfinite(weights) & (weights > 0)

    def band(lo, hi):
        rows = (lat >= lo) & (lat < hi)
        return area_fraction(selected & rows[:, None], weights, selected)

    return {
        "area": area_fraction(selected, weights, selected),
        "cells": int(selected.sum()),
        "south_of_42N": band(-90, 42),
        "lat_42_to_45": band(42, 45),
        "north_of_45N": band(45, 90),
        "early_ndvi": None if not np.any(selected & np.isfinite(early)) else float(np.average(early[selected & np.isfinite(early)], weights=weights[selected & np.isfinite(early)])),
        "irrigation_percent": None
        if irrigation is None or not np.any(selected & np.isfinite(irrigation))
        else float(np.average(irrigation[selected & np.isfinite(irrigation)], weights=weights[selected & np.isfinite(irrigation)])),
    }


def main() -> None:
    grid, _points, _summary = load_grid()
    area = grid["area_km2"].astype(np.float64)
    xinjiang = grid["mask"] == 1
    reference = np.load(C.OUTPUT_DIR / "analysis_pack.npz")["reference"].astype(bool)
    coarse_area = to_coarse(area, np.ones_like(area), how="sum")
    inside = to_coarse(xinjiang.astype(np.float32), area, how="sum")
    inside_fraction = np.divide(inside, coarse_area, out=np.zeros_like(coarse_area), where=coarse_area > 0)
    reference_area = to_coarse(reference.astype(np.float32), area, how="sum")
    reference_fraction = np.divide(reference_area, inside, out=np.zeros_like(reference_area), where=inside > 0)
    vegetation = (inside_fraction >= 0.5) & (reference_fraction >= 0.5)

    mod16_et = _load_stack("mod16_complete", "et")
    mod16_days = _load_stack("mod16_complete", "days")
    pml_gpp_fine = _load_stack("pml_calendar", "gpp")
    pml_et_fine = _load_stack("pml_calendar", "et")
    pml_gpp_days = _load_stack("pml_calendar", "gpp_days")
    pml_et_days = _load_stack("pml_calendar", "et_days")
    pml_gpp_native = _load_stack("pml_calendar", "gpp_native")
    pml_et_native = _load_stack("pml_calendar", "et_native")
    mod16_complete = np.zeros(mod16_days.shape, dtype=bool)
    pml_gpp_complete = np.zeros(pml_gpp_days.shape, dtype=bool)
    pml_et_complete = np.zeros(pml_et_days.shape, dtype=bool)
    for index, year in enumerate(C.YEARS):
        year_days = 366 if year % 4 == 0 else 365
        mod16_complete[index] = np.isfinite(mod16_days[index]) & (mod16_days[index] >= year_days - 0.5)
        pml_gpp_complete[index] = np.isfinite(pml_gpp_days[index]) & (pml_gpp_days[index] >= year_days - 0.5)
        pml_et_complete[index] = np.isfinite(pml_et_days[index]) & (pml_et_days[index] >= year_days - 0.5)
    mod16, _mod16_cover = _coarse_complete(mod16_et, mod16_complete, xinjiang, area)
    pml_et, _pml_et_cover = _coarse_complete(pml_et_fine, pml_et_complete, xinjiang, area)
    pml_gpp, _pml_gpp_cover = _coarse_complete(pml_gpp_fine, pml_gpp_complete, xinjiang, area)
    mod17_fine, mod17_fraction = load_mod17_corrected()
    mod17_finite = np.isfinite(mod17_fine)
    mod17, _mod17_cover = _coarse_complete(mod17_fine, mod17_finite, xinjiang, area)

    def _fine_fraction(mask):
        return area_fraction(mask & xinjiang, area, xinjiang)["fraction"]

    def _coarse_fraction(finite_coarse):
        universe = inside > 0
        numerator = float(np.sum(inside[finite_coarse & universe]))
        denominator = float(np.sum(inside[universe]))
        return None if denominator <= 0 else numerator / denominator

    def _native_mean(layer):
        valid = xinjiang & np.isfinite(layer)
        if not np.any(valid):
            return None
        return float(np.average(layer[valid], weights=area[valid]))

    coverage_rows = []
    for index, year in enumerate(C.YEARS):
        coverage_rows.append({
            "year": int(year),
            "year_days": 366 if year % 4 == 0 else 365,
            "pml_gpp_005deg": _fine_fraction(pml_gpp_complete[index]),
            "pml_et_005deg": _fine_fraction(pml_et_complete[index]),
            "mod16_005deg": _fine_fraction(mod16_complete[index]),
            "mod17_005deg": _fine_fraction(mod17_finite[index]),
            "mod17_native_valid_area": _native_mean(mod17_fraction[index]),
            "pml_gpp_native_mean": _native_mean(pml_gpp_native[index]),
            "pml_et_native_mean": _native_mean(pml_et_native[index]),
            "pml_gpp_01deg": _coarse_fraction(np.isfinite(pml_gpp[index])),
            "pml_et_01deg": _coarse_fraction(np.isfinite(pml_et[index])),
            "mod16_01deg": _coarse_fraction(np.isfinite(mod16[index])),
            "mod17_01deg": _coarse_fraction(np.isfinite(mod17[index])),
        })

    series = {"pml_gpp": pml_gpp, "pml_et": pml_et, "mod17": mod17, "mod16": mod16}

    def trends(cube: np.ndarray, family_space: np.ndarray):
        slope, p_value = map_trends_coarse(cube, family_space)
        family = family_space & np.isfinite(slope)
        return slope, p_value, _state(slope, p_value, family), family

    own = {}
    own_state = {}
    for name, cube in series.items():
        slope, p_value, state, family = trends(cube, vegetation)
        own[name] = {"slope": slope, "p": p_value, "family_cells": int(family.sum())}
        own_state[name] = state

    common_year = np.isfinite(pml_gpp) & np.isfinite(pml_et) & np.isfinite(mod17) & np.isfinite(mod16)
    common = {}
    common_state = {}
    for name, cube in series.items():
        slope, p_value, state, family = trends(np.where(common_year, cube, np.nan), vegetation)
        common[name] = {"slope": slope, "p": p_value, "family_cells": int(family.sum())}
        common_state[name] = state

    finite4 = vegetation & np.all(np.stack([np.isfinite(common[name]["slope"]) for name in series]), axis=0)
    missing = vegetation & ~finite4
    gpp_state, et_state = common_state["pml_gpp"], common_state["pml_et"]
    mod17_state, mod16_state = common_state["mod17"], common_state["mod16"]
    agree = finite4 & (gpp_state == mod17_state) & (et_state == mod16_state)
    only_gpp = finite4 & (gpp_state != mod17_state) & (et_state == mod16_state)
    only_et = finite4 & (gpp_state == mod17_state) & (et_state != mod16_state)
    both_diff = finite4 & (gpp_state != mod17_state) & (et_state != mod16_state)

    def pack(selected):
        return {**area_fraction(selected, coarse_area, finite4), "cells": int(selected.sum())}

    mcd43 = load_band("mcd43_metrics", "strict_NDVI_mean")
    count = load_band("mcd43_metrics", "strict_count")
    valid = np.isfinite(count) & (count >= C.VALID_FRAC * C.NOMINAL_MCD43_ANCHORS)
    early_fine = np.nanmean(np.where(valid[:5], mcd43[:5], np.nan), axis=0)
    early = to_coarse(early_fine.astype(np.float32), area)
    irrigation = None
    aux_path = C.OUTPUT_DIR / "aux_pack.npz"
    if aux_path.exists():
        with np.load(aux_path) as aux:
            if "irrigation_mean" in aux.files:
                irrigation = to_coarse(aux["irrigation_mean"].astype(np.float32), area)
    lat = C.LAT_MAX - (np.arange(vegetation.shape[0]) + 0.5) * C.RES_COARSE
    profile = {
        "vegetation_set": _profile(vegetation, coarse_area, early, irrigation, lat),
        "common_support_tested": _profile(finite4, coarse_area, early, irrigation, lat),
        "missing_a_common_year_slope": _profile(missing, coarse_area, early, irrigation, lat),
    }

    early_slice, late_slice = slice(0, 5), slice(19, 24)
    gpp_common = {name: np.where(common_year, cube, np.nan) for name, cube in (("pml", pml_gpp), ("mod17", mod17))}
    et_common = {"pml": np.where(common_year, pml_et, np.nan), "mod16": np.where(common_year, mod16, np.nan)}

    def period_mean(cube):
        with np.errstate(all="ignore"):
            return np.nanmean(cube[early_slice], axis=0), np.nanmean(cube[late_slice], axis=0)

    def finite_years(cube, window):
        return np.sum(np.isfinite(cube[window]), axis=0)

    pml_early, pml_late = period_mean(et_common["pml"])
    mod_early, mod_late = period_mean(et_common["mod16"])
    et_gate = (
        finite4
        & np.isfinite(pml_early)
        & np.isfinite(pml_late)
        & np.isfinite(mod_early)
        & np.isfinite(mod_late)
        & (pml_early >= C.WUE_MIN_ET_MM)
        & (pml_late >= C.WUE_MIN_ET_MM)
        & (mod_early >= C.WUE_MIN_ET_MM)
        & (mod_late >= C.WUE_MIN_ET_MM)
    )
    deltas = {}
    period_values = {}
    for name, gpp, et_early, et_late in (
        ("pml_gpp_pml_et", gpp_common["pml"], pml_early, pml_late),
        ("pml_gpp_mod16_et", gpp_common["pml"], mod_early, mod_late),
        ("mod17_gpp_pml_et", gpp_common["mod17"], pml_early, pml_late),
        ("mod17_gpp_mod16_et", gpp_common["mod17"], mod_early, mod_late),
    ):
        with np.errstate(all="ignore"):
            early_ratio = np.nanmean(gpp[early_slice], axis=0) / et_early
            late_ratio = np.nanmean(gpp[late_slice], axis=0) / et_late
        deltas[name] = late_ratio - early_ratio
        period_values[name] = (early_ratio, late_ratio)
    shared = et_gate & np.all(np.stack([np.isfinite(deltas[name]) for name in deltas]), axis=0)
    excluded = finite4 & ~shared
    reason_masks = {
        "pml_early_missing": finite4 & ~np.isfinite(pml_early),
        "pml_late_missing": finite4 & ~np.isfinite(pml_late),
        "mod16_early_missing": finite4 & ~np.isfinite(mod_early),
        "mod16_late_missing": finite4 & ~np.isfinite(mod_late),
        "pml_early_below_50mm": finite4 & np.isfinite(pml_early) & (pml_early < C.WUE_MIN_ET_MM),
        "pml_late_below_50mm": finite4 & np.isfinite(pml_late) & (pml_late < C.WUE_MIN_ET_MM),
        "mod16_early_below_50mm": finite4 & np.isfinite(mod_early) & (mod_early < C.WUE_MIN_ET_MM),
        "mod16_late_below_50mm": finite4 & np.isfinite(mod_late) & (mod_late < C.WUE_MIN_ET_MM),
        "gpp_window_missing": et_gate & ~shared,
    }
    lon = C.LON0 + (np.arange(shared.shape[1]) + 0.5) * C.RES_COARSE
    block = (np.floor(lat)[:, None] * 1000 + np.floor(lon)[None, :]).astype(np.int32)
    selected, points, sampled = _joint_block(deltas, coarse_area, block, shared) if int(shared.sum()) else (shared, {}, {})
    ratios = {}
    for name in deltas:
        early_ratio, late_ratio = period_values[name]
        ratios[name] = {
            "cells": int(selected.sum()) if isinstance(selected, np.ndarray) else 0,
            "early": None if name not in points else float(np.average(early_ratio[selected], weights=coarse_area[selected])),
            "late": None if name not in points else float(np.average(late_ratio[selected], weights=coarse_area[selected])),
            "late_minus_early_unrounded": points.get(name),
            "interval95": None if name not in sampled else _interval(sampled[name]),
        }
    reference_name = "mod17_gpp_mod16_et"
    paired = {}
    if reference_name in sampled:
        for name, draws in sampled.items():
            if name == reference_name:
                continue
            difference = draws - sampled[reference_name]
            paired[name] = {
                "difference_minus_mod17_mod16": points[name] - points[reference_name],
                "interval95": _interval(difference),
            }
    window_years = {}
    for label, cube in (
        ("pml_gpp", gpp_common["pml"]),
        ("mod17", gpp_common["mod17"]),
        ("pml_et", et_common["pml"]),
        ("mod16", et_common["mod16"]),
    ):
        early_n = finite_years(cube, early_slice)
        late_n = finite_years(cube, late_slice)
        window_years[label] = {
            "early_min": None if selected.sum() == 0 else int(np.min(early_n[selected])),
            "late_min": None if selected.sum() == 0 else int(np.min(late_n[selected])),
            "early_cells_below_5": int(np.sum(selected & (early_n < 5))),
            "late_cells_below_5": int(np.sum(selected & (late_n < 5))),
        }
    common_counts = np.sum(common_year, axis=0)
    common_year_distribution = {
        "vegetation_set": _quantile_summary(common_counts[vegetation]),
        "tested": _quantile_summary(common_counts[finite4]),
        "missing_a_slope": _quantile_summary(common_counts[missing]),
    }

    xinjiang_years = int(xinjiang.sum() * len(C.YEARS))
    mod16_summary = {
        "source": "MOD16A2GF.061. The stored lower bound of 0 is an author filter. The Collection 6.1 valid range includes negative ET down to -32767. MOD16A3GF is not in the Earth Engine catalog.",
        "rule": "A 0.05° cell-year is annual when mean covered days are within half a day of the calendar length. A 0.1° cell-year is used when those cells cover at least 70% of its Xinjiang area. Gaps are not filled with zero and the sum is not rescaled. The 0.05° mean skips fully masked native pixels.",
        "pixel_years_complete": int(mod16_complete[:, xinjiang].sum()),
        "fraction_of_xinjiang_pixel_years": float(mod16_complete[:, xinjiang].sum() / xinjiang_years),
        "composites_per_year": 46,
        "official_valid_range": [-32767, 32700],
        "author_filter": [0, 32700],
    }

    display = np.zeros(vegetation.shape, dtype=np.int8)
    display[vegetation] = 6
    display[agree & (gpp_state == 1) & (et_state == 1)] = 1
    display[agree & ~((gpp_state == 1) & (et_state == 1))] = 2
    display[only_et] = 3
    display[only_gpp] = 4
    display[both_diff] = 5
    np.savez_compressed(
        C.OUTPUT_DIR / "carbon_r4.npz",
        display=display,
        vegetation=vegetation.astype(np.uint8),
        finite4=finite4.astype(np.uint8),
        common_year=common_year.astype(np.uint8),
        slope_pml_gpp=common["pml_gpp"]["slope"].astype(np.float32),
        slope_pml_et=common["pml_et"]["slope"].astype(np.float32),
        slope_mod17=common["mod17"]["slope"].astype(np.float32),
        slope_mod16=common["mod16"]["slope"].astype(np.float32),
    )
    rows = np.flatnonzero(vegetation.ravel())
    width = vegetation.shape[1]
    master = {
        "cell_id": rows,
        "row": rows // width,
        "col": rows % width,
        "tested": finite4.ravel()[rows].astype(np.int8),
        "display": display.ravel()[rows],
    }
    for name in series:
        master[f"{name}_slope"] = common[name]["slope"].ravel()[rows]
        master[f"{name}_state"] = common_state[name].ravel()[rows]
    np.savez_compressed(AUDIT / "vegetation_cells.npz", **master)
    (AUDIT.parent / "audit_r5").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        AUDIT.parent / "audit_r5" / "carbon_p.npz",
        family=finite4.astype(np.uint8),
        pml_gpp=common["pml_gpp"]["p"].astype(np.float32),
        pml_et=common["pml_et"]["p"].astype(np.float32),
        mod17=common["mod17"]["p"].astype(np.float32),
        mod16=common["mod16"]["p"].astype(np.float32),
    )

    payload = {
        "vegetation_rule": "0.1° cell with at least half its area in Xinjiang and at least half of that area in the reference vegetation. This set does not use a pixel p-value.",
        "bh_family": "For each variable, the vegetation-set cells with a finite slope on the series being tested. The four variables are not pooled into one q.",
        "common_year": "A 0.1° cell-year is used only when all four variables are finite. PML GPP, PML ET, MOD16 and MOD17 each already require the valid 0.05° cells to cover at least 70% of the cell's Xinjiang area. A MOD17 0.05° cell is finite only when at least one native pixel is inside the official integer range 0–65500. Cells whose native pixels are only special codes are missing, not zero.",
        "pml_rule": "Composite length is the gap to the next image, not 8 days. A 0.05° cell-year is complete when the mean of covered days is within half a day of the calendar length. The previous count threshold of 47.5 is not used. The 0.05° mean skips fully masked native pixels.",
        "mod16": mod16_summary,
        "coverage_by_year": coverage_rows,
        "common_year_distribution": common_year_distribution,
        "vegetation_cells": int(vegetation.sum()),
        "tested_cells": int(finite4.sum()),
        "missing_cells": int(missing.sum()),
        "profile": profile,
        "own_domain_family_cells": {name: own[name]["family_cells"] for name in own},
        "common_family_cells": {name: common[name]["family_cells"] for name in common},
        "agree": pack(agree),
        "only_gpp": pack(only_gpp),
        "only_et": pack(only_et),
        "both_differ": pack(both_diff),
        "slope_sign_gpp": int((finite4 & (common["pml_gpp"]["slope"] * common["mod17"]["slope"] < 0)).sum()),
        "slope_sign_et": int((finite4 & (common["pml_et"]["slope"] * common["mod16"]["slope"] < 0)).sum()),
        "significant_opposite_gpp": int((finite4 & (gpp_state * mod17_state < 0)).sum()),
        "significant_opposite_et": int((finite4 & (et_state * mod16_state < 0)).sum()),
        "common_p": {
            name: {
                "family_cells": int(finite4.sum()),
                "min_p": None if finite4.sum() == 0 else float(np.nanmin(common[name]["p"][finite4])),
                "min_adjusted_p": None if finite4.sum() == 0 else float(np.nanmin(adjusted_p(common[name]["p"][finite4]))),
                "raw_p_le_0.05": int(np.sum(np.isfinite(common[name]["p"][finite4]) & (common[name]["p"][finite4] <= C.FDR_ALPHA))),
                "rejections": int(np.sum(common_state[name][finite4] != 0)),
            }
            for name in series
        },
        "pml_nine": _nine(gpp_state, et_state, finite4, coarse_area, "pml"),
        "modis_nine": _nine(mod17_state, mod16_state, finite4, coarse_area, "mod"),
        "gpp_pairs": _pair_counts(gpp_state, mod17_state, finite4, coarse_area),
        "et_pairs": _pair_counts(et_state, mod16_state, finite4, coarse_area),
        "wue_cells": int(selected.sum()),
        "wue_exclusion": {
            "tested_cells": int(finite4.sum()),
            "retained_cells": int(selected.sum()),
            "excluded_cells": int((finite4 & ~selected).sum()),
            "reasons_can_overlap": {name: int(mask.sum()) for name, mask in reason_masks.items()},
            "window_years_on_retained_cells": window_years,
            "paired_minus_mod17_mod16": paired,
            "multiplicity": "Four marginal intervals and three paired differences. No multiplicity adjustment.",
        },
        "wue": ratios,
        "display_counts": {str(code): int(np.sum(display == code)) for code in range(7)},
    }
    (AUDIT / "carbon.json").write_text(json.dumps(_json_clean(payload), ensure_ascii=False, indent=2), encoding="utf-8")
    results_path = C.OUTPUT_DIR / "results.json"
    results = json.loads(results_path.read_text(encoding="utf-8"))
    results["revision"]["r4"]["carbon"] = _json_clean(payload)
    results_path.write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")
    print("tested", payload["tested_cells"], "missing", payload["missing_cells"], "agree", payload["agree"], flush=True)


if __name__ == "__main__":
    main()
