"""Recompute the core tables from the exported annual grids.

Run this file from the supplementary-data directory. It does not read the
project stacks or start a satellite download.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
YEARS = np.arange(2001, 2025, dtype=np.float64)


def sen_series(years, series) -> float:
    slopes = []
    for left in range(len(years) - 1):
        for right in range(left + 1, len(years)):
            if np.isfinite(series[left]) and np.isfinite(series[right]) and years[right] != years[left]:
                slopes.append((series[right] - series[left]) / (years[right] - years[left]))
    return float(np.median(slopes) * 10.0)


def cell_slopes(cube, valid, minimum=20) -> np.ndarray:
    values = np.moveaxis(np.where(valid, cube, np.nan), 0, -1)
    flat = values.reshape(-1, cube.shape[0])
    keep = np.isfinite(flat).sum(axis=1) >= minimum
    slopes = np.full(flat.shape[0], np.nan)
    finite = np.isfinite(flat)
    pairs = []
    for left in range(cube.shape[0] - 1):
        for right in range(left + 1, cube.shape[0]):
            pair = finite[:, left] & finite[:, right]
            slope = np.full(flat.shape[0], np.nan)
            slope[pair] = (flat[pair, right] - flat[pair, left]) / (YEARS[right] - YEARS[left])
            pairs.append(slope)
    stacked = np.stack(pairs, axis=1)
    slopes[keep] = np.nanmedian(stacked[keep], axis=1)
    return slopes.reshape(cube.shape[1:])


def opposite(left, right, mask) -> tuple[int, int]:
    both = mask & np.isfinite(left) & np.isfinite(right)
    return int(both.sum()), int((both & (left * right < 0)).sum())


def regional_slope(values, weights, index) -> float:
    series = []
    for time in index:
        finite = np.isfinite(values[:, time])
        series.append(np.sum(weights[finite] * values[finite, time]) / np.sum(weights[finite]))
    return sen_series(YEARS[index], np.asarray(series))


def main() -> None:
    archive = np.load(DATA / "ndvi_reference_pixels_0.05deg.npz")
    ndvi = archive["ndvi_mcd43_strict"].astype(np.float64)
    if ndvi.shape[0] == 24:
        ndvi = ndvi.T
    area = archive["area_km2"].astype(np.float64)
    finite = np.isfinite(ndvi)
    full = np.arange(24)
    late = np.arange(3, 24)
    sets = {
        "yearly_valid": np.ones(ndvi.shape[0], dtype=bool),
        "complete_2001_2024": finite.all(axis=1),
        "complete_2004_2024": finite[:, 3:].all(axis=1),
        "valid_in_2001": finite[:, 0],
        "valid_in_2002": finite[:, 1],
    }
    r10 = json.loads((RESULTS / "r10_ndvi.json").read_text(encoding="utf-8"))
    for row in r10["cross"]["rows"]:
        pixel = sets[row["sample"]]
        for key, index in (("slope_2001_2024", full), ("slope_2004_2024", late)):
            got = regional_slope(ndvi[pixel], area[pixel], index)
            if abs(got - row[key]) > 1e-6:
                raise SystemExit(f"{row['sample']} {key} {got} {row[key]}")
    print("cross table matches r10_ndvi.json")

    added = sets["complete_2004_2024"] & ~sets["complete_2001_2024"]
    r12 = json.loads((RESULTS / "r12.json").read_text(encoding="utf-8"))
    got_added = regional_slope(ndvi[added], area[added], late)
    expected_added = r12["disjoint"]["sets"]["added_2004_2024"]["slope_2004_2024"]
    if abs(got_added - expected_added) > 1e-6 or int(added.sum()) != r12["disjoint"]["sets"]["added_2004_2024"]["pixels"]:
        raise SystemExit(f"added pixels {added.sum()} {got_added}")
    print("disjoint 2004-2024 sample matches r12.json")

    flux = np.load(DATA / "flux_support.npz")
    vegetation = flux["vegetation"].astype(bool)
    tested = flux["tested"].astype(bool)
    old_valid = flux["old_valid"].astype(bool)
    new_valid = flux["new_valid"].astype(bool)
    if np.any(new_valid & ~old_valid):
        raise SystemExit("native-coverage mask is outside the calendar mask")
    r11 = json.loads((RESULTS / "r11.json").read_text(encoding="utf-8"))
    gap = r11["flux"]["support_gap"]
    inside = int(((old_valid.sum(axis=0) >= 20) & vegetation).sum())
    outside = int(((old_valid.sum(axis=0) >= 20) & ~vegetation).sum())
    strict = int(((new_valid.sum(axis=0) >= 20) & vegetation).sum())
    if inside != gap["calendar_restricted_inside_vegetation"] or outside != gap["calendar_restricted_outside_vegetation_excluded"]:
        raise SystemExit(f"domain counts {inside} {outside}")
    if strict != gap["native_restricted_inside_vegetation"]:
        raise SystemExit(f"native count {strict}")

    original = np.isfinite(flux["pml_gpp"]) & np.isfinite(flux["pml_et"]) & np.isfinite(flux["mod17"]) & np.isfinite(flux["mod16"])
    retained = vegetation & tested & (old_valid.sum(axis=0) >= 20)
    removed = int((retained & original & ~old_valid).sum())
    if removed != 0:
        raise SystemExit(f"calendar restriction removed {removed} cell-years")
    print("B and C-time share the same years on the retained cells")

    cells = np.genfromtxt(DATA / "carbon_cells_0.1deg.csv", delimiter=",", names=True)
    stored = {name: np.full(tested.shape, np.nan) for name in ("pml_gpp", "mod17", "pml_et", "mod16")}
    stored["pml_gpp"][cells["row"].astype(int), cells["col"].astype(int)] = cells["pml_gpp_slope"]
    stored["mod17"][cells["row"].astype(int), cells["col"].astype(int)] = cells["mod17_slope"]
    stored["pml_et"][cells["row"].astype(int), cells["col"].astype(int)] = cells["pml_et_slope"]
    stored["mod16"][cells["row"].astype(int), cells["col"].astype(int)] = cells["mod16_slope"]
    cubes = {name: flux[name] for name in ("pml_gpp", "pml_et", "mod17", "mod16")}
    joint = {name: flux[f"{name}_calendar_joint"] for name in cubes}
    time_fixed = original & old_valid
    time_slopes = {name: cell_slopes(cubes[name], time_fixed) for name in cubes}
    space_slopes = {name: cell_slopes(joint[name], time_fixed) for name in cubes}
    experiments = r11["flux"]["experiments"]
    checks = {
        "A_stored_5115": (stored, tested),
        "B_stored_on_coverage_restricted_cells": (stored, retained),
        "C_time_same_cells_original_values_shared_years": (time_slopes, retained),
        "C_space_same_cells_and_years_restricted_values": (space_slopes, retained),
    }
    for name, (slopes, mask) in checks.items():
        for family, left, right in (("gpp", "pml_gpp", "mod17"), ("et", "pml_et", "mod16")):
            count, signs = opposite(slopes[left], slopes[right], mask)
            expected = experiments[name][family]
            if count != expected["cells"] or signs != expected["counts"][0]["cells"]:
                raise SystemExit(f"{name} {family} {count} {signs}")
            for row in expected["counts"][1:]:
                both = mask & np.isfinite(slopes[left]) & np.isfinite(slopes[right])
                large = both & (slopes[left] * slopes[right] < 0)
                large &= np.abs(slopes[left]) >= row["threshold"]
                large &= np.abs(slopes[right]) >= row["threshold"]
                if int(large.sum()) != row["cells"]:
                    raise SystemExit(f"{name} {family} threshold {row['threshold']} {int(large.sum())}")
    print("flux experiments A, B, C-time, and C-space match r11.json, including magnitude thresholds")
    print("A and B use the stored slopes; C-time and C-space recompute slopes from the annual grids")

    def finite_mean(values):
        count = np.isfinite(values).sum(axis=0)
        total = np.where(np.isfinite(values), values, 0.0).sum(axis=0)
        out = np.full(count.shape, np.nan, dtype=np.float64)
        np.divide(total, count, out=out, where=count > 0)
        return out

    coarse_area = np.load(DATA / "grid_cell_area.npz")["coarse_area_km2"]
    gate = tested.copy()
    for name in ("pml_et", "mod16"):
        early = finite_mean(cubes[name][:5])
        end = finite_mean(cubes[name][19:])
        gate &= np.isfinite(early) & np.isfinite(end) & (early >= 50) & (end >= 50)
    for name in ("pml_gpp", "mod17"):
        gate &= np.isfinite(finite_mean(cubes[name][:5])) & np.isfinite(finite_mean(cubes[name][19:]))
    annual = np.broadcast_to(gate, cubes["pml_gpp"].shape).copy()
    for name in cubes:
        annual &= np.isfinite(cubes[name])
    annual &= (cubes["pml_et"] >= 50) & (cubes["mod16"] >= 50)
    shared = annual.all(axis=0)
    if int(gate.sum()) != r11["flux"]["wue"]["gate_cells"] or int(shared.sum()) != r11["flux"]["wue"]["shared_full_period_cells"]:
        raise SystemExit("WUE support counts differ")
    if [int(value) for value in annual.sum(axis=(1, 2))] != r11["flux"]["wue"]["dynamic_cells_by_year"]:
        raise SystemExit("WUE annual counts differ")
    pairings = {
        "PML GPP / PML ET": ("pml_gpp", "pml_et"),
        "PML GPP / MOD16 ET": ("pml_gpp", "mod16"),
        "MOD17 GPP / PML ET": ("mod17", "pml_et"),
        "MOD17 GPP / MOD16 ET": ("mod17", "mod16"),
    }
    stored_pairs = {row["pairing"]: row for row in r11["flux"]["wue"]["pairings"]}
    for label, (gpp_name, et_name) in pairings.items():
        for block_name, mask in (("dynamic_common_support", annual), ("common_2001_2024", np.broadcast_to(shared, annual.shape))):
            series = []
            for time in range(24):
                use = mask[time]
                weights = coarse_area[use]
                series.append(np.sum(weights * cubes[gpp_name][time][use]) / np.sum(weights * cubes[et_name][time][use]))
            slope = sen_series(YEARS, np.asarray(series))
            expected = stored_pairs[label][block_name]["slope_per_decade"]
            if abs(slope - expected) > 1e-5:
                raise SystemExit(f"{label} {block_name} {slope} {expected}")
    print("common WUE support and slopes match r11.json")
    drop = r12["mod16_support_drop"]
    if int(gate.sum()) != drop["eligible_cells"]:
        raise SystemExit("eligible WUE cells differ")
    for year, index, common_key, missing_key, low_key in (
        (2023, 22, "common_2023", None, "pml_et_below_50_2023"),
        (2024, 23, "common_2024", "mod16_missing_2024", "pml_et_below_50_2024"),
    ):
        if int(annual[index].sum()) != drop[common_key]:
            raise SystemExit(f"common cells {year}")
        if int((gate & np.isfinite(cubes["pml_et"][index]) & (cubes["pml_et"][index] < 50)).sum()) != drop[low_key]:
            raise SystemExit(f"ET threshold {year}")
        if missing_key and int((gate & ~np.isfinite(cubes["mod16"][index])).sum()) != drop[missing_key]:
            raise SystemExit("MOD16 missing count")
    print("2024 support contraction matches the MOD16 diagnostic in r12.json")

    def sen_per_decade(series):
        years = np.arange(2001, 2001 + len(series), dtype=np.float64)
        slopes = [(series[j] - series[i]) / (years[j] - years[i]) for i in range(len(series) - 1) for j in range(i + 1, len(series)) if np.isfinite(series[i]) and np.isfinite(series[j])]
        return float(np.median(slopes) * 10.0)

    def ratio_series(mask):
        rows = []
        for time in range(mask.shape[0]):
            use = mask[time]
            area = coarse_area[use]
            rows.append(float(np.sum(area * cubes["pml_gpp"][time][use]) / np.sum(area * cubes["pml_et"][time][use])))
        return np.asarray(rows)

    pml_mask = np.broadcast_to(gate, cubes["pml_gpp"].shape).copy()
    pml_mask &= np.isfinite(cubes["pml_gpp"]) & np.isfinite(cubes["pml_et"]) & (cubes["pml_et"] >= 50)
    pml_fixed = np.broadcast_to(pml_mask.all(axis=0), pml_mask.shape)
    expected_rows = {row["definition"]: row for row in r12["pml_only_wue"]["rows"]}
    for name, mask in (("pml_only_dynamic", pml_mask), ("pml_only_fixed", pml_fixed), ("four_product_dynamic", annual), ("four_product_fixed", np.broadcast_to(shared, annual.shape))):
        series = ratio_series(mask)
        if abs(sen_per_decade(series) - expected_rows[name]["slope_2001_2024"]) > 1e-6:
            raise SystemExit(f"{name} slope")
        if abs(sen_per_decade(series[:23]) - expected_rows[name]["slope_2001_2023_same_cells"]) > 1e-6:
            raise SystemExit(f"{name} truncated slope")
        if int(mask[23].sum()) != expected_rows[name]["cells_2024"]:
            raise SystemExit(f"{name} cells")
    print("PML-only and four-product support slopes match r12.json")

    coarse_row = archive["row"] // 2
    coarse_col = archive["col"] // 2
    reference_area = np.zeros(tested.shape)
    np.add.at(reference_area, (coarse_row, coarse_col), area)
    means = np.full((24, *tested.shape), np.nan)
    fractions = np.zeros((24, *tested.shape))
    for time in range(24):
        valid = np.isfinite(ndvi[:, time])
        numerator = np.zeros(tested.shape)
        denominator = np.zeros(tested.shape)
        np.add.at(numerator, (coarse_row[valid], coarse_col[valid]), area[valid] * ndvi[valid, time])
        np.add.at(denominator, (coarse_row[valid], coarse_col[valid]), area[valid])
        good = denominator > 0
        means[time, good] = numerator[good] / denominator[good]
        base = reference_area > 0
        fractions[time, base] = denominator[base] / reference_area[base]
    for row in r12["ndvi_coverage_sensitivity"]:
        threshold = {"any valid reference pixel": 0.0, ">=50% of reference area": 0.5, ">=70% of reference area": 0.7, "100% of reference area": 1.0}[row["rule"]]
        allowed = original & np.isfinite(means) & (fractions >= threshold) & tested
        ndvi_slope = cell_slopes(means, allowed)
        for name in ("pml_gpp", "mod17", "pml_et", "mod16"):
            flux_slope = cell_slopes(cubes[name], allowed)
            both = np.isfinite(ndvi_slope) & np.isfinite(flux_slope)
            if int(both.sum()) != row["cells"]:
                raise SystemExit(f"{row['rule']} cells {both.sum()}")
            rho = float(spearmanr(ndvi_slope[both], flux_slope[both]).statistic)
            if abs(rho - row[name]) > 1e-6:
                raise SystemExit(f"{row['rule']} {name} {rho}")
    print("NDVI coverage sensitivity matches r12.json")
    bootstrap = np.load(RESULTS / "ipw_bootstrap.npz")
    if int(bootstrap["slopes"].size) != 500 or float(bootstrap["converged"].mean()) != 1.0:
        raise SystemExit("IPW bootstrap file is incomplete")
    low, high = np.quantile(bootstrap["slopes"], [0.025, 0.975])
    if abs(low - r12["ipw_bootstrap"]["interval95"][0]) > 1e-10 or abs(high - r12["ipw_bootstrap"]["interval95"][1]) > 1e-10:
        raise SystemExit("IPW interval does not match the saved draws")
    print("saved IPW bootstrap matches r12.json")
    print("verification passed")


if __name__ == "__main__":
    main()
