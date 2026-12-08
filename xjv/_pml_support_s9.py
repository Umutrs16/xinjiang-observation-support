"""PML-only water-use sensitivity on the existing 5,041-cell gate.

Does not rebuild the gate and does not replace the four-product slopes.
"""

from __future__ import annotations

import json

import numpy as np

import config as C
from xjv.analyze import block_codes
from xjv.stats_core import theil_sen_slope

SEED = 20261220
DRAWS = 1000
YEARS = np.asarray(C.YEARS, dtype=np.float64)


def _finite_mean(values: np.ndarray) -> np.ndarray:
    count = np.isfinite(values).sum(axis=0)
    total = np.nansum(values, axis=0)
    out = np.full(count.shape, np.nan, dtype=np.float64)
    np.divide(total, count, out=out, where=count > 0)
    return out


def _series(gpp, et, mask, weights, index):
    rows = []
    for time in index:
        use = mask[time]
        if not np.any(use):
            rows.append(np.nan)
            continue
        area = weights[use]
        rows.append(float(np.sum(area * gpp[time][use]) / np.sum(area * et[time][use])))
    return np.asarray(rows, dtype=np.float64)


def _slope(series, index):
    return float(theil_sen_slope(YEARS[index], series[None, :])[0] * 10.0)


def _interval(gpp, et, mask, weights, block, index, rng):
    domain = mask.any(axis=0) & (block >= 0)
    unique = np.unique(block[domain])
    inverse = {int(code): position for position, code in enumerate(unique)}
    sum_g = np.zeros((unique.size, len(index)))
    sum_e = np.zeros((unique.size, len(index)))
    for position, time in enumerate(index):
        use = mask[time] & (block >= 0)
        if not np.any(use):
            continue
        codes = np.array([inverse[int(code)] for code in block[use]], dtype=np.int32)
        np.add.at(sum_g[:, position], codes, weights[use] * gpp[time][use])
        np.add.at(sum_e[:, position], codes, weights[use] * et[time][use])
    chosen = rng.integers(0, unique.size, size=(DRAWS, unique.size))
    numerator = sum_g[chosen].sum(axis=1)
    denominator = sum_e[chosen].sum(axis=1)
    ratio = np.divide(numerator, denominator, out=np.full(numerator.shape, np.nan), where=denominator > 0)
    samples = theil_sen_slope(YEARS[index], ratio) * 10.0
    finite = samples[np.isfinite(samples)]
    low, high = np.quantile(finite, [0.025, 0.975])
    return [float(low), float(high)], int(finite.size)


def main():
    flux = np.load(C.OUTPUT_DIR / "audit_r11" / "flux_support.npz")
    area = np.load(C.OUTPUT_DIR / "audit_r12" / "grid_cell_area.npz")["coarse_area_km2"]
    tested = flux["tested"].astype(bool)
    cubes = {name: flux[name].astype(np.float64) for name in ("pml_gpp", "pml_et", "mod17", "mod16")}
    gate = tested.copy()
    for name in ("pml_et", "mod16"):
        early = _finite_mean(cubes[name][:5])
        late = _finite_mean(cubes[name][19:])
        gate &= np.isfinite(early) & np.isfinite(late) & (early >= 50) & (late >= 50)
    for name in ("pml_gpp", "mod17"):
        gate &= np.isfinite(_finite_mean(cubes[name][:5])) & np.isfinite(_finite_mean(cubes[name][19:]))
    four = np.broadcast_to(gate, cubes["pml_gpp"].shape).copy()
    for name in cubes:
        four &= np.isfinite(cubes[name])
    four &= (cubes["pml_et"] >= 50) & (cubes["mod16"] >= 50)
    pml = np.broadcast_to(gate, cubes["pml_gpp"].shape).copy()
    pml &= np.isfinite(cubes["pml_gpp"]) & np.isfinite(cubes["pml_et"]) & (cubes["pml_et"] >= 50)
    four_fixed = np.broadcast_to(four.all(axis=0), four.shape)
    pml_fixed = np.broadcast_to(pml.all(axis=0), pml.shape)
    lat = C.LAT_MAX - (np.arange(tested.shape[0]) + 0.5) * C.RES_COARSE
    lon = C.LON0 + (np.arange(tested.shape[1]) + 0.5) * C.RES_COARSE
    block = block_codes(lat, lon, 1.0, gate)
    specs = (
        ("four_product_dynamic", four, list(range(24))),
        ("four_product_fixed", four_fixed, list(range(24))),
        ("pml_only_dynamic", pml, list(range(24))),
        ("pml_only_fixed", pml_fixed, list(range(24))),
    )
    rng = np.random.default_rng(SEED)
    rows = []
    for name, mask, index in specs:
        full = _series(cubes["pml_gpp"], cubes["pml_et"], mask, area, index)
        short_index = list(range(23))
        short = full[:23]
        interval, finite = _interval(cubes["pml_gpp"], cubes["pml_et"], mask, area, block, index, rng)
        short_interval, short_finite = _interval(cubes["pml_gpp"], cubes["pml_et"], mask, area, block, short_index, rng)
        cell_count = int(mask[23].sum()) if mask.ndim == 3 else int(mask[0].sum())
        fixed_cells = int(mask[0].sum()) if name.endswith("fixed") else None
        rows.append({
            "definition": name,
            "gate_cells": int(gate.sum()),
            "cells_2024": int(mask[23].sum()),
            "cells_in_slope": cell_count if name.endswith("dynamic") else fixed_cells,
            "slope_2001_2024": _slope(full, index),
            "interval95_2001_2024": interval,
            "finite_draws_2001_2024": finite,
            "slope_2001_2023_same_cells": _slope(short, short_index),
            "interval95_2001_2023_same_cells": short_interval,
            "finite_draws_2001_2023": short_finite,
            "ratio_2024": None if not np.isfinite(full[23]) else float(full[23]),
            "note": "The 2001-2023 slope drops 2024 from the series and keeps the same cells. The 5,041-cell gate still uses 2020-2024 means.",
        })
        print(name, rows[-1]["cells_2024"], rows[-1]["slope_2001_2024"], rows[-1]["slope_2001_2023_same_cells"], rows[-1]["ratio_2024"], interval)
    path = C.OUTPUT_DIR / "audit_r12" / "r12.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["pml_only_wue"] = {
        "seed": SEED,
        "draws": DRAWS,
        "block_deg": 1.0,
        "rows": rows,
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
