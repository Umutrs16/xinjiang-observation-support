"""Second-round checks. Writes outputs/audit_r10 and does not rewrite earlier results.

New seeds are 20261208 (sample-by-window interval), 20261209 (missingness),
20261210 (power), 20261211 (IPW refit interval), 20261212 (water-use interval),
and 20261213 (NDVI–flux rank correlation). They do not replace seed 20261112.
"""

from __future__ import annotations

import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

import config as C
from xjv.analyze import apply_validity, block_codes, load_band, load_grid, to_coarse
from xjv.calibrate_r4 import _ar1, _spatial_ar1
from xjv.carbon_r4 import _coarse_complete, _load_stack, load_mod17_corrected
from xjv.stats_core import benjamini_hochberg, mann_kendall_gaussian_ar1, mann_kendall_hamed_rao, theil_sen_slope
from xjv.support_r9 import (
    AI_NAMES,
    COHORT_NAMES,
    _block_sums,
    _clean,
    _draw_slopes,
    _dynamic,
    _effect_counts,
    _ipw_series,
    _keep,
    _sen,
    _years,
)

OUT = C.OUTPUT_DIR / "audit_r10"
YEARS = np.asarray(C.YEARS, dtype=np.float64)
SEED_CROSS = 20261208
SEED_MISSING = 20261209
SEED_POWER = 20261210
SEED_IPW = 20261211
SEED_WUE = 20261212
SEED_RANK = 20261213
DRAWS = 1000
SIM_REPS = 80
SIM_BOOT = 200


def _axis(length: int) -> np.ndarray:
    if length == 24:
        return YEARS
    if length == 21:
        return YEARS[3:]
    if length == 23:
        return YEARS[:23]
    if length == 20:
        return YEARS[3:23]
    raise ValueError(length)


def _slope_matrix(values: np.ndarray, weights: np.ndarray, observed: np.ndarray) -> float:
    """values, observed: (pixel, time)."""
    series = np.empty(values.shape[1], dtype=np.float64)
    for time in range(values.shape[1]):
        use = observed[:, time]
        if not np.any(use):
            series[time] = np.nan
            continue
        series[time] = float(np.sum(weights[use] * values[use, time]) / np.sum(weights[use]))
    fitted = theil_sen_slope(_axis(values.shape[1]), series[None, :])[0]
    return float(fitted * 10.0)


def _set_slope(stack, area, pixel_set, index) -> float:
    return _sen(index, _dynamic(stack, pixel_set, area, index))


def _cross(stack, reference, area) -> dict:
    full, late = _years(2001, 2024), _years(2004, 2024)
    sets = {
        "yearly_valid": reference,
        "complete_2001_2024": _keep(stack, reference, full, 1.0),
        "complete_2004_2024": _keep(stack, reference, late, 1.0),
        "valid_in_2001": reference & np.isfinite(stack[0]),
        "valid_in_2002": reference & np.isfinite(stack[1]),
    }
    rows = []
    for name, pixel_set in sets.items():
        rows.append({
            "sample": name,
            "area_km2": float(area[pixel_set].sum()),
            "fraction_of_reference": float(area[pixel_set].sum() / area[reference].sum()),
            "slope_2001_2024": _set_slope(stack, area, pixel_set, full),
            "slope_2004_2024": _set_slope(stack, area, pixel_set, late),
            "full_period_allows_early_gaps": name == "complete_2004_2024",
        })
    left, right = sets["complete_2004_2024"], sets["complete_2001_2024"]
    left_y, left_w = _block_sums(stack, left, area, reference)
    right_y, right_w = _block_sums(stack, right, area, reference)
    rng = np.random.default_rng(SEED_CROSS)
    draws = rng.integers(0, left_y.shape[0], size=(DRAWS, left_y.shape[0]))
    difference = _draw_slopes(left_y, left_w, draws, late) - _draw_slopes(right_y, right_w, draws, late)
    point = rows[2]["slope_2004_2024"] - rows[1]["slope_2004_2024"]
    contrast = {
        "seed": SEED_CROSS,
        "draws": DRAWS,
        "block_degrees": C.AREA_BLOCK_DEG,
        "window": "2004-2024",
        "complete_2004_2024": rows[2]["slope_2004_2024"],
        "complete_2001_2024": rows[1]["slope_2004_2024"],
        "difference": point,
        "difference_interval95": [float(x) for x in np.quantile(difference[np.isfinite(difference)], [0.025, 0.975])],
        "finite_draws": int(np.isfinite(difference).sum()),
    }
    return {
        "note": (
            "Pixel sets are held fixed while the years change. Yearly valid still uses whatever reference pixels are valid in each year. "
            "The 2004–2024 complete set is not required to be valid in 2001–2003, so its 2001–2024 mean can miss those years inside the set. "
            "The interval resamples 0.5° blocks on the 2004–2024 window. It does not resample years and is not an equivalence test."
        ),
        "rows": rows,
        "paired_difference_samples": difference,
        "paired_2004_2024": contrast,
    }


def _pack(stack, domain, area, fields: dict[str, np.ndarray]) -> dict:
    rows, cols = np.nonzero(domain)
    lat = C.LAT_MAX - (np.arange(stack.shape[1]) + 0.5) * C.RES
    lon = C.LON0 + (np.arange(stack.shape[2]) + 0.5) * C.RES
    codes = block_codes(lat, lon, C.AREA_BLOCK_DEG, domain)
    packed = {
        "values": np.transpose(stack[:, rows, cols], (1, 0)).astype(np.float64),
        "weights": area[rows, cols].astype(np.float64),
        "block": codes[rows, cols].astype(np.int32),
    }
    packed["finite"] = np.isfinite(packed["values"])
    for name, grid in fields.items():
        packed[name] = np.asarray(grid)[rows, cols]
    return packed


def _complete_slope(values, weights, observed) -> float:
    keep = observed.all(axis=1)
    if int(keep.sum()) < 10:
        return np.nan
    return _slope_matrix(values[keep], weights[keep], observed[keep])


def _stratum_slope(values, weights, observed, codes) -> float:
    present = [int(code) for code in np.unique(codes) if int(code) >= 0]
    total = float(weights.sum())
    shares = {code: float(weights[codes == code].sum()) / total for code in present}
    series = np.empty(values.shape[1], dtype=np.float64)
    for time in range(values.shape[1]):
        numerator = denominator = 0.0
        for code in present:
            use = observed[:, time] & (codes == code)
            if not np.any(use):
                continue
            numerator += shares[code] * float(np.sum(weights[use] * values[use, time]) / np.sum(weights[use]))
            denominator += shares[code]
        series[time] = numerator / denominator if denominator else np.nan
    return float(theil_sen_slope(_axis(values.shape[1]), series[None, :])[0] * 10.0)


def _ipw_fit_slope(values, weights, observed, covariates) -> float:
    n_pix, n_time = observed.shape
    y = np.transpose(observed).ravel(order="C")
    year = np.repeat(_axis(n_time), n_pix)
    columns = [year]
    for column in covariates:
        columns.append(np.tile(np.asarray(column, dtype=np.float64), n_time))
    x = np.column_stack(columns)
    good = np.isfinite(x).all(axis=1)
    if np.unique(y[good]).size < 2:
        return np.nan
    model = LogisticRegression(max_iter=250, solver="lbfgs")
    model.fit(x[good], y[good].astype(np.int8))
    probability = np.full(y.shape, np.nan)
    probability[good] = model.predict_proba(x[good])[:, 1]
    probability = probability.reshape(n_time, n_pix)
    series = np.empty(n_time, dtype=np.float64)
    observed_tn = np.transpose(observed)
    for time in range(n_time):
        use = observed_tn[time] & np.isfinite(probability[time]) & (probability[time] >= 0.02)
        if not np.any(use):
            series[time] = np.nan
            continue
        weight = weights[use] / probability[time, use]
        series[time] = float(np.sum(weight * values[use, time]) / np.sum(weight))
    return float(theil_sen_slope(_axis(n_time), series[None, :])[0] * 10.0)


def _bootstrap_dynamic(values, weights, observed, block, draws: int, rng) -> np.ndarray:
    unique, inverse = np.unique(block, return_inverse=True)
    n_time = values.shape[1]
    sum_wy = np.zeros((unique.size, n_time))
    sum_w = np.zeros((unique.size, n_time))
    for time in range(n_time):
        use = observed[:, time]
        np.add.at(sum_wy[:, time], inverse[use], weights[use] * values[use, time])
        np.add.at(sum_w[:, time], inverse[use], weights[use])
    chosen = rng.integers(0, unique.size, size=(draws, unique.size))
    number = sum_wy[chosen].sum(axis=1)
    denominator = sum_w[chosen].sum(axis=1)
    series = np.divide(number, denominator, out=np.full(number.shape, np.nan), where=denominator > 0)
    return theil_sen_slope(_axis(n_time), series) * 10.0


def _covers(samples: np.ndarray, target: float) -> bool:
    finite = samples[np.isfinite(samples)]
    if finite.size < 20:
        return False
    low, high = np.quantile(finite, [0.025, 0.975])
    return bool(low <= target <= high)


def _evaluate(values, weights, observed, block, codes, covariates, target, rng) -> dict:
    row = {
        "dynamic": _slope_matrix(values, weights, observed),
        "complete_case": _complete_slope(values, weights, observed),
        "fixed_stratum": _stratum_slope(values, weights, observed, codes),
        "ipw": _ipw_fit_slope(values, weights, observed, covariates),
    }
    row["dynamic_covers"] = _covers(_bootstrap_dynamic(values, weights, observed, block, SIM_BOOT, rng), target)
    keep = observed.all(axis=1)
    if int(keep.sum()) >= 10:
        row["complete_case_covers"] = _covers(
            _bootstrap_dynamic(values[keep], weights[keep], observed[keep], block[keep], SIM_BOOT, rng), target
        )
    else:
        row["complete_case_covers"] = False
    row["fixed_stratum_covers"] = None
    row["ipw_covers"] = None
    return row


def _summarize(records: list[dict], target: float, label: str) -> dict:
    out = {"label": label, "replicates": len(records), "reference_slope": target}
    for name in ("dynamic", "complete_case", "fixed_stratum", "ipw"):
        estimates = np.array([row[name] for row in records], dtype=np.float64)
        finite = estimates[np.isfinite(estimates)]
        flags = [row[name + "_covers"] for row in records if row[name + "_covers"] is not None]
        out[name] = {
            "finite_replicates": int(finite.size),
            "mean_estimate": None if finite.size == 0 else float(finite.mean()),
            "bias": None if finite.size == 0 else float(finite.mean() - target),
            "rmse": None if finite.size == 0 else float(np.sqrt(np.mean((finite - target) ** 2))),
            "interval_coverage": None if not flags else float(np.mean(flags)),
        }
    return out


def _missingness(stack, reference, area, ai_class, elevation, aridity, north) -> dict:
    domain = _keep(stack, reference, _years(2004, 2024), 1.0)
    packed = _pack(stack, domain, area, {
        "ai_class": ai_class,
        "elevation": elevation,
        "aridity": aridity,
        "north": north,
    })
    values21 = packed["values"][:, 3:]
    finite21 = packed["finite"][:, 3:]
    weights = packed["weights"]
    block = packed["block"]
    codes = packed["ai_class"].astype(np.int16)
    covariates = [packed["elevation"] / 1000.0, packed["aridity"].astype(np.float64), packed["north"].astype(np.float64)]
    target = _slope_matrix(values21, weights, finite21)
    rng = np.random.default_rng(SEED_MISSING)
    n_pix, n_time = finite21.shape
    print("simulation reference", target, "pixels", n_pix, flush=True)

    def run(label: str, masks: list[np.ndarray]) -> dict:
        records = []
        for index, mask in enumerate(masks):
            if index % 20 == 0:
                print(label, index, flush=True)
            observed = finite21 & mask
            records.append(_evaluate(values21, weights, observed, block, codes, covariates, target, rng))
        return _summarize(records, target, label)

    scenarios = []
    for rate in (0.10, 0.30, 0.50):
        scenarios.append(run(
            f"MCAR, drop {rate:.0%} of pixel-years",
            [rng.random((n_pix, n_time)) >= rate for _ in range(SIM_REPS)],
        ))
    elevation_z = (packed["elevation"] - np.nanmean(packed["elevation"])) / np.nanstd(packed["elevation"])
    aridity_z = (packed["aridity"] - np.nanmean(packed["aridity"])) / np.nanstd(packed["aridity"])
    score = elevation_z + aridity_z + packed["north"]
    rank = np.argsort(np.argsort(score)).astype(np.float64)
    mar = 0.05 + 0.55 * (rank / max(n_pix - 1, 1))
    scenarios.append(run(
        "MAR from elevation, aridity, and north, mean drop {:.0%}".format(float(np.mean(mar))),
        [rng.random((n_pix, n_time)) >= mar[:, None] for _ in range(SIM_REPS)],
    ))
    pixel_slope = theil_sen_slope(YEARS[3:], values21)
    slow = pixel_slope < np.nanmedian(pixel_slope)
    trend_p = np.where(slow, 0.50, 0.10)
    scenarios.append(run(
        "MNAR by below-median pixel slope (drop 50% or 10%)",
        [rng.random((n_pix, n_time)) >= trend_p[:, None] for _ in range(SIM_REPS)],
    ))
    center = float(np.nanmean(values21))
    scale = float(np.nanstd(values21))
    level_p = 1.0 / (1.0 + np.exp(1.2 * (values21 - center) / scale))
    level_p[~finite21] = 1.0
    scenarios.append(run(
        "MNAR by NDVI level, mean drop {:.0%}".format(float(np.nanmean(level_p))),
        [rng.random((n_pix, n_time)) >= level_p for _ in range(SIM_REPS)],
    ))
    empirical = []
    for label, mask in (
        ("Empirical map of 2001–2021 coverage onto 2004–2024", packed["finite"][:, 0:21]),
        ("2001 locations, held for every year of 2004–2024", np.repeat(packed["finite"][:, 0:1], n_time, axis=1)),
        ("2002 locations, held for every year of 2004–2024", np.repeat(packed["finite"][:, 1:2], n_time, axis=1)),
    ):
        print(label, flush=True)
        empirical.append(_summarize([
            _evaluate(values21, weights, finite21 & mask, block, codes, covariates, target, rng)
        ], target, label))
    return {
        "reference_domain": "Pixels valid in every year from 2004 through 2024. The reference slope is that sample's slope, not a trend for all Xinjiang vegetation.",
        "reference_slope_per_decade": target,
        "pixels": int(n_pix),
        "replicates": SIM_REPS,
        "bootstrap_draws": SIM_BOOT,
        "estimators": "Dynamic uses the pixels still observed in a year. Complete-case keeps pixels observed in every simulated year. Fixed-stratum weights are the reference-domain aridity shares. IPW refits a logistic model on elevation, aridity, north, and year, and drops predicted probabilities below 0.02.",
        "coverage_note": "Interval coverage is reported for the dynamic and complete-case estimators. Stratum and IPW coverage are not, because those weights were not rebuilt inside the block draws.",
        "scenarios": scenarios,
        "empirical": empirical,
    }


def _design(stack, reference, area, features: dict[str, np.ndarray]):
    rows, cols = np.nonzero(reference)
    observed = np.isfinite(stack[:, rows, cols])
    n_pix = rows.size
    year = np.repeat(YEARS, n_pix)
    names = ["year", "terra_only_calendar_year"]
    columns = [year, (year <= 2002).astype(np.float64)]
    pixel = []
    pixel_names = []
    for name, grid in features.items():
        value = grid[rows, cols].astype(np.float64)
        pixel.append(value)
        pixel_names.append(name)
        columns.append(np.tile(value, observed.shape[0]))
        names.append(name)
    x = np.column_stack(columns)
    y = observed.ravel(order="C")
    good = np.isfinite(x).all(axis=1)
    lat = C.LAT_MAX - (np.arange(stack.shape[1]) + 0.5) * C.RES
    lon = C.LON0 + (np.arange(stack.shape[2]) + 0.5) * C.RES
    block = block_codes(lat, lon, C.AREA_BLOCK_DEG, reference)[rows, cols]
    return {
        "rows": rows, "cols": cols, "observed": observed, "x": x, "y": y, "good": good,
        "names": names, "pixel": np.column_stack(pixel), "pixel_names": pixel_names,
        "block": block, "area": area[rows, cols].astype(np.float64),
        "stack_index": (rows, cols),
    }


def _metrics(y, probability) -> dict:
    finite = np.isfinite(probability)
    return {
        "auc": float(roc_auc_score(y[finite], probability[finite])),
        "brier": float(brier_score_loss(y[finite], probability[finite])),
    }


def _calibration(y, probability) -> list[dict]:
    finite = np.isfinite(probability)
    y = y[finite]
    probability = probability[finite]
    edges = np.quantile(probability, np.linspace(0, 1, 11))
    edges[0], edges[-1] = -np.inf, np.inf
    rows = []
    for left, right in zip(edges[:-1], edges[1:]):
        take = (probability > left) & (probability <= right) if np.isfinite(left) else (probability <= right)
        if not np.any(take):
            continue
        rows.append({
            "mean_predicted": float(probability[take].mean()),
            "observed_rate": float(y[take].mean()),
            "pixel_years": int(take.sum()),
        })
    return rows


def _ipw_diagnostics(stack, reference, area, features: dict[str, np.ndarray]) -> dict:
    design = _design(stack, reference, area, features)
    model = LogisticRegression(max_iter=400, solver="lbfgs")
    model.fit(design["x"][design["good"]], design["y"][design["good"]].astype(int))
    probability = np.full(design["y"].shape, np.nan)
    probability[design["good"]] = model.predict_proba(design["x"][design["good"]])[:, 1]
    shaped = probability.reshape(design["observed"].shape)
    caps = {}
    for cap in (10.0, 20.0, 50.0, None):
        fitted = _ipw_series(stack, area, design["rows"], design["cols"], design["observed"], shaped, cap)
        caps["uncapped" if cap is None else f"cap_{int(cap)}"] = {
            "slope_per_decade": fitted["slope_per_decade"],
            "effective_sample_size_min": fitted["effective_sample_size_min"],
            "max_inverse_probability": fitted["max_inverse_probability"],
        }
    weights = np.divide(1.0, probability, out=np.zeros_like(probability), where=np.isfinite(probability) & (probability > 0))
    observed_weights = weights[design["y"] == 1]
    quantiles = {
        str(prob): float(np.quantile(observed_weights[np.isfinite(observed_weights)], prob))
        for prob in (0.5, 0.9, 0.95, 0.99, 1.0)
    }
    smd = []
    for index, name in enumerate(design["names"]):
        column = design["x"][:, index]
        finite = design["good"] & np.isfinite(column)
        population = column[finite]
        scale = float(np.std(population))
        if scale == 0:
            continue
        before = column[finite & (design["y"] == 1)]
        after_w = weights[finite & (design["y"] == 1)]
        smd.append({
            "covariate": name,
            "before": float((before.mean() - population.mean()) / scale),
            "after": float((np.sum(after_w * before) / np.sum(after_w) - population.mean()) / scale),
        })
    unique = np.unique(design["block"])
    fold_id = np.random.default_rng(SEED_IPW).integers(0, 5, size=unique.size)
    fold_of = {int(block): int(fold) for block, fold in zip(unique, fold_id)}
    pixel_fold = np.array([fold_of[int(block)] for block in design["block"]])
    year_count = design["observed"].shape[0]
    fold_row = np.tile(pixel_fold, year_count)
    held_y = []
    held_p = []
    for fold in range(5):
        train = design["good"] & (fold_row != fold)
        test = design["good"] & (fold_row == fold)
        fold_model = LogisticRegression(max_iter=400, solver="lbfgs")
        fold_model.fit(design["x"][train], design["y"][train].astype(int))
        held_y.append(design["y"][test])
        held_p.append(fold_model.predict_proba(design["x"][test])[:, 1])
    spatial = _metrics(np.concatenate(held_y), np.concatenate(held_p))
    quadratic = design["x"].copy()
    extra = []
    for index, name in enumerate(design["names"]):
        if name in {"year", "elevation_km", "aridity", "irrigation_percent", "latitude"}:
            extra.append(design["x"][:, index] ** 2)
    quadratic = np.column_stack([design["x"], *extra]) if extra else design["x"]
    q_good = np.isfinite(quadratic).all(axis=1)
    q_y, q_p = [], []
    quadratic_error = None
    try:
        for fold in range(5):
            train = q_good & (fold_row != fold)
            test = q_good & (fold_row == fold)
            fold_model = LogisticRegression(max_iter=500, solver="lbfgs")
            fold_model.fit(quadratic[train], design["y"][train].astype(int))
            q_y.append(design["y"][test])
            q_p.append(fold_model.predict_proba(quadratic[test])[:, 1])
        quadratic_cv = _metrics(np.concatenate(q_y), np.concatenate(q_p))
    except Exception as exc:
        quadratic_cv = None
        quadratic_error = f"{type(exc).__name__}: {exc}"
    print("ipw refit bootstrap", flush=True)
    slopes = _refit_bootstrap(design, stack, 80)
    finite = slopes[np.isfinite(slopes)]
    low, high = np.quantile(finite, [0.025, 0.975])
    return {
        "wording": "reweighted estimate",
        "in_sample": _metrics(design["y"][design["good"]], probability[design["good"]]),
        "spatial_block_cv": spatial,
        "quadratic_spatial_block_cv": quadratic_cv,
        "quadratic_error": quadratic_error,
        "calibration_deciles": _calibration(design["y"], probability),
        "weight_quantiles_among_observed": quantiles,
        "standardized_mean_differences": smd,
        "caps": caps,
        "coefficients": {name: float(value) for name, value in zip(design["names"], model.coef_[0])},
        "intercept": float(model.intercept_[0]),
        "refit_interval": {
            "seed": SEED_IPW,
            "draws": 80,
            "estimate": caps["uncapped"]["slope_per_decade"],
            "interval95": [float(low), float(high)],
            "note": "Each draw resamples 0.5° blocks of pixels and refits the logistic model. Eighty draws make the percentile interval approximate.",
        },
    }


def _refit_bootstrap(design, stack, draws: int) -> np.ndarray:
    rng = np.random.default_rng(SEED_IPW)
    unique, inverse = np.unique(design["block"], return_inverse=True)
    groups = [np.flatnonzero(inverse == index) for index in range(unique.size)]
    slopes = np.empty(draws)
    names = design["pixel_names"]
    for draw in range(draws):
        chosen = rng.integers(0, unique.size, size=unique.size)
        index = np.concatenate([groups[int(block)] for block in chosen])
        rows, cols = design["rows"][index], design["cols"][index]
        observed = np.isfinite(stack[:, rows, cols])
        n_pix = index.size
        year = np.repeat(YEARS, n_pix)
        columns = [year, (year <= 2002).astype(np.float64)]
        for column in design["pixel"][index].T:
            columns.append(np.tile(column, observed.shape[0]))
        x = np.column_stack(columns)
        y = observed.ravel(order="C")
        good = np.isfinite(x).all(axis=1)
        model = LogisticRegression(max_iter=250, solver="lbfgs")
        model.fit(x[good], y[good].astype(np.int8))
        probability = np.full(y.shape, np.nan)
        probability[good] = model.predict_proba(x[good])[:, 1]
        shaped = probability.reshape(observed.shape)
        pixel_area = design["area"][index]
        series = []
        for time in range(observed.shape[0]):
            use = observed[time] & np.isfinite(shaped[time]) & (shaped[time] > 0)
            if not np.any(use):
                series.append(np.nan)
                continue
            weight = pixel_area[use] / shaped[time, use]
            series.append(float(np.sum(weight * stack[time, rows[use], cols[use]]) / np.sum(weight)))
        slopes[draw] = float(theil_sen_slope(YEARS, np.asarray(series)[None, :])[0] * 10.0)
        if draw % 20 == 0:
            print("ipw draw", draw, slopes[draw], flush=True)
    del names
    return slopes


def _same_sample(stack, reference, ai_class) -> dict:
    complete = reference & np.isfinite(stack).all(axis=0)
    rows, cols = np.nonzero(complete)
    dense = np.transpose(stack[:, rows, cols], (1, 0))
    out = {"pixels": int(rows.size), "rho": {}}
    for rho in (0.2, 0.4, 0.6):
        p_values = mann_kendall_gaussian_ar1(YEARS, dense, rho)
        reject = benjamini_hochberg(p_values, C.FDR_ALPHA)
        out["rho"][str(rho)] = {
            "raw_rejections": int(np.sum(p_values <= C.FDR_ALPHA)),
            "bh_rejections": int(reject.sum()),
            "bh_proportion": float(reject.mean()),
        }
    hamed_p = mann_kendall_hamed_rao(dense)[1]
    classical = mann_kendall_gaussian_ar1(YEARS, dense, 0.0)
    for name, p_values in (("classical_mk", classical), ("hamed_rao", hamed_p)):
        reject = benjamini_hochberg(p_values, C.FDR_ALPHA)
        out[name] = {
            "raw_rejections": int(np.sum(p_values <= C.FDR_ALPHA)),
            "bh_rejections": int(reject.sum()),
            "bh_proportion": float(reject.mean()),
        }
    slopes = theil_sen_slope(YEARS, dense)
    residual = dense - slopes[:, None] * (YEARS - YEARS.mean())
    residual = residual - np.mean(residual, axis=1, keepdims=True)
    left, right = residual[:, :-1], residual[:, 1:]
    numerator = np.sum(left * right, axis=1)
    denominator = np.sqrt(np.sum(left * left, axis=1) * np.sum(right * right, axis=1))
    rho = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    out["detrended_lag1"] = _distribution(rho)
    by_class = []
    classes = ai_class[rows, cols]
    for code, name in enumerate(AI_NAMES):
        take = classes == code
        if int(take.sum()) < 30:
            continue
        by_class.append({"class": name, "pixels": int(take.sum()), **_distribution(rho[take])})
    out["detrended_lag1_by_aridity"] = by_class
    out["wording"] = "The primary high-persistence test uses a fixed AR(1) coefficient of 0.6. Other coefficients are sensitivity scenarios. This was a design choice in the analysis, not a public preregistration."
    return out


def _distribution(values: np.ndarray) -> dict:
    finite = values[np.isfinite(values)]
    points = np.quantile(finite, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {
        "p05": float(points[0]), "p25": float(points[1]), "p50": float(points[2]),
        "p75": float(points[3]), "p95": float(points[4]),
    }


def _power_case(rng, n: int, true_rho: float, test_rho: float, beta: float, pi: float, masks, spatial: bool) -> dict:
    years = YEARS.copy()
    if spatial:
        values = _spatial_ar1(rng, 40, n // 40, 24, true_rho, 0.5)
    else:
        values = _ar1(rng, n, 24, true_rho)
    is_null = np.ones(n, dtype=bool)
    n_alt = int(round(pi * n))
    if n_alt:
        is_null[:n_alt] = False
        values[~is_null] += beta * (years - years.mean())
    if masks is not None:
        chosen = masks[rng.integers(0, masks.shape[0], size=n)]
        values = values.copy()
        values[~chosen] = np.nan
    p_values = mann_kendall_gaussian_ar1(years, values, test_rho)
    rejected = benjamini_hochberg(p_values, C.FDR_ALPHA)
    discoveries = int(rejected.sum())
    false_discoveries = int((rejected & is_null).sum())
    alternative = ~is_null & np.isfinite(p_values)
    return {
        "raw_false_positive": float(np.mean(p_values[is_null] <= C.FDR_ALPHA)),
        "fdp": 0.0 if discoveries == 0 else false_discoveries / discoveries,
        "detection": None if not np.any(alternative) else float(np.mean(rejected[alternative])),
        "discoveries": discoveries,
    }


def _power(stack, reference) -> dict:
    enough = reference & (np.isfinite(stack).sum(axis=0) >= C.MIN_VALID_YEARS)
    masks = np.transpose(np.isfinite(stack[:, enough]), (1, 0))
    rng = np.random.default_rng(SEED_POWER)
    scenarios = []
    plan = []
    for true_rho in (0.0, 0.2, 0.4, 0.6, 0.8):
        for test_rho in (0.2, 0.4, 0.6):
            plan.append((true_rho, test_rho, 0.0, 0.0, False, False))
    for true_rho in (0.2, 0.4, 0.6, 0.8):
        for test_rho in (0.2, 0.4, 0.6):
            for beta in (0.05, 0.10, 0.20, 0.30):
                for pi in (0.25, 0.50):
                    plan.append((true_rho, test_rho, beta, pi, False, False))
    for beta in (0.10, 0.20):
        for pi in (0.10, 0.75):
            plan.append((0.6, 0.6, beta, pi, False, False))
    for beta, pi in ((0.0, 0.0), (0.10, 0.25), (0.20, 0.50)):
        plan.append((0.6, 0.6, beta, pi, True, False))
    plan.append((0.6, 0.6, 0.0, 0.0, False, True))
    plan.append((0.6, 0.6, 0.20, 0.25, False, True))
    for index, (true_rho, test_rho, beta, pi, gaps, spatial) in enumerate(plan):
        if index % 25 == 0:
            print("power", index, len(plan), flush=True)
        reps = []
        for _ in range(12):
            reps.append(_power_case(rng, 1200, true_rho, test_rho, beta, pi, masks if gaps else None, spatial))
        def mean_of(name):
            values = [row[name] for row in reps if row[name] is not None]
            return None if not values else float(np.mean(values))
        scenarios.append({
            "true_rho": true_rho,
            "test_rho": test_rho,
            "beta_sd_per_year": beta,
            "pi": pi,
            "realistic_missingness": gaps,
            "spatial_share_0.5": spatial,
            "replicates": 12,
            "series": 1200,
            "raw_false_positive": mean_of("raw_false_positive"),
            "false_discovery_proportion": mean_of("fdp"),
            "detection": mean_of("detection"),
        })
    return {
        "seed": SEED_POWER,
        "definition": "Beta is residual standard deviations per year on a unit-variance AR(1), the same scale as the earlier calibration. This matrix uses 1,200 series and 12 replicates. It does not replace the calibration that used 8,000 series and 40 replicates.",
        "fdp": "Mean across replicates of false discoveries divided by discoveries. A replicate with no discovery contributes 0.",
        "scenarios": scenarios,
    }


def _cell_slopes(cube: np.ndarray, valid: np.ndarray, minimum: int = 20) -> np.ndarray:
    flat = np.moveaxis(np.where(valid, cube, np.nan), 0, -1).reshape(-1, cube.shape[0])
    slopes = np.full(flat.shape[0], np.nan)
    keep = np.isfinite(flat).sum(axis=1) >= minimum
    if np.any(keep):
        slopes[keep] = theil_sen_slope(YEARS, flat[keep])
    return slopes.reshape(cube.shape[1:])


def _coarse_class(codes: np.ndarray, area: np.ndarray) -> np.ndarray:
    best = np.full((C.HEIGHT_COARSE, C.WIDTH_COARSE), -1, dtype=np.int16)
    best_weight = np.zeros(best.shape)
    for code in [int(item) for item in np.unique(codes) if int(item) >= 0]:
        summed = to_coarse(np.where(codes == code, area, 0.0).astype(np.float32), np.ones_like(area), how="sum")
        take = summed > best_weight
        best[take] = code
        best_weight[take] = summed[take]
    return best


def _spearman(left: np.ndarray, right: np.ndarray) -> float:
    from scipy.stats import spearmanr

    finite = np.isfinite(left) & np.isfinite(right)
    if int(finite.sum()) < 30:
        return np.nan
    return float(spearmanr(left[finite], right[finite]).statistic)


def _rank_interval(left, right, block, seed: int) -> dict:
    point = _spearman(left, right)
    rng = np.random.default_rng(seed)
    finite = np.isfinite(left) & np.isfinite(right) & (block >= 0)
    unique = np.unique(block[finite])
    groups_l = []
    groups_r = []
    for code in unique:
        take = finite & (block == code)
        groups_l.append(left[take])
        groups_r.append(right[take])
    draws = []
    for _ in range(400):
        chosen = rng.integers(0, len(groups_l), size=len(groups_l))
        a = np.concatenate([groups_l[index] for index in chosen])
        b = np.concatenate([groups_r[index] for index in chosen])
        draws.append(_spearman(a, b))
    samples = np.asarray(draws, dtype=np.float64)
    finite_samples = samples[np.isfinite(samples)]
    interval = None if finite_samples.size < 20 else [float(x) for x in np.quantile(finite_samples, [0.025, 0.975])]
    return {
        "estimate": point,
        "interval95": interval,
        "cells": int(finite.sum()),
        "seed": seed,
        "draws": 400,
    }


def _flux(area, xinjiang, stack, reference, ai_class, irrigation, cohort) -> dict:
    print("load flux", flush=True)
    mod16_et = _load_stack("mod16_complete", "et")
    mod16_days = _load_stack("mod16_complete", "days")
    pml_gpp_fine = _load_stack("pml_calendar", "gpp")
    pml_et_fine = _load_stack("pml_calendar", "et")
    pml_gpp_days = _load_stack("pml_calendar", "gpp_days")
    pml_et_days = _load_stack("pml_calendar", "et_days")
    pml_gpp_native = _load_stack("pml_calendar", "gpp_native")
    pml_et_native = _load_stack("pml_calendar", "et_native")
    mod17_fine, mod17_fraction = load_mod17_corrected()
    mod16_ok = np.zeros(mod16_days.shape, dtype=bool)
    pml_gpp_ok = np.zeros(pml_gpp_days.shape, dtype=bool)
    pml_et_ok = np.zeros(pml_et_days.shape, dtype=bool)
    for index, year in enumerate(C.YEARS):
        year_days = 366 if int(year) % 4 == 0 else 365
        mod16_ok[index] = np.isfinite(mod16_days[index]) & (mod16_days[index] >= year_days - 0.5)
        pml_gpp_ok[index] = np.isfinite(pml_gpp_days[index]) & (pml_gpp_days[index] >= year_days - 0.5)
        pml_et_ok[index] = np.isfinite(pml_et_days[index]) & (pml_et_days[index] >= year_days - 0.5)
    mod17_native = np.isfinite(mod17_fraction) & (mod17_fraction >= C.VALID_FRAC)
    pml_gpp_native_ok = np.isfinite(pml_gpp_native) & (pml_gpp_native >= C.VALID_FRAC)
    pml_et_native_ok = np.isfinite(pml_et_native) & (pml_et_native >= C.VALID_FRAC)
    old_joint = mod17_native & np.isfinite(mod17_fine) & pml_gpp_ok & pml_et_ok & mod16_ok
    # Native fractions are added to the calendar-complete rule. They do not replace it.
    common_fine = old_joint & pml_gpp_native_ok & pml_et_native_ok
    cubes = {
        "pml_gpp": _coarse_complete(pml_gpp_fine, pml_gpp_ok, xinjiang, area)[0],
        "pml_et": _coarse_complete(pml_et_fine, pml_et_ok, xinjiang, area)[0],
        "mod16": _coarse_complete(mod16_et, mod16_ok, xinjiang, area)[0],
        "mod17": _coarse_complete(mod17_fine, np.isfinite(mod17_fine), xinjiang, area)[0],
    }
    old_cubes = {
        "pml_gpp": _coarse_complete(pml_gpp_fine, old_joint, xinjiang, area)[0],
        "pml_et": _coarse_complete(pml_et_fine, old_joint, xinjiang, area)[0],
        "mod16": _coarse_complete(mod16_et, old_joint, xinjiang, area)[0],
        "mod17": _coarse_complete(mod17_fine, old_joint, xinjiang, area)[0],
    }
    new_cubes = {
        "pml_gpp": _coarse_complete(pml_gpp_fine, common_fine, xinjiang, area)[0],
        "pml_et": _coarse_complete(pml_et_fine, common_fine, xinjiang, area)[0],
        "mod16": _coarse_complete(mod16_et, common_fine, xinjiang, area)[0],
        "mod17": _coarse_complete(mod17_fine, common_fine, xinjiang, area)[0],
    }
    inside = to_coarse(xinjiang.astype(np.float32), area, how="sum")
    reference_area = to_coarse(reference.astype(np.float32), area, how="sum")
    coarse_area = to_coarse(area, np.ones_like(area), how="sum")
    vegetation = (inside / np.where(coarse_area > 0, coarse_area, np.nan) >= 0.5) & (reference_area / np.where(inside > 0, inside, np.nan) >= 0.5)
    vegetation = np.isfinite(vegetation) & vegetation
    separate = np.ones(old_cubes["pml_gpp"].shape, dtype=bool)
    for mask in (mod17_native, pml_gpp_native_ok, pml_et_native_ok, mod16_ok):
        fraction = _coarse_complete(mask.astype(np.float32), mask, xinjiang, area)[1]
        separate &= fraction >= C.VALID_FRAC
    common_fraction = _coarse_complete(common_fine.astype(np.float32), common_fine, xinjiang, area)[1]
    intersection = common_fraction >= C.VALID_FRAC
    veg_t = np.broadcast_to(vegetation, separate.shape)
    support_gap = {
        "vegetation_cells": int(vegetation.sum()),
        "separate_70_cell_years": int((separate & veg_t).sum()),
        "intersection_70_cell_years": int((intersection & veg_t).sum()),
        "separate_but_not_intersection": int((separate & ~intersection & veg_t).sum()),
        "mod16_note": "MOD16 has no native-pixel fraction. Its 0.05° mask is calendar completeness. The 70% comparison is a common 0.05° aggregation support, not a 500 m pixel identity.",
        "native_rule": "Native-coverage-restricted comparison. PML native fractions are required in addition to the calendar-complete joint mask.",
    }
    cells = np.load(C.OUTPUT_DIR / "audit_r4" / "vegetation_cells.npz")
    tested = np.zeros(vegetation.shape, dtype=bool)
    tested[cells["row"], cells["col"]] = cells["tested"].astype(bool)
    stored = {
        "pml_gpp": np.full(vegetation.shape, np.nan),
        "mod17": np.full(vegetation.shape, np.nan),
        "pml_et": np.full(vegetation.shape, np.nan),
        "mod16": np.full(vegetation.shape, np.nan),
    }
    stored["pml_gpp"][cells["row"], cells["col"]] = cells["pml_gpp_slope"]
    stored["mod17"][cells["row"], cells["col"]] = cells["mod17_slope"]
    stored["pml_et"][cells["row"], cells["col"]] = cells["pml_et_slope"]
    stored["mod16"][cells["row"], cells["col"]] = cells["mod16_slope"]
    old_valid = np.isfinite(old_cubes["pml_gpp"]) & np.isfinite(old_cubes["mod17"]) & np.isfinite(old_cubes["pml_et"]) & np.isfinite(old_cubes["mod16"])
    new_valid = np.isfinite(new_cubes["pml_gpp"]) & np.isfinite(new_cubes["mod17"]) & np.isfinite(new_cubes["pml_et"]) & np.isfinite(new_cubes["mod16"])
    if np.any(new_valid & ~old_valid):
        raise RuntimeError("native-coverage mask is not a subset of the calendar-complete mask")
    old_cells = old_valid.sum(axis=0) >= 20
    new_cells = new_valid.sum(axis=0) >= 20
    restricted_cells = vegetation & old_cells
    strict_restricted_cells = vegetation & new_cells
    if np.any(restricted_cells & ~vegetation) or np.any(strict_restricted_cells & ~vegetation):
        raise RuntimeError("coverage restriction left the vegetation candidate domain")
    support_gap["calendar_restricted_inside_vegetation"] = int(restricted_cells.sum())
    support_gap["native_restricted_inside_vegetation"] = int(strict_restricted_cells.sum())
    support_gap["calendar_restricted_outside_vegetation_excluded"] = int((~vegetation & old_cells).sum())
    original_valid = np.isfinite(cubes["pml_gpp"]) & np.isfinite(cubes["pml_et"]) & np.isfinite(cubes["mod17"]) & np.isfinite(cubes["mod16"])
    old_slopes = {name: _cell_slopes(old_cubes[name], old_valid) for name in old_cubes}
    both_old = tested & np.isfinite(old_slopes["pml_gpp"]) & np.isfinite(old_slopes["mod17"])
    time_fixed = original_valid & old_valid
    time_slopes = {name: _cell_slopes(cubes[name], time_fixed) for name in ("pml_gpp", "mod17", "pml_et", "mod16")}
    space_slopes = {name: _cell_slopes(old_cubes[name], time_fixed) for name in old_cubes}
    new_slopes = {name: _cell_slopes(new_cubes[name], new_valid) for name in new_cubes}

    def rates(left, right, mask, thresholds):
        left_m = np.where(mask, left, np.nan)
        right_m = np.where(mask, right, np.nan)
        both = np.isfinite(left_m) & np.isfinite(right_m)
        return {"cells": int(both.sum()), "counts": _effect_counts(left_m, right_m, thresholds)}

    gpp_thresholds = [0.25, 0.5, 1.0]
    et_thresholds = [0.5, 1.0, 2.0]
    experiments = {
        "A_stored_5115": {
            "gpp": rates(stored["pml_gpp"], stored["mod17"], tested, gpp_thresholds),
            "et": rates(stored["pml_et"], stored["mod16"], tested, et_thresholds),
        },
        "B_stored_on_coverage_restricted_cells": {
            "gpp": rates(stored["pml_gpp"], stored["mod17"], both_old, gpp_thresholds),
            "et": rates(stored["pml_et"], stored["mod16"], both_old, et_thresholds),
        },
        "C_time_same_cells_original_values_shared_years": {
            "gpp": rates(time_slopes["pml_gpp"], time_slopes["mod17"], both_old, gpp_thresholds),
            "et": rates(time_slopes["pml_et"], time_slopes["mod16"], both_old, et_thresholds),
        },
        "C_space_same_cells_and_years_restricted_values": {
            "gpp": rates(space_slopes["pml_gpp"], space_slopes["mod17"], both_old, gpp_thresholds),
            "et": rates(space_slopes["pml_et"], space_slopes["mod16"], both_old, et_thresholds),
        },
    }
    common_cells = vegetation & np.isfinite(new_slopes["pml_gpp"]) & np.isfinite(new_slopes["mod17"])
    common_support = {
        "gpp": rates(new_slopes["pml_gpp"], new_slopes["mod17"], common_cells, gpp_thresholds),
        "et": rates(new_slopes["pml_et"], new_slopes["mod16"], common_cells & np.isfinite(new_slopes["pml_et"]) & np.isfinite(new_slopes["mod16"]), et_thresholds),
    }
    print("wue", flush=True)
    wue = _wue(cubes, tested, coarse_area)
    print("ndvi link", flush=True)
    link = _link(stack, area, reference, cubes, original_valid, tested, coarse_area, ai_class, irrigation, cohort)
    np.savez_compressed(
        OUT / "flux_support.npz",
        tested=tested.astype(np.uint8),
        vegetation=vegetation.astype(np.uint8),
        old_valid=old_valid.astype(np.uint8),
        new_valid=new_valid.astype(np.uint8),
        pml_gpp=cubes["pml_gpp"].astype(np.float32),
        pml_et=cubes["pml_et"].astype(np.float32),
        mod17=cubes["mod17"].astype(np.float32),
        mod16=cubes["mod16"].astype(np.float32),
        pml_gpp_calendar_joint=old_cubes["pml_gpp"].astype(np.float32),
        pml_et_calendar_joint=old_cubes["pml_et"].astype(np.float32),
        mod17_calendar_joint=old_cubes["mod17"].astype(np.float32),
        mod16_calendar_joint=old_cubes["mod16"].astype(np.float32),
        pml_gpp_native_restricted=new_cubes["pml_gpp"].astype(np.float32),
        pml_et_native_restricted=new_cubes["pml_et"].astype(np.float32),
        mod17_native_restricted=new_cubes["mod17"].astype(np.float32),
        mod16_native_restricted=new_cubes["mod16"].astype(np.float32),
    )
    return {
        "vegetation_rule": "A 0.1° cell is a vegetation candidate when at least half of its area is inside Xinjiang and at least half of that Xinjiang area is reference vegetation.",
        "support_gap": support_gap,
        "experiments": experiments,
        "common_native_fraction": common_support,
        "common_native_rule": "Native-coverage-restricted comparison, not matched native support. A 0.05° pixel-year must already pass the calendar-complete joint mask. PML GPP and PML ET native fractions of at least 0.70 are additional requirements. MOD16 has no native-pixel fraction, so its contribution remains calendar completeness. The 0.1° value is kept when the accepted 0.05° pixels cover at least 70% of the cell's Xinjiang area. Counts are limited to the 5,558 vegetation candidates.",
        "experiment_note": "A uses the original common-year slopes on the 5,115 tested vegetation cells. B keeps those slopes on the tested cells that also meet the calendar coverage restriction. C_time recomputes slopes from the original aggregates on the shared years. C_space uses the coverage-restricted aggregates on those same years and cells. Cells outside the vegetation candidates are excluded.",
        "wue": wue,
        "ndvi_flux": link,
    }


def _annual_support(cubes, gate) -> np.ndarray:
    """One cell-year mask for every GPP/ET pairing."""
    support = np.broadcast_to(gate, cubes["pml_gpp"].shape).copy()
    for name in ("pml_gpp", "pml_et", "mod17", "mod16"):
        support &= np.isfinite(cubes[name])
    support &= (cubes["pml_et"] >= 50) & (cubes["mod16"] >= 50)
    return support


def _wue(cubes, tested, coarse_area) -> dict:
    early, late = slice(0, 5), slice(19, 24)
    et_early = {name: np.nanmean(cubes[name][early], axis=0) for name in ("pml_et", "mod16")}
    et_late = {name: np.nanmean(cubes[name][late], axis=0) for name in ("pml_et", "mod16")}
    gate = tested.copy()
    for name in ("pml_et", "mod16"):
        gate &= np.isfinite(et_early[name]) & np.isfinite(et_late[name]) & (et_early[name] >= 50) & (et_late[name] >= 50)
    for name in ("pml_gpp", "mod17"):
        gate &= np.isfinite(np.nanmean(cubes[name][early], axis=0)) & np.isfinite(np.nanmean(cubes[name][late], axis=0))
    annual = _annual_support(cubes, gate)
    shared = annual.all(axis=0)
    shared_2001_2023 = annual[:23].all(axis=0)
    shared_2004_2023 = annual[3:23].all(axis=0)
    lat = C.LAT_MAX - (np.arange(tested.shape[0]) + 0.5) * C.RES_COARSE
    lon = C.LON0 + (np.arange(tested.shape[1]) + 0.5) * C.RES_COARSE
    block = block_codes(lat, lon, 1.0, tested)
    pairings = (
        ("PML GPP / PML ET", "pml_gpp", "pml_et"),
        ("PML GPP / MOD16 ET", "pml_gpp", "mod16"),
        ("MOD17 GPP / PML ET", "mod17", "pml_et"),
        ("MOD17 GPP / MOD16 ET", "mod17", "mod16"),
    )

    def series_for(mask_time, gpp_name, et_name, index):
        rows = []
        counts = []
        pixel_means = []
        for time in index:
            use = mask_time[time] if mask_time.ndim == 3 else mask_time
            counts.append(int(use.sum()))
            if not np.any(use):
                rows.append(np.nan)
                pixel_means.append(np.nan)
                continue
            gpp = cubes[gpp_name][time][use]
            et = cubes[et_name][time][use]
            weights = coarse_area[use]
            rows.append(float(np.sum(weights * gpp) / np.sum(weights * et)))
            pixel_means.append(float(np.average(gpp / et, weights=weights)))
        return np.asarray(rows), counts, np.asarray(pixel_means)

    def sums_for(mask_time, gpp_name, et_name, index, inverse, n_blocks):
        sum_g = np.zeros((n_blocks, len(index)))
        sum_e = np.zeros((n_blocks, len(index)))
        for position, time in enumerate(index):
            use = mask_time[time] if mask_time.ndim == 3 else mask_time
            use = use & (block >= 0)
            if not np.any(use):
                continue
            codes = np.array([inverse[int(code)] for code in block[use]], dtype=np.int32)
            np.add.at(sum_g[:, position], codes, coarse_area[use] * cubes[gpp_name][time][use])
            np.add.at(sum_e[:, position], codes, coarse_area[use] * cubes[et_name][time][use])
        return sum_g, sum_e

    def quantile_interval(samples):
        finite = samples[np.isfinite(samples)]
        if finite.size < 20:
            return None
        return [float(x) for x in np.quantile(finite, [0.025, 0.975])]

    full = annual.shape
    definitions = {
        "dynamic_common_support": (annual, list(range(24))),
        "common_2001_2024": (np.broadcast_to(shared, full), list(range(24))),
        "common_2001_2023": (np.broadcast_to(shared_2001_2023, full), list(range(23))),
        "common_2004_2023": (np.broadcast_to(shared_2004_2023, full), list(range(3, 23))),
    }
    rows = []
    rng = np.random.default_rng(20261215)
    for label, gpp_name, et_name in pairings:
        item = {"pairing": label}
        dynamic_samples = fixed_samples = None
        for name, (mask_time, index) in definitions.items():
            series, counts, pixel_means = series_for(mask_time, gpp_name, et_name, index)
            slope = float(theil_sen_slope(YEARS[index], series[None, :])[0] * 10.0)
            pixel_slope = float(theil_sen_slope(YEARS[index], pixel_means[None, :])[0] * 10.0)
            item[name] = {
                "cells": 0,
                "slope_per_decade": slope,
                "pixel_mean_slope_per_decade": pixel_slope,
                "interval95": None,
                "series": [None if not np.isfinite(value) else float(value) for value in series],
                "pixel_mean_series": [None if not np.isfinite(value) else float(value) for value in pixel_means],
                "cells_by_year": counts,
                "slope_without_2024": None,
            }
            if name == "dynamic_common_support" and len(index) == 24:
                item[name]["slope_without_2024"] = float(theil_sen_slope(YEARS[:23], series[None, :23])[0] * 10.0)
        # The cell count above is awkward for a 2-D fixed mask. Replace it explicitly.
        item["dynamic_common_support"]["cells"] = int(gate.sum())
        item["common_2001_2024"]["cells"] = int(shared.sum())
        item["common_2001_2023"]["cells"] = int(shared_2001_2023.sum())
        item["common_2004_2023"]["cells"] = int(shared_2004_2023.sum())
        domain = gate & (block >= 0)
        unique = np.unique(block[domain])
        inverse = {int(code): index for index, code in enumerate(unique)}
        chosen = rng.integers(0, unique.size, size=(DRAWS, unique.size))
        paired = {}
        for name, index in (
            ("dynamic_common_support", list(range(24))),
            ("common_2001_2024", list(range(24))),
        ):
            mask_time = definitions[name][0]
            sum_g, sum_e = sums_for(mask_time, gpp_name, et_name, index, inverse, unique.size)
            numerator = sum_g[chosen].sum(axis=1)
            denominator = sum_e[chosen].sum(axis=1)
            ratio = np.divide(numerator, denominator, out=np.full(numerator.shape, np.nan), where=denominator > 0)
            samples = theil_sen_slope(YEARS[index], ratio) * 10.0
            item[name]["interval95"] = quantile_interval(samples)
            paired[name] = samples
        difference = paired["dynamic_common_support"] - paired["common_2001_2024"]
        item["dynamic_minus_fixed"] = {
            "estimate": item["dynamic_common_support"]["slope_per_decade"] - item["common_2001_2024"]["slope_per_decade"],
            "interval95": quantile_interval(difference),
        }
        rows.append(item)
        del dynamic_samples, fixed_samples
    endpoints = _wue_endpoints(cubes, coarse_area, shared, pairings)
    counts = rows[0]["dynamic_common_support"]["cells_by_year"]
    if any(row["dynamic_common_support"]["cells_by_year"] != counts for row in rows):
        raise RuntimeError("WUE pairings do not share one annual support")
    return {
        "gate_cells": int(gate.sum()),
        "shared_full_period_cells": int(shared.sum()),
        "shared_2001_2023_cells": int(shared_2001_2023.sum()),
        "shared_2004_2023_cells": int(shared_2004_2023.sum()),
        "dynamic_cells_by_year": counts,
        "pairings": rows,
        "endpoints_on_fixed_cells": endpoints,
        "rule": "Every pairing uses the same cell-year: all four fluxes are finite and both ET products are at least 50 mm. Fixed rows keep cells that pass that rule in every year of the window. The ratio is the ratio of area sums. Intervals are 1,000 paired 1° block draws, seed 20261215.",
    }


def _wue_endpoints(cubes, coarse_area, shared, pairings) -> dict:
    early, late = slice(0, 5), slice(19, 24)
    rows = []
    weights = coarse_area[shared]
    for label, gpp_name, et_name in pairings:
        gpp = cubes[gpp_name]
        et = cubes[et_name]
        gpp_early = np.nanmean(gpp[early], axis=0)
        gpp_late = np.nanmean(gpp[late], axis=0)
        et_early = np.nanmean(et[early], axis=0)
        et_late = np.nanmean(et[late], axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio_early = gpp_early / et_early
            ratio_late = gpp_late / et_late
        regional_early = float(np.sum(weights * gpp_early[shared]) / np.sum(weights * et_early[shared]))
        regional_late = float(np.sum(weights * gpp_late[shared]) / np.sum(weights * et_late[shared]))
        rows.append({
            "pairing": label,
            "mean_of_pixel_ratios_delta": float(np.average(ratio_late[shared] - ratio_early[shared], weights=weights)),
            "regional_ratio_delta": regional_late - regional_early,
            "delta_ln_gpp": float(np.log(np.sum(weights * gpp_late[shared]) / np.sum(weights * gpp_early[shared]))),
            "delta_ln_et": float(np.log(np.sum(weights * et_late[shared]) / np.sum(weights * et_early[shared]))),
        })
    return {"cells": int(shared.sum()), "window": "2001–2005 versus 2020–2024", "pairings": rows}


def _link(stack, area, reference, cubes, original_valid, tested, coarse_area, ai_class, irrigation, cohort) -> dict:
    ndvi = []
    for time in range(stack.shape[0]):
        layer = np.where(reference & np.isfinite(stack[time]), stack[time], np.nan)
        ndvi.append(to_coarse(layer.astype(np.float32), area))
    ndvi = np.stack(ndvi)
    flux_years = original_valid & tested
    ndvi_years = flux_years & np.isfinite(ndvi)
    old_ndvi = _cell_slopes(ndvi, flux_years)
    old_gpp = _cell_slopes(cubes["pml_gpp"], flux_years)
    comparable = tested & np.isfinite(old_ndvi) & np.isfinite(old_gpp)
    mismatch = comparable & (flux_years.sum(axis=0) != ndvi_years.sum(axis=0))
    valid = ndvi_years
    slopes = _cell_slopes(ndvi, valid)
    lat = C.LAT_MAX - (np.arange(tested.shape[0]) + 0.5) * C.RES_COARSE
    lon = C.LON0 + (np.arange(tested.shape[1]) + 0.5) * C.RES_COARSE
    block = block_codes(lat, lon, C.AREA_BLOCK_DEG, tested)
    flux_slopes = {name: _cell_slopes(cubes[name], valid) for name in cubes}
    pairs = {}
    for name in ("pml_gpp", "mod17", "pml_et", "mod16"):
        pairs[name] = _rank_interval(slopes, flux_slopes[name], block, 20261216)
    green = np.isfinite(slopes) & (slopes > 0) & tested

    def share(mask):
        base = green & np.isfinite(flux_slopes["pml_gpp"]) & np.isfinite(flux_slopes["mod17"])
        chosen = base & mask
        if not np.any(base):
            return None
        return {
            "cells": int(chosen.sum()),
            "area_share_of_greening_cells": float(coarse_area[chosen].sum() / coarse_area[base].sum()),
        }

    screens = {
        "pml_gpp_negative": share(flux_slopes["pml_gpp"] < 0),
        "mod17_negative": share(flux_slopes["mod17"] < 0),
        "both_gpp_negative": share((flux_slopes["pml_gpp"] < 0) & (flux_slopes["mod17"] < 0)),
        "both_et_positive": share((flux_slopes["pml_et"] > 0) & (flux_slopes["mod16"] > 0)),
        "both_gpp_negative_and_large": share((flux_slopes["pml_gpp"] <= -0.5) & (flux_slopes["mod17"] <= -0.5) & (slopes >= 0.001)),
    }
    classes = {
        "aridity": _coarse_class(ai_class, area),
        "cohort": _coarse_class(cohort, area),
    }
    by_class = []
    for family, grid, names in (
        ("aridity", classes["aridity"], {i: name for i, name in enumerate(AI_NAMES)}),
        ("cohort", classes["cohort"], COHORT_NAMES),
    ):
        for code, name in names.items():
            take = tested & (grid == code) & np.isfinite(slopes) & np.isfinite(flux_slopes["pml_gpp"])
            if int(take.sum()) < 40:
                continue
            by_class.append({
                "family": family,
                "class": name,
                "cells": int(take.sum()),
                "spearman_ndvi_pml_gpp": _spearman(slopes[take], flux_slopes["pml_gpp"][take]),
                "spearman_ndvi_mod17": _spearman(slopes[take], flux_slopes["mod17"][take]),
                "spearman_ndvi_pml_et": _spearman(slopes[take], flux_slopes["pml_et"][take]),
                "spearman_ndvi_mod16": _spearman(slopes[take], flux_slopes["mod16"][take]),
                "pml_gpp_interval95": _rank_interval(slopes, flux_slopes["pml_gpp"], np.where(take, block, -1), 20261216)["interval95"],
                "mod17_interval95": _rank_interval(slopes, flux_slopes["mod17"], np.where(take, block, -1), 20261216)["interval95"],
            })
    irrigation_coarse = to_coarse(irrigation.astype(np.float32), area)
    return {
        "rule": "A 0.1° cell-year enters the slope only when NDVI and all four fluxes are finite. The same joint years are used for every variable. Rank correlations use cells with both slopes.",
        "year_mismatch_if_ndvi_is_allowed_to_drop": {
            "cells_with_both_slopes_under_the_flux_year_rule": int(comparable.sum()),
            "cells_whose_ndvi_years_differ": int(mismatch.sum()),
        },
        "pairs": pairs,
        "greening_contrasts": screens,
        "by_class": by_class,
        "irrigation_available": bool(np.isfinite(irrigation_coarse).any()),
    }


def _mod13(stack, reference, area) -> dict:
    count = load_band("mod13_metrics", "strict_count")
    mean = load_band("mod13_metrics", "strict_NDVI_mean")
    mod = np.full_like(mean, np.nan)
    for time, year in enumerate(C.YEARS):
        nominal = 14.0 if int(year) % 4 == 0 else 13.0
        mod[time] = np.where(np.isfinite(count[time]) & (count[time] >= C.VALID_FRAC * nominal), mean[time], np.nan)
    rows = []
    for start, end in ((2001, 2024), (2004, 2024)):
        index = _years(start, end)
        dynamic = _set_slope(mod, area, reference, index)
        complete = _keep(mod, reference, index, 1.0)
        fixed = _set_slope(mod, area, complete, index)
        rows.append({
            "start": start,
            "end": end,
            "dynamic_per_decade": dynamic,
            "complete_per_decade": fixed,
            "complete_fraction_of_reference": float(area[complete].sum() / area[reference].sum()),
        })
    enough = reference & (np.isfinite(stack).sum(0) >= 20) & (np.isfinite(mod).sum(0) >= 20)
    mcd = _pixel_slopes(stack, enough)
    other = _pixel_slopes(mod, enough)
    finite = np.isfinite(mcd) & np.isfinite(other)
    agree = finite & (np.sign(mcd) == np.sign(other)) & (mcd != 0) & (other != 0)
    return {
        "windows": rows,
        "pixels_with_both_slopes": int(finite.sum()),
        "same_sign_fraction": float(agree.sum() / finite.sum()),
        "note": "MOD13Q1 is another treatment of MODIS observations, not an independent sensor. Same-sign rate excludes exact zeroes.",
    }


def _pixel_slopes(stack, mask) -> np.ndarray:
    slopes = np.full(mask.shape, np.nan)
    rows, cols = np.nonzero(mask)
    values = np.transpose(stack[:, rows, cols], (1, 0))
    keep = np.isfinite(values).sum(axis=1) >= 20
    slopes[rows[keep], cols[keep]] = theil_sen_slope(YEARS, values[keep]) * 10.0
    return slopes


def _region_features(shape):
    from xjv.boundary import rasterize, region_codes, xinjiang_prefectures

    prefs = xinjiang_prefectures().copy()
    prefs["region_code"] = prefs["name"].map(region_codes(prefs)).astype(int)
    region = rasterize(prefs, value_column="region_code").astype(np.int16)
    return region, (region == 2).astype(np.float64), (region == 3).astype(np.float64)


def _save(payload: dict) -> None:
    stored = dict(payload)
    samples = None
    if "cross" in stored and "paired_difference_samples" in stored["cross"]:
        samples = stored["cross"].pop("paired_difference_samples")
    (OUT / "r10.json").write_text(json.dumps(_clean(stored), ensure_ascii=False, indent=2), encoding="utf-8")
    if samples is not None:
        np.savez_compressed(OUT / "cross_bootstrap.npz", difference_2004_sets=samples)
        stored["cross"]["paired_difference_samples"] = samples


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
    print("cross", flush=True)
    cross = _cross(stack, reference, area)
    for row in cross["rows"]:
        print(row["sample"], row["slope_2001_2024"], row["slope_2004_2024"], flush=True)
    print("paired", cross["paired_2004_2024"], flush=True)
    payload = {"cross": cross}
    _save(payload)
    region, north, east = _region_features(stack.shape[1:])
    print("missingness", flush=True)
    payload["missingness"] = _missingness(
        stack, reference, area, aux["ai_class"].astype(np.int16),
        pack["elevation"], aux["ai"], north,
    )
    _save(payload)
    print("ipw diagnostics", flush=True)
    latitude = np.broadcast_to((C.LAT_MAX - (np.arange(stack.shape[1]) + 0.5) * C.RES)[:, None], stack.shape[1:]).copy()
    payload["ipw"] = _ipw_diagnostics(stack, reference, area, {
        "elevation_km": pack["elevation"] / 1000.0,
        "aridity": aux["ai"],
        "irrigation_percent": aux["irrigation_mean"],
        "latitude": latitude,
        "north": north,
        "east": east,
    })
    _save(payload)
    print("same sample", flush=True)
    payload["same_sample"] = _same_sample(stack, reference, aux["ai_class"].astype(np.int16))
    print("mod13", flush=True)
    payload["mod13"] = _mod13(stack, reference, area)
    _save(payload)
    payload["flux"] = _flux(
        area, xinjiang, stack, reference,
        aux["ai_class"].astype(np.int16), aux["irrigation_mean"], pack["cohort"].astype(np.int16),
    )
    _save(payload)
    print("power", flush=True)
    payload["power"] = _power(stack, reference)
    _save(payload)
    rows, cols = np.nonzero(reference)
    np.savez_compressed(
        OUT / "reference_covariates.npz",
        row=(rows).astype(np.int16),
        col=(cols).astype(np.int16),
        area_km2=area[rows, cols].astype(np.float32),
        elevation_m=pack["elevation"][rows, cols].astype(np.float32),
        aridity=aux["ai"][rows, cols].astype(np.float32),
        irrigation_percent=aux["irrigation_mean"][rows, cols].astype(np.float32),
        ai_class=aux["ai_class"][rows, cols].astype(np.int8),
        cohort=pack["cohort"][rows, cols].astype(np.int8),
        region=region[rows, cols].astype(np.int8),
    )
    print("wrote", OUT / "r10.json", flush=True)


if __name__ == "__main__":
    main()
