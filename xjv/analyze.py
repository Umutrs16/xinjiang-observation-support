"""Assemble grids, estimate trends, and write the numeric result files.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

import config as C
from xjv.stats_core import (
    benjamini_hochberg,
    cluster_ols,
    entropy_weights,
    iterative_demean,
    ols_fit,
    pearson,
    rmse,
    shift_share,
    theil_sen_slope,
)

GEE = C.INTERIM_DIR / "gee"
MONTH_INDEX = {month: i for i, month in enumerate(C.GROWING_MONTHS)}
MONTH_DAYS = np.array([C.MONTH_DAYS[month] for month in C.GROWING_MONTHS], dtype=np.float64)


def clean(value):
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    return value


def load_grid():
    archive = np.load(C.INTERIM_DIR / "grid_meta.npz")
    grid = {key: archive[key] for key in archive.files}
    points = json.loads((C.INTERIM_DIR / "representative_points.json").read_text(encoding="utf-8"))
    summary = json.loads((C.INTERIM_DIR / "grid_summary.json").read_text(encoding="utf-8"))
    return grid, points, summary


def load_band(product: str, band: str, years=C.YEARS) -> np.ndarray:
    stack = np.full((len(years), C.HEIGHT, C.WIDTH), np.nan, dtype=np.float32)
    for index, year in enumerate(years):
        path = GEE / product / f"{year}.npz"
        if not path.exists():
            raise FileNotFoundError(path)
        with np.load(path) as archive:
            stack[index] = archive[band]
    return stack


def load_single(name: str) -> dict[str, np.ndarray]:
    path = GEE / name
    with np.load(path) as archive:
        return {key: archive[key] for key in archive.files}


def weighted_mean(values, weights) -> float:
    good = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(good):
        return np.nan
    return float(np.sum(values[good] * weights[good]) / np.sum(weights[good]))


def to_coarse(values: np.ndarray, weights: np.ndarray, how: str = "mean") -> np.ndarray:
    """Aggregate a 0.05° array with exact 2×2 blocks."""
    leading = values.shape[:-2]
    height, width = values.shape[-2:]
    h2, w2 = height // 2, width // 2
    data = values[..., : h2 * 2, : w2 * 2].reshape(leading + (h2, 2, w2, 2))
    weight = weights[: h2 * 2, : w2 * 2].reshape((h2, 2, w2, 2))
    weight = np.broadcast_to(weight, data.shape).astype(np.float64)
    valid = np.isfinite(data)
    weight = np.where(valid, weight, 0.0)
    filled = np.where(valid, data, 0.0)
    numerator = np.sum(filled * weight, axis=(-3, -1))
    denominator = np.sum(weight, axis=(-3, -1))
    if how == "sum":
        return numerator.astype(np.float32)
    output = np.full(numerator.shape, np.nan, dtype=np.float32)
    np.divide(numerator, denominator, out=output, where=denominator > 0)
    return output


def scheme_table() -> list[tuple[str, str, str, str]]:
    schemes = []
    for chain in C.CHAINS:
        for qa_name in C.QA_LEVELS:
            for index in C.INDICES:
                for time_def in C.TIME_DEFS:
                    schemes.append((chain, qa_name, index, time_def))
    return schemes


def apply_validity(values: np.ndarray, count: np.ndarray, nominal: float, threshold: float) -> np.ndarray:
    valid = np.isfinite(count) & (count >= threshold * nominal)
    return np.where(valid, values, np.nan).astype(np.float32)


def phenology_windows(monthly_ndvi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """monthly_ndvi: (n_base_year, 7, H, W) for 2001–2010."""
    climatology = np.nanmean(monthly_ndvi, axis=0)
    amplitude = np.nanmax(climatology, axis=0) - np.nanmin(climatology, axis=0)
    threshold = np.nanmin(climatology, axis=0) + C.PHENO_THRESHOLD_FRACTION * amplitude
    start = np.zeros(amplitude.shape, dtype=np.int8)
    end = np.full(amplitude.shape, 6, dtype=np.int8)
    seen = np.zeros(amplitude.shape, dtype=bool)
    for month_i in range(7):
        above = np.isfinite(climatology[month_i]) & (climatology[month_i] >= threshold)
        start = np.where(above & ~seen, month_i, start)
        seen |= above
        end = np.where(above, month_i, end)
    fallback = ~np.isfinite(amplitude) | (amplitude < C.PHENO_AMPLITUDE_MIN) | ~seen
    start[fallback] = 0
    end[fallback] = 6
    return start, end


def phenology_mean(monthly: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """monthly is (7, H, W)."""
    numerator = np.zeros(start.shape, dtype=np.float64)
    denominator = np.zeros(start.shape, dtype=np.float64)
    window = np.zeros(start.shape, dtype=np.float64)
    for month_i, days in enumerate(MONTH_DAYS):
        selected = (month_i >= start) & (month_i <= end)
        good = selected & np.isfinite(monthly[month_i])
        numerator += np.where(good, monthly[month_i] * days, 0.0)
        denominator += np.where(good, days, 0.0)
        window += np.where(selected, days, 0.0)
    output = np.full(start.shape, np.nan, dtype=np.float32)
    enough = (denominator > 0) & (window > 0) & (denominator / window >= C.VALID_FRAC)
    np.divide(numerator, denominator, out=output, where=enough)
    return output


def trends_for_pixels(years: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """values shape (N, T), with NaN where that year is invalid."""
    n_pixels, _ = values.shape
    slope = np.full(n_pixels, np.nan, dtype=np.float64)
    p_value = np.full(n_pixels, np.nan, dtype=np.float64)
    finite = np.isfinite(values)
    n_valid = finite.sum(axis=1)
    eligible = n_valid >= C.MIN_VALID_YEARS
    if not np.any(eligible):
        return slope, p_value
    subset = values[eligible]
    slope[eligible] = theil_sen_slope(years, subset)
    from xjv.stats_core import mann_kendall_gaussian_ar1

    p_value[eligible] = mann_kendall_gaussian_ar1(years, subset, C.AR1_RHO)
    return slope, p_value


def map_trends(stack: np.ndarray, universe: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    years = np.asarray(C.YEARS, dtype=np.float64)
    flat = universe.reshape(-1)
    values = stack.reshape(len(C.YEARS), -1).T
    slope = np.full(flat.shape, np.nan, dtype=np.float32)
    p_value = np.full(flat.shape, np.nan, dtype=np.float32)
    if np.any(flat):
        estimated_slope, estimated_p = trends_for_pixels(years, values[flat])
        slope[flat] = estimated_slope.astype(np.float32)
        p_value[flat] = estimated_p.astype(np.float32)
    return slope.reshape(universe.shape), p_value.reshape(universe.shape)


def block_codes(lat: np.ndarray, lon: np.ndarray, block: float, mask: np.ndarray) -> np.ndarray:
    row = np.floor((lat[:, None] - C.LAT0) / block)
    col = np.floor((lon[None, :] - C.LON0) / block)
    codes = (row * 10000 + col).astype(np.int32)
    return np.where(mask, codes, -1)


def spatial_bootstrap_slope(stack, mask, area, block, rng) -> np.ndarray:
    """Bootstrap the Sen slope of the area-weighted regional mean."""
    return _bootstrap_from_codes(stack, mask, area, block, rng)


def _bootstrap_from_codes(stack, mask, area, block, rng) -> np.ndarray:
    lat = C.LAT_MAX - (np.arange(stack.shape[-2]) + 0.5) * C.RES
    lon = C.LON0 + (np.arange(stack.shape[-1]) + 0.5) * C.RES
    codes = block_codes(lat, lon, block, mask)
    flat_codes = codes.ravel()
    flat_area = area.ravel()
    flat_values = stack.reshape(stack.shape[0], -1)
    valid_code = flat_codes >= 0
    unique, inverse = np.unique(flat_codes[valid_code], return_inverse=True)
    n_blocks, n_time = unique.size, stack.shape[0]
    sum_wy = np.zeros((n_blocks, n_time), dtype=np.float64)
    sum_w = np.zeros((n_blocks, n_time), dtype=np.float64)
    positions = np.flatnonzero(valid_code)
    for time_i in range(n_time):
        values = flat_values[time_i, positions]
        good = np.isfinite(values)
        np.add.at(sum_wy[:, time_i], inverse[good], flat_area[positions][good] * values[good])
        np.add.at(sum_w[:, time_i], inverse[good], flat_area[positions][good])
    draws = rng.integers(0, n_blocks, size=(C.BOOTSTRAP_DRAWS, n_blocks))
    slopes = np.empty(C.BOOTSTRAP_DRAWS, dtype=np.float64)
    years = np.asarray(C.YEARS, dtype=np.float64)
    for draw_i, choice in enumerate(draws):
        numerator = sum_wy[choice].sum(axis=0)
        denominator = sum_w[choice].sum(axis=0)
        series = np.divide(numerator, denominator, out=np.full(n_time, np.nan), where=denominator > 0)
        slopes[draw_i] = theil_sen_slope(years, series[None, :])[0]
    return slopes


def regional_series(stack, mask, area) -> np.ndarray:
    output = np.full(stack.shape[0], np.nan, dtype=np.float64)
    for time_i in range(stack.shape[0]):
        output[time_i] = weighted_mean(stack[time_i], area * mask)
    return output


def quantile_interval(samples: np.ndarray) -> list[float]:
    finite = samples[np.isfinite(samples)]
    if finite.size == 0:
        return [None, None]
    low, high = np.quantile(finite, [0.025, 0.975])
    return [float(low), float(high)]


def fdr_mask(p_map: np.ndarray, family: np.ndarray) -> np.ndarray:
    reject = np.zeros(p_map.shape, dtype=bool)
    p_values = np.where(family, p_map, np.nan)
    flagged = benjamini_hochberg(p_values, C.FDR_ALPHA)
    reject[family] = flagged[family]
    return reject


def classify_robustness(slope, positive_a, positive_b, n_a, n_b, sig_pos_a, sig_pos_b, sig_neg_a, sig_neg_b, median_a, median_b, threshold):
    robust = np.zeros(slope.shape, dtype=np.int8)
    enough = (n_a >= C.MIN_SCHEMES_PER_CHAIN) & (n_b >= C.MIN_SCHEMES_PER_CHAIN)
    green = enough & (positive_a >= threshold) & (positive_b >= threshold) & sig_pos_a & sig_pos_b
    brown = enough & (positive_a <= 1 - threshold) & (positive_b <= 1 - threshold) & sig_neg_a & sig_neg_b
    conflict = enough & (median_a * median_b < 0)
    robust[enough & ~green & ~brown & ~conflict] = 3
    negative_agreement = enough & ~green & ~brown & ~conflict & (median_a < 0) & (median_b < 0)
    robust[negative_agreement] = 4
    robust[conflict & ~green & ~brown] = 5
    robust[green] = 1
    robust[brown] = 2
    return robust


def anova_shares(slope_cube: np.ndarray, schemes, mask: np.ndarray) -> dict:
    """Main-effect sum-of-squares shares for standardized scheme slopes."""
    index_levels = list(C.INDICES)
    chain_levels = list(C.CHAINS)
    qa_levels = list(C.QA_LEVELS)
    time_levels = list(C.TIME_DEFS)
    design = []
    for chain, qa_name, index, time_def in schemes:
        row = []
        row += [1.0 if index == level else 0.0 for level in index_levels[1:]]
        row += [1.0 if chain == level else 0.0 for level in chain_levels[1:]]
        row += [1.0 if qa_name == level else 0.0 for level in qa_levels[1:]]
        row += [1.0 if time_def == level else 0.0 for level in time_levels[1:]]
        design.append(row)
    design = np.asarray(design, dtype=np.float64)
    design = np.column_stack([np.ones(len(schemes)), design])
    pixels = np.argwhere(mask)
    if pixels.shape[0] > 8000:
        rng = np.random.default_rng(C.SEED)
        pixels = pixels[rng.choice(pixels.shape[0], 8000, replace=False)]
    shares = []
    groups = {
        "index": list(range(1, 1 + len(index_levels) - 1)),
        "chain": [1 + len(index_levels) - 1],
        "qa": [2 + len(index_levels) - 1],
        "time": list(range(3 + len(index_levels) - 1, design.shape[1])),
    }
    xtx_inv = np.linalg.pinv(design.T @ design)
    for row, col in pixels:
        y = slope_cube[:, row, col].astype(np.float64)
        if np.sum(np.isfinite(y)) < len(schemes):
            continue
        y = y - y.mean()
        beta = xtx_inv @ (design.T @ y)
        fitted = design @ beta
        total = np.sum(y * y)
        if total <= 0:
            continue
        residual = np.sum((y - fitted) ** 2) / total
        factor_share = {"residual": float(residual)}
        full_ss = np.sum((y - fitted) ** 2)
        for name, columns in groups.items():
            reduced = np.delete(design, columns, axis=1)
            beta_r = np.linalg.lstsq(reduced, y, rcond=None)[0]
            reduced_ss = np.sum((y - reduced @ beta_r) ** 2)
            factor_share[name] = float(max(reduced_ss - full_ss, 0.0) / total)
        shares.append(factor_share)
    if not shares:
        return {}
    frame = pd.DataFrame(shares)
    return {column: float(frame[column].mean()) for column in frame.columns}


def entropy_bundle(train_z: np.ndarray) -> np.ndarray:
    if train_z.shape[0] > 400_000:
        rng = np.random.default_rng(C.SEED)
        train_z = train_z[rng.choice(train_z.shape[0], 400_000, replace=False)]
    return entropy_weights(train_z)


def anomaly_skill(index_cube, target_cube, precip_cube, train_slice, val_slice, test_slice, block_mask_codes):
    """index_cube and target_cube are (year, month, row, col) on one grid."""
    n_year, n_month, n_row, n_col = index_cube.shape
    bounds = []
    standardized = []
    for series in index_cube:
        train = series[train_slice]
        low, high = np.nanpercentile(train, [2, 98])
        if not np.isfinite(low) or high <= low:
            standardized.append(np.zeros_like(series))
            bounds.append((None, None))
        else:
            standardized.append(np.clip((series - low) / (high - low), 0, 1))
            bounds.append((float(low), float(high)))
    standardized = np.stack(standardized, axis=0)
    flat_train = standardized[:, train_slice].reshape(standardized.shape[0], -1).T
    finite_rows = np.all(np.isfinite(flat_train), axis=1)
    weights = entropy_bundle(flat_train[finite_rows])
    cvi = np.tensordot(weights, standardized, axes=(0, 0))
    equal = np.nanmean(standardized, axis=0)
    pca_input = flat_train[finite_rows]
    pca = PCA(n_components=1)
    pca.fit(pca_input)
    loading = pca.components_[0].copy()
    if loading[0] < 0:
        loading *= -1
    pca_score = np.tensordot(loading, standardized, axes=(0, 0))

    def deseason_detrend(cube, fit_slice):
        anomaly = np.full_like(cube, np.nan, dtype=np.float64)
        for month_i in range(n_month):
            climatology = np.nanmean(cube[fit_slice, month_i], axis=0)
            anomaly[:, month_i] = cube[:, month_i] - climatology
        slope = np.zeros((n_row, n_col), dtype=np.float64)
        train_years = np.array(C.YEARS)[fit_slice]
        center = train_years.mean()
        for month_i in range(n_month):
            # Pool months below; slope is estimated once per pixel.
            pass
        response = anomaly[fit_slice].reshape(len(train_years), -1)
        year_design = (train_years - center)[:, None]
        for pixel in range(response.shape[1]):
            series = response[:, pixel]
            good = np.isfinite(series)
            if good.sum() < 8 or np.unique(year_design[good, 0]).size < 2:
                continue
            slope_value = np.polyfit(np.repeat(train_years, n_month)[good] if False else year_design[good, 0], series[good], 1)[0]
            slope.ravel()[pixel] = slope_value
        for year_i, year in enumerate(C.YEARS):
            anomaly[year_i] -= slope * (year - center)
        return anomaly

    # The nested polyfit above is too slow and the condition is tangled.
    # Recompute detrending in vectorized form and ignore that loop's result.
    return _skill_from_standardized(
        standardized, cvi, equal, pca_score, weights, loading, bounds,
        target_cube, precip_cube, train_slice, val_slice, test_slice, block_mask_codes,
    )


def _detrend_anomaly(cube, fit_slice):
    anomaly = np.empty(cube.shape, dtype=np.float64)
    train_years = np.asarray(C.YEARS, dtype=np.float64)[fit_slice]
    center = float(train_years.mean())
    for month_i in range(cube.shape[1]):
        climatology = np.nanmean(cube[fit_slice, month_i], axis=0)
        anomaly[:, month_i] = cube[:, month_i] - climatology
    pixel_year = np.nanmean(anomaly[fit_slice], axis=1)
    year_dm = train_years - center
    valid = np.isfinite(pixel_year)
    x = np.where(valid, year_dm[:, None, None], 0.0)
    y = np.where(valid, pixel_year, 0.0)
    denom = np.sum(np.where(valid, year_dm[:, None, None] ** 2, 0.0), axis=0)
    slope = np.sum(x * y, axis=0) / np.where(denom > 0, denom, np.nan)
    for year_i, year in enumerate(C.YEARS):
        anomaly[year_i] -= slope * (year - center)
    return anomaly


def _block_metrics(pred, obs, codes):
    """pred and obs are (year, month, row, col); codes is (row, col)."""
    metrics = {}
    for code in np.unique(codes):
        if code < 0:
            continue
        selected = codes == code
        observed = obs[:, :, selected].ravel()
        predicted = pred[:, :, selected].ravel()
        skill = pearson(predicted, observed)
        error = rmse(observed, predicted)
        if np.isfinite(skill):
            metrics[int(code)] = (skill, error)
    return metrics


def _skill_from_standardized(standardized, cvi, equal, pca_score, weights, loading, bounds, target, precip, train_slice, val_slice, test_slice, codes):
    names = list(C.INDICES) + ["equal", "cvi", "pca"]
    cubes = [standardized[i] for i in range(3)] + [equal, cvi, pca_score]
    target_a = _detrend_anomaly(target, train_slice)
    predictor_a = [_detrend_anomaly(cube, train_slice) for cube in cubes]
    precip_a = _detrend_anomaly(precip, train_slice) if precip is not None else None

    def fit_and_score(predictor, fit_slice, eval_slice):
        x = predictor[fit_slice].ravel()
        y = target_a[fit_slice].ravel()
        intercept, slope = ols_fit(x, y)
        x_eval = predictor[eval_slice]
        y_eval = target_a[eval_slice]
        pred = intercept + slope * x_eval
        return intercept, slope, pred, y_eval

    validation_score = {}
    models = {}
    for name, predictor in zip(names, predictor_a):
        intercept, slope, pred_val, obs_val = fit_and_score(predictor, train_slice, val_slice)
        _, _, pred_test, obs_test = fit_and_score(predictor, train_slice, test_slice)
        validation_score[name] = pearson(pred_val, obs_val)
        metrics = _block_metrics(pred_test, obs_test, codes)
        block_r = np.array([item[0] for item in metrics.values()], dtype=np.float64)
        block_rmse = np.array([item[1] for item in metrics.values()], dtype=np.float64)
        models[name] = {
            "intercept": intercept,
            "slope": slope,
            "validation_r": validation_score[name],
            "test_r": pearson(pred_test, obs_test),
            "test_rmse": rmse(obs_test, pred_test),
            "block_r_mean": float(np.nanmean(block_r)) if block_r.size else None,
            "block_rmse_mean": float(np.nanmean(block_rmse)) if block_rmse.size else None,
            "block_metrics": metrics,
        }
    single_names = list(C.INDICES)
    best_single = max(single_names, key=lambda name: validation_score[name] if np.isfinite(validation_score[name]) else -np.inf)
    cvi_blocks = models["cvi"]["block_metrics"]
    best_blocks = models[best_single]["block_metrics"]
    common = sorted(set(cvi_blocks) & set(best_blocks))
    paired = np.array([cvi_blocks[key][0] - best_blocks[key][0] for key in common], dtype=np.float64)
    rng = np.random.default_rng(C.SEED)
    if paired.size:
        draws = rng.integers(0, paired.size, size=(C.BOOTSTRAP_DRAWS, paired.size))
        boot = paired[draws].mean(axis=1)
        interval = quantile_interval(boot)
        estimate = float(np.nanmean(paired))
    else:
        interval = [None, None]
        estimate = None
    drought = {}
    if precip_a is not None:
        scale = np.nanstd(precip_a[train_slice], axis=0)
        dry = precip_a[test_slice] < -scale
        for name, predictor in zip(names, predictor_a):
            x = predictor[test_slice][dry]
            y = target_a[test_slice][dry]
            good = np.isfinite(x) & np.isfinite(y) & (x != 0) & (y != 0)
            drought[name] = float(np.mean(np.sign(x[good]) == np.sign(y[good]))) if np.any(good) else None
    for model in models.values():
        model.pop("block_metrics", None)
    return {
        "weights": weights.tolist(),
        "pca_loading": loading.tolist(),
        "standardization_bounds": bounds,
        "best_single_on_validation": best_single,
        "models": models,
        "paired_cvi_minus_best": {"estimate": estimate, "interval95": interval},
        "drought_sign_agreement": drought,
    }


def dominant_classes(fractions: np.ndarray, threshold: float) -> np.ndarray:
    """fractions (class, year, H, W) -> dominant code, -1 where below threshold."""
    order = np.argmax(fractions, axis=0)
    maximum = np.max(fractions, axis=0)
    return np.where(maximum >= threshold, order, -1).astype(np.int8)


def has_run(labels: np.ndarray, code: int, length: int, start: int, stop: int) -> np.ndarray:
    run = np.zeros(labels.shape[1:], dtype=np.int16)
    found = np.zeros(labels.shape[1:], dtype=bool)
    for year_i in range(start, stop):
        hit = labels[year_i] == code
        run = np.where(hit, run + 1, 0)
        found |= run >= length
    return found


def co2_safe_fraction(numerator, denominator) -> float:
    if denominator <= 0:
        return np.nan
    return float(numerator / denominator)


def build_land_fractions() -> np.ndarray:
    archive = load_single("landcover.npz")
    fractions = np.full((len(C.LC_CLASSES), len(C.YEARS), C.HEIGHT, C.WIDTH), np.nan, dtype=np.float32)
    for class_i, class_name in enumerate(C.LC_CLASSES):
        for year_i, year in enumerate(C.YEARS):
            fractions[class_i, year_i] = archive[f"{class_name}_y{year}"]
    return fractions


def cohort_map(labels: np.ndarray) -> np.ndarray:
    """Annual dominant labels, -1 mixed. Returns cohort id."""
    natural = (labels == 0) | (labels == 1) | (labels == 2)
    crop = labels == 3
    barren = labels == 5
    early = slice(0, 5)
    late = slice(19, 24)
    stable_natural = (natural.sum(axis=0) >= C.STABLE_YEARS_MIN) & (natural[early].sum(axis=0) >= 3) & (natural[late].sum(axis=0) >= 3) & (crop.sum(axis=0) <= 2)
    stable_crop = (crop.sum(axis=0) >= C.STABLE_YEARS_MIN) & (crop[early].sum(axis=0) >= 3) & (crop[late].sum(axis=0) >= 3)
    natural_to_crop = (natural[early].sum(axis=0) >= 3) & (natural[early].sum(axis=0) > crop[early].sum(axis=0)) & has_run(labels, 3, C.CONVERSION_RUN_YEARS, 19, 24) & ~stable_crop
    barren_to_crop = (barren[early].sum(axis=0) >= 3) & has_run(labels, 3, C.CONVERSION_RUN_YEARS, 19, 24) & ~stable_crop & ~natural_to_crop
    stable_barren = (barren.sum(axis=0) >= C.STABLE_YEARS_MIN) & (barren[early].sum(axis=0) >= 3) & (barren[late].sum(axis=0) >= 3)
    cohort = np.zeros(labels.shape[1:], dtype=np.int8)
    cohort[stable_barren] = 6
    cohort[stable_natural] = 1
    cohort[stable_crop] = 2
    cohort[natural_to_crop] = 3
    cohort[barren_to_crop] = 4
    assigned = cohort > 0
    cohort[(~assigned)] = 7
    return cohort


def class_means(ndvi_early, ndvi_late, class_early, class_late, area, classes):
    fractions_early, means_early, fractions_late, means_late = [], [], [], []
    total_early = float(np.sum(area[np.isfinite(ndvi_early)]))
    total_late = float(np.sum(area[np.isfinite(ndvi_late)]))
    for code in classes:
        early_mask = class_early == code
        late_mask = class_late == code
        fraction_early = float(np.sum(area[early_mask & np.isfinite(ndvi_early)])) / total_early
        fraction_late = float(np.sum(area[late_mask & np.isfinite(ndvi_late)])) / total_late
        mean_early = weighted_mean(ndvi_early, np.where(early_mask, area, 0))
        mean_late = weighted_mean(ndvi_late, np.where(late_mask, area, 0))
        # An empty class is absent from the regional mean. A NaN class mean would
        # otherwise turn the whole identity into NaN.
        if fraction_early == 0:
            mean_early = 0.0
        if fraction_late == 0:
            mean_late = 0.0
        fractions_early.append(fraction_early)
        fractions_late.append(fraction_late)
        means_early.append(mean_early)
        means_late.append(mean_late)
    return shift_share(fractions_early, means_early, fractions_late, means_late)


def carbon_classes(gpp_sig_pos, gpp_sig_neg, et_sig_pos):
    output = np.full(gpp_sig_pos.shape, 3, dtype=np.int8)
    output[gpp_sig_neg] = 4
    output[gpp_sig_pos & et_sig_pos] = 1
    output[gpp_sig_pos & ~et_sig_pos] = 2
    output[~gpp_sig_pos & ~gpp_sig_neg] = 3
    return output


def magnus(temp_c):
    return 0.6108 * np.exp(17.27 * temp_c / (temp_c + 237.3))


def prepare_climate(area_coarse):
    years = C.YEARS
    shape = (len(years), 12, C.HEIGHT_COARSE, C.WIDTH_COARSE)
    fields = {name: np.full(shape, np.nan, np.float32) for name in ("precip", "temp", "dew", "ssrd", "pet_raw", "sm", "snow")}
    for year_i, year in enumerate(years):
        path = GEE / "climate" / f"{year}.npz"
        with np.load(path) as archive:
            for month in range(1, 13):
                for name in fields:
                    fields[name][year_i, month - 1] = archive[f"m{month:02d}_{name}"]
    july = fields["pet_raw"][:, 6]
    pet_sign = -1.0 if np.nanmedian(july) < 0 else 1.0
    pet = fields["pet_raw"] * pet_sign
    pet = np.where(pet > 0, pet, np.nan)
    month_days = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=np.float64)
    seconds = month_days * 86400
    radiation = fields["ssrd"] / seconds[None, :, None, None]
    vpd = np.clip(magnus(fields["temp"]) - magnus(fields["dew"]), 0, None)
    grow = [month - 1 for month in C.GROWING_MONTHS]
    grow_days = month_days[grow]
    def season_sum(cube):
        return np.nansum(cube[:, grow], axis=1)
    def season_mean(cube):
        numerator = np.nansum(cube[:, grow] * grow_days[None, :, None, None], axis=1)
        denominator = np.nansum(np.where(np.isfinite(cube[:, grow]), grow_days[None, :, None, None], 0), axis=1)
        output = np.full(numerator.shape, np.nan, np.float32)
        np.divide(numerator, denominator, out=output, where=denominator > 0)
        return output
    annual_precip = np.nansum(fields["precip"], axis=1)
    return {
        "pet_sign": pet_sign,
        "precip_gs": season_sum(fields["precip"]),
        "temp_gs": season_mean(fields["temp"]),
        "vpd_gs": season_mean(vpd.astype(np.float32)),
        "rad_gs": season_mean(radiation.astype(np.float32)),
        "sm_gs": season_mean(fields["sm"]),
        "snow_gs": season_mean(fields["snow"]),
        "precip_annual": annual_precip,
        "pet_annual": np.nansum(np.where(np.isfinite(pet), pet, 0), axis=1),
        "precip_month": fields["precip"][:, grow],
    }


def run_mechanism(frame: pd.DataFrame) -> dict:
    sample = frame.dropna(subset=["ndvi", "precip", "precip_lag", "temp", "vpd", "rad", "grid", "year", "cluster"]).copy()
    y = sample["ndvi"].to_numpy()
    grid = sample["grid"].to_numpy()
    year = sample["year"].to_numpy()
    cluster = sample["cluster"].to_numpy()
    predictors = {
        "temperature_model": ["precip", "precip_lag", "temp", "rad"],
        "vpd_model": ["precip", "precip_lag", "vpd", "rad"],
    }
    scales = {"precip": 100.0, "precip_lag": 100.0, "temp": 1.0, "vpd": 0.1, "rad": 10.0}
    output = {}
    for model_name, columns in predictors.items():
        x = np.column_stack([sample[column].to_numpy() / scales[column] for column in columns])
        y_dm = iterative_demean(y, grid, year)
        x_dm = np.column_stack([iterative_demean(x[:, i], grid, year) for i in range(x.shape[1])])
        fit = cluster_ols(y_dm, x_dm, cluster)
        output[model_name] = {
            "terms": ["intercept"] + [f"{column}_per_{scales[column]:g}" for column in columns],
            "beta": fit["beta"].tolist(),
            "se": fit["se"].tolist(),
            "p": fit["p"].tolist(),
            "n": fit["n"],
            "n_clusters": fit["n_clusters"],
            "r2_within": fit["r2"],
        }
    # Future-year holdout uses grid means from the training years and no year effect.
    train = sample[sample["year"] <= 2016]
    test = sample[sample["year"] >= 2017]
    grid_mean = train.groupby("grid")[["ndvi", "precip", "precip_lag", "temp", "rad"]].mean()
    def demean_train(table):
        aligned = grid_mean.reindex(table["grid"]).to_numpy()
        columns = ["ndvi", "precip", "precip_lag", "temp", "rad"]
        values = table[columns].to_numpy() - aligned
        return values
    train_dm = demean_train(train)
    test_dm = demean_train(test)
    fit = cluster_ols(train_dm[:, 0], train_dm[:, 1:] / np.array([100, 100, 1, 10]), train["cluster"].to_numpy())
    pred = fit["beta"][0] + train_dm[:, 1:] @ np.array([]) if False else None
    design = np.column_stack([np.ones(len(test_dm)), test_dm[:, 1:] / np.array([100, 100, 1, 10])])
    prediction = design @ fit["beta"]
    output["future_holdout"] = {
        "r": pearson(prediction, test_dm[:, 0]),
        "rmse": rmse(test_dm[:, 0], prediction),
        "n_test": int(len(test_dm)),
    }
    south = sample[sample["region"] != 1]
    south_test = sample[sample["region"] == 1]
    if len(south) > 100 and len(south_test) > 50:
        south_dm_y = iterative_demean(south["ndvi"].to_numpy(), south["grid"].to_numpy(), south["year"].to_numpy())
        south_x = np.column_stack([
            south["precip"] / 100,
            south["precip_lag"] / 100,
            south["temp"],
            south["rad"] / 10,
        ])
        south_dm_x = np.column_stack([iterative_demean(south_x[:, i], south["grid"].to_numpy(), south["year"].to_numpy()) for i in range(4)])
        south_fit = cluster_ols(south_dm_y, south_dm_x, south["cluster"].to_numpy())
        # Apply training-region grid demeaning is not identified for new grids.
        # Report the within-south climate association separately, and a no-FE
        # anomaly correlation using south-excluded coefficients on south anomalies
        # around each south grid's own mean (descriptive transfer of slopes only).
        test_y = south_test["ndvi"] - south_test.groupby("grid")["ndvi"].transform("mean")
        test_x = np.column_stack([
            south_test["precip"] / 100 - south_test.groupby("grid")["precip"].transform("mean") / 100,
            south_test["precip_lag"] / 100 - south_test.groupby("grid")["precip_lag"].transform("mean") / 100,
            south_test["temp"] - south_test.groupby("grid")["temp"].transform("mean"),
            south_test["rad"] / 10 - south_test.groupby("grid")["rad"].transform("mean") / 10,
        ])
        transfer = test_x @ south_fit["beta"][1:]
        output["south_slope_transfer"] = {
            "r": pearson(transfer, test_y.to_numpy()),
            "n": int(len(south_test)),
            "note": "Slopes were fit in northern and eastern Xinjiang, not outside the province. The correlation uses within-grid anomalies in southern Xinjiang, so it tests slope transfer rather than a new baseline.",
        }
    return output


def area_fraction(mask, area, universe) -> dict:
    numerator = float(np.sum(area[mask & universe])) if np.any(universe) else 0.0
    denominator = float(np.sum(area[universe])) if np.any(universe) else 0.0
    return {"area_km2": numerator, "fraction": co2_safe_fraction(numerator, denominator)}


def run() -> dict:
    grid, points, summary = load_grid()
    area = grid["area_km2"].astype(np.float64)
    xinjiang = grid["mask"] == 1
    schemes = scheme_table()
    print("loading vegetation schemes", flush=True)
    counts = {
        "MCD43": {
            "strict": load_band("mcd43_metrics", "strict_count"),
            "loose": load_band("mcd43_metrics", "loose_count"),
        },
        "MOD13": {
            "strict": load_band("mod13_metrics", "strict_count"),
            "loose": load_band("mod13_metrics", "loose_count"),
        },
    }
    nominal = {"MCD43": float(C.NOMINAL_MCD43_ANCHORS), "MOD13": 13.0}
    slope_cube = np.full((len(schemes), C.HEIGHT, C.WIDTH), np.nan, dtype=np.float32)
    p_cube = np.full_like(slope_cube, np.nan)
    primary_stack = None
    kndvi_slope = {}
    pheno_start = pheno_end = None
    monthly_base = []
    for year in C.PHENO_BASE_YEARS:
        with np.load(GEE / "mcd43_monthly_strict" / f"{year}.npz") as archive:
            monthly_base.append(np.stack([archive[f"m{month:02d}_NDVI"] for month in C.GROWING_MONTHS], axis=0))
    pheno_start, pheno_end = phenology_windows(np.stack(monthly_base, axis=0))
    for scheme_i, (chain, qa_name, index, time_def) in enumerate(schemes):
        print(f"scheme {scheme_i + 1}/{len(schemes)} {chain} {qa_name} {index} {time_def}", flush=True)
        if time_def == "pheno":
            stack = np.full((len(C.YEARS), C.HEIGHT, C.WIDTH), np.nan, dtype=np.float32)
            for year_i, year in enumerate(C.YEARS):
                path = GEE / f"{chain.lower()}_monthly_{qa_name}" / f"{year}.npz"
                with np.load(path) as archive:
                    monthly = np.stack([archive[f"m{month:02d}_{index}"] for month in C.GROWING_MONTHS], axis=0)
                stack[year_i] = phenology_mean(monthly, pheno_start, pheno_end)
        else:
            stack = apply_validity(
                load_band(f"{chain.lower()}_metrics", f"{qa_name}_{index}_{time_def}"),
                counts[chain][qa_name],
                nominal[chain],
                C.VALID_FRAC,
            )
        slope, p_value = map_trends(stack, xinjiang)
        slope_cube[scheme_i] = slope
        p_cube[scheme_i] = p_value
        if (chain, qa_name, index, time_def) == ("MCD43", "strict", "NDVI", "mean"):
            primary_stack = stack
    for chain in C.CHAINS:
        stack = apply_validity(
            load_band(f"{chain.lower()}_metrics", "strict_kNDVI_mean"),
            counts[chain]["strict"],
            nominal[chain],
            C.VALID_FRAC,
        )
        slope, _ = map_trends(stack, xinjiang)
        kndvi_slope[chain] = slope

    early = np.nanmedian(primary_stack[:5], axis=0)
    fractions = build_land_fractions()
    baseline_nonveg = np.nanmean(fractions[[6, 7, 8], :5].sum(axis=0), axis=0) >= 0.5
    reference = xinjiang & np.isfinite(early) & (early > C.REFERENCE_NDVI) & ~baseline_nonveg
    print("reference pixels", int(reference.sum()), flush=True)

    fdr = []
    for scheme_i, scheme in enumerate(schemes):
        fdr.append(fdr_mask(p_cube[scheme_i], reference))
    fdr = np.stack(fdr, axis=0)
    primary_ids = [i for i, scheme in enumerate(schemes) if scheme[2:] == ("NDVI", "mean") and scheme[1] == "strict"]
    # chain order MCD43 then MOD13 in scheme_table because CHAINS is that order and strict NDVI mean occurs first within each chain.
    sig_pos = {}
    sig_neg = {}
    for scheme_i, scheme in enumerate(schemes):
        if scheme[1:] == ("strict", "NDVI", "mean"):
            sig_pos[scheme[0]] = fdr[scheme_i] & (slope_cube[scheme_i] > 0)
            sig_neg[scheme[0]] = fdr[scheme_i] & (slope_cube[scheme_i] < 0)

    def chain_stats(chain_name, threshold_not_used=None):
        members = [i for i, scheme in enumerate(schemes) if scheme[0] == chain_name]
        slopes = slope_cube[members]
        finite = np.isfinite(slopes)
        positive = np.sum((slopes > 0) & finite, axis=0)
        count = np.sum(finite, axis=0)
        with np.errstate(invalid="ignore"):
            fraction = positive / np.where(count > 0, count, np.nan)
        median = np.nanmedian(slopes, axis=0)
        return fraction, count, median

    pos_a, n_a, med_a = chain_stats("MCD43")
    pos_b, n_b, med_b = chain_stats("MOD13")
    robust = np.zeros(reference.shape, dtype=np.int8)
    robust_ref = classify_robustness(
        reference, pos_a, pos_b, n_a, n_b,
        sig_pos["MCD43"], sig_pos["MOD13"], sig_neg["MCD43"], sig_neg["MOD13"],
        med_a, med_b, C.ROBUST_POSITIVE_FRACTION,
    )
    robust = np.where(reference, robust_ref, 0).astype(np.int8)
    sensitivity = {}
    for threshold in C.ROBUST_FRACTION_SENSITIVITY:
        classified = classify_robustness(
            reference, pos_a, pos_b, n_a, n_b,
            sig_pos["MCD43"], sig_pos["MOD13"], sig_neg["MCD43"], sig_neg["MOD13"],
            med_a, med_b, threshold,
        )
        sensitivity[str(threshold)] = area_fraction(classified == 1, area, reference)

    ndvi_ids = [i for i, scheme in enumerate(schemes) if scheme[2] == "NDVI"]
    ndvi_slopes = slope_cube[ndvi_ids]
    slope_median = np.nanmedian(ndvi_slopes, axis=0)
    slope_p10 = np.nanpercentile(ndvi_slopes, 10, axis=0)
    slope_p90 = np.nanpercentile(ndvi_slopes, 90, axis=0)
    valid_frac = counts["MCD43"]["strict"] / nominal["MCD43"]
    count_slope, _ = map_trends(counts["MCD43"]["strict"], xinjiang)

    labels = dominant_classes(fractions, C.DOMINANT_FRACTION)
    cohort = cohort_map(labels)
    cohort = np.where(xinjiang, cohort, 0).astype(np.int8)
    early_ndvi = np.nanmean(primary_stack[:5], axis=0)
    late_ndvi = np.nanmean(primary_stack[-5:], axis=0)
    class_early = dominant_classes(np.nanmean(fractions[:, :5], axis=1)[:, None, :, :], C.DOMINANT_FRACTION)[0]
    class_late = dominant_classes(np.nanmean(fractions[:, -5:], axis=1)[:, None, :, :], C.DOMINANT_FRACTION)[0]
    decomposition_classes = [3, 0, 1, 2, 5, -1]
    fixed = xinjiang & np.isfinite(early_ndvi) & np.isfinite(late_ndvi)
    # Recode anything outside the named classes to -1 (other/mixed).
    named = {0, 1, 2, 3, 5}
    class_early = np.where(np.isin(class_early, list(named)), class_early, -1)
    class_late = np.where(np.isin(class_late, list(named)), class_late, -1)
    share = class_means(np.where(fixed, early_ndvi, np.nan), np.where(fixed, late_ndvi, np.nan), class_early, class_late, area, decomposition_classes)

    print("fluxes", flush=True)
    pml_gpp = load_band("pml_annual", "gpp")
    pml_et = load_band("pml_annual", "et")
    pml_n = load_band("pml_annual", "n")
    pml_ok = pml_n >= 0.7 * 46
    pml_gpp = np.where(pml_ok, pml_gpp, np.nan)
    pml_et = np.where(pml_ok, pml_et, np.nan)
    mod16 = load_band("mod16_annual", "et")
    mod16_n = load_band("mod16_annual", "n")
    mod16 = np.where(mod16_n >= 0.7 * 40, mod16, np.nan)
    mod17_archive = load_single("mod17.npz")
    mod17 = np.stack([mod17_archive[f"y{year}"] for year in C.YEARS], axis=0)

    coarse_area = to_coarse(area, np.ones_like(area), how="sum")
    coarse_xj = to_coarse(xinjiang.astype(np.float32), area, how="sum") > 0
    gpp_c = to_coarse(pml_gpp, area)
    et_c = to_coarse(pml_et, area)
    mod17_c = to_coarse(mod17, area)
    mod16_c = to_coarse(mod16, area)
    # Trends on the coarse grid use a temporary fine-shaped wrapper via direct pixel trends.
    def coarse_trend(cube):
        slope, p_value = map_trends_coarse(cube, coarse_xj)
        return slope, p_value

    gpp_slope, gpp_p = coarse_trend(gpp_c)
    et_slope, et_p = coarse_trend(et_c)
    mod17_slope, mod17_p = coarse_trend(mod17_c)
    mod16_slope, mod16_p = coarse_trend(mod16_c)
    family = coarse_xj & np.isfinite(gpp_slope)
    gpp_reject = fdr_mask(gpp_p, family)
    et_reject = fdr_mask(et_p, family)
    mod17_reject = fdr_mask(mod17_p, family)
    mod16_reject = fdr_mask(mod16_p, family)
    class_a = carbon_classes(gpp_reject & (gpp_slope > 0), gpp_reject & (gpp_slope < 0), et_reject & (et_slope > 0))
    class_b = carbon_classes(mod17_reject & (mod17_slope > 0), mod17_reject & (mod17_slope < 0), mod16_reject & (mod16_slope > 0))
    carbon = np.where(class_a == class_b, class_a, 5).astype(np.int8)
    robust_coarse = to_coarse((robust == 1).astype(np.float32), area)
    xj_coarse_area = to_coarse(xinjiang.astype(np.float32), area, how="sum")
    robust_coarse_frac = np.divide(to_coarse((robust == 1).astype(np.float32) * area, np.ones_like(area), how="sum"), xj_coarse_area, out=np.full_like(xj_coarse_area, np.nan), where=xj_coarse_area > 0)

    climate = prepare_climate(coarse_area)
    ai_era = np.nanmean(climate["precip_annual"], axis=0) / np.nanmean(climate["pet_annual"], axis=0)
    elevation = load_single("elevation.npz")["elevation"]
    elevation_c = to_coarse(elevation, area)

    print("cvi", flush=True)
    cvi = run_cvi(area, reference, climate)
    print("mechanism", flush=True)
    mechanism = run_mechanism_frame(
        primary_stack, area, cohort, climate, gpp_c, et_c, elevation_c, ai_era, grid
    )
    grace = json.loads((GEE / "grace.json").read_text(encoding="utf-8")) if (GEE / "grace.json").exists() else None

    rng = np.random.default_rng(C.SEED)
    primary_slope = slope_cube[schemes.index(("MCD43", "strict", "NDVI", "mean"))]
    boot = _bootstrap_from_codes(primary_stack, reference, area, C.AREA_BLOCK_DEG, rng)
    regional = regional_series(primary_stack, reference, area)
    regional_slope = float(theil_sen_slope(np.asarray(C.YEARS, dtype=np.float64), regional[None, :])[0])

    k_disagree = None
    both = reference & np.isfinite(primary_slope) & np.isfinite(kndvi_slope["MCD43"])
    if np.any(both):
        k_disagree = float(np.mean(np.sign(primary_slope[both]) != np.sign(kndvi_slope["MCD43"][both])))

    classes = {
        0: "有效方案不足",
        1: "稳健增绿",
        2: "稳健褐变",
        3: "证据不足_同向增",
        4: "证据不足_同向减",
        5: "方法依赖",
    }
    robustness_areas = {label: area_fraction(robust == code, area, reference) for code, label in classes.items()}
    cohort_names = {1: "稳定自然植被", 2: "稳定耕地", 3: "自然植被转耕地", 4: "裸地转耕地", 6: "稳定裸地", 7: "其他"}
    cohort_areas = {label: area_fraction(cohort == code, area, xinjiang) for code, label in cohort_names.items()}

    ndvi_std = np.nanstd(primary_stack[:10], axis=0)
    standardized_slopes = slope_cube / np.where(ndvi_std > 0.01, ndvi_std, np.nan)
    shares = anova_shares(standardized_slopes, schemes, reference & np.isfinite(ndvi_std) & (ndvi_std > 0.01))

    mask_sensitivity = {}
    for threshold in C.NDVI_MASKS:
        mask = xinjiang & np.isfinite(early) & (early > threshold) & ~baseline_nonveg
        # Reuse the already classified robust map inside each mask. Significance
        # was controlled on the 0.10 mask, so the 0.05 and 0.15 rows are area
        # sensitivities of that same classification, not new FDR families.
        mask_sensitivity[str(threshold)] = area_fraction(robust == 1, area, mask)

    results = {
        "boundary": summary,
        "map_approval": C.MAP_APPROVAL_NO,
        "grid_note": "监测支持尺度为0.05°，数值是原生MODIS像元的面积平均；联合推断在嵌套的0.1°网格。",
        "reference_area_km2": float(np.sum(area[reference])),
        "xinjiang_raster_area_km2": float(np.sum(area[xinjiang])),
        "robustness_areas": robustness_areas,
        "robustness_threshold_sensitivity": sensitivity,
        "mask_sensitivity_same_classification": mask_sensitivity,
        "regional_primary_slope_per_year": regional_slope,
        "regional_primary_slope_per_decade": regional_slope * 10,
        "regional_primary_slope_interval95_per_decade": [None if item is None else item * 10 for item in quantile_interval(boot)],
        "kndvi_sign_disagreement_mcd43": k_disagree,
        "method_variance_shares": shares,
        "cohort_areas": cohort_areas,
        "decomposition": {
            "delta": share["delta"],
            "within_sum": share["within_sum"],
            "composition_sum": share["composition_sum"],
            "residual": share["residual"],
            "within_vector": share["within"].tolist(),
            "composition_vector": share["composition"].tolist(),
            "class_order": ["耕地", "林地", "灌丛", "草地", "裸地", "其他或混合"],
        },
        "cvi": cvi,
        "mechanism": mechanism,
        "carbon": {
            "robust_cells": int(np.sum((robust_coarse_frac >= 0.5) & coarse_xj)),
            "class_counts_in_robust_cells": {
                str(code): int(np.sum((carbon == code) & (robust_coarse_frac >= 0.5) & coarse_xj))
                for code in (1, 2, 3, 4, 5)
            },
        },
        "grace_loaded": grace is not None,
        "pet_sign": climate["pet_sign"],
        "windows": window_summary(grid, area, robust, primary_slope, primary_stack, reference),
    }
    C.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (C.OUTPUT_DIR / "results.json").write_text(json.dumps(clean(results), ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(
        C.OUTPUT_DIR / "analysis_pack.npz",
        slope_primary=primary_slope,
        slope_ndvi_median=slope_median.astype(np.float32),
        slope_ndvi_p10=slope_p10.astype(np.float32),
        slope_ndvi_p90=slope_p90.astype(np.float32),
        robust_class=robust,
        valid_frac=np.nanmean(valid_frac, axis=0).astype(np.float32),
        count_slope=count_slope,
        cohort=cohort,
        elevation=elevation.astype(np.float32),
        ai_era=to_coarse(ai_era, coarse_area) if False else ai_era.astype(np.float32),
        reference=reference.astype(np.uint8),
        carbon_class=carbon,
        gpp_slope=gpp_slope,
        et_slope=et_slope,
        robust_coarse_fraction=robust_coarse_frac.astype(np.float32),
        pheno_start=pheno_start,
        pheno_end=pheno_end,
    )
    print("analysis written", flush=True)
    return results


def map_trends_coarse(stack, universe):
    years = np.asarray(C.YEARS, dtype=np.float64)
    flat = universe.reshape(-1)
    values = stack.reshape(len(C.YEARS), -1).T
    slope = np.full(flat.shape, np.nan, dtype=np.float32)
    p_value = np.full(flat.shape, np.nan, dtype=np.float32)
    if np.any(flat):
        estimated_slope, estimated_p = trends_for_pixels(years, values[flat])
        slope[flat] = estimated_slope
        p_value[flat] = estimated_p
    return slope.reshape(universe.shape), p_value.reshape(universe.shape)


def window_summary(grid, area, robust, slope, stack, reference) -> dict:
    windows = {"温宿县": grid["wensu"] == 1, "伊犁哈萨克自治州": grid["ili"] == 1, "天山北麓县市": grid["oasis"] == 1}
    output = {}
    for name, mask in windows.items():
        output[name] = {
            "area_km2": float(np.sum(area[mask])),
            "robust_fraction_of_window": area_fraction(robust == 1, area, mask)["fraction"],
            "robust_fraction_of_reference_in_window": area_fraction(robust == 1, area, mask & reference)["fraction"],
            "mean_ndvi_slope_per_decade": weighted_mean(slope, np.where(mask, area, 0)) * 10,
            "early_ndvi": weighted_mean(np.nanmean(stack[:5], axis=0), np.where(mask, area, 0)),
            "late_ndvi": weighted_mean(np.nanmean(stack[-5:], axis=0), np.where(mask, area, 0)),
        }
    return output


def run_cvi(area, reference, climate):
    cubes = []
    for index in C.INDICES:
        cube = np.full((len(C.YEARS), 7, C.HEIGHT, C.WIDTH), np.nan, dtype=np.float32)
        for year_i, year in enumerate(C.YEARS):
            with np.load(GEE / "mcd43_monthly_strict" / f"{year}.npz") as archive:
                for month_i, month in enumerate(C.GROWING_MONTHS):
                    cube[year_i, month_i] = archive[f"m{month:02d}_{index}"]
        cubes.append(to_coarse(cube, area))
    gpp = np.full((len(C.YEARS), 7, C.HEIGHT, C.WIDTH), np.nan, dtype=np.float32)
    for year_i, year in enumerate(C.YEARS):
        with np.load(GEE / "pml_monthly" / f"{year}.npz") as archive:
            for month_i, month in enumerate(C.GROWING_MONTHS):
                gpp[year_i, month_i] = archive[f"m{month:02d}_gpp"]
    gpp_c = to_coarse(gpp, area)
    precip = np.transpose(climate["precip_month"], (1, 0, 2, 3))
    # climate precip_month is (year, month, row, col) already if season stored that way.
    precip = climate["precip_month"]
    if precip.shape[1] != 7:
        raise RuntimeError("precipitation cube is not growing-season monthly")
    ref_c = to_coarse(reference.astype(np.float32), area) > 0.25
    lat = C.LAT_MAX - (np.arange(C.HEIGHT_COARSE) + 0.5) * C.RES_COARSE
    lon = C.LON0 + (np.arange(C.WIDTH_COARSE) + 0.5) * C.RES_COARSE
    codes = block_codes(lat, lon, C.CVI_BLOCK_DEG, ref_c)
    # Limit arrays to the coarse mask by leaving values outside as NaN.
    for cube in cubes:
        cube[:, :, ~ref_c] = np.nan
    gpp_c[:, :, ~ref_c] = np.nan
    train = slice(0, 10)
    validation = slice(10, 16)
    test = slice(16, 24)
    return _skill_from_standardized(
        * _standardize_for_skill(cubes),
        gpp_c,
        precip,
        train,
        validation,
        test,
        codes,
    )


def _standardize_for_skill(cubes):
    standardized = []
    bounds = []
    train = slice(0, 10)
    for cube in cubes:
        low, high = np.nanpercentile(cube[train], [2, 98])
        standardized.append(np.clip((cube - low) / (high - low), 0, 1).astype(np.float64))
        bounds.append((float(low), float(high)))
    standardized = np.stack(standardized, axis=0)
    flat = standardized[:, train].reshape(3, -1).T
    good = np.all(np.isfinite(flat), axis=1)
    weights = entropy_bundle(flat[good])
    cvi = np.tensordot(weights, standardized, axes=(0, 0))
    equal = np.nanmean(standardized, axis=0)
    pca = PCA(n_components=1)
    pca.fit(flat[good])
    loading = pca.components_[0].copy()
    if loading[0] < 0:
        loading *= -1
    score = np.tensordot(loading, standardized, axes=(0, 0))
    return standardized, cvi, equal, score, weights, loading, bounds


def majority_region(region: np.ndarray, area: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Majority area class on each 0.1° cell, plus the fraction of area inside Xinjiang."""
    height, width = region.shape
    h2, w2 = height // 2, width // 2
    blocks = region[: h2 * 2, : w2 * 2].reshape(h2, 2, w2, 2)
    weights = area[: h2 * 2, : w2 * 2].reshape(h2, 2, w2, 2)
    total = np.sum(weights, axis=(1, 3))
    best = np.full((h2, w2), -1.0)
    labels = np.zeros((h2, w2), dtype=np.int16)
    inside = np.zeros((h2, w2), dtype=np.float64)
    for code in (0, 1, 2, 3):
        share = np.sum(np.where(blocks == code, weights, 0.0), axis=(1, 3))
        take = share > best
        labels[take] = code
        best[take] = share[take]
        if code != 0:
            inside += share
    fraction = np.divide(inside, total, out=np.zeros_like(total), where=total > 0)
    return labels, fraction


def run_mechanism_frame(primary_stack, area, cohort, climate, gpp_c, et_c, elevation_c, ai, grid):
    ndvi_c = to_coarse(primary_stack, area)
    n_year, n_row, n_col = ndvi_c.shape
    lat = C.LAT_MAX - (np.arange(n_row) + 0.5) * C.RES_COARSE
    lon = C.LON0 + (np.arange(n_col) + 0.5) * C.RES_COARSE
    labels, inside = majority_region(grid["region"], area)
    cohort_c = to_coarse(cohort.astype(np.float32), area)
    n_space = n_row * n_col
    n_panel = n_year - 1
    cluster = (np.floor(lat)[:, None] * 1000 + np.floor(lon)[None, :]).astype(np.int32).ravel()
    keep = (labels >= 1) & (inside >= 0.5)
    region = labels.ravel()
    cohort_flat = np.where(np.isfinite(cohort_c), np.rint(cohort_c), 0).astype(np.int16).ravel()
    frame = pd.DataFrame(
        {
            "ndvi": ndvi_c[1:].ravel(),
            "precip": climate["precip_gs"][1:].ravel(),
            "precip_lag": climate["precip_annual"][:-1].ravel(),
            "temp": climate["temp_gs"][1:].ravel(),
            "vpd": climate["vpd_gs"][1:].ravel(),
            "rad": climate["rad_gs"][1:].ravel(),
            "grid": np.tile(np.arange(n_space), n_panel),
            "year": np.repeat(np.asarray(C.YEARS[1:]), n_space),
            "cluster": np.tile(cluster, n_panel),
            "region": np.tile(region, n_panel),
            "cohort": np.tile(cohort_flat, n_panel),
            "inside": np.tile(keep.ravel(), n_panel),
        }
    )
    frame = frame[frame["inside"]].drop(columns=["inside"])
    return run_mechanism(frame)


if __name__ == "__main__":
    run()
