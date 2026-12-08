"""Trend, entropy-weight, and resampling utilities.

The functions are array-native and do not read Earth Engine. They are the
reference implementation used by the regional analysis.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm, rankdata


def theil_sen_slope(years: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Median pairwise slope.

    Parameters
    ----------
    years:
        Shape (T,), numeric time.
    values:
        Shape (N, T). NaN pairs are skipped. The slope is NaN when fewer than
        two finite observations exist.
    """
    years = np.asarray(years, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    n_obs, n_time = values.shape
    if years.shape != (n_time,):
        raise ValueError("years must have shape (T,)")
    slopes = []
    finite = np.isfinite(values)
    for i in range(n_time - 1):
        for j in range(i + 1, n_time):
            dt = years[j] - years[i]
            if dt == 0:
                continue
            pair = finite[:, i] & finite[:, j]
            slope = np.full(n_obs, np.nan, dtype=np.float64)
            dy = values[pair, j] - values[pair, i]
            slope[pair] = dy / dt
            slopes.append(slope)
    if not slopes:
        return np.full(n_obs, np.nan)
    stacked = np.stack(slopes, axis=1)
    with np.errstate(all="ignore"):
        return np.nanmedian(stacked, axis=1)


def _rank_2d(values: np.ndarray) -> np.ndarray:
    """Average ranks along time. Tied residuals, including a fully removed
    linear trend, stay tied instead of being given a fake time order."""
    return rankdata(values, method="average", axis=1).astype(np.float64)


def _acf_lags(series: np.ndarray, max_lag: int) -> np.ndarray:
    """Lag-1..max_lag autocorrelation. series shape (N, T)."""
    x = series - np.nanmean(series, axis=1, keepdims=True)
    denom = np.sum(x * x, axis=1)
    out = np.zeros((series.shape[0], max_lag), dtype=np.float64)
    n_time = series.shape[1]
    for lag in range(1, max_lag + 1):
        if lag >= n_time:
            break
        num = np.sum(x[:, :-lag] * x[:, lag:], axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[:, lag - 1] = np.where(denom > 0, num / denom, 0.0)
    return out


def mann_kendall_hamed_rao(
    values: np.ndarray,
    max_lag: int = 5,
    alpha_acf: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mann–Kendall S, two-sided p, and Hamed–Rao variance-correction factor.

    Values must already be restricted to finite observations in time order,
    with the same length for every series. Shape (N, T).
    """
    values = np.asarray(values, dtype=np.float64)
    n_obs, n_time = values.shape
    if n_time < 4:
        nan = np.full(n_obs, np.nan)
        return nan, nan, np.ones(n_obs)

    sign_sum = np.zeros(n_obs, dtype=np.float64)
    for i in range(n_time - 1):
        diff = values[:, i + 1 :] - values[:, i : i + 1]
        sign_sum += np.sign(diff).sum(axis=1)

    # Autocorrelation is estimated on the Sen-detrended ranks so that a real
    # trend is not penalised for the persistence it itself creates.
    index = np.arange(n_time, dtype=np.float64)
    slope = theil_sen_slope(index, values)
    detrended = values - slope[:, None] * index[None, :]
    detrended = np.where(np.isfinite(detrended), detrended, 0.0)
    ranks = _rank_2d(detrended)
    n = float(n_time)
    var_s = n * (n - 1.0) * (2.0 * n + 5.0) / 18.0
    acf = _acf_lags(ranks, min(max_lag, n_time - 3))
    flat = np.nanstd(detrended, axis=1) < 1e-8
    acf[flat] = 0.0
    threshold = norm.ppf(1.0 - alpha_acf / 2.0) / np.sqrt(n)
    acf = np.where(np.abs(acf) >= threshold, acf, 0.0)

    correction = np.ones(n_obs, dtype=np.float64)
    n_lags = acf.shape[1]
    accum = np.zeros(n_obs, dtype=np.float64)
    for lag in range(1, n_lags + 1):
        weight = (n - lag) * (n - lag - 1.0) * (n - lag - 2.0)
        if weight <= 0:
            continue
        accum += weight * acf[:, lag - 1]
    factor = 1.0 + (2.0 / (n * (n - 1.0) * (n - 2.0))) * accum
    # A negative factor means the truncated ACF estimate is unstable.
    correction = np.where(factor > 0.05, factor, 1.0)
    var_corr = var_s * correction
    std = np.sqrt(var_corr)
    z = np.zeros(n_obs, dtype=np.float64)
    pos = sign_sum > 0
    neg = sign_sum < 0
    z[pos] = (sign_sum[pos] - 1.0) / std[pos]
    z[neg] = (sign_sum[neg] + 1.0) / std[neg]
    p_value = 2.0 * norm.sf(np.abs(z))
    return sign_sum, p_value, correction


def mann_kendall_calendar_ar1(years: np.ndarray, values: np.ndarray, rho: float | None = None) -> np.ndarray:
    """Two-sided Mann–Kendall p-values with a fixed AR(1) Hamed–Rao factor.

    The correlation is not estimated from the series. n is the number of finite
    years, and lag k in rho**k is the index of that formula, not the calendar
    gap between the observed years. On a complete series the two coincide. On a
    gapped series the finite years are treated as if they were adjacent.
    ``years`` is checked for length and is not used inside the variance.
    """
    import config as C

    values = np.asarray(values, dtype=np.float64)
    years = np.asarray(years, dtype=np.float64)
    n_obs, n_time = values.shape
    if years.shape != (n_time,):
        raise ValueError("years must have shape (T,)")
    if rho is None:
        rho = C.AR1_RHO
    rho = float(np.clip(rho, 0.0, 0.9))
    sign_sum = np.zeros(n_obs, dtype=np.float64)
    for i in range(n_time - 1):
        later = values[:, i + 1 :]
        now = values[:, i : i + 1]
        valid = np.isfinite(later) & np.isfinite(now)
        sign_sum += np.sign(np.where(valid, later - now, 0.0)).sum(axis=1)
    n = np.sum(np.isfinite(values), axis=1).astype(np.float64)
    rho_value = np.full(n_obs, rho, dtype=np.float64)
    accum = np.zeros(n_obs, dtype=np.float64)
    rho_power = np.ones(n_obs, dtype=np.float64)
    for lag in range(1, n_time):
        rho_power = rho_power * rho_value
        weight = (n - lag) * (n - lag - 1.0) * (n - lag - 2.0)
        weight = np.where(weight > 0, weight, 0.0)
        accum += weight * rho_power
        if not np.any(weight > 0):
            break
    denom = n * (n - 1.0) * (n - 2.0)
    factor = np.ones(n_obs, dtype=np.float64)
    usable = denom > 0
    factor[usable] = 1.0 + (2.0 / denom[usable]) * accum[usable]
    factor = np.maximum(factor, 1.0)
    var_s = n * (n - 1.0) * (2.0 * n + 5.0) / 18.0
    std = np.sqrt(np.maximum(var_s * factor, 0.0))
    z = np.zeros(n_obs, dtype=np.float64)
    positive = (sign_sum > 0) & (std > 0) & (n >= 4)
    negative = (sign_sum < 0) & (std > 0) & (n >= 4)
    z[positive] = (sign_sum[positive] - 1.0) / std[positive]
    z[negative] = (sign_sum[negative] + 1.0) / std[negative]
    p_value = np.full(n_obs, np.nan, dtype=np.float64)
    tested = n >= 4
    p_value[tested] = 2.0 * norm.sf(np.abs(z[tested]))
    return p_value


_AR1_VARIANCE_CACHE: dict[tuple[float, bytes], float] = {}


def gaussian_ar1_kendall_variance(times: np.ndarray, rho: float) -> float:
    """Variance of Mann–Kendall S for a Gaussian AR(1) observed at ``times``.

    Corr(X_s, X_t) = rho**|year_s - year_t|. The sign-indicator covariance is
    (2/pi) arcsin of the correlation between pairwise differences. Missing years
    are simply absent from ``times``. The same definition is used for complete
    and gapped series.
    """
    if not 0.0 <= rho < 1.0:
        raise ValueError("rho must lie in [0, 1)")
    times = np.asarray(times, dtype=np.int64)
    key = (float(rho), times.tobytes())
    cached = _AR1_VARIANCE_CACHE.get(key)
    if cached is not None:
        return cached
    count = int(times.size)
    if count < 4 or np.unique(times).size != count:
        _AR1_VARIANCE_CACHE[key] = np.nan
        return np.nan
    gap = np.abs(times[:, None] - times[None, :]).astype(np.float64)
    corr = np.power(float(rho), gap)
    earlier, later = np.triu_indices(count, k=1)
    cov = (
        corr[np.ix_(later, later)]
        - corr[np.ix_(later, earlier)]
        - corr[np.ix_(earlier, later)]
        + corr[np.ix_(earlier, earlier)]
    )
    var_pair = np.clip(np.diag(cov).copy(), 0.0, None)
    scale = np.sqrt(var_pair[:, None] * var_pair[None, :])
    with np.errstate(divide="ignore", invalid="ignore"):
        correlation = np.divide(cov, scale, out=np.ones_like(cov), where=scale > 0)
    sign_cov = (2.0 / np.pi) * np.arcsin(np.clip(correlation, -1.0, 1.0))
    variance = float(sign_cov.sum())
    _AR1_VARIANCE_CACHE[key] = variance
    return variance


def mann_kendall_gaussian_ar1(years: np.ndarray, values: np.ndarray, rho: float) -> np.ndarray:
    """Two-sided p-values using the calendar-lag Gaussian AR(1) variance.

    S compares every pair of finite years. The variance uses rho to the power
    of the actual year separation and omits missing years. A tie adds nothing
    to S; the continuous model has no separate tie correction. The normal
    tail uses the continuity correction (S - sign(S)) / sqrt(Var(S)).
    """
    values = np.asarray(values, dtype=np.float64)
    years = np.asarray(years, dtype=np.float64)
    if values.ndim != 2 or years.shape != (values.shape[1],):
        raise ValueError("values must have shape (N, T) and years shape (T,)")
    n_obs, n_time = values.shape
    finite = np.isfinite(values)
    sign_sum = np.zeros(n_obs, dtype=np.float64)
    for i in range(n_time - 1):
        later = values[:, i + 1 :]
        now = values[:, i : i + 1]
        valid = np.isfinite(later) & np.isfinite(now)
        sign_sum += np.sign(np.where(valid, later - now, 0.0)).sum(axis=1)
    bit = np.left_shift(np.uint32(1), np.arange(n_time, dtype=np.uint32))
    keys = finite.astype(np.uint32) @ bit
    unique_keys, inverse = np.unique(keys, return_inverse=True)
    first = np.empty(unique_keys.size, dtype=np.int64)
    first[inverse[::-1]] = np.arange(n_obs, dtype=np.int64)[::-1]
    year_number = np.rint(years).astype(np.int64)
    unique_variance = np.empty(unique_keys.size, dtype=np.float64)
    for index in range(unique_keys.size):
        observed = year_number[finite[first[index]]]
        unique_variance[index] = gaussian_ar1_kendall_variance(observed, float(rho))
    variance = unique_variance[inverse]
    std = np.sqrt(variance)
    usable = np.isfinite(std) & (std > 0)
    z = np.zeros(n_obs, dtype=np.float64)
    z[usable] = (sign_sum[usable] - np.sign(sign_sum[usable])) / std[usable]
    p_value = np.full(n_obs, np.nan, dtype=np.float64)
    p_value[usable] = np.minimum(1.0, 2.0 * norm.sf(np.abs(z[usable])))
    return p_value


def benjamini_hochberg(p_values: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Return a boolean mask of discoveries. NaN p-values are not rejected."""
    p_values = np.asarray(p_values, dtype=np.float64)
    reject = np.zeros(p_values.shape, dtype=bool)
    finite = np.isfinite(p_values)
    if finite.sum() == 0:
        return reject
    p = p_values[finite]
    order = np.argsort(p)
    m = p.size
    thresh = alpha * (np.arange(1, m + 1) / m)
    below = p[order] <= thresh
    if not np.any(below):
        return reject
    cutoff = p[order][np.max(np.flatnonzero(below))]
    rejected = np.zeros(m, dtype=bool)
    rejected[order] = p[order] <= cutoff
    reject[finite] = rejected
    return reject


def entropy_weights(standardized: np.ndarray) -> np.ndarray:
    """Entropy weights for columns of a sample matrix.

    Parameters
    ----------
    standardized:
        Shape (N, K), values in [0, 1]. Non-finite rows are dropped.
        If every column has zero diversity, weights are equal.
    """
    z = np.asarray(standardized, dtype=np.float64)
    z = z[np.all(np.isfinite(z), axis=1)]
    if z.size == 0:
        raise ValueError("no finite samples for entropy weights")
    z = np.clip(z, 0.0, None)
    n_sample, n_index = z.shape
    weights = np.full(n_index, 1.0 / n_index)
    diversity = np.zeros(n_index, dtype=np.float64)
    log_n = np.log(n_sample)
    if log_n <= 0:
        return weights
    for j in range(n_index):
        column = z[:, j]
        total = column.sum()
        if total <= 0:
            diversity[j] = 0.0
            continue
        p = column / total
        positive = p > 0
        entropy = 0.0
        if np.any(positive):
            entropy = -np.sum(p[positive] * np.log(p[positive])) / log_n
        diversity[j] = max(0.0, 1.0 - entropy)
    if float(diversity.sum()) <= 1e-12:
        return weights
    return diversity / diversity.sum()


def moving_block_indices(n_time: int, block: int, n_draw: int, rng: np.random.Generator) -> np.ndarray:
    """Circular moving-block bootstrap indices, shape (n_draw, n_time)."""
    if block < 1 or block > n_time:
        raise ValueError("block length must be inside 1..T")
    n_blocks = int(np.ceil(n_time / block))
    starts = rng.integers(0, n_time, size=(n_draw, n_blocks))
    offsets = np.arange(block)
    windows = (starts[..., None] + offsets) % n_time
    flat = windows.reshape(n_draw, n_blocks * block)
    return flat[:, :n_time]


def ols_fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Simple regression y = a + b x. Returns (a, b)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if x.size < 3 or np.unique(x).size < 2:
        return np.nan, np.nan
    b = np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1)
    a = y.mean() - b * x.mean()
    return float(a), float(b)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if mask.sum() == 0:
        return np.nan
    err = y_true[mask] - y_pred[mask]
    return float(np.sqrt(np.mean(err * err)))


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return np.nan
    xs = x[mask]
    ys = y[mask]
    if np.std(xs) == 0 or np.std(ys) == 0:
        return np.nan
    return float(np.corrcoef(xs, ys)[0, 1])


def iterative_demean(values: np.ndarray, group_a: np.ndarray, group_b: np.ndarray, n_iter: int = 40) -> np.ndarray:
    """Two-way within transform for unbalanced panels."""
    out = np.array(values, dtype=np.float64, copy=True)
    for _ in range(n_iter):
        out -= _group_mean(out, group_a)
        out -= _group_mean(out, group_b)
    return out


def _group_mean(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    _labels, codes = np.unique(groups, return_inverse=True)
    finite = np.isfinite(values)
    sums = np.zeros(_labels.size, dtype=np.float64)
    counts = np.zeros(_labels.size, dtype=np.float64)
    np.add.at(sums, codes[finite], values[finite])
    np.add.at(counts, codes[finite], 1.0)
    means = np.zeros(_labels.size, dtype=np.float64)
    valid_groups = counts > 0
    means[valid_groups] = sums[valid_groups] / counts[valid_groups]
    return means[codes]


def cluster_ols(y: np.ndarray, x: np.ndarray, clusters: np.ndarray) -> dict:
    """OLS with an intercept and Liang–Zeger cluster-robust covariance.

    Parameters
    ----------
    y:
        Shape (N,).
    x:
        Shape (N, K), without an intercept column.
    clusters:
        Shape (N,) cluster ids.
    """
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    clusters = np.asarray(clusters)
    if x.ndim == 1:
        x = x[:, None]
    mask = np.isfinite(y) & np.all(np.isfinite(x), axis=1)
    y = y[mask]
    x = x[mask]
    clusters = clusters[mask]
    design = np.column_stack([np.ones(y.size), x])
    n_obs, n_coef = design.shape
    xtx = design.T @ design
    try:
        xtx_inv = np.linalg.inv(xtx)
    except np.linalg.LinAlgError:
        xtx_inv = np.linalg.pinv(xtx)
    beta = xtx_inv @ (design.T @ y)
    resid = y - design @ beta
    unique, inverse = np.unique(clusters, return_inverse=True)
    meat = np.zeros((n_coef, n_coef))
    for idx in range(unique.size):
        sel = inverse == idx
        score = design[sel].T @ resid[sel]
        meat += np.outer(score, score)
    g_clusters = unique.size
    scale = (g_clusters / max(g_clusters - 1, 1)) * ((n_obs - 1) / max(n_obs - n_coef, 1))
    covariance = scale * (xtx_inv @ meat @ xtx_inv)
    se = np.sqrt(np.clip(np.diag(covariance), 0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        t_stat = np.where(se > 0, beta / se, np.nan)
        p_value = 2.0 * norm.sf(np.abs(t_stat))
    y_hat = design @ beta
    ss_tot = np.sum((y - y.mean()) ** 2)
    ss_res = np.sum((y - y_hat) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return {
        "beta": beta,
        "se": se,
        "p": p_value,
        "n": int(n_obs),
        "n_clusters": int(g_clusters),
        "r2": float(r2),
    }


def shift_share(fraction_early, mean_early, fraction_late, mean_late) -> dict:
    """Symmetric composition identity.

    All inputs are shape (C,). The identity is exact when the regional mean
    is the fraction-weighted sum of class means.
    """
    f1 = np.asarray(fraction_early, dtype=np.float64)
    f2 = np.asarray(fraction_late, dtype=np.float64)
    y1 = np.asarray(mean_early, dtype=np.float64)
    y2 = np.asarray(mean_late, dtype=np.float64)
    fbar = 0.5 * (f1 + f2)
    ybar = 0.5 * (y1 + y2)
    within = fbar * (y2 - y1)
    composition = ybar * (f2 - f1)
    total_early = float(np.sum(f1 * y1))
    total_late = float(np.sum(f2 * y2))
    delta = total_late - total_early
    explained = float(np.sum(within) + np.sum(composition))
    return {
        "delta": delta,
        "within": within,
        "composition": composition,
        "within_sum": float(np.sum(within)),
        "composition_sum": float(np.sum(composition)),
        "residual": delta - explained,
        "early": total_early,
        "late": total_late,
    }
