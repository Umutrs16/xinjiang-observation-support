"""Mixed-field check of the pixel trend tests. Seed 20261119 was not used to choose rho.

The pass/fail cutoffs below were written before the replicates were drawn.
They are not moved to keep a particular greening area.
"""

from __future__ import annotations

import json
import time

import numpy as np

import config as C
from xjv.analyze import load_band
from xjv.stats_core import (
    benjamini_hochberg,
    gaussian_ar1_kendall_variance,
    mann_kendall_calendar_ar1,
    mann_kendall_gaussian_ar1,
    theil_sen_slope,
)

SEED = 20261119
MASK_SEED = 20261120
M = 8000
REPS = 80
# A mean raw null rate above this is too large for a nominal 5% test.
# A mean false-discovery proportion above this is not 5% FDR control.
SIZE_FAIL = 0.08
FDP_FAIL = 0.10
SIZE_OK = 0.06
FDP_OK = 0.06


def _classical(n: int) -> float:
    return n * (n - 1) * (2 * n + 5) / 18.0


def _ar1(rng: np.random.Generator, n: int, n_time: int, rho: float) -> np.ndarray:
    innov = rng.normal(size=(n, n_time))
    out = np.empty((n, n_time), dtype=np.float64)
    out[:, 0] = innov[:, 0]
    scale = np.sqrt(1.0 - rho * rho)
    for time_i in range(1, n_time):
        out[:, time_i] = rho * out[:, time_i - 1] + scale * innov[:, time_i]
    return out


def _spatial_ar1(rng: np.random.Generator, n_blocks: int, block: int, n_time: int, rho: float, share: float) -> np.ndarray:
    common = _ar1(rng, n_blocks, n_time, rho)
    idiosyncratic = _ar1(rng, n_blocks * block, n_time, rho)
    return np.sqrt(share) * np.repeat(common, block, axis=0) + np.sqrt(1.0 - share) * idiosyncratic


def _sign_sum(values: np.ndarray) -> np.ndarray:
    sign_sum = np.zeros(values.shape[0], dtype=np.float64)
    for i in range(values.shape[1] - 1):
        later = values[:, i + 1 :]
        now = values[:, i : i + 1]
        valid = np.isfinite(later) & np.isfinite(now)
        sign_sum += np.sign(np.where(valid, later - now, 0.0)).sum(axis=1)
    return sign_sum


def _check_variance() -> dict:
    identity = []
    for n in (6, 10, 24):
        got = gaussian_ar1_kendall_variance(np.arange(2001, 2001 + n), 0.0)
        expected = _classical(n)
        if abs(got - expected) > 1e-6:
            raise RuntimeError(f"iid variance mismatch at n={n}: {got} vs {expected}")
        identity.append({"n": n, "formula": expected, "gaussian_ar1_rho0": got})
    rng = np.random.default_rng(SEED)
    draws = _ar1(rng, 5000, 24, 0.5)
    sample = float(_sign_sum(draws).var(ddof=1))
    theory = gaussian_ar1_kendall_variance(np.arange(2001, 2025), 0.5)
    relative = abs(sample - theory) / theory
    if relative > 0.08:
        raise RuntimeError(f"Monte Carlo variance does not match the formula: {sample} vs {theory}")
    years = np.arange(2001, 2025, dtype=np.float64)
    white = _ar1(rng, 200, 24, 0.0)
    p_gaussian = mann_kendall_gaussian_ar1(years, white, 0.0)
    p_compressed = mann_kendall_calendar_ar1(years, white, 0.0)
    gap = abs(float(np.nanmax(np.abs(p_gaussian - p_compressed))))
    if gap > 1e-8:
        raise RuntimeError(f"rho=0 complete-series p-values differ by {gap}")
    # A gapped series: drop years 2002, 2007, 2013 and 2019. Order-lag and calendar-lag differ.
    gapped = white[:1].copy()
    for year in (2002, 2007, 2013, 2019):
        gapped[0, int(year - 2001)] = np.nan
    return {
        "iid_variance_matches_classical": identity,
        "monte_carlo_var_s_rho0.5_n24": {"draws": 5000, "sample": sample, "formula": theory, "relative_gap": relative},
        "complete_rho0_max_abs_p_gap": gap,
        "gapped_example_p": {
            "years_removed": [2002, 2007, 2013, 2019],
            "gaussian_calendar_lag_rho0.3": float(mann_kendall_gaussian_ar1(years, gapped, 0.3)[0]),
            "hamed_rao_order_lag_rho0.3": float(mann_kendall_calendar_ar1(years, gapped, 0.3)[0]),
        },
    }


def _p_values(method: str, years: np.ndarray, values: np.ndarray, assumed: float) -> np.ndarray:
    if method == "gaussian":
        return mann_kendall_gaussian_ar1(years, values, assumed)
    if method == "compressed":
        return mann_kendall_calendar_ar1(years, values, assumed)
    raise KeyError(method)


def _one(p_values: np.ndarray, is_null: np.ndarray) -> dict:
    finite = np.isfinite(p_values)
    null = is_null & finite
    alternative = (~is_null) & finite
    rejected = benjamini_hochberg(p_values, 0.05)
    discoveries = int(rejected.sum())
    false_discoveries = int((rejected & is_null & finite).sum())
    row = {
        "raw_0.01": float(np.mean(p_values[null] <= 0.01)) if np.any(null) else np.nan,
        "raw_0.05": float(np.mean(p_values[null] <= 0.05)) if np.any(null) else np.nan,
        "raw_0.10": float(np.mean(p_values[null] <= 0.10)) if np.any(null) else np.nan,
        "fdp": 0.0 if discoveries == 0 else false_discoveries / discoveries,
        "r_positive": 1.0 if discoveries > 0 else 0.0,
        "detection": float(np.mean(rejected[alternative])) if np.any(alternative) else np.nan,
        "discoveries": discoveries,
    }
    return row


def _summarize(rows: list[dict]) -> dict:
    summary = {"replicates": len(rows)}
    for name in ("raw_0.01", "raw_0.05", "raw_0.10", "fdp", "r_positive", "detection", "discoveries"):
        values = np.array([row[name] for row in rows], dtype=np.float64)
        finite = values[np.isfinite(values)]
        summary[name] = {
            "mean": None if finite.size == 0 else float(finite.mean()),
            "se": None if finite.size < 2 else float(finite.std(ddof=1) / np.sqrt(finite.size)),
            "p2.5": None if finite.size == 0 else float(np.percentile(finite, 2.5)),
            "p97.5": None if finite.size == 0 else float(np.percentile(finite, 97.5)),
        }
    return summary


def _draw(rng, scenario, masks: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_time = 24 if scenario["gaps"] or scenario["length"] == 24 else scenario["length"]
    start = 2001 if n_time == 24 else 2005
    years = np.arange(start, start + n_time, dtype=np.float64)
    if scenario["spatial"]:
        values = _spatial_ar1(rng, 80, M // 80, n_time, scenario["true_rho"], 0.5)
    else:
        values = _ar1(rng, M, n_time, scenario["true_rho"])
    is_null = np.ones(M, dtype=bool)
    n_alt = int(round(scenario["pi"] * M))
    if n_alt:
        is_null[:n_alt] = False
        center = years - years.mean()
        values[~is_null] += scenario["beta"] * center
    if scenario["gaps"]:
        choice = rng.integers(0, masks.shape[0], size=M)
        keep = masks[choice]
        # masks are stored on the 2001–2024 axis. length-20 scenarios are not gapped.
        values = values.copy()
        values[~keep] = np.nan
    return years, values, is_null


def _data_correlation(masks_source: np.ndarray) -> dict:
    """Calendar lag-1 correlation of Sen residuals. Describes the series; it is not a plug-in rho."""
    years = np.asarray(C.YEARS, dtype=np.float64)
    slopes = theil_sen_slope(years, masks_source)
    residual = masks_source - slopes[:, None] * years
    pair = np.isfinite(residual[:, :-1]) & np.isfinite(residual[:, 1:])
    center = np.nanmean(residual, axis=1)
    z = residual - center[:, None]
    left, right = z[:, :-1], z[:, 1:]
    numerator = np.sum(np.where(pair, left * right, 0.0), axis=1)
    left_ss = np.sum(np.where(pair, left * left, 0.0), axis=1)
    right_ss = np.sum(np.where(pair, right * right, 0.0), axis=1)
    corr = np.divide(numerator, np.sqrt(left_ss * right_ss), out=np.full(numerator.shape, np.nan), where=(left_ss > 0) & (right_ss > 0))
    usable = pair.sum(axis=1) >= 15
    corr = corr[usable & np.isfinite(corr)]
    scale = np.nanstd(residual, axis=1)
    std_slope = slopes / scale
    std_slope = std_slope[np.isfinite(std_slope)]
    def _q(values, probs):
        return {f"p{int(p * 100)}": float(np.quantile(values, p)) for p in probs}

    return {
        "pixels": int(corr.size),
        "calendar_lag1_of_sen_residual": {
            **_q(corr, (0.1, 0.25, 0.5, 0.75, 0.9, 0.95)),
            "share_above_0.3": float(np.mean(corr > 0.3)),
            "share_above_0.6": float(np.mean(corr > 0.6)),
        },
        "sen_slope_over_residual_sd": _q(std_slope, (0.1, 0.5, 0.9)),
    }


def _load_reference_series() -> np.ndarray:
    archive = np.load(C.OUTPUT_DIR / "audit_r3" / "robust_class.npz")
    reference = archive["reference"].astype(bool)
    stack = load_band("mcd43_metrics", "strict_NDVI_mean")
    count = load_band("mcd43_metrics", "strict_count")
    kept = np.isfinite(count) & (count >= C.VALID_FRAC * C.NOMINAL_MCD43_ANCHORS)
    stack = np.where(kept, stack, np.nan)
    if reference.shape != stack.shape[1:]:
        raise RuntimeError(f"reference shape {reference.shape} does not match {stack.shape[1:]}")
    flat = np.moveaxis(stack, 0, -1).reshape(-1, stack.shape[0])
    chosen = reference.ravel() & (np.isfinite(flat).sum(axis=1) >= C.MIN_VALID_YEARS)
    return flat[chosen]


def _scenarios() -> list[dict]:
    rows = []

    def add(**kwargs):
        base = {"pi": 0.0, "beta": 0.0, "length": 24, "spatial": False, "gaps": False, "m": M, "reps": REPS}
        base.update(kwargs)
        rows.append(base)

    for rho in (0.0, 0.3, 0.6):
        add(name=f"null_gaussian_matched_{rho}", method="gaussian", true_rho=rho, assumed=rho)
        add(name=f"null_compressed_assumed0.3_true{rho}", method="compressed", true_rho=rho, assumed=0.3)
    for rho in (0.0, 0.3):
        add(name=f"null_gaussian_assumed0.6_true{rho}", method="gaussian", true_rho=rho, assumed=0.6)
    for method, true_rho, assumed in (
        ("gaussian", 0.3, 0.3),
        ("gaussian", 0.6, 0.6),
        ("gaussian", 0.3, 0.6),
        ("compressed", 0.3, 0.3),
        ("compressed", 0.6, 0.3),
    ):
        for beta in (0.08, 0.20):
            add(
                name=f"mixed_{method}_true{true_rho}_assumed{assumed}_beta{beta}_pi0.25",
                method=method,
                true_rho=true_rho,
                assumed=assumed,
                beta=beta,
                pi=0.25,
            )
    for method, true_rho, assumed in (
        ("gaussian", 0.6, 0.6),
        ("gaussian", 0.3, 0.6),
        ("compressed", 0.6, 0.3),
    ):
        add(
            name=f"mixed_{method}_true{true_rho}_assumed{assumed}_beta0.2_pi0.5",
            method=method,
            true_rho=true_rho,
            assumed=assumed,
            beta=0.20,
            pi=0.5,
        )
    add(name="null_gaussian_matched_0.6_length20", method="gaussian", true_rho=0.6, assumed=0.6, length=20)
    add(name="null_compressed_true0.6_length20", method="compressed", true_rho=0.6, assumed=0.3, length=20)
    add(name="null_gaussian_gaps_true0.6", method="gaussian", true_rho=0.6, assumed=0.6, gaps=True)
    add(name="null_compressed_gaps_true0.6", method="compressed", true_rho=0.6, assumed=0.3, gaps=True)
    add(
        name="mixed_gaussian_gaps_true0.6_beta0.08",
        method="gaussian",
        true_rho=0.6,
        assumed=0.6,
        gaps=True,
        beta=0.08,
        pi=0.25,
    )
    add(
        name="mixed_compressed_gaps_true0.6_beta0.08",
        method="compressed",
        true_rho=0.6,
        assumed=0.3,
        gaps=True,
        beta=0.08,
        pi=0.25,
    )
    add(name="null_gaussian_spatial_rho0.3", method="gaussian", true_rho=0.3, assumed=0.3, spatial=True)
    add(name="null_compressed_spatial_true0.6", method="compressed", true_rho=0.6, assumed=0.3, spatial=True)
    add(
        name="mixed_gaussian_spatial_rho0.3_beta0.08",
        method="gaussian",
        true_rho=0.3,
        assumed=0.3,
        spatial=True,
        beta=0.08,
        pi=0.25,
    )
    add(
        name="mixed_compressed_spatial_true0.6_beta0.08",
        method="compressed",
        true_rho=0.6,
        assumed=0.3,
        spatial=True,
        beta=0.08,
        pi=0.25,
    )
    return rows


def main() -> None:
    started = time.time()
    check = _check_variance()
    print("variance check passed", flush=True)
    series = _load_reference_series()
    picker = np.random.default_rng(MASK_SEED)
    take = picker.choice(series.shape[0], size=min(4000, series.shape[0]), replace=False)
    sample = series[take]
    masks = np.isfinite(sample)
    described = _data_correlation(sample)
    print(
        "lag1 median",
        described["calendar_lag1_of_sen_residual"]["p50"],
        "share>0.6",
        described["calendar_lag1_of_sen_residual"]["share_above_0.6"],
        flush=True,
    )
    rng = np.random.default_rng(SEED)
    results = []
    for scenario in _scenarios():
        tick = time.time()
        rows = []
        for _ in range(scenario["reps"]):
            years, values, is_null = _draw(rng, scenario, masks)
            p_values = _p_values(scenario["method"], years, values, scenario["assumed"])
            rows.append(_one(p_values, is_null))
        summary = _summarize(rows)
        summary["design"] = {
            "method": scenario["method"],
            "true_rho": scenario["true_rho"],
            "assumed_rho": scenario["assumed"],
            "beta_sd_per_year": scenario["beta"],
            "non_null_fraction": scenario["pi"],
            "length": scenario["length"],
            "spatial_share": 0.5 if scenario["spatial"] else 0.0,
            "real_missingness": scenario["gaps"],
            "family": scenario["m"],
        }
        summary["name"] = scenario["name"]
        results.append(summary)
        raw = summary["raw_0.05"]["mean"]
        fdp = summary["fdp"]["mean"]
        print(f"{scenario['name']}: raw05={raw:.4f} fdp={fdp:.4f} det={summary['detection']['mean']} ({time.time() - tick:.1f}s)", flush=True)

    def _fail_size(name_part: str) -> list[str]:
        failed = []
        for item in results:
            if name_part not in item["name"] or not item["name"].startswith("null_"):
                continue
            if item["raw_0.05"]["mean"] > SIZE_FAIL:
                failed.append(item["name"])
        return failed

    def _fail_fdp(name_part: str) -> list[str]:
        failed = []
        for item in results:
            if name_part not in item["name"] or not item["name"].startswith("mixed_"):
                continue
            if item["fdp"]["mean"] > FDP_FAIL:
                failed.append(item["name"])
        return failed

    payload = {
        "seed": SEED,
        "mask_sample_seed": MASK_SEED,
        "family": M,
        "replicates": REPS,
        "cutoffs_fixed_before_the_draw": {
            "raw_rate_not_a_5_percent_test_if_mean_above": SIZE_FAIL,
            "mixed_fdp_not_5_percent_control_if_mean_above": FDP_FAIL,
            "reported_as_close_only_if_mean_at_most": SIZE_OK,
        },
        "fdp_definition": "V/R when R>0, and 0 when R=0. r_positive is the replicate fraction with R>0.",
        "variance_check": check,
        "observed_primary_ndvi": described,
        "scenarios": results,
        "compressed_size_failures": _fail_size("compressed"),
        "compressed_mixed_failures": _fail_fdp("compressed"),
        "gaussian_matched_size_failures": _fail_size("gaussian_matched"),
        "gaussian_assumed0.6_size_failures": _fail_size("gaussian_assumed0.6"),
        "gaussian_mixed_failures": _fail_fdp("gaussian"),
        "seconds": time.time() - started,
    }
    out = C.OUTPUT_DIR / "audit_r4"
    out.mkdir(parents=True, exist_ok=True)
    (out / "calibration.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out / 'calibration.json'} in {payload['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
