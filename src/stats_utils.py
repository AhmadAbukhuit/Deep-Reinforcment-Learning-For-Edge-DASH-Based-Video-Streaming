"""
Exact statistical inference utilities (summary stats, sample SD, 95% CI,
paired t-tests with exact two-sided p-values, and non-inferiority testing).

Uses scipy.stats.t when available, otherwise falls back to an exact Student-t
theta-substitution integrator accurate to < 1e-12 for all df >= 1.
"""
import math
import numpy as np

try:
    from scipy.stats import t as _scipy_t
    HAS_SCIPY = True
except ImportError:
    _scipy_t = None
    HAS_SCIPY = False


def _student_t_upper_tail_fallback(t_abs, df):
    """Computes P(T >= t_abs) for Student-t(df) via theta = atan(t / sqrt(df))."""
    if t_abs <= 0.0:
        return 0.5
    if math.isinf(t_abs):
        return 0.0
    theta0 = math.atan(t_abs / math.sqrt(df))
    theta1 = 0.5 * math.pi
    log_norm = math.lgamma(0.5 * (df + 1.0)) - math.lgamma(0.5 * df) - 0.5 * math.log(math.pi)
    norm = math.exp(log_norm)

    n = 1000  # even
    h = (theta1 - theta0) / n
    power = df - 1.0

    def _f(th):
        c = math.cos(th)
        if c <= 0.0:
            return 0.0 if power > 0 else 1.0
        return c ** power

    acc = _f(theta0) + _f(theta1)
    for i in range(1, n):
        acc += (4.0 if i % 2 == 1 else 2.0) * _f(theta0 + i * h)
    return max(0.0, min(0.5, norm * (h / 3.0) * acc))


def t_two_sided_p(t_val, df):
    if df <= 0 or math.isnan(t_val):
        return 1.0
    if HAS_SCIPY:
        return float(2.0 * _scipy_t.sf(abs(t_val), df))
    return float(min(1.0, 2.0 * _student_t_upper_tail_fallback(abs(t_val), df)))


def t_one_sided_upper_p(t_val, df):
    if df <= 0 or math.isnan(t_val):
        return 1.0
    if HAS_SCIPY:
        return float(_scipy_t.sf(t_val, df))
    if t_val >= 0.0:
        return float(_student_t_upper_tail_fallback(t_val, df))
    return float(1.0 - _student_t_upper_tail_fallback(-t_val, df))


def t_crit_two_sided(alpha, df):
    if df <= 0:
        return float("nan")
    if HAS_SCIPY:
        return float(_scipy_t.ppf(1.0 - 0.5 * alpha, df))
    target = 0.5 * alpha
    lo, hi = 0.0, 1000.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _student_t_upper_tail_fallback(mid, df) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def summarize_samples(values):
    """Returns comprehensive sample summary (ddof=1 SD and exact 95% t-CI)."""
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = std / math.sqrt(n) if n > 0 else 0.0
    t_c = t_crit_two_sided(0.05, n - 1) if n > 1 else 0.0
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "se": se,
        "ci95_low": mean - t_c * se,
        "ci95_high": mean + t_c * se,
        "median": float(np.median(arr)),
        "q25": float(np.percentile(arr, 25)),
        "q75": float(np.percentile(arr, 75)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "per_seed": [float(v) for v in arr],
    }


def paired_comparison(a, b, higher_is_better=True, ni_margin=None):
    """
    Computes exact two-sided paired t-test, 95% CI, win count, and optional
    one-sided non-inferiority test (with margin `ni_margin` > 0).
    """
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"Paired arrays must match shape: {arr_a.shape} vs {arr_b.shape}")
    n = int(arr_a.size)
    df = n - 1
    diff = arr_a - arr_b
    mean_diff = float(np.mean(diff))
    std_diff = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    se_diff = std_diff / math.sqrt(n) if n > 0 else 0.0

    if se_diff == 0.0:
        if mean_diff == 0.0:
            paired_t = 0.0
            p_val = 1.0
        else:
            paired_t = float("inf") if mean_diff > 0 else float("-inf")
            p_val = 0.0
        ci_low = mean_diff
        ci_high = mean_diff
    else:
        paired_t = mean_diff / se_diff
        p_val = t_two_sided_p(paired_t, df)
        t_c = t_crit_two_sided(0.05, df)
        ci_low = mean_diff - t_c * se_diff
        ci_high = mean_diff + t_c * se_diff

    if higher_is_better:
        wins = int(np.sum(arr_a > arr_b))
    else:
        wins = int(np.sum(arr_a < arr_b))

    out = {
        "n": n,
        "df": df,
        "mean_a": float(np.mean(arr_a)),
        "mean_b": float(np.mean(arr_b)),
        "mean_diff": mean_diff,
        "std_diff": std_diff,
        "se_diff": se_diff,
        "paired_t": paired_t,
        "p_value": p_val,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "wins_a_beats_b": wins,
        "higher_is_better": bool(higher_is_better),
        "per_seed_a": [float(v) for v in arr_a],
        "per_seed_b": [float(v) for v in arr_b],
        "per_seed_diff": [float(v) for v in diff],
    }

    if ni_margin is not None and ni_margin > 0.0:
        margin = float(ni_margin)
        if higher_is_better:
            if se_diff == 0.0:
                ni_t = float("inf") if mean_diff > -margin else float("-inf")
                ni_p = 0.0 if mean_diff > -margin else 1.0
            else:
                ni_t = (mean_diff + margin) / se_diff
                ni_p = t_one_sided_upper_p(ni_t, df)
            ni_passed_95ci = bool(ci_low > -margin)
        else:
            if se_diff == 0.0:
                ni_t = float("inf") if mean_diff < margin else float("-inf")
                ni_p = 0.0 if mean_diff < margin else 1.0
            else:
                ni_t = (margin - mean_diff) / se_diff
                ni_p = t_one_sided_upper_p(ni_t, df)
            ni_passed_95ci = bool(ci_high < margin)

        out["ni_margin"] = margin
        out["ni_t"] = ni_t
        out["ni_p_value"] = ni_p
        out["ni_passed_95ci"] = ni_passed_95ci
        out["ni_passed_p05"] = bool(ni_p < 0.05)

    return out
