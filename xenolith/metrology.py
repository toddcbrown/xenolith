"""Dual-source power metrology, lag recovery, model shootout, and artifact forensics.

Implements four competing error models between reference sensor (x = pedals) and
subject sensor (y = smart trainer):
  M0: y = s * x                 (pure ratio / single brake-factor assumption)
  M1: y = a + s * x             (affine: fixed drag/zero-offset + slope)
  M2: y = a + s1 * x (x<=k),    (piecewise knee / brake-clamp transition)
          a + s1 * k + s2*(x-k) (x>k)
  M3: y = a + s * x + d * t_min (affine + linear thermal/time drift)

Models are ranked using BIC, AIC, in-sample RMSE, and Leave-One-Out (or K-fold)
cross-validation RMSE so the simplest model that explains the data wins.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple


def _mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _std(xs: List[float], mu: Optional[float] = None) -> float:
    if len(xs) < 2:
        return 0.0
    m = _mean(xs) if mu is None else mu
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def _solve_linear(mat: List[List[float]], rhs: List[float]) -> Optional[List[float]]:
    """Gaussian elimination with partial pivoting for small dense systems."""
    n = len(rhs)
    a = [row[:] + [rhs[i]] for i, row in enumerate(mat)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) < 1e-12:
            return None
        if pivot != col:
            a[col], a[pivot] = a[pivot], a[col]
        div = a[col][col]
        for j in range(col, n + 1):
            a[col][j] /= div
        for r in range(n):
            if r == col:
                continue
            factor = a[r][col]
            for j in range(col, n + 1):
                a[r][j] -= factor * a[col][j]
    return [a[i][n] for i in range(n)]


def _ols_design(design: List[List[float]], y: List[float]) -> Optional[List[float]]:
    """Solve normal equations (X^T X) b = X^T y with tiny ridge guard."""
    if not design or not y or len(design) != len(y):
        return None
    p = len(design[0])
    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p
    for row, yi in zip(design, y):
        for j in range(p):
            rj = row[j]
            xty[j] += rj * yi
            for k in range(p):
                xtx[j][k] += rj * row[k]
    for j in range(p):
        xtx[j][j] += 1e-9
    return _solve_linear(xtx, xty)


def _rmse(y_true: List[float], y_pred: List[float]) -> float:
    if not y_true:
        return 0.0
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(y_true, y_pred)) / len(y_true))


def _r2(y_true: List[float], y_pred: List[float]) -> float:
    if len(y_true) < 2:
        return 0.0
    m = _mean(y_true)
    ss_tot = sum((a - m) ** 2 for a in y_true)
    if ss_tot < 1e-9:
        return 0.0
    ss_res = sum((a - b) ** 2 for a, b in zip(y_true, y_pred))
    return 1.0 - ss_res / ss_tot


def _aic_bic(n: int, k: int, rss: float) -> Tuple[float, float]:
    """Compute Gaussian AIC and BIC given sample count n, param count k, and RSS."""
    if n <= k + 1 or rss <= 0:
        return float("inf"), float("inf")
    sigma2 = max(rss / n, 1e-9)
    log_term = n * math.log(sigma2)
    aic = log_term + 2 * k
    bic = log_term + k * math.log(n)
    return aic, bic


def _kfold_rmse(
    xs: List[float],
    ys: List[float],
    ts: List[float],
    fit_predict_fn,
    folds: int = 5,
) -> float:
    """Deterministic interleaved K-fold CV RMSE (immune to time-ordering bias)."""
    n = len(xs)
    if n < folds * 2:
        folds = max(2, min(folds, n // 2))
    if n < 4:
        return 0.0
    sq_err = 0.0
    count = 0
    for f in range(folds):
        tr_x, tr_y, tr_t = [], [], []
        te_x, te_y, te_t = [], [], []
        for i in range(n):
            if i % folds == f:
                te_x.append(xs[i])
                te_y.append(ys[i])
                te_t.append(ts[i])
            else:
                tr_x.append(xs[i])
                tr_y.append(ys[i])
                tr_t.append(ts[i])
        preds = fit_predict_fn(tr_x, tr_y, tr_t, te_x, te_t)
        if preds is None:
            continue
        for yt, yp in zip(te_y, preds):
            sq_err += (yt - yp) ** 2
            count += 1
    return math.sqrt(sq_err / count) if count else 0.0


def find_optimal_lag(
    times: List[float],
    primary: List[float],
    secondary: List[float],
    max_lag_s: int = 8,
) -> Dict[str, Any]:
    """Find integer-second lag maximizing normalized cross-correlation on first differences.

    Differencing removes low-frequency drift so lag reflects true event timing.
    Positive lag means secondary trails primary by +lag seconds.
    """
    if len(times) < 20:
        return {"best_lag_s": 0, "best_corr": 0.0, "spectrum": []}

    # Build uniform 1s bins of active values.
    t0 = times[0]
    p_map: Dict[int, List[float]] = {}
    s_map: Dict[int, List[float]] = {}
    for t, p, s in zip(times, primary, secondary):
        b = int(round(t - t0))
        p_map.setdefault(b, []).append(p)
        s_map.setdefault(b, []).append(s)

    bins = sorted(set(p_map.keys()) | set(s_map.keys()))
    if len(bins) < 20:
        return {"best_lag_s": 0, "best_corr": 0.0, "spectrum": []}

    max_b = bins[-1]
    p_arr: List[Optional[float]] = [None] * (max_b + 1)
    s_arr: List[Optional[float]] = [None] * (max_b + 1)
    for b in bins:
        if b in p_map:
            p_arr[b] = _mean(p_map[b])
        if b in s_map:
            s_arr[b] = _mean(s_map[b])

    def corr_for_lag(lag: int) -> Tuple[float, int]:
        dp, ds = [], []
        for i in range(1, max_b + 1):
            j = i + lag
            if j < 1 or j > max_b:
                continue
            p0, p1 = p_arr[i - 1], p_arr[i]
            s0, s1 = s_arr[j - 1], s_arr[j]
            if None in (p0, p1, s0, s1):
                continue
            dp.append(p1 - p0)
            ds.append(s1 - s0)
        if len(dp) < 12:
            return 0.0, len(dp)
        mp, ms = _mean(dp), _mean(ds)
        num = sum((a - mp) * (b - ms) for a, b in zip(dp, ds))
        den_p = math.sqrt(sum((a - mp) ** 2 for a in dp))
        den_s = math.sqrt(sum((b - ms) ** 2 for b in ds))
        if den_p < 1e-6 or den_s < 1e-6:
            return 0.0, len(dp)
        return num / (den_p * den_s), len(dp)

    spectrum = []
    best_lag = 0
    best_corr = -2.0
    for lag in range(-max_lag_s, max_lag_s + 1):
        c, pairs = corr_for_lag(lag)
        spectrum.append({"lag_s": lag, "corr": round(c, 4), "pairs": pairs})
        if c > best_corr and pairs >= 12:
            best_corr = c
            best_lag = lag

    if best_corr < 0.05:
        best_lag = 0
    return {
        "best_lag_s": best_lag,
        "best_corr": round(max(0.0, best_corr), 4),
        "spectrum": spectrum,
    }


def apply_lag_alignment(
    times: List[float],
    primary: List[float],
    secondary: List[float],
    lag_s: int,
) -> Tuple[List[float], List[float], List[float]]:
    """Shift secondary backwards by lag_s seconds using nearest 1s bucket matching."""
    if lag_s == 0 or not times:
        return times, primary, secondary
    t0 = times[0]
    p_map: Dict[int, List[float]] = {}
    s_map: Dict[int, List[float]] = {}
    for t, p, s in zip(times, primary, secondary):
        b = int(round(t - t0))
        p_map.setdefault(b, []).append(p)
        s_map.setdefault(b, []).append(s)
    at, ap, as_ = [], [], []
    for b in sorted(p_map.keys()):
        sb = b + lag_s
        if sb in s_map:
            at.append(float(b))
            ap.append(_mean(p_map[b]))
            as_.append(_mean(s_map[sb]))
    if len(at) < 12:
        return times, primary, secondary
    return at, ap, as_


def bin_pairs(
    times: List[float],
    primary: List[float],
    secondary: List[float],
    window_s: float = 10.0,
    min_per_bin: int = 2,
) -> Tuple[List[float], List[float], List[float]]:
    """Group paired samples into fixed time windows to reduce pedal stroke jitter."""
    if not times:
        return [], [], []
    t0 = times[0]
    buckets: Dict[int, Tuple[List[float], List[float], List[float]]] = {}
    for t, p, s in zip(times, primary, secondary):
        idx = int(math.floor((t - t0) / window_s))
        if idx not in buckets:
            buckets[idx] = ([], [], [])
        buckets[idx][0].append(t - t0)
        buckets[idx][1].append(p)
        buckets[idx][2].append(s)
    bt, bp, bs = [], [], []
    for idx in sorted(buckets.keys()):
        ts_b, ps_b, ss_b = buckets[idx]
        if len(ps_b) < min_per_bin:
            continue
        bt.append(round(_mean(ts_b), 2))
        bp.append(round(_mean(ps_b), 2))
        bs.append(round(_mean(ss_b), 2))
    if len(bt) < 6:
        return list(times), list(primary), list(secondary)
    return bt, bp, bs


def detect_artifacts(times: List[float], primary: List[float], secondary: List[float]) -> Dict[str, Any]:
    """Flag flatlined/frozen feeds, sudden step jumps, and narrow-band ERG masking."""
    n = len(primary)
    if n < 10:
        return {"flags": ["insufficient_samples"], "frozen_frac_secondary": 0.0, "step_jumps": 0}

    flags: List[str] = []
    # Frozen secondary: consecutive identical readings lasting >= 5 samples
    flat_s = 0
    run_len = 1
    for i in range(1, n):
        if abs(secondary[i] - secondary[i - 1]) < 0.05:
            run_len += 1
        else:
            if run_len >= 5:
                flat_s += run_len
            run_len = 1
    if run_len >= 5:
        flat_s += run_len
    frozen_frac = flat_s / n
    if frozen_frac > 0.15:
        flags.append("secondary_frozen_feed")

    # Step jumps in delta (possible brake-factor write mid-run or dropout glitch)
    deltas = [s - p for p, s in zip(primary, secondary)]
    d_std = _std(deltas)
    step_jumps = 0
    if d_std > 2.0:
        for i in range(1, n):
            if abs(deltas[i] - deltas[i - 1]) > max(35.0, 3.8 * d_std):
                step_jumps += 1
    if step_jumps >= 3:
        flags.append("abrupt_delta_jumps")

    # ERG masking: primary spread extremely narrow
    p_std = _std(primary)
    if p_std < 10.0:
        flags.append("narrow_watt_band_or_erg")

    # Coverage gap above 250W (classic reason single brake factor fails in races)
    if max(primary) < 250.0:
        flags.append("missing_high_watt_range")

    return {
        "flags": flags,
        "frozen_frac_secondary": round(frozen_frac, 3),
        "step_jumps": step_jumps,
        "primary_std_w": round(p_std, 1),
        "delta_std_w": round(d_std, 1),
    }


def _fit_m0(xs: List[float], ys: List[float]) -> Optional[float]:
    den = sum(x * x for x in xs)
    if den < 1e-9:
        return None
    return sum(x * y for x, y in zip(xs, ys)) / den


def _fit_m1(xs: List[float], ys: List[float]) -> Optional[Tuple[float, float]]:
    sol = _ols_design([[1.0, x] for x in xs], ys)
    return (sol[0], sol[1]) if sol else None


def _fit_m2(xs: List[float], ys: List[float], knee_grid: Optional[List[float]] = None) -> Optional[Tuple[float, float, float, float]]:
    """Continuous hinge regression: y = a + s1*x + d_s*max(0, x-k)."""
    if len(xs) < 12:
        return None
    lo, hi = min(xs), max(xs)
    if hi - lo < 40.0:
        return None
    if knee_grid is None:
        step = max(10.0, (hi - lo) / 14.0)
        knee_grid = [lo + 15.0 + i * step for i in range(1, 13) if lo + 15.0 + i * step < hi - 15.0]
    best = None
    best_rss = float("inf")
    for k in knee_grid:
        design = [[1.0, x, max(0.0, x - k)] for x in xs]
        sol = _ols_design(design, ys)
        if sol is None:
            continue
        a, s1, ds = sol
        preds = [a + s1 * x + ds * max(0.0, x - k) for x in xs]
        rss = sum((yt - yp) ** 2 for yt, yp in zip(ys, preds))
        if rss < best_rss:
            best_rss = rss
            best = (a, s1, s1 + ds, k)
    return best


def _fit_m3(xs: List[float], ys: List[float], ts: List[float]) -> Optional[Tuple[float, float, float]]:
    t_mins = [t / 60.0 for t in ts]
    if _std(t_mins) < 0.15:
        return None
    sol = _ols_design([[1.0, x, tm] for x, tm in zip(xs, t_mins)], ys)
    return (sol[0], sol[1], sol[2]) if sol else None


def analyze_dual_power(
    times: List[float],
    primary: List[float],
    secondary: List[float],
    window_s: float = 10.0,
) -> Dict[str, Any]:
    """Run complete dual-source forensics: lag recovery, binning, 4-model shootout, bands."""
    if len(primary) < 12:
        return {"ok": False, "error": "Need at least 12 paired active samples"}

    artifacts = detect_artifacts(times, primary, secondary)
    lag_info = find_optimal_lag(times, primary, secondary, max_lag_s=8)
    at, ap, as_ = apply_lag_alignment(times, primary, secondary, lag_info["best_lag_s"])
    bt, bx, by = bin_pairs(at, ap, as_, window_s=window_s)

    n = len(bx)
    models: List[Dict[str, Any]] = []

    # M0: Pure ratio (what a single brake factor assumes)
    s0 = _fit_m0(bx, by)
    if s0 is not None:
        pred0 = [s0 * x for x in bx]
        rss0 = sum((yt - yp) ** 2 for yt, yp in zip(by, pred0))
        aic0, bic0 = _aic_bic(n, 1, rss0)
        cv0 = _kfold_rmse(bx, by, bt, lambda tx, ty, _tt, ex, _et: ([(_fit_m0(tx, ty) or 1.0) * x for x in ex]))
        models.append({
            "id": "M0",
            "name": "Pure Ratio (Brake Factor Only)",
            "equation": f"CORE = {s0:.4f} * Pedal",
            "params": {"slope": round(s0, 4)},
            "k": 1,
            "rmse_w": round(_rmse(by, pred0), 2),
            "cv_rmse_w": round(cv0, 2),
            "r2": round(_r2(by, pred0), 4),
            "aic": round(aic0, 1),
            "bic": round(bic0, 1),
            "predictions": [round(p, 2) for p in pred0],
            "residuals": [round(yt - yp, 2) for yt, yp in zip(by, pred0)],
        })

    # M1: Affine (fixed offset + slope)
    m1 = _fit_m1(bx, by)
    if m1 is not None:
        a1, s1 = m1
        pred1 = [a1 + s1 * x for x in bx]
        rss1 = sum((yt - yp) ** 2 for yt, yp in zip(by, pred1))
        aic1, bic1 = _aic_bic(n, 2, rss1)

        def cv_m1(tx, ty, _tt, ex, _et):
            fit = _fit_m1(tx, ty)
            return [fit[0] + fit[1] * x for x in ex] if fit else None

        cv1 = _kfold_rmse(bx, by, bt, cv_m1)
        models.append({
            "id": "M1",
            "name": "Affine (Offset + Slope)",
            "equation": f"CORE = {a1:+.1f} + {s1:.4f} * Pedal",
            "params": {"offset_w": round(a1, 2), "slope": round(s1, 4)},
            "k": 2,
            "rmse_w": round(_rmse(by, pred1), 2),
            "cv_rmse_w": round(cv1, 2),
            "r2": round(_r2(by, pred1), 4),
            "aic": round(aic1, 1),
            "bic": round(bic1, 1),
            "predictions": [round(p, 2) for p in pred1],
            "residuals": [round(yt - yp, 2) for yt, yp in zip(by, pred1)],
        })

    # M2: Piecewise knee (hinge at transition watt level)
    m2 = _fit_m2(bx, by)
    if m2 is not None:
        a2, sl2, sh2, knee = m2
        pred2 = [a2 + sl2 * x + (sh2 - sl2) * max(0.0, x - knee) for x in bx]
        rss2 = sum((yt - yp) ** 2 for yt, yp in zip(by, pred2))
        aic2, bic2 = _aic_bic(n, 4, rss2)

        def cv_m2(tx, ty, _tt, ex, _et):
            fit = _fit_m2(tx, ty, knee_grid=[knee])
            if not fit:
                return None
            fa, fsl, fsh, fk = fit
            return [fa + fsl * x + (fsh - fsl) * max(0.0, x - fk) for x in ex]

        cv2 = _kfold_rmse(bx, by, bt, cv_m2)
        models.append({
            "id": "M2",
            "name": "Piecewise Knee (2-Slope Hinge)",
            "equation": f"CORE = {a2:+.1f} + {sl2:.3f}*P (<= {knee:.0f}W), slope {sh2:.3f} above",
            "params": {
                "offset_w": round(a2, 2),
                "slope_low": round(sl2, 4),
                "slope_high": round(sh2, 4),
                "knee_w": round(knee, 1),
            },
            "k": 4,
            "rmse_w": round(_rmse(by, pred2), 2),
            "cv_rmse_w": round(cv2, 2),
            "r2": round(_r2(by, pred2), 4),
            "aic": round(aic2, 1),
            "bic": round(bic2, 1),
            "predictions": [round(p, 2) for p in pred2],
            "residuals": [round(yt - yp, 2) for yt, yp in zip(by, pred2)],
        })

    # M3: Thermal / time drift (affine + watts per minute)
    m3 = _fit_m3(bx, by, bt)
    if m3 is not None:
        a3, s3, d3 = m3
        pred3 = [a3 + s3 * x + d3 * (t / 60.0) for x, t in zip(bx, bt)]
        rss3 = sum((yt - yp) ** 2 for yt, yp in zip(by, pred3))
        aic3, bic3 = _aic_bic(n, 3, rss3)

        def cv_m3(tx, ty, tt, ex, et):
            fit = _fit_m3(tx, ty, tt)
            if not fit:
                return None
            fa, fs, fd = fit
            return [fa + fs * x + fd * (t / 60.0) for x, t in zip(ex, et)]

        cv3 = _kfold_rmse(bx, by, bt, cv_m3)
        models.append({
            "id": "M3",
            "name": "Thermal Drift (Affine + Time)",
            "equation": f"CORE = {a3:+.1f} + {s3:.4f}*P {d3:+.2f}*min",
            "params": {"offset_w": round(a3, 2), "slope": round(s3, 4), "drift_w_per_min": round(d3, 3)},
            "k": 3,
            "rmse_w": round(_rmse(by, pred3), 2),
            "cv_rmse_w": round(cv3, 2),
            "r2": round(_r2(by, pred3), 4),
            "aic": round(aic3, 1),
            "bic": round(bic3, 1),
            "predictions": [round(p, 2) for p in pred3],
            "residuals": [round(yt - yp, 2) for yt, yp in zip(by, pred3)],
        })

    winner = min(models, key=lambda m: m["bic"]) if models else None
    # Practical parsimony guard: if M1/M2/M3 barely improve RMSE over M0 (<0.4 W)
    # and the offset is tiny (<3 W), prefer the simpler pure-ratio model M0.
    m0_model = next((m for m in models if m["id"] == "M0"), None)
    if winner and m0_model and winner["id"] == "M1":
        if abs(winner["params"].get("offset_w", 99.0)) < 3.0 and (m0_model["rmse_w"] - winner["rmse_w"]) < 0.5:
            winner = m0_model

    # Band summary & missing-range diagnosis for guided .zwo generation
    band_defs = [
        ("Recovery", 80, 140),
        ("Endurance", 140, 185),
        ("Tempo", 185, 230),
        ("Threshold", 230, 285),
        ("VO2", 285, 360),
    ]
    bands = []
    missing_targets = []
    for name, lo, hi in band_defs:
        pts = [(p, s) for p, s in zip(bx, by) if lo <= p < hi]
        if pts:
            mp = _mean([a for a, _ in pts])
            ms = _mean([b for _, b in pts])
            d = ms - mp
            pct = (d / mp * 100.0) if mp > 0 else 0.0
            bands.append({
                "band": name,
                "lo": lo,
                "hi": hi,
                "count": len(pts),
                "pedal_w": round(mp, 1),
                "core_w": round(ms, 1),
                "delta_w": round(d, 1),
                "delta_pct": round(pct, 2),
                "coverage_ok": len(pts) >= 4,
            })
            if len(pts) < 4:
                missing_targets.append(round((lo + hi) / 2.0))
        else:
            bands.append({
                "band": name,
                "lo": lo,
                "hi": hi,
                "count": 0,
                "pedal_w": None,
                "core_w": None,
                "delta_w": None,
                "delta_pct": None,
                "coverage_ok": False,
            })
            missing_targets.append(round((lo + hi) / 2.0))

    # Linearization trap warning: how much error a single slope calibrated at 200W
    # creates at 120W, 200W, 300W, and 380W under the affine M1 reality.
    trap_table = []
    if m1 is not None:
        a1, s1 = m1
        # If someone tuned slope at 200W so y_pred(200) == 200:
        naive_mult = 200.0 / max(10.0, a1 + s1 * 200.0)
        for target_w in (120, 160, 200, 250, 300, 350, 400):
            raw_core = a1 + s1 * target_w
            naive_corrected = raw_core * naive_mult
            err = naive_corrected - target_w
            trap_table.append({
                "pedal_w": target_w,
                "raw_core_w": round(raw_core, 1),
                "naive_slope_w": round(naive_corrected, 1),
                "error_w": round(err, 1),
                "error_pct": round(err / target_w * 100.0, 2),
            })

    # Plain-language diagnostic verdict grounded in r/cycling metrology wisdom
    verdict = "Insufficient data for calibration diagnosis."
    if winner:
        if winner["id"] == "M1" and abs(winner["params"]["offset_w"]) >= 12:
            verdict = (
                f"Affine offset dominates ({winner['params']['offset_w']:+.1f} W fixed offset, "
                f"{winner['params']['slope']:.3f}x slope). A single brake factor cannot flatten the full curve."
            )
        elif winner["id"] == "M3" and abs(winner["params"]["drift_w_per_min"]) >= 0.4:
            verdict = (
                f"Thermal/time drift detected ({winner['params']['drift_w_per_min']:+.2f} W/min). "
                "Warm the trainer 10-15 min before spindown or comparing."
            )
        elif winner["id"] == "M2":
            verdict = (
                f"Non-linear hinge detected near {winner['params']['knee_w']:.0f} W "
                f"(slope {winner['params']['slope_low']:.3f} -> {winner['params']['slope_high']:.3f})."
            )
        elif winner["id"] == "M0":
            verdict = f"Pure multiplicative scaling fits best ({winner['params']['slope']:.4f}x). A single factor write is well-suited."
        else:
            verdict = f"Winning model: {winner['name']} (BIC {winner['bic']}, CV RMSE {winner['cv_rmse_w']} W)."

    overall_p = _mean(ap)
    overall_s = _mean(as_)
    return {
        "ok": True,
        "window_s": window_s,
        "raw_pairs": len(primary),
        "binned_pairs": n,
        "lag": lag_info,
        "artifacts": artifacts,
        "mean_pedal_w": round(overall_p, 1),
        "mean_core_w": round(overall_s, 1),
        "mean_delta_w": round(overall_s - overall_p, 1),
        "mean_delta_pct": round((overall_s - overall_p) / overall_p * 100.0, 2) if overall_p > 0 else 0.0,
        "models": models,
        "winner_id": winner["id"] if winner else None,
        "verdict": verdict,
        "bands": bands,
        "recommended_targets_w": missing_targets or [140, 200, 260, 310],
        "linearization_trap": trap_table,
        "points": [
            {"t": round(t, 1), "pedal_w": round(x, 1), "core_w": round(y, 1), "delta_w": round(y - x, 1)}
            for t, x, y in zip(bt, bx, by)
        ],
    }
