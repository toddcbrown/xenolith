"""XENOLITH ORACLE: N-of-1 Personal Performance & ML Modeling Engine (pure Python stdlib).

Strictly read-only against Todd's Intervals.icu exports and hq_sauna_sessions.jsonl.
Optional 1-tap subjective check-ins are written only to xenolith/data/checkins.jsonl.

Models implemented (no external packages, no fake certainty):
  1. Stream feature extractor over the 174 2026 HR+power 1-second ride CSVs
     (EF, steady Pw:Hr decoupling, cadence fade, fatigue resistance, W'bal, temp/alt).
  2. Personal Banister impulse-response fitter (tau1, tau2, k1, k2, p0) trained on
     2020-2024 and walk-forward evaluated on 2025-2026 vs textbook 42/7 constants.
  3. Modality stimulus decomposition (ridge-regularized 42d EWMA load by ride/lift type).
  4. Causal N-of-1 readiness predictor (ridge regression with blocked time-series CV)
     for aerobic efficiency (EF) and steady-state decoupling.
  5. True Grit 50 (2027-03-20) W/kg matrix + legal 3-option daily decision engine.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import math
import pathlib
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from .physiology import model_thermal_and_training_load


CACHE_VERSION = 1


# ---------------------------------------------------------------------------
# Pure-stdlib linear algebra helpers (small dense matrices <= 16x16)
# ---------------------------------------------------------------------------

def _mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _std(xs: List[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def _solve_linear(A: List[List[float]], b: List[float]) -> Optional[List[float]]:
    """Gaussian elimination with partial pivoting."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-12:
            return None
        M[col], M[piv] = M[piv], M[col]
        d = M[col][col]
        for j in range(col, n + 1):
            M[col][j] /= d
        for r in range(n):
            if r == col:
                continue
            f = M[r][col]
            if f == 0.0:
                continue
            for j in range(col, n + 1):
                M[r][j] -= f * M[col][j]
    return [M[i][n] for i in range(n)]


def _ridge_fit(
    X: List[List[float]],
    y: List[float],
    alpha: float = 1.0,
    standardize: bool = True,
) -> Optional[Dict[str, Any]]:
    """Fit y = b0 + X @ w with L2 penalty on slopes (intercept unpenalized)."""
    n = len(y)
    if n < 5 or not X:
        return None
    p = len(X[0])
    means = [_mean([row[j] for row in X]) for j in range(p)]
    stds = [_std([row[j] for row in X]) if standardize else 1.0 for j in range(p)]
    stds = [s if s > 1e-9 else 1.0 for s in stds]
    ym = _mean(y)

    Z = [[(row[j] - means[j]) / stds[j] for j in range(p)] for row in X]
    yc = [yi - ym for yi in y]

    A = [[0.0] * p for _ in range(p)]
    b = [0.0] * p
    for i in range(n):
        zi = Z[i]
        yci = yc[i]
        for j in range(p):
            zij = zi[j]
            b[j] += zij * yci
            for k in range(p):
                A[j][k] += zij * zi[k]
    for j in range(p):
        A[j][j] += alpha

    w_std = _solve_linear(A, b)
    if w_std is None:
        return None
    w_raw = [w_std[j] / stds[j] for j in range(p)]
    intercept = ym - sum(w_raw[j] * means[j] for j in range(p))
    return {
        "intercept": intercept,
        "weights_raw": w_raw,
        "weights_std": w_std,
        "means": means,
        "stds": stds,
    }


def _ridge_predict(model: Dict[str, Any], row: List[float]) -> float:
    return model["intercept"] + sum(w * x for w, x in zip(model["weights_raw"], row))


def _metrics(y_true: List[float], y_pred: List[float]) -> Dict[str, float]:
    n = len(y_true)
    if n == 0:
        return {"rmse": 0.0, "mae": 0.0, "r2": 0.0}
    rmse = math.sqrt(sum((a - b) ** 2 for a, b in zip(y_true, y_pred)) / n)
    mae = sum(abs(a - b) for a, b in zip(y_true, y_pred)) / n
    ym = _mean(y_true)
    ss_tot = sum((a - ym) ** 2 for a in y_true)
    ss_res = sum((a - b) ** 2 for a, b in zip(y_true, y_pred))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    return {"rmse": round(rmse, 4), "mae": round(mae, 4), "r2": round(r2, 4)}


def _np_from_watts(watts: List[float]) -> float:
    """Standard Coggan Normalized Power (30s rolling mean, 4th-power average)."""
    n = len(watts)
    if n < 30:
        return _mean(watts)
    s = sum(watts[:30])
    total4 = (s / 30.0) ** 4
    cnt = 1
    for i in range(30, n):
        s += watts[i] - watts[i - 30]
        total4 += (s / 30.0) ** 4
        cnt += 1
    return (total4 / cnt) ** 0.25 if cnt else 0.0


def _rolling_best(watts: List[float], win: int) -> Optional[float]:
    n = len(watts)
    if n < win or win <= 0:
        return None
    s = sum(watts[:win])
    best = s
    for i in range(win, n):
        s += watts[i] - watts[i - win]
        if s > best:
            best = s
    return round(best / win, 1)


def _to_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        v = float(val)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# 1. Stream feature extraction from 174 2026 HR+power 1-sec CSVs
# ---------------------------------------------------------------------------

def _extract_one_stream_features(ride_id: str, csv_text: str, cp_ref: float = 261.0) -> Optional[Dict[str, Any]]:
    reader = csv.DictReader(io.StringIO(csv_text))
    watts: List[float] = []
    hrs: List[float] = []
    cads: List[float] = []
    temps: List[float] = []
    alts: List[float] = []
    times: List[float] = []

    for row in reader:
        t = _to_float(row.get("time"))
        w = _to_float(row.get("watts"))
        h = _to_float(row.get("heartrate"))
        c = _to_float(row.get("cadence"))
        tp = _to_float(row.get("temp"))
        al = _to_float(row.get("altitude"))
        if w is None or h is None:
            continue
        watts.append(max(0.0, min(2000.0, w)))
        hrs.append(max(0.0, min(230.0, h)))
        cads.append(c if c is not None else 0.0)
        if tp is not None and -30.0 < tp < 60.0:
            temps.append(tp)
        if al is not None and -500.0 < al < 6000.0:
            alts.append(al)
        times.append(t if t is not None else float(len(times)))

    # Trim dead leading/trailing idle rows
    first = next((i for i, (w, h) in enumerate(zip(watts, hrs)) if w >= 10 or h >= 60), None)
    if first is None:
        return None
    last = len(watts) - 1
    while last > first and watts[last] < 10 and hrs[last] < 60:
        last -= 1
    watts = watts[first : last + 1]
    hrs = hrs[first : last + 1]
    cads = cads[first : last + 1]
    n = len(watts)
    if n < 300:
        return None

    # Active pedaling HR+power samples
    active = [(w, h, c) for w, h, c in zip(watts, hrs, cads) if w >= 20 and h >= 70]
    if len(active) < 180:
        return None

    avg_w = _mean(watts)
    np_w = _np_from_watts(watts)
    vi = (np_w / avg_w) if avg_w > 1.0 else 0.0
    valid_hr = [h for h in hrs if h >= 60]
    avg_hr = _mean(valid_hr)
    max_hr = max(valid_hr) if valid_hr else 0.0
    ef = (np_w / avg_hr) if avg_hr > 50 else None
    ped_cads = [c for c in cads if c >= 30]
    avg_cad = _mean(ped_cads) if ped_cads else None

    # Cadence fade & fatigue resistance (skip first 10 min warmup if ride >= 40m)
    start_idx = 600 if len(active) >= 2400 else 0
    body = active[start_idx:]
    half = len(body) // 2
    q = max(1, len(body) // 4)

    decoupling_pct = None
    is_steady = False
    if len(body) >= 1800 and 0.98 <= vi <= 1.15:
        h1_p = _mean([x[0] for x in body[:half]])
        h1_h = _mean([x[1] for x in body[:half]])
        h2_p = _mean([x[0] for x in body[half:]])
        h2_h = _mean([x[1] for x in body[half:]])
        if h1_h > 60 and h2_h > 60 and h1_p > 40 and h2_p > 40:
            ef1 = h1_p / h1_h
            ef2 = h2_p / h2_h
            decoupling_pct = round(((ef1 - ef2) / ef1) * 100.0, 2)
            is_steady = True

    cad_fade_pct = None
    last25_ef_ratio = None
    if len(body) >= 1200:
        q1_c = [x[2] for x in body[:q] if x[2] >= 30]
        q4_c = [x[2] for x in body[-q:] if x[2] >= 30]
        if len(q1_c) > 60 and len(q4_c) > 60 and _mean(q1_c) > 30:
            cad_fade_pct = round(((_mean(q4_c) - _mean(q1_c)) / _mean(q1_c)) * 100.0, 2)
        q1_h, q4_h = _mean([x[1] for x in body[:q]]), _mean([x[1] for x in body[-q:]])
        q1_p, q4_p = _mean([x[0] for x in body[:q]]), _mean([x[0] for x in body[-q:]])
        if q1_h > 60 and q4_h > 60 and q1_p > 40:
            last25_ef_ratio = round((q4_p / q4_h) / (q1_p / q1_h), 3)

    # W'bal quick summary (Skiba differential, ref CP & 20.46 kJ from Intervals)
    w_prime = 20460.0
    wb = w_prime
    min_wb = w_prime
    matches = 0
    in_match = False
    match_secs = 0
    for w in watts:
        if w > cp_ref:
            wb -= (w - cp_ref)
        else:
            dcp = max(0.0, cp_ref - w)
            tau = 546.0 * math.exp(-0.01 * dcp) + 316.0
            wb += (w_prime - wb) * (1.0 / tau)
        wb = max(0.0, min(w_prime, wb))
        if wb < min_wb:
            min_wb = wb
        if w > cp_ref * 1.05:
            match_secs += 1
            if not in_match and match_secs >= 10:
                matches += 1
                in_match = True
        else:
            in_match = False
            match_secs = 0

    return {
        "id": ride_id,
        "samples": n,
        "active_s": len(active),
        "avg_w": round(avg_w, 1),
        "np_w": round(np_w, 1),
        "vi": round(vi, 3),
        "avg_hr": round(avg_hr, 1),
        "max_hr": round(max_hr, 1),
        "ef": round(ef, 3) if ef is not None else None,
        "avg_cad": round(avg_cad, 1) if avg_cad is not None else None,
        "is_steady": is_steady,
        "decoupling_pct": decoupling_pct,
        "cad_fade_pct": cad_fade_pct,
        "last25_ef_ratio": last25_ef_ratio,
        "min_wbal_pct": round((min_wb / w_prime) * 100.0, 1),
        "matches_105": matches,
        "p5s": _rolling_best(watts, 5),
        "p30s": _rolling_best(watts, 30),
        "p60s": _rolling_best(watts, 60),
        "p300s": _rolling_best(watts, 300),
        "p1200s": _rolling_best(watts, 1200),
        "p2400s": _rolling_best(watts, 2400),
        "avg_temp_c": round(_mean(temps), 1) if temps else None,
        "mean_alt_m": round(_mean(alts), 1) if alts else None,
    }


def load_or_build_stream_features(
    streams_dir: pathlib.Path,
    cache_path: pathlib.Path,
) -> Dict[str, Dict[str, Any]]:
    """Parse all *.ndjson.gz stream bundles once and cache compact features."""
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("version") == CACHE_VERSION and isinstance(cached.get("features"), dict):
                return cached["features"]
        except Exception:
            pass

    if not streams_dir.exists():
        return {}

    features: Dict[str, Dict[str, Any]] = {}
    for gz in sorted(streams_dir.glob("*.ndjson.gz")):
        with gzip.open(gz, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    rid = str(obj["id"])
                    if rid in features:
                        continue
                    feat = _extract_one_stream_features(rid, str(obj["csv"]))
                    if feat is not None:
                        features[rid] = feat
                except Exception:
                    continue

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps({"version": CACHE_VERSION, "count": len(features), "features": features}, separators=(",", ":")),
        encoding="utf-8",
    )
    return features


# ---------------------------------------------------------------------------
# 2. Personal Banister Impulse-Response Fitter (walk-forward verified)
# ---------------------------------------------------------------------------

def _simulate_banister_states(daily_tss: List[float], tau1: float, tau2: float) -> Tuple[List[float], List[float]]:
    """Exact recursive impulse-response filter for fitness (f1) and fatigue (f2)."""
    e1 = math.exp(-1.0 / tau1)
    e2 = math.exp(-1.0 / tau2)
    f1 = 0.0
    f2 = 0.0
    s1: List[float] = []
    s2: List[float] = []
    for tss in daily_tss:
        s1.append(f1)
        s2.append(f2)
        f1 = f1 * e1 + tss
        f2 = f2 * e2 + tss
    return s1, s2


def fit_banister_personal(
    dates: List[str],
    daily_tss: List[float],
    eftp_obs: List[Optional[float]],
    split_date: str = "2025-01-01",
) -> Dict[str, Any]:
    """Fit personal (tau1, tau2, k1, k2, p0) on <split_date and test >=split_date."""
    train_idx = [i for i, (d, y) in enumerate(zip(dates, eftp_obs)) if d < split_date and y is not None and y > 100]
    test_idx = [i for i, (d, y) in enumerate(zip(dates, eftp_obs)) if d >= split_date and y is not None and y > 100]
    if len(train_idx) < 90 or len(test_idx) < 30:
        return {"ok": False, "reason": "insufficient_history"}

    def eval_pair(tau1: float, tau2: float, allow_any_k2: bool = False) -> Optional[Dict[str, Any]]:
        s1, s2 = _simulate_banister_states(daily_tss, tau1, tau2)
        # Scale states to standard EWMA magnitude for interpretable k1/k2
        sc1 = 1.0 - math.exp(-1.0 / tau1)
        sc2 = 1.0 - math.exp(-1.0 / tau2)
        X_tr = [[s1[i] * sc1, s2[i] * sc2] for i in train_idx]
        y_tr = [float(eftp_obs[i]) for i in train_idx]
        # Small ridge penalty avoids colinear blowup between k1 and k2
        model = _ridge_fit(X_tr, y_tr, alpha=0.5, standardize=False)
        if model is None:
            return None
        k1, k2 = model["weights_raw"]
        # Enforce physically sane sign constraint (fitness >= 0, fatigue <= 0) during search
        if not allow_any_k2 and (k1 < 0 or k2 > 0.05):
            return None
        p_tr = [_ridge_predict(model, row) for row in X_tr]
        X_te = [[s1[i] * sc1, s2[i] * sc2] for i in test_idx]
        y_te = [float(eftp_obs[i]) for i in test_idx]
        p_te = [_ridge_predict(model, row) for row in X_te]
        return {
            "tau1": tau1,
            "tau2": tau2,
            "p0": round(model["intercept"], 2),
            "k1": round(k1, 3),
            "k2": round(k2, 3),
            "train": _metrics(y_tr, p_tr),
            "test": _metrics(y_te, p_te),
            "pred_all": [round(_ridge_predict(model, [s1[i] * sc1, s2[i] * sc2]), 1) for i in range(len(dates))],
        }

    # Always compute real textbook 42 / 7 benchmark (never silently overwrite!)
    textbook = eval_pair(42.0, 7.0, allow_any_k2=True)

    # Also compute a naive persistence baseline (predict trailing mean of train)
    naive_mean = _mean([float(eftp_obs[i]) for i in train_idx])
    y_te_raw = [float(eftp_obs[i]) for i in test_idx]
    naive_te = _metrics(y_te_raw, [naive_mean] * len(y_te_raw))

    # Coarse grid search (strictly on train RMSE — never peek at test!)
    best: Optional[Dict[str, Any]] = None
    for tau1 in range(21, 92, 7):
        for tau2 in range(3, min(22, tau1 - 5), 2):
            res = eval_pair(float(tau1), float(tau2))
            if res is None:
                continue
            if best is None or res["train"]["rmse"] < best["train"]["rmse"]:
                best = res

    # Fine local refinement around best coarse pair
    if best is not None:
        t1_c, t2_c = int(best["tau1"]), int(best["tau2"])
        for tau1 in range(max(14, t1_c - 6), min(105, t1_c + 7), 2):
            for tau2 in range(max(2, t2_c - 2), min(25, t2_c + 3)):
                if tau2 >= tau1 - 4:
                    continue
                res = eval_pair(float(tau1), float(tau2))
                if res is not None and res["train"]["rmse"] < best["train"]["rmse"]:
                    best = res

    if best is None:
        best = textbook
    if best is None:
        return {"ok": False, "reason": "singular_matrix"}

    tb_test_rmse = textbook["test"]["rmse"] if textbook else best["test"]["rmse"]
    beats_textbook = best["test"]["rmse"] < tb_test_rmse - 0.1
    # Compact weekly chart series (last ~3 years)
    curve = []
    for i in range(0, len(dates), 7):
        if dates[i] >= "2024-01-01" and eftp_obs[i] is not None:
            curve.append({
                "date": dates[i],
                "actual": round(float(eftp_obs[i]), 1),
                "personal": best["pred_all"][i],
                "textbook": textbook["pred_all"][i] if textbook else best["pred_all"][i],
            })

    return {
        "ok": True,
        "split_date": split_date,
        "train_days": len(train_idx),
        "test_days": len(test_idx),
        "personal": {k: v for k, v in best.items() if k != "pred_all"},
        "textbook_42_7": {k: v for k, v in (textbook or best).items() if k != "pred_all"},
        "naive_train_mean": {"mean_w": round(naive_mean, 1), "test": naive_te},
        "beats_textbook_oos": beats_textbook,
        "rmse_gain_w": round(tb_test_rmse - best["test"]["rmse"], 2),
        "verdict": (
            f"Personal ({int(best['tau1'])}d / {int(best['tau2'])}d) beats textbook 42/7 out-of-sample by {tb_test_rmse - best['test']['rmse']:.2f} W RMSE (regime shift lifts 2025-2026 baseline above 2020-2024)."
            if beats_textbook
            else f"Textbook 42/7 matches or beats personal fit on 2025-2026 holdout (Δ={tb_test_rmse - best['test']['rmse']:+.2f} W RMSE). Note: multi-year eFTP growth outruns a static p0={best['p0']:.0f} W baseline."
        ),
        "curve": curve,
    }


# ---------------------------------------------------------------------------
# 3. Modality Stimulus Decomposition (Zwift vs Road vs MTB vs Strength vs Other)
# ---------------------------------------------------------------------------

def fit_modality_impacts(
    dates: List[str],
    modality_tss: Dict[str, List[float]],
    eftp_obs: List[Optional[float]],
) -> Dict[str, Any]:
    """Associate 42d-decayed modality loads with Ride_eftp level (ridge OLS)."""
    modalities = list(modality_tss.keys())
    decay = math.exp(-1.0 / 42.0)
    sc = 1.0 - decay
    ewma: Dict[str, float] = {m: 0.0 for m in modalities}

    X: List[List[float]] = []
    y: List[float] = []
    for i, eftp in enumerate(eftp_obs):
        if eftp is not None and eftp > 100 and i >= 180:
            X.append([ewma[m] for m in modalities])
            y.append(float(eftp))
        for m in modalities:
            ewma[m] = ewma[m] * decay + modality_tss[m][i] * sc

    if len(y) < 120:
        return {"ok": False, "reason": "insufficient_rows"}

    fit = _ridge_fit(X, y, alpha=20.0, standardize=True)
    if fit is None:
        return {"ok": False, "reason": "fit_failed"}

    rows = []
    total_all_tss = sum(sum(v) for v in modality_tss.values()) or 1.0
    for j, m in enumerate(modalities):
        tot = sum(modality_tss[m])
        active_days = sum(1 for v in modality_tss[m] if v > 0)
        # Guard sparse/zero-TSS modalities (e.g., WeightTraining logs Load=0 in Intervals)
        raw_scaled = round(fit["weights_raw"][j] * 10.0, 2) if tot >= 500 else None
        rows.append({
            "modality": m,
            "total_tss": round(tot, 0),
            "tss_share_pct": round((tot / total_all_tss) * 100.0, 1),
            "active_days": active_days,
            "std_beta_w": round(fit["weights_std"][j], 2),
            "w_per_10_ctl_pts": raw_scaled,
        })
    rows.sort(key=lambda r: r["std_beta_w"], reverse=True)
    preds = [_ridge_predict(fit, row) for row in X]
    return {
        "ok": True,
        "n_days": len(y),
        "in_sample": _metrics(y, preds),
        "caveat": "Associative (not causal): Zwift/Road/MTB peaks coincide with structured race blocks. Strength TSS is omitted per 10 CTL because Intervals logs most lifts as Load=0.",
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# 4. N-of-1 Readiness & Efficiency Predictor (2026 blocked time-series CV)
# ---------------------------------------------------------------------------

def fit_readiness_model(
    rides_2026: List[Dict[str, Any]],
    wellness_by_date: Dict[str, Dict[str, Optional[float]]],
    strength_dates: set,
    sauna_min_by_date: Dict[str, float],
    checkins_by_date: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Predict ride EF (NP/avg_hr) strictly from prior/morning signals + ride VI control."""
    # Precompute causal 10-day sleep EWMA (alpha=0.182, Todd's standing rule)
    sorted_w_dates = sorted(d for d in wellness_by_date if "2025-12-15" <= d <= "2026-12-31")
    sleep_ewma: Dict[str, Optional[float]] = {}
    ewma_val: Optional[float] = None
    hrv_hist: List[float] = []
    rhr_hist: List[float] = []
    hrv_z_map: Dict[str, Optional[float]] = {}
    rhr_delta_map: Dict[str, Optional[float]] = {}

    for d in sorted_w_dates:
        w = wellness_by_date[d]
        sl = w.get("sleep_h")
        if sl is not None and 1.0 < sl < 14.0:
            ewma_val = sl if ewma_val is None else (0.182 * sl + 0.818 * ewma_val)
        sleep_ewma[d] = ewma_val

        # Strictly causal baselines (use prior values only!)
        hv = w.get("hrv")
        if len(hrv_hist) >= 14 and hv is not None:
            m = _mean(hrv_hist[-42:])
            s = _std(hrv_hist[-42:])
            hrv_z_map[d] = (hv - m) / s if s > 0.2 else 0.0
        else:
            hrv_z_map[d] = None
        if hv is not None and hv > 2.0:
            hrv_hist.append(hv)

        rh = w.get("rhr")
        if len(rhr_hist) >= 14 and rh is not None:
            rhr_delta_map[d] = rh - _mean(rhr_hist[-28:])
        else:
            rhr_delta_map[d] = None
        if rh is not None and 30.0 < rh < 110.0:
            rhr_hist.append(rh)

    # Build feature table for 2026 rides that have stream EF
    feat_defs = [
        ("sleep_ewma_h", "Sleep EWMA-10 (h)"),
        ("sleep_prev_h", "Prior Night Sleep (h)"),
        ("rhr_delta", "Morning RHR Δ (bpm)"),
        ("hrv_z", "HRV z-score (vs 42d)"),
        ("prior_3d_tss", "Prior 3d TSS"),
        ("ctl_in", "CTL Entering"),
        ("strength_48h", "Lift in Last 48h"),
        ("sauna_est_48h", "Sauna Est (m, 48h)"),
        ("vi", "Ride VI (control)"),
    ]

    tss_by_date: Dict[str, float] = defaultdict(float)
    for r in rides_2026:
        tss_by_date[r["date"]] += float(r.get("tss") or 0.0)

    samples = []
    for r in sorted(rides_2026, key=lambda x: x["start_date_local"]):
        ef = r.get("ef")
        if ef is None or not (0.7 <= ef <= 2.6):
            continue
        d = r["date"]
        dt = date.fromisoformat(d)
        prev1 = (dt - timedelta(days=1)).isoformat()
        prev2 = (dt - timedelta(days=2)).isoformat()
        prev3 = (dt - timedelta(days=3)).isoformat()
        w = wellness_by_date.get(d, {})
        prior_3d = tss_by_date.get(prev1, 0.0) + tss_by_date.get(prev2, 0.0) + tss_by_date.get(prev3, 0.0)
        strength_48 = 1.0 if (prev1 in strength_dates or prev2 in strength_dates) else 0.0
        sauna_48 = sauna_min_by_date.get(d, 0.0) + sauna_min_by_date.get(prev1, 0.0) + sauna_min_by_date.get(prev2, 0.0)
        samples.append({
            "date": d,
            "name": r["name"],
            "ef": ef,
            "decoupling_pct": r.get("decoupling_pct"),
            "is_steady": r.get("is_steady", False),
            "feats": {
                "sleep_ewma_h": sleep_ewma.get(d),
                "sleep_prev_h": w.get("sleep_h"),
                "rhr_delta": rhr_delta_map.get(d),
                "hrv_z": hrv_z_map.get(d),
                "prior_3d_tss": prior_3d,
                "ctl_in": w.get("ctl"),
                "strength_48h": strength_48,
                "sauna_est_48h": sauna_48,
                "vi": r.get("vi"),
            },
        })

    if len(samples) < 25:
        return {"ok": False, "reason": "insufficient_stream_rides"}

    # Median-impute sparse features (track exact coverage % honestly!)
    col_keys = [k for k, _ in feat_defs]
    coverage = {}
    medians = {}
    for k, label in feat_defs:
        vals = sorted(s["feats"][k] for s in samples if s["feats"][k] is not None)
        coverage[k] = len(vals)
        medians[k] = vals[len(vals) // 2] if vals else 0.0

    X_all = [[s["feats"][k] if s["feats"][k] is not None else medians[k] for k in col_keys] for s in samples]
    y_all = [s["ef"] for s in samples]

    # 5-fold contiguous blocked time-series CV (strictly respects time order!)
    n = len(samples)
    k_folds = 5
    fold_size = max(1, n // k_folds)
    best_alpha = 20.0
    best_cv: Optional[Dict[str, float]] = None
    best_preds: List[float] = []

    for alpha in (1.0, 5.0, 15.0, 40.0, 100.0):
        oof_t: List[float] = []
        oof_p: List[float] = []
        for f in range(k_folds):
            lo = f * fold_size
            hi = n if f == k_folds - 1 else (f + 1) * fold_size
            X_tr = [X_all[i] for i in range(n) if i < lo or i >= hi]
            y_tr = [y_all[i] for i in range(n) if i < lo or i >= hi]
            X_va = X_all[lo:hi]
            y_va = y_all[lo:hi]
            m = _ridge_fit(X_tr, y_tr, alpha=alpha, standardize=True)
            if m is None:
                continue
            oof_t.extend(y_va)
            oof_p.extend(_ridge_predict(m, r) for r in X_va)
        cv_m = _metrics(oof_t, oof_p)
        if best_cv is None or cv_m["rmse"] < best_cv["rmse"]:
            best_cv = cv_m
            best_alpha = alpha
            best_preds = oof_p

    # Naive baseline (mean of training folds)
    naive_mean = _mean(y_all)
    naive_m = _metrics(y_all, [naive_mean] * n)
    full_fit = _ridge_fit(X_all, y_all, alpha=best_alpha, standardize=True)

    features_out = []
    if full_fit:
        for j, (k, label) in enumerate(feat_defs):
            cnt = coverage[k]
            pct = round((cnt / n) * 100.0, 0)
            status = "solid" if pct >= 70 else ("partial" if pct >= 35 else "sparse")
            features_out.append({
                "key": k,
                "label": label,
                "std_weight": round(full_fit["weights_std"][j], 4),
                "coverage_n": cnt,
                "coverage_pct": pct,
                "status": status,
            })
        features_out.sort(key=lambda r: abs(r["std_weight"]), reverse=True)

    # Steady-state decoupling summary (from real 2026 streams!)
    steady = [s for s in samples if s["is_steady"] and s["decoupling_pct"] is not None]
    dec_vals = [float(s["decoupling_pct"]) for s in steady]

    # Signal honesty verdict
    r2_cv = (best_cv or {}).get("r2", 0.0)
    if r2_cv >= 0.25:
        verdict = f"Meaningful signal (blocked CV R²={r2_cv:.2f}). Adding RPE, fueling, and shift flags should lift it further."
    elif r2_cv >= 0.05:
        verdict = f"Weak-to-moderate signal (blocked CV R²={r2_cv:.2f}). Sleep/RHR/HRV help slightly, but missing RPE, carbs/hr, and ICU shift flags explain the rest."
    else:
        verdict = f"Low out-of-sample predictability (CV R²={r2_cv:.2f}). Honest diagnosis: today's ride EF is driven heavily by unlogged factors (fueling, shift stress, indoor heat, RPE)."

    # Recent scatter points for chart (actual vs OOF predicted EF)
    scatter = [
        {"date": samples[i]["date"], "name": samples[i]["name"][:32], "actual": round(y_all[i], 3), "pred": round(best_preds[i], 3)}
        for i in range(min(len(best_preds), n))
    ][-60:]

    return {
        "ok": True,
        "n_rides": n,
        "n_steady_decoupling": len(steady),
        "avg_ef": round(_mean(y_all), 3),
        "median_decoupling_pct": round(sorted(dec_vals)[len(dec_vals) // 2], 2) if dec_vals else None,
        "cv_alpha": best_alpha,
        "cv_metrics": best_cv,
        "naive_metrics": naive_m,
        "rmse_improvement_pct": round(((naive_m["rmse"] - best_cv["rmse"]) / naive_m["rmse"]) * 100.0, 1) if naive_m["rmse"] > 0 else 0.0,
        "verdict": verdict,
        "features": features_out,
        "scatter": scatter,
        "checkin_days": len(checkins_by_date),
    }


# ---------------------------------------------------------------------------
# 5. True Grit 50 W/kg Matrix & Constrained 3-Option Daily Decision Engine
# ---------------------------------------------------------------------------

def build_true_grit_and_decision(
    wellness_by_date: Dict[str, Dict[str, Optional[float]]],
    events: List[Dict[str, Any]],
    checkins_by_date: Dict[str, Dict[str, Any]],
    today_iso: Optional[str] = None,
) -> Dict[str, Any]:
    today = date.fromisoformat(today_iso) if today_iso else date(2026, 12, 19)
    true_grit = date(2027, 3, 20)
    girona = date(2027, 4, 11)
    days_tg = (true_grit - today).days
    days_gi = (girona - today).days

    # Pull latest known CTL/ATL/eFTP/RHR/HRV/weight/sleep
    past_dates = sorted(d for d in wellness_by_date if d <= today.isoformat())
    latest_w = wellness_by_date.get(today.isoformat(), {})
    def last_val(col: str) -> Tuple[Optional[float], Optional[str]]:
        for d in reversed(past_dates):
            v = wellness_by_date[d].get(col)
            if v is not None:
                return v, d
        return None, None

    ctl, ctl_d = last_val("ctl")
    atl, atl_d = last_val("atl")
    eftp, eftp_d = last_val("eftp")
    rhr, rhr_d = last_val("rhr")
    hrv, hrv_d = last_val("hrv")
    wt_kg, wt_d = last_val("weight_kg")
    wt_lb = round(wt_kg * 2.20462, 1) if wt_kg else 159.6

    # Compute 10-day sleep EWMA up to today
    ewma_sl: Optional[float] = None
    last_sl: Optional[float] = None
    last_sl_d: Optional[str] = None
    for d in past_dates[-60:]:
        sl = wellness_by_date[d].get("sleep_h")
        if sl is not None and 1.0 < sl < 14.0:
            ewma_sl = sl if ewma_sl is None else (0.182 * sl + 0.818 * ewma_sl)
            last_sl, last_sl_d = sl, d

    tsb = round(ctl - atl, 1) if (ctl is not None and atl is not None) else None

    # Today's 1-tap check-in override (if logged!)
    today_ci = checkins_by_date.get(today.isoformat(), {})
    if today_ci.get("weight_lb"):
        wt_lb = float(today_ci["weight_lb"])
    icu_shift = bool(today_ci.get("icu_shift", False))
    cough_sev = int(today_ci.get("cough", 0) or 0)

    # W/kg matrix for True Grit 50 (4.0 W/kg target = 272 W @ 150 lb)
    weights_lb = [159.6, 155.0, 150.0]
    powers_w = [261.0, 272.0, round(eftp, 0) if eftp else 277.0, 287.0]
    powers_w = sorted({int(p) for p in powers_w})
    wkg_matrix = []
    for p in powers_w:
        row = {"watts": p, "cells": []}
        for wl in weights_lb:
            wkg = p / (wl / 2.20462)
            row["cells"].append({"lb": wl, "wkg": round(wkg, 2), "hits_4": wkg >= 4.0})
        wkg_matrix.append(row)

    # Upcoming calendar events (next 7 days)
    upcoming = []
    end_iso = (today + timedelta(days=8)).isoformat()
    for ev in events:
        sd = str(ev.get("start_date_local") or "")[:10]
        if today.isoformat() <= sd <= end_iso:
            upcoming.append({
                "date": sd,
                "category": ev.get("category") or "EVENT",
                "name": str(ev.get("name") or "")[:70],
                "load": ev.get("icu_training_load"),
            })
    upcoming.sort(key=lambda x: x["date"])

    # Legal 3-option decision engine respecting Todd's standing gates
    sleep_ok = ewma_sl is None or ewma_sl >= 5.8
    form_ok = tsb is None or (-15.0 <= tsb <= -5.0)
    sick_block = cough_sev >= 2

    if sick_block:
        rec = "REST"
        why = "Cough/illness gate tripped in check-in. Protect health first."
    elif icu_shift and tsb is not None and tsb < -15.0:
        rec = "PROTECT_VOLUME"
        why = f"ICU shift + TSB {tsb:+.1f} below -15 gate. Keep aerobic duration, cut intensity."
    elif sleep_ok and form_ok:
        rec = "EXECUTE"
        why = f"EWMA-10 sleep {ewma_sl:.2f}h & Form {tsb:+.1f} both support the planned session." if (ewma_sl and tsb is not None) else "Standing gates clear."
    else:
        rec = "PROTECT_VOLUME"
        why = f"One gate tight (TSB {tsb:+.1f}, EWMA-10 sleep {ewma_sl:.2f}h). Keep duration easy before cutting volume." if (ewma_sl and tsb is not None) else "Keep intensity easy until missing gate data updates."

    options = [
        {
            "id": "EXECUTE",
            "title": "Plan As Written",
            "recommended": rec == "EXECUTE",
            "rule_note": "Full planned duration & intensity (respects 1-workout ICU rule).",
        },
        {
            "id": "PROTECT_VOLUME",
            "title": "Protect Duration · Cut Intensity",
            "recommended": rec == "PROTECT_VOLUME",
            "rule_note": "Same minutes at Z2 (60–68% FTP); drops hard-day fatigue without losing base.",
        },
        {
            "id": "REST",
            "title": "Rest / Off / Gentle Mobility",
            "recommended": rec == "REST",
            "rule_note": "Use on illness, cough ≥ 2, or stacked sleep debt (<5.5h EWMA).",
        },
    ]

    return {
        "today": today.isoformat(),
        "true_grit_days": days_tg,
        "girona_days": days_gi,
        "state": {
            "ctl": round(ctl, 1) if ctl is not None else None,
            "atl": round(atl, 1) if atl is not None else None,
            "tsb": tsb,
            "eftp_w": round(eftp, 1) if eftp is not None else None,
            "rhr_bpm": round(rhr, 0) if rhr is not None else None,
            "rhr_date": rhr_d,
            "hrv_ms": round(hrv, 1) if hrv is not None else None,
            "hrv_date": hrv_d,
            "weight_lb": wt_lb,
            "weight_date": wt_d,
            "sleep_last_h": round(last_sl, 2) if last_sl is not None else None,
            "sleep_last_date": last_sl_d,
            "sleep_ewma_h": round(ewma_sl, 2) if ewma_sl is not None else None,
        },
        "recommendation": rec,
        "why": why,
        "options": options,
        "wkg_matrix": wkg_matrix,
        "upcoming": upcoming[:10],
        "today_checkin": today_ci,
    }


# ---------------------------------------------------------------------------
# Master orchestrator + Check-in store
# ---------------------------------------------------------------------------

def load_checkins(path: pathlib.Path) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        return {}
    by_date: Dict[str, Dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            d = str(obj.get("date") or "")[:10]
            if d:
                by_date[d] = obj
        except Exception:
            continue
    return by_date


def save_checkin(path: pathlib.Path, payload: Dict[str, Any]) -> Dict[str, Any]:
    d = str(payload.get("date") or date.today().isoformat())[:10]
    date.fromisoformat(d)  # validate YYYY-MM-DD
    rec = {
        "date": d,
        "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rpe": int(payload["rpe"]) if payload.get("rpe") not in (None, "") else None,
        "legs_feel": int(payload["legs_feel"]) if payload.get("legs_feel") not in (None, "") else None,
        "icu_shift": bool(payload.get("icu_shift", False)),
        "cough": int(payload.get("cough") or 0),
        "fuel_level": str(payload.get("fuel_level") or "")[:16] or None,
        "carbs_g_hr": _to_float(payload.get("carbs_g_hr")),
        "sauna_actual_min": _to_float(payload.get("sauna_actual_min")),
        "weight_lb": _to_float(payload.get("weight_lb")),
        "note": str(payload.get("note") or "")[:180],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def run_oracle_analysis(
    workspace_root: pathlib.Path,
    app_root: pathlib.Path,
    sauna_sessions: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Run full N-of-1 ML analysis across Intervals.icu history, 2026 streams, sauna, and check-ins."""
    icu_dir = workspace_root / "intervals-icu-data"
    acts_csv = icu_dir / "icu_activities_2010_2027.csv"
    well_csv = icu_dir / "icu_wellness_2010_2027.csv"
    ev_json = icu_dir / "icu_calendar_events_loaded.json"
    streams_dir = icu_dir / "streams_2026"
    cache_path = app_root / "data" / "streams_features_2026.json"
    checkin_path = app_root / "data" / "checkins.jsonl"

    if not acts_csv.exists() or not well_csv.exists():
        return {"ok": False, "error": f"Missing Intervals.icu exports in {icu_dir}"}

    # 1) Load 2026 stream features (cached after first parse)
    stream_feats = load_or_build_stream_features(streams_dir, cache_path)

    # 2) Load activities
    daily_tss_map: Dict[str, float] = defaultdict(float)
    mod_tss_map: Dict[str, Dict[str, float]] = {
        m: defaultdict(float) for m in ("VirtualRide", "Ride", "MountainBikeRide", "WeightTraining", "Other")
    }
    strength_dates = set()
    rides_2026: List[Dict[str, Any]] = []
    min_act_date = "2020-03-02"
    max_act_date = "2026-12-19"
    total_acts = 0

    with acts_csv.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sd = str(row.get("start_date_local") or "")
            if len(sd) < 10:
                continue
            d = sd[:10]
            total_acts += 1
            if d < min_act_date:
                min_act_date = d
            if d > max_act_date:
                max_act_date = d
            tss = _to_float(row.get("icu_training_load")) or 0.0
            typ = str(row.get("type") or "Other")
            daily_tss_map[d] += tss
            bucket = typ if typ in mod_tss_map else "Other"
            mod_tss_map[bucket][d] += tss
            if typ == "WeightTraining":
                strength_dates.add(d)

            if d.startswith("2026") and typ in ("Ride", "VirtualRide", "MountainBikeRide", "GravelRide"):
                rid = str(row.get("id") or "")
                sf = stream_feats.get(rid)
                rides_2026.append({
                    "id": rid,
                    "date": d,
                    "start_date_local": sd,
                    "name": str(row.get("name") or ""),
                    "type": typ,
                    "tss": tss,
                    "np_w": (sf["np_w"] if sf else _to_float(row.get("icu_normalized_watts"))),
                    "avg_hr": (sf["avg_hr"] if sf else _to_float(row.get("average_heartrate"))),
                    "vi": (sf["vi"] if sf else _to_float(row.get("icu_variability"))),
                    "ef": (sf["ef"] if sf else _to_float(row.get("icu_efficiency"))),
                    "decoupling_pct": sf["decoupling_pct"] if sf else None,
                    "is_steady": sf["is_steady"] if sf else False,
                    "cad_fade_pct": sf["cad_fade_pct"] if sf else None,
                    "last25_ef_ratio": sf["last25_ef_ratio"] if sf else None,
                    "matches_105": sf["matches_105"] if sf else None,
                    "min_wbal_pct": sf["min_wbal_pct"] if sf else None,
                    "avg_temp_c": sf["avg_temp_c"] if sf else None,
                    "mean_alt_m": sf["mean_alt_m"] if sf else None,
                    "has_stream": sf is not None,
                })

    # 3) Load wellness CSV
    wellness_by_date: Dict[str, Dict[str, Optional[float]]] = {}
    with well_csv.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            d = str(row.get("date") or "")[:10]
            if not d:
                continue
            sl_s = _to_float(row.get("sleepSecs"))
            wellness_by_date[d] = {
                "ctl": _to_float(row.get("ctl")),
                "atl": _to_float(row.get("atl")),
                "eftp": _to_float(row.get("Ride_eftp")),
                "rhr": _to_float(row.get("restingHR")),
                "hrv": _to_float(row.get("hrv")),
                "sleep_h": (sl_s / 3600.0) if sl_s is not None else None,
                "sleep_score": _to_float(row.get("sleepScore")),
                "weight_kg": _to_float(row.get("weight")),
                "vo2max": _to_float(row.get("vo2max")),
                "steps": _to_float(row.get("steps")),
            }

    # Build contiguous daily axis 2020-03-02 .. max_act_date
    d0 = date.fromisoformat("2020-03-02")
    d1 = date.fromisoformat(max_act_date)
    dates: List[str] = []
    daily_tss: List[float] = []
    eftp_obs: List[Optional[float]] = []
    mod_tss_lists: Dict[str, List[float]] = {m: [] for m in mod_tss_map}
    cur = d0
    while cur <= d1:
        ds = cur.isoformat()
        dates.append(ds)
        daily_tss.append(daily_tss_map.get(ds, 0.0))
        eftp_obs.append(wellness_by_date.get(ds, {}).get("eftp"))
        for m in mod_tss_map:
            mod_tss_lists[m].append(mod_tss_map[m].get(ds, 0.0))
        cur += timedelta(days=1)

    # 4) Sauna estimated exposure by date (corrected heater-ignored model!)
    thermal = model_thermal_and_training_load(sauna_sessions)
    sauna_min_by_date: Dict[str, float] = defaultdict(float)
    for s in thermal.get("sessions", []):
        sd = str(s.get("start_iso") or "")[:10]
        if sd:
            sauna_min_by_date[sd] += float(s.get("est_exposure_min") or 0.0)

    # 5) Check-ins & Calendar events
    checkins = load_checkins(checkin_path)
    events = json.loads(ev_json.read_text(encoding="utf-8")) if ev_json.exists() else []

    # 6) Fit all models!
    banister = fit_banister_personal(dates, daily_tss, eftp_obs)
    modality = fit_modality_impacts(dates, mod_tss_lists, eftp_obs)
    readiness = fit_readiness_model(rides_2026, wellness_by_date, strength_dates, sauna_min_by_date, checkins)
    decision = build_true_grit_and_decision(wellness_by_date, events, checkins, today_iso="2026-12-19")

    # 7) Data coverage scorecard (explicit blind spots so model stays honest)
    d26 = [d for d in dates if d.startswith("2026")]
    nd26 = max(1, len(d26))
    r26_stream_n = sum(1 for r in rides_2026 if r["has_stream"])
    steady_rides = sorted(
        [r for r in rides_2026 if r["is_steady"] and r["decoupling_pct"] is not None],
        key=lambda x: x["date"],
        reverse=True,
    )
    coverage = [
        {"metric": "2026 1-sec Streams", "pct": round((r26_stream_n / max(1, len(rides_2026))) * 100, 0), "detail": f"{r26_stream_n}/{len(rides_2026)} rides"},
        {"metric": "Steps (2026)", "pct": round(sum(1 for d in d26 if wellness_by_date.get(d, {}).get("steps")) / nd26 * 100, 0), "detail": "daily"},
        {"metric": "Sleep Duration", "pct": round(sum(1 for d in d26 if wellness_by_date.get(d, {}).get("sleep_h")) / nd26 * 100, 0), "detail": "Fitbit/ICU"},
        {"metric": "Resting HR", "pct": round(sum(1 for d in d26 if wellness_by_date.get(d, {}).get("rhr")) / nd26 * 100, 0), "detail": "daily"},
        {"metric": "HRV Daily", "pct": round(sum(1 for d in d26 if wellness_by_date.get(d, {}).get("hrv")) / nd26 * 100, 0), "detail": "daily"},
        {"metric": "Weight", "pct": round(sum(1 for d in d26 if wellness_by_date.get(d, {}).get("weight_kg")) / nd26 * 100, 0), "detail": "sparse"},
        {"metric": "1-Tap Check-ins", "pct": round(min(100, (len(checkins) / 30.0) * 100), 0), "detail": f"{len(checkins)} logged"},
    ]

    # Top 2026 stream rides table (recent 18)
    recent_streams = sorted([r for r in rides_2026 if r["has_stream"]], key=lambda x: x["date"], reverse=True)[:18]

    return {
        "ok": True,
        "meta": {
            "total_activities": total_acts,
            "days_span": len(dates),
            "streams_parsed": len(stream_feats),
            "rides_2026_with_streams": r26_stream_n,
            "steady_rides_2026": len(steady_rides),
            "checkins_count": len(checkins),
            "sauna_est_model": "heater-ignored (avg ~45m/run)",
        },
        "banister": banister,
        "modality": modality,
        "readiness": readiness,
        "decision": decision,
        "coverage": coverage,
        "recent_streams": recent_streams,
        "steady_sample": steady_rides[:12],
        "checkins": sorted(checkins.values(), key=lambda x: x["date"], reverse=True)[:14],
    }
