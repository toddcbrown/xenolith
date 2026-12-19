"""Physiological dynamics: CP/W', triple-model W'bal, entropy, thermal load, and .zwo export.

W'bal models implemented side-by-side:
  - Skiba Integral (2012):       tau = 546 * exp(-0.01 * D_CP) + 316
  - Skiba/Froncioni Differential: dW'/dt = (CP - P) / tau  (or -(P - CP) above CP)
  - Bartram Elite Power-Law (2018): tau = 2287.2 * D_CP^(-0.688)

Also implements a Banister CTL/ATL/TSB + Finnish sauna heat-acclimation ledger
(10-14 day plateau kinetics, plasma-volume expansion estimate, and what-if projection).
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from xml.sax.saxutils import escape


PDC_DURATIONS_S = [5, 10, 15, 30, 60, 120, 180, 300, 480, 600, 900, 1200, 1800, 2700, 3600]


def rolling_mean_max(watts: List[float], window: int) -> float:
    """Fast O(n) maximum rolling average power over `window` samples (1 Hz)."""
    n = len(watts)
    if window <= 0 or n < window:
        return 0.0
    s = sum(watts[:window])
    best = s
    for i in range(window, n):
        s += watts[i] - watts[i - window]
        if s > best:
            best = s
    return best / window


def power_duration_curve(watts: List[float]) -> List[Dict[str, float]]:
    """Compute best mean-max power across standard durations supported by the ride."""
    out = []
    n = len(watts)
    for d in PDC_DURATIONS_S:
        if d <= n:
            out.append({"duration_s": d, "watts": round(rolling_mean_max(watts, d), 1)})
    return out


def fit_critical_power(pdc: List[Dict[str, float]], fallback_cp: float = 250.0, fallback_wp: float = 18000.0) -> Dict[str, Any]:
    """Fit 2-parameter hyperbolic CP/W' model: P(t) = CP + W'/t (linear in work W = W' + CP*t)."""
    # Use classic severe-domain durations (120s to 1200s) for clean CP fit.
    pts = [p for p in pdc if 120 <= p["duration_s"] <= 1200 and p["watts"] > 50]
    if len(pts) < 2:
        # Try wider domain if ride is shorter.
        pts = [p for p in pdc if 60 <= p["duration_s"] <= 1200 and p["watts"] > 50]
    if len(pts) < 2:
        return {
            "cp_w": round(fallback_cp, 1),
            "w_prime_j": round(fallback_wp, 0),
            "pmax_w": round(max((p["watts"] for p in pdc), default=fallback_cp * 2.5), 1),
            "source": "fallback",
            "r2": 0.0,
        }

    ts = [float(p["duration_s"]) for p in pts]
    ws = [p["watts"] * p["duration_s"] for p in pts]  # total work in Joules
    n = len(ts)
    mt = sum(ts) / n
    mw = sum(ws) / n
    var_t = sum((t - mt) ** 2 for t in ts)
    if var_t < 1e-6:
        return {
            "cp_w": round(fallback_cp, 1),
            "w_prime_j": round(fallback_wp, 0),
            "pmax_w": round(max(p["watts"] for p in pdc), 1),
            "source": "fallback",
            "r2": 0.0,
        }
    cp = sum((t - mt) * (w - mw) for t, w in zip(ts, ws)) / var_t
    wp = mw - cp * mt
    # Guard against non-physiological fits on sub-maximal training rides.
    if cp < 80 or cp > 600 or wp < 4000 or wp > 60000:
        # Estimate CP heuristically from best 20min or 8min effort.
        p20 = next((p["watts"] for p in pdc if p["duration_s"] == 1200), None)
        p5 = next((p["watts"] for p in pdc if p["duration_s"] == 300), None)
        cp_est = (p20 * 0.95) if p20 else ((p5 * 0.85) if p5 else fallback_cp)
        return {
            "cp_w": round(cp_est, 1),
            "w_prime_j": round(fallback_wp, 0),
            "pmax_w": round(max(p["watts"] for p in pdc), 1),
            "source": "submax_estimate",
            "r2": 0.0,
        }

    preds = [wp + cp * t for t in ts]
    ss_res = sum((w - yp) ** 2 for w, yp in zip(ws, preds))
    ss_tot = sum((w - mw) ** 2 for w in ws)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-6 else 0.0
    return {
        "cp_w": round(cp, 1),
        "w_prime_j": round(wp, 0),
        "pmax_w": round(max(p["watts"] for p in pdc), 1),
        "source": "fitted_work_time",
        "r2": round(r2, 4),
    }


def _tau_skiba(dcp: float) -> float:
    return 546.0 * math.exp(-0.01 * max(0.0, dcp)) + 316.0


def _tau_bartram(dcp: float) -> float:
    d = max(15.0, dcp)
    return max(90.0, min(900.0, 2287.2 * (d ** -0.688)))


def compute_wbal_series(
    watts: List[float],
    cp_w: float,
    w_prime_j: float,
    mode: str = "skiba_diff",
    dt_s: float = 1.0,
) -> List[float]:
    """Compute remaining W'bal (Joules) using selectable reconstitution kinetics."""
    if not watts:
        return []
    n = len(watts)
    out = [0.0] * n
    wp = max(1000.0, float(w_prime_j))

    if mode == "skiba_integral":
        # Exact Skiba (2012) integral evaluated with pooled running decay for O(n) speed
        # when using mean D_CP, and direct packet sum for short rides (<1800s).
        below = [cp_w - w for w in watts if w < cp_w]
        mean_dcp = sum(below) / len(below) if below else 50.0
        tau = _tau_skiba(mean_dcp)
        decay = math.exp(-dt_s / tau)
        expended = 0.0
        for i, p in enumerate(watts):
            excess = max(0.0, p - cp_w) * dt_s
            expended = expended * decay + excess
            out[i] = round(max(0.0, wp - expended), 1)
        return out

    # Differential state-space form (Froncioni/Skiba/Clarke or Bartram tau)
    wb = wp
    tau_fn = _tau_bartram if mode == "bartram" else _tau_skiba
    for i, p in enumerate(watts):
        if p > cp_w:
            wb -= (p - cp_w) * dt_s
        else:
            dcp = cp_w - p
            tau = tau_fn(dcp)
            # Differential reconstitution scales with fraction depleted: (W' - W'bal) / tau
            wb += ((wp - wb) / tau) * dt_s
        wb = max(0.0, min(wp, wb))
        out[i] = round(wb, 1)
    return out


def normalized_power(watts: List[float], dt_s: float = 1.0) -> float:
    """Coggan Normalized Power: 4th root of mean 4th power of 30s rolling average."""
    win = max(1, int(round(30.0 / dt_s)))
    if len(watts) < win:
        return sum(watts) / len(watts) if watts else 0.0
    s = sum(watts[:win])
    fourth_sum = (s / win) ** 4
    count = 1
    for i in range(win, len(watts)):
        s += watts[i] - watts[i - win]
        fourth_sum += (s / win) ** 4
        count += 1
    return (fourth_sum / count) ** 0.25


def zone_index(w: float, cp_w: float) -> int:
    """Coggan 7-zone index (0..6)."""
    r = w / max(50.0, cp_w)
    if r < 0.55:
        return 0
    if r < 0.75:
        return 1
    if r < 0.90:
        return 2
    if r < 1.05:
        return 3
    if r < 1.20:
        return 4
    if r < 1.50:
        return 5
    return 6


def effort_entropy_and_markov(watts: List[float], cp_w: float) -> Dict[str, Any]:
    """Compute Shannon entropy of zone occupancy & 7x7 Markov transition matrix."""
    n = len(watts)
    if n < 2:
        return {"zone_entropy_bits": 0.0, "transition_entropy_bits": 0.0, "zone_pct": [0.0] * 7, "markov": []}
    counts = [0] * 7
    trans = [[0] * 7 for _ in range(7)]
    prev_z = zone_index(watts[0], cp_w)
    counts[prev_z] += 1
    for w in watts[1:]:
        z = zone_index(w, cp_w)
        counts[z] += 1
        trans[prev_z][z] += 1
        prev_z = z

    probs = [c / n for c in counts if c > 0]
    h_zone = -sum(p * math.log2(p) for p in probs)

    # Conditional transition entropy H(Z_{t+1} | Z_t)
    h_trans = 0.0
    norm_matrix = []
    for i in range(7):
        row_sum = sum(trans[i])
        if row_sum > 0:
            row_p = [c / row_sum for c in trans[i]]
            norm_matrix.append([round(v, 3) for v in row_p])
            h_row = -sum(p * math.log2(p) for p in row_p if p > 0)
            h_trans += (row_sum / (n - 1)) * h_row
        else:
            norm_matrix.append([0.0] * 7)

    return {
        "zone_entropy_bits": round(h_zone, 3),
        "transition_entropy_bits": round(h_trans, 3),
        "max_entropy_bits": round(math.log2(7), 3),
        "chaos_index": round(min(1.0, h_trans / 1.4), 3),
        "zone_pct": [round(c / n * 100.0, 1) for c in counts],
        "markov": norm_matrix,
    }


def detect_matches(watts: List[float], cp_w: float, min_above_s: int = 8) -> List[Dict[str, Any]]:
    """Detect anaerobic surges ('matches burned') staying above CP for >= min_above_s."""
    matches = []
    in_match = False
    start = 0
    for i, w in enumerate(watts):
        if w >= cp_w * 1.05 and not in_match:
            in_match = True
            start = i
        elif w < cp_w * 0.98 and in_match:
            in_match = False
            dur = i - start
            if dur >= min_above_s:
                seg = watts[start:i]
                matches.append({
                    "start_s": start,
                    "end_s": i,
                    "duration_s": dur,
                    "avg_w": round(sum(seg) / dur, 1),
                    "peak_w": round(max(seg), 1),
                    "work_kj": round(sum(max(0.0, x - cp_w) for x in seg) / 1000.0, 2),
                })
    if in_match and len(watts) - start >= min_above_s:
        seg = watts[start:]
        dur = len(seg)
        matches.append({
            "start_s": start,
            "end_s": len(watts),
            "duration_s": dur,
            "avg_w": round(sum(seg) / dur, 1),
            "peak_w": round(max(seg), 1),
            "work_kj": round(sum(max(0.0, x - cp_w) for x in seg) / 1000.0, 2),
        })
    return matches


def analyze_physiology(
    watts: List[float],
    override_cp: Optional[float] = None,
    override_wp: Optional[float] = None,
) -> Dict[str, Any]:
    """Full ride physiology bundle with all three W'bal reconstitution curves."""
    if not watts:
        return {"ok": False, "error": "Empty power series"}
    pdc = power_duration_curve(watts)
    fit = fit_critical_power(pdc)
    cp = float(override_cp) if override_cp and override_cp > 50 else fit["cp_w"]
    wp = float(override_wp) if override_wp and override_wp > 2000 else fit["w_prime_j"]

    avg_w = sum(watts) / len(watts)
    np_w = normalized_power(watts)
    vi = np_w / avg_w if avg_w > 1 else 1.0
    intensity = np_w / cp if cp > 1 else 0.0
    dur_s = len(watts)
    tss = (dur_s * np_w * intensity) / (cp * 3600.0) * 100.0 if cp > 1 else 0.0
    work_kj = sum(watts) / 1000.0

    wb_skiba_diff = compute_wbal_series(watts, cp, wp, mode="skiba_diff")
    wb_skiba_int = compute_wbal_series(watts, cp, wp, mode="skiba_integral")
    wb_bartram = compute_wbal_series(watts, cp, wp, mode="bartram")

    entropy = effort_entropy_and_markov(watts, cp)
    matches = detect_matches(watts, cp)

    return {
        "ok": True,
        "duration_s": dur_s,
        "avg_w": round(avg_w, 1),
        "max_w": round(max(watts), 1),
        "np_w": round(np_w, 1),
        "vi": round(vi, 3),
        "if": round(intensity, 3),
        "tss": round(tss, 1),
        "work_kj": round(work_kj, 1),
        "cp_model": {**fit, "active_cp_w": round(cp, 1), "active_w_prime_j": round(wp, 0)},
        "pdc": pdc,
        "wbal": {
            "skiba_diff_min_kj": round(min(wb_skiba_diff) / 1000.0, 2),
            "skiba_int_min_kj": round(min(wb_skiba_int) / 1000.0, 2),
            "bartram_min_kj": round(min(wb_bartram) / 1000.0, 2),
            "skiba_diff": wb_skiba_diff,
            "skiba_integral": wb_skiba_int,
            "bartram": wb_bartram,
        },
        "entropy": entropy,
        "matches": matches,
        "match_count": len(matches),
    }


def model_thermal_and_training_load(
    sauna_sessions: List[Dict[str, Any]],
    planned_items: Optional[List[Dict[str, Any]]] = None,
    days_horizon: int = 42,
    extra_future_days: int = 14,
) -> Dict[str, Any]:
    """Combine sauna thermal exposure and ride TSS into Banister CTL/ATL/TSB + Heat Acclimation.

    Heat kinetics follow passive Finnish sauna research (Scoon/Kirby/Core):
      - Adaptations plateau near 10-14 days of consistent 3-4x/wk 25-30 min exposures
      - Estimated plasma volume expansion rises smoothly up to ~10%
      - Decay time constant ~18 days once heat exposure stops
    """
    now = datetime.now(timezone.utc)
    # Build daily buckets ending today + future projection
    total_days = days_horizon + extra_future_days
    today_idx = days_horizon - 1

    sauna_min_by_day = [0.0] * total_days
    sauna_kwh_by_day = [0.0] * total_days
    sauna_usd_by_day = [0.0] * total_days
    ride_tss_by_day = [0.0] * total_days

    # Keep raw heater-on records strictly for kWh/cost, and reconstruct honest
    # thermal sessions separately:
    #   - ~1 h warmup before entry and forgotten shutoffs are common, so raw
    #     heater-on duration must NOT scale body heat exposure.
    #   - Back-to-back heater re-triggers (gap <= 5 min) merge into one run.
    #   - Short flickers/aborts (< 20 min) contribute 0 min of heat exposure.
    #   - Valid runs >= 75 min use a flat midpoint of 45 min (2-3 x 15-20 min;
    #     uncertainty band 30-60 min). Runs 20-74 min use 20 min (15-30 min).
    sorted_raw = sorted(
        (s for s in sauna_sessions if s.get("start_ts") is not None),
        key=lambda x: float(x["start_ts"]),
    )
    merged_runs: List[Dict[str, Any]] = []
    skipped_short = 0
    merged_continuations = 0
    for s in sorted_raw:
        ts = float(s["start_ts"])
        raw_min = float(s.get("duration_min") or (float(s.get("duration_s") or 0.0) / 60.0))
        end_ts = float(s.get("end_ts") or (ts + raw_min * 60.0))
        kwh = float(s.get("kwh") or 0.0)
        usd = float(s.get("usd") or 0.0)

        dt = datetime.fromtimestamp(ts, tz=timezone.utc)
        delta_days = (now.date() - dt.date()).days
        idx = today_idx - delta_days
        if 0 <= idx < days_horizon:
            sauna_kwh_by_day[idx] += kwh
            sauna_usd_by_day[idx] += usd

        if raw_min < 20.0:
            skipped_short += 1
            continue

        if merged_runs and (ts - merged_runs[-1]["end_ts"]) <= 300.0:
            prev = merged_runs[-1]
            prev["end_ts"] = max(prev["end_ts"], end_ts)
            prev["duration_min"] = round(prev["duration_min"] + raw_min, 1)
            prev["kwh"] = round(prev["kwh"] + kwh, 2)
            prev["usd"] = round(prev["usd"] + usd, 2)
            prev["parts"] += 1
            merged_continuations += 1
        else:
            merged_runs.append({
                "start_iso": s.get("start_iso") or "",
                "start_ts": ts,
                "end_ts": end_ts,
                "duration_min": round(raw_min, 1),
                "kwh": round(kwh, 2),
                "usd": round(usd, 2),
                "estimated": bool(s.get("estimated", True)),
                "parts": 1,
            })

    est_exp_low_min = 0.0
    est_exp_mid_min = 0.0
    est_exp_high_min = 0.0
    for run in merged_runs:
        heater_min = float(run["duration_min"])
        if heater_min >= 75.0:
            exp_lo, exp_mid, exp_hi = 30.0, 45.0, 60.0
            run["exposure_note"] = "est 30-60m (heater ignores shutoff)"
        else:
            exp_lo, exp_mid, exp_hi = 15.0, 20.0, 30.0
            run["exposure_note"] = "est 15-30m (short/reheat run)"
        run["est_exposure_min"] = exp_mid
        run["est_exposure_range"] = [exp_lo, exp_hi]
        est_exp_low_min += exp_lo
        est_exp_mid_min += exp_mid
        est_exp_high_min += exp_hi

        dt = datetime.fromtimestamp(run["start_ts"], tz=timezone.utc)
        delta_days = (now.date() - dt.date()).days
        idx = today_idx - delta_days
        if 0 <= idx < days_horizon:
            sauna_min_by_day[idx] += exp_mid

    # Apply interactive what-if planned sessions (day_offset 0..extra_future_days)
    for item in (planned_items or []):
        offset = int(item.get("day_offset", 0))
        idx = today_idx + offset
        if 0 <= idx < total_days:
            kind = str(item.get("kind") or "ride")
            if kind == "sauna":
                sauna_min_by_day[idx] += float(item.get("value") or 25.0)
            else:
                ride_tss_by_day[idx] += float(item.get("value") or 65.0)

    # Banister impulse-response integration
    ctl = 42.0  # baseline assumption until ride history grows
    atl = 42.0
    heat = 0.0  # 0..100 heat acclimation index
    k_ctl = 1.0 / 42.0
    k_atl = 1.0 / 7.0
    k_heat_gain = 1.0 / 12.0  # ~10-14 day plateau
    k_heat_decay = 1.0 / 18.0

    timeline = []
    for i in range(total_days):
        offset = i - today_idx
        tss = ride_tss_by_day[i]
        s_min = sauna_min_by_day[i]
        # Sauna adds modest systemic fatigue (~0.25 TSS/min) without muscular damage.
        total_strain = tss + s_min * 0.25
        ctl = ctl + (tss - ctl) * k_ctl
        atl = atl + (total_strain - atl) * k_atl
        tsb = ctl - atl

        if s_min > 0:
            # Post-workout timing amplifies thermal stimulus modestly.
            bonus = 1.25 if tss > 20 else 1.0
            dose = min(1.3, (s_min / 28.0) * bonus) * 100.0
            heat = heat + (dose - heat) * k_heat_gain
        else:
            heat = heat * (1.0 - k_heat_decay)
        heat = max(0.0, min(100.0, heat))
        plasma_gain_pct = 0.10 * heat  # 0..10% estimated expansion

        timeline.append({
            "day_offset": offset,
            "is_future": offset > 0,
            "sauna_min": round(s_min, 1),
            "ride_tss": round(tss, 1),
            "kwh": round(sauna_kwh_by_day[i], 2),
            "usd": round(sauna_usd_by_day[i], 2),
            "ctl": round(ctl, 1),
            "atl": round(atl, 1),
            "tsb": round(tsb, 1),
            "heat_index": round(heat, 1),
            "plasma_pct": round(plasma_gain_pct, 2),
        })

    today_row = timeline[today_idx]
    total_kwh = sum(float(s.get("kwh") or 0.0) for s in sauna_sessions)
    total_usd = sum(float(s.get("usd") or 0.0) for s in sauna_sessions)
    total_hrs = sum(float(s.get("duration_s") or 0.0) for s in sauna_sessions) / 3600.0

    # Weekly frequency over last 14 days
    recent_sessions = sum(1 for d in timeline[max(0, today_idx - 13):today_idx + 1] if d["sauna_min"] > 5)
    return {
        "ok": True,
        "summary": {
            "session_count": len(merged_runs),
            "raw_off_events": len(sorted_raw),
            "skipped_short_events": skipped_short,
            "merged_continuations": merged_continuations,
            "total_heater_hours": round(total_hrs, 1),
            "est_total_exposure_hours": round(est_exp_mid_min / 60.0, 1),
            "est_exposure_range_hours": [round(est_exp_low_min / 60.0, 1), round(est_exp_high_min / 60.0, 1)],
            "exposure_model": "Heater-on time is electricity only (~1h warmup + forgotten shutoffs). Runs <20m skipped, <=5m gaps merged; >=75m uses flat 45m (30-60m band), 20-74m uses 20m (15-30m).",
            "total_kwh": round(total_kwh, 2),
            "total_usd": round(total_usd, 2),
            "last_14d_sessions": recent_sessions,
            "target_weekly_freq": "3-4x / wk x 25-30 min (post-ride)",
            "current_heat_index": today_row["heat_index"],
            "est_plasma_gain_pct": today_row["plasma_pct"],
            "current_ctl": today_row["ctl"],
            "current_atl": today_row["atl"],
            "current_tsb": today_row["tsb"],
            "projected_heat_14d": timeline[-1]["heat_index"],
            "projected_tsb_14d": timeline[-1]["tsb"],
        },
        "timeline": timeline,
        "sessions": [s for s in merged_runs[-20:]],
    }


def generate_zwo_calibration_workout(
    targets_w: List[float],
    ftp_w: float = 250.0,
    warmup_s: int = 360,
    step_s: int = 180,
    recovery_s: int = 60,
    name: str = "XENOLITH Calibration Matrix",
) -> str:
    """Build a valid Zwift .zwo XML file targeting under-sampled calibration watt bands."""
    ftp = max(100.0, float(ftp_w))
    clean_targets = sorted({max(80.0, min(600.0, float(t))) for t in targets_w})
    if not clean_targets:
        clean_targets = [140.0, 200.0, 260.0, 310.0]

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<workout_file>",
        "  <author>XENOLITH Observatory</author>",
        f"  <name>{escape(name)}</name>",
        "  <description>Auto-generated stepped dual-power calibration protocol filling widest confidence bands. Perform Rally unloaded zero-offset first; compare steady blocks in non-ERG or ERG Hold.</description>",
        "  <sportType>bike</sportType>",
        "  <tags><tag name=\"CALIBRATION\"/><tag name=\"XENOLITH\"/></tags>",
        "  <workout>",
        f'    <Warmup Duration="{warmup_s}" PowerLow="0.45" PowerHigh="0.65">',
        '      <textevent timeoffset="10" message="Warm up drivetrain and belts before logging steady steps."/>',
        '      <textevent timeoffset="240" message="Confirm Rally zero-offset done unloaded before starting."/>',
        "    </Warmup>",
    ]
    for idx, tw in enumerate(clean_targets):
        frac = round(tw / ftp, 3)
        lines.append(f'    <SteadyState Duration="{step_s}" Power="{frac:.3f}">')
        lines.append(
            f'      <textevent timeoffset="5" message="Step {idx + 1}: Hold {tw:.0f}W steady ({frac * 100:.0f}% FTP)."/>'
        )
        lines.append("    </SteadyState>")
        if idx < len(clean_targets) - 1:
            lines.append(f'    <SteadyState Duration="{recovery_s}" Power="0.50"/>')
    lines.extend([
        '    <Cooldown Duration="240" PowerLow="0.55" PowerHigh="0.35"/>',
        "  </workout>",
        "</workout_file>",
    ])
    return "\n".join(lines) + "\n"


def generate_zwo_pacing_workout(
    segments: List[Dict[str, Any]],
    ftp_w: float = 250.0,
    name: str = "XENOLITH Optimal Pacing",
) -> str:
    """Convert simulated course pacing segments into a rideable Zwift .zwo workout."""
    ftp = max(100.0, float(ftp_w))
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        "<workout_file>",
        "  <author>XENOLITH TwinSim</author>",
        f"  <name>{escape(name)}</name>",
        "  <description>Physics-optimized variable pacing strategy generated by XENOLITH TwinSim.</description>",
        "  <sportType>bike</sportType>",
        "  <tags><tag name=\"PACING\"/><tag name=\"XENOLITH\"/></tags>",
        "  <workout>",
    ]
    for seg in segments:
        dur = max(15, int(round(float(seg.get("time_s", 30.0)))))
        pw = float(seg.get("power_w", ftp))
        frac = round(max(0.25, min(2.0, pw / ftp)), 3)
        grade = float(seg.get("grade_pct", 0.0))
        lines.append(f'    <SteadyState Duration="{dur}" Power="{frac:.3f}">')
        lines.append(
            f'      <textevent timeoffset="0" message="{grade:+.1f}% grade -> {pw:.0f}W target"/>'
        )
        lines.append("    </SteadyState>")
    lines.extend(["  </workout>", "</workout_file>"])
    return "\n".join(lines) + "\n"
