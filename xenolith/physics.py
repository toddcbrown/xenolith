"""Aerodynamic road-power physics, ISA altitude air density, GPX parsing, and optimal pacing.

Replaces subscription pacing simulators with a deterministic physics & optimization engine:
  - International Standard Atmosphere barometric pressure & air density (rho)
  - Altitude-induced sustainable power (FTP/CP) drop above ~500-1000 m
  - Steady-state cubic road-power solver with headwind/tailwind (vg + vw)^2 * vg
  - GPX route parser (XML stdlib) + built-in benchmark courses (incl. Utah canyon climb)
  - Optimal variable-watt pacing solver using marginal-time-saved equalization under
    a finite W'bal anaerobic constraint + Ghost Duel comparison (Constant vs Optimal)
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple

GRAVITY = 9.80665
R_DRY_AIR = 287.058


def air_density_isa(altitude_m: float, temp_c: float = 20.0) -> Tuple[float, float]:
    """Return (rho kg/m^3, pressure_pa) via barometric formula + ideal gas law."""
    h = max(-200.0, min(6000.0, float(altitude_m)))
    p0 = 101325.0
    t0 = 288.15
    lapse = 0.0065
    pressure_pa = p0 * ((1.0 - lapse * h / t0) ** 5.25588)
    temp_k = max(230.0, min(330.0, float(temp_c) + 273.15))
    rho = pressure_pa / (R_DRY_AIR * temp_k)
    return rho, pressure_pa


def altitude_cp_factor(altitude_m: float, acclimatized: bool = False) -> float:
    """Estimate fraction of sea-level aerobic power available at elevation.

    Empirical literature approximation (~0.6-1.0% drop per 100m above 500m-1000m).
    """
    h = max(0.0, float(altitude_m))
    threshold = 850.0 if acclimatized else 500.0
    if h <= threshold:
        return 1.0
    km_above = (h - threshold) / 1000.0
    rate = 0.062 if acclimatized else 0.075
    return max(0.65, 1.0 - rate * km_above)


def power_for_speed(
    vg: float,
    grade_frac: float,
    mass_kg: float,
    cda: float,
    crr: float,
    rho: float,
    wind_mps: float = 0.0,
    drivetrain_loss: float = 0.025,
) -> float:
    """Pedal power (watts) required to hold ground speed vg (m/s)."""
    if vg <= 0.0:
        return 0.0
    theta = math.atan(grade_frac)
    f_grav = mass_kg * GRAVITY * math.sin(theta)
    f_roll = mass_kg * GRAVITY * math.cos(theta) * crr
    v_air = vg + wind_mps  # positive wind_mps = headwind
    f_aero = 0.5 * cda * rho * v_air * abs(v_air)
    p_wheel = (f_grav + f_roll + f_aero) * vg
    if p_wheel <= 0.0:
        return 0.0
    return p_wheel / max(0.85, 1.0 - drivetrain_loss)


def solve_speed_for_power(
    power_w: float,
    grade_frac: float,
    mass_kg: float,
    cda: float,
    crr: float,
    rho: float,
    wind_mps: float = 0.0,
    drivetrain_loss: float = 0.025,
) -> float:
    """Solve steady-state ground speed (m/s) for a given rider power via safeguarded bisection."""
    if power_w <= 0.0 and grade_frac >= 0.0:
        return 0.5
    p_target = max(0.0, power_w)
    lo = 0.4
    hi = 32.0
    # Expand upper bound for fast descents
    while power_for_speed(hi, grade_frac, mass_kg, cda, crr, rho, wind_mps, drivetrain_loss) < p_target and hi < 60.0:
        hi += 10.0
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        pm = power_for_speed(mid, grade_frac, mass_kg, cda, crr, rho, wind_mps, drivetrain_loss)
        if pm < p_target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def power_breakdown(
    vg: float,
    grade_frac: float,
    mass_kg: float,
    cda: float,
    crr: float,
    rho: float,
    wind_mps: float = 0.0,
    drivetrain_loss: float = 0.025,
) -> Dict[str, float]:
    """Decompose steady-state power into aero, gravity, rolling, and drivetrain watts."""
    theta = math.atan(grade_frac)
    f_grav = mass_kg * GRAVITY * math.sin(theta)
    f_roll = mass_kg * GRAVITY * math.cos(theta) * crr
    v_air = vg + wind_mps
    f_aero = 0.5 * cda * rho * v_air * abs(v_air)
    p_grav = f_grav * vg
    p_roll = f_roll * vg
    p_aero = f_aero * vg
    p_wheel = max(0.0, p_grav + p_roll + p_aero)
    p_total = p_wheel / max(0.85, 1.0 - drivetrain_loss)
    p_dt = p_total - p_wheel
    return {
        "aero_w": round(p_aero, 1),
        "gravity_w": round(p_grav, 1),
        "rolling_w": round(p_roll, 1),
        "drivetrain_w": round(p_dt, 1),
        "total_w": round(p_total, 1),
    }


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def parse_gpx_to_segments(gpx_text: str, seg_len_m: float = 250.0, max_segs: int = 80) -> Dict[str, Any]:
    """Parse a GPX XML track into uniform-distance slope/altitude segments."""
    root = ET.fromstring(gpx_text)
    pts: List[Tuple[float, float, float]] = []  # (lat, lon, ele)
    for elem in root.iter():
        if elem.tag.endswith("trkpt"):
            lat = elem.attrib.get("lat")
            lon = elem.attrib.get("lon")
            if lat is None or lon is None:
                continue
            ele = 0.0
            for child in elem:
                if child.tag.endswith("ele") and child.text:
                    try:
                        ele = float(child.text.strip())
                    except ValueError:
                        pass
            pts.append((float(lat), float(lon), ele))
    if len(pts) < 4:
        raise ValueError("GPX contains fewer than 4 track points")

    cum_d = [0.0]
    for i in range(1, len(pts)):
        d = _haversine_m(pts[i - 1][0], pts[i - 1][1], pts[i][0], pts[i][1])
        cum_d.append(cum_d[-1] + d)
    total_m = cum_d[-1]
    if total_m < 200.0:
        raise ValueError("GPX route too short (<200m)")

    eff_len = max(seg_len_m, total_m / max_segs)
    n_segs = max(4, min(max_segs, int(round(total_m / eff_len))))
    step = total_m / n_segs

    def ele_at(dist: float) -> float:
        for i in range(1, len(cum_d)):
            if cum_d[i] >= dist:
                span = cum_d[i] - cum_d[i - 1]
                f = (dist - cum_d[i - 1]) / span if span > 1e-6 else 0.0
                return pts[i - 1][2] + f * (pts[i][2] - pts[i - 1][2])
        return pts[-1][2]

    segs = []
    for k in range(n_segs):
        d0 = k * step
        d1 = (k + 1) * step
        e0 = ele_at(d0)
        e1 = ele_at(d1)
        grade = max(-0.18, min(0.20, (e1 - e0) / step))
        segs.append({
            "idx": k,
            "dist_m": round(step, 1),
            "start_m": round(d0, 1),
            "ele_m": round(0.5 * (e0 + e1), 1),
            "grade_pct": round(grade * 100.0, 2),
            "wind_mps": 0.0,
        })
    return {"name": "Uploaded GPX Route", "total_m": round(total_m, 1), "segments": segs}


def builtin_courses() -> Dict[str, Dict[str, Any]]:
    """Built-in benchmark courses including a high-elevation Utah canyon climb."""
    def make_course(cid: str, name: str, base_ele: float, profile_fn, total_m: float, n_segs: int = 36) -> Dict[str, Any]:
        step = total_m / n_segs
        segs = []
        ele = base_ele
        for k in range(n_segs):
            frac = (k + 0.5) / n_segs
            grade_pct, wind = profile_fn(frac)
            ele_mid = ele + 0.5 * step * (grade_pct / 100.0)
            ele += step * (grade_pct / 100.0)
            segs.append({
                "idx": k,
                "dist_m": round(step, 1),
                "start_m": round(k * step, 1),
                "ele_m": round(ele_mid, 1),
                "grade_pct": round(grade_pct, 2),
                "wind_mps": round(wind, 2),
            })
        return {"id": cid, "name": name, "total_m": total_m, "segments": segs}

    return {
        "wasatch_canyon": make_course(
            "wasatch_canyon",
            "Wasatch Foothill Out-and-Back (12 km · Utah Altitude)",
            1420.0,
            lambda f: (
                (6.8 + 1.8 * math.sin(f * 14.0), 1.6) if f < 0.48
                else (-5.5 + 1.4 * math.sin(f * 12.0), -1.4)
            ),
            12000.0,
            36,
        ),
        "rolling_crit": make_course(
            "rolling_crit",
            "Punchy Rolling Circuit (10 km)",
            180.0,
            lambda f: (5.2 * math.sin(f * 6.0 * math.pi) + 2.1 * math.cos(f * 10.0 * math.pi), 2.5 * math.sin(f * 2.0 * math.pi)),
            10000.0,
            40,
        ),
        "windy_tt": make_course(
            "windy_tt",
            "Exposed Headwind/Tailwind TT (16 km)",
            90.0,
            lambda f: (0.4 * math.sin(f * 4.0 * math.pi), 5.0 if f < 0.5 else -5.0),
            16000.0,
            32,
        ),
        "alpe_gradient": make_course(
            "alpe_gradient",
            "High Alpine Summit Finish (11 km)",
            980.0,
            lambda f: (7.5 + 3.0 * math.sin(f * 8.0 * math.pi) + 1.5 * f, 0.8),
            11000.0,
            34,
        ),
    }


def simulate_pacing_plan(
    segments: List[Dict[str, Any]],
    powers_w: List[float],
    mass_kg: float = 82.0,
    cda: float = 0.30,
    crr: float = 0.004,
    cp_w: float = 250.0,
    w_prime_j: float = 18000.0,
    temp_c: float = 20.0,
    wind_offset_mps: float = 0.0,
    drivetrain_loss: float = 0.025,
    altitude_acclimatized: bool = False,
) -> Dict[str, Any]:
    """Forward simulate rider speed, elapsed time, energy, and W'bal across segments."""
    wb = float(w_prime_j)
    min_wb = wb
    elapsed = 0.0
    total_kj = 0.0
    rows = []
    for seg, pw in zip(segments, powers_w):
        dist = float(seg["dist_m"])
        ele = float(seg.get("ele_m", 0.0))
        grade = float(seg.get("grade_pct", 0.0)) / 100.0
        wind = float(seg.get("wind_mps", 0.0)) + wind_offset_mps
        rho, _ = air_density_isa(ele, temp_c)
        eff_cp = cp_w * altitude_cp_factor(ele, altitude_acclimatized)
        p_use = max(0.0, float(pw))

        # On steep descents above ~45 km/h coasting is often faster/safer.
        v_coast = solve_speed_for_power(0.0, grade, mass_kg, cda, crr, rho, wind, drivetrain_loss)
        if grade < -0.04 and v_coast > 13.0:
            p_eff = min(p_use, 80.0)
        else:
            p_eff = p_use
        vg = solve_speed_for_power(p_eff, grade, mass_kg, cda, crr, rho, wind, drivetrain_loss)
        dt = dist / max(0.5, vg)
        elapsed += dt
        total_kj += (p_eff * dt) / 1000.0

        if p_eff > eff_cp:
            wb -= (p_eff - eff_cp) * dt
        else:
            dcp = eff_cp - p_eff
            tau = 546.0 * math.exp(-0.01 * max(0.0, dcp)) + 316.0
            wb += ((w_prime_j - wb) / tau) * dt
        wb = max(0.0, min(w_prime_j, wb))
        min_wb = min(min_wb, wb)
        bd = power_breakdown(vg, grade, mass_kg, cda, crr, rho, wind, drivetrain_loss)

        rows.append({
            "idx": seg["idx"],
            "start_m": seg["start_m"],
            "dist_m": dist,
            "ele_m": ele,
            "grade_pct": seg["grade_pct"],
            "wind_mps": round(wind, 2),
            "rho": round(rho, 3),
            "eff_cp_w": round(eff_cp, 1),
            "power_w": round(p_eff, 1),
            "speed_kmh": round(vg * 3.6, 2),
            "time_s": round(dt, 2),
            "cum_time_s": round(elapsed, 1),
            "wbal_kj": round(wb / 1000.0, 2),
            "aero_pct": round(bd["aero_w"] / max(1.0, bd["total_w"]) * 100.0, 1),
        })

    avg_p = (total_kj * 1000.0) / max(1.0, elapsed)
    return {
        "total_time_s": round(elapsed, 1),
        "avg_power_w": round(avg_p, 1),
        "total_kj": round(total_kj, 1),
        "min_wbal_kj": round(min_wb / 1000.0, 2),
        "blew_up": min_wb <= 200.0,
        "segments": rows,
    }


def optimize_course_pacing(
    segments: List[Dict[str, Any]],
    mass_kg: float = 82.0,
    cda: float = 0.30,
    crr: float = 0.004,
    cp_w: float = 250.0,
    w_prime_j: float = 18000.0,
    target_power_w: Optional[float] = None,
    temp_c: float = 20.0,
    wind_offset_mps: float = 0.0,
    drivetrain_loss: float = 0.025,
    altitude_acclimatized: bool = False,
) -> Dict[str, Any]:
    """Find iso-energy optimal variable pacing plan beating flat watts on climbs/headwinds.

    Uses greedy coordinate-descent marginal time-saved transfer between segments:
    repeatedly shifts small watt increments from low-ROI segments (tailwinds/descents)
    to high-ROI segments (steep climbs/headwinds) while holding total work (kJ) constant
    and protecting the rider's W'bal tank above 1.0 kJ.
    """
    n = len(segments)
    if n < 2:
        raise ValueError("Course needs at least 2 segments")
    avg_ele_init = sum(float(s.get("ele_m", 0.0)) for s in segments) / n
    eff_cp_init = cp_w * altitude_cp_factor(avg_ele_init, altitude_acclimatized)
    base_p = float(target_power_w) if target_power_w else eff_cp_init * 0.94
    base_p = max(100.0, min(550.0, base_p))

    flat_powers = [base_p] * n
    flat_sim = simulate_pacing_plan(
        segments, flat_powers, mass_kg, cda, crr, cp_w, w_prime_j, temp_c, wind_offset_mps, drivetrain_loss, altitude_acclimatized
    )
    budget_kj = flat_sim["total_kj"]

    # Initialize optimal plan with mild slope + headwind heuristic before refinement
    opt = [base_p] * n
    for i, seg in enumerate(segments):
        grade = float(seg.get("grade_pct", 0.0))
        wind = float(seg.get("wind_mps", 0.0)) + wind_offset_mps
        if grade < -3.5:
            opt[i] = max(0.0, base_p * 0.25)
        elif grade < -1.0:
            opt[i] = base_p * 0.72
        else:
            boost = 1.0 + max(-0.18, min(0.28, 0.022 * grade + 0.015 * wind))
            opt[i] = min(cp_w * 1.48, max(base_p * 0.65, base_p * boost))

    def rescale_to_budget(vec: List[float]) -> List[float]:
        # Proportional adjustment on pedaling segments so total kJ matches constant-power baseline
        for _ in range(4):
            sim = simulate_pacing_plan(
                segments, vec, mass_kg, cda, crr, cp_w, w_prime_j, temp_c, wind_offset_mps, drivetrain_loss, altitude_acclimatized
            )
            cur = sim["total_kj"]
            if cur < 1e-3:
                break
            ratio = budget_kj / cur
            ratio = max(0.8, min(1.25, ratio))
            vec = [min(cp_w * 1.55, max(0.0, p * ratio)) if p > 20 else p for p in vec]
        return vec

    opt = rescale_to_budget(opt)

    # Coordinate refinement using exact marginal dt/dE across segments
    def seg_time_and_energy(i: int, p: float) -> Tuple[float, float]:
        seg = segments[i]
        rho, _ = air_density_isa(float(seg.get("ele_m", 0.0)), temp_c)
        grade = float(seg.get("grade_pct", 0.0)) / 100.0
        wind = float(seg.get("wind_mps", 0.0)) + wind_offset_mps
        vg = solve_speed_for_power(p, grade, mass_kg, cda, crr, rho, wind, drivetrain_loss)
        dt = float(seg["dist_m"]) / max(0.5, vg)
        return dt, p * dt  # time_s, energy_J

    for step_w in (16.0, 8.0, 4.0):
        for _ in range(18):
            rois = []
            for i in range(n):
                if segments[i]["grade_pct"] < -4.0:
                    continue
                t0, e0 = seg_time_and_energy(i, opt[i])
                p_up = min(cp_w * 1.48, opt[i] + step_w)
                p_dn = max(base_p * 0.45, opt[i] - step_w)
                if p_up - opt[i] > 1.0:
                    t1, e1 = seg_time_and_energy(i, p_up)
                    gain_roi = (t0 - t1) / max(1.0, e1 - e0)
                else:
                    gain_roi = -1.0
                if opt[i] - p_dn > 1.0:
                    t2, e2 = seg_time_and_energy(i, p_dn)
                    loss_roi = (t2 - t0) / max(1.0, e0 - e2)
                else:
                    loss_roi = 1e9
                rois.append((i, gain_roi, loss_roi))
            if not rois:
                break
            best_add = max(rois, key=lambda r: r[1])
            best_cut = min(rois, key=lambda r: r[2])
            if best_add[0] == best_cut[0] or best_add[1] <= best_cut[2] * 1.03:
                break
            trial = opt[:]
            trial[best_add[0]] = min(cp_w * 1.48, trial[best_add[0]] + step_w)
            trial[best_cut[0]] = max(base_p * 0.45, trial[best_cut[0]] - step_w)
            trial_sim = simulate_pacing_plan(
                segments, trial, mass_kg, cda, crr, cp_w, w_prime_j, temp_c, wind_offset_mps, drivetrain_loss, altitude_acclimatized
            )
            if trial_sim["min_wbal_kj"] >= 0.8:
                opt = trial

    opt = rescale_to_budget(opt)
    # Final safety guard against W'bal blow-up: iteratively blend toward feasible flat baseline
    opt_sim = simulate_pacing_plan(
        segments, opt, mass_kg, cda, crr, cp_w, w_prime_j, temp_c, wind_offset_mps, drivetrain_loss, altitude_acclimatized
    )
    if opt_sim["min_wbal_kj"] < 0.8:
        lo_a, hi_a = 0.0, 1.0
        best_opt = flat_powers[:]
        best_sim = flat_sim
        for _ in range(12):
            mid = 0.5 * (lo_a + hi_a)
            cand = [base_p + mid * (p - base_p) for p in opt]
            cand_sim = simulate_pacing_plan(
                segments, cand, mass_kg, cda, crr, cp_w, w_prime_j, temp_c, wind_offset_mps, drivetrain_loss, altitude_acclimatized
            )
            if cand_sim["min_wbal_kj"] >= 0.8:
                best_opt = cand
                best_sim = cand_sim
                lo_a = mid
            else:
                hi_a = mid
        opt = best_opt
        opt_sim = best_sim

    # Also enforce fair avg-power ceiling so optimal never cheats by burning extra watts overall
    if opt_sim["avg_power_w"] > flat_sim["avg_power_w"] * 1.015:
        scale_down = flat_sim["avg_power_w"] / max(1.0, opt_sim["avg_power_w"])
        opt = [p * scale_down for p in opt]
        opt_sim = simulate_pacing_plan(
            segments, opt, mass_kg, cda, crr, cp_w, w_prime_j, temp_c, wind_offset_mps, drivetrain_loss, altitude_acclimatized
        )

    saved_s = round(flat_sim["total_time_s"] - opt_sim["total_time_s"], 1)
    avg_ele = sum(float(s.get("ele_m", 0.0)) for s in segments) / n
    rho_avg, press_avg = air_density_isa(avg_ele, temp_c)

    return {
        "ok": True,
        "environment": {
            "avg_elevation_m": round(avg_ele, 0),
            "air_density_kg_m3": round(rho_avg, 3),
            "pressure_kpa": round(press_avg / 1000.0, 2),
            "sea_level_rho": 1.225,
            "aero_reduction_pct": round((1.0 - rho_avg / 1.225) * 100.0, 1),
            "altitude_cp_factor": round(altitude_cp_factor(avg_ele, altitude_acclimatized), 3),
            "temp_c": temp_c,
            "wind_offset_mps": wind_offset_mps,
        },
        "flat": flat_sim,
        "optimal": opt_sim,
        "seconds_saved": saved_s,
        "pct_faster": round((saved_s / max(1.0, flat_sim["total_time_s"])) * 100.0, 2),
    }
