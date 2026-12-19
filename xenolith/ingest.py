"""Data ingestion, idle-tail trimming, pairing, and safe read-only discovery.

All readers are strictly read-only against existing user files. Uploaded
content is kept in memory or written only inside XENOLITH's own data directory.
"""

from __future__ import annotations

import csv
import io
import json
import math
import pathlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple


@dataclass
class RideSeries:
    dataset_id: str
    title: str
    source_kind: str  # "single_power", "dual_ble", "compare_run", "synthetic"
    timestamps: List[float] = field(default_factory=list)  # seconds from start
    iso_start: Optional[str] = None
    watts: List[float] = field(default_factory=list)  # primary / pedal power
    secondary_watts: List[Optional[float]] = field(default_factory=list)  # trainer power
    watts_3s: List[Optional[float]] = field(default_factory=list)
    watts_30s: List[Optional[float]] = field(default_factory=list)
    cadence: List[Optional[float]] = field(default_factory=list)
    heart: List[Optional[float]] = field(default_factory=list)
    balance_pct: List[Optional[float]] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_summary(self) -> Dict[str, Any]:
        active = [w for w in self.watts if w is not None and w > 0]
        dur = self.timestamps[-1] - self.timestamps[0] if len(self.timestamps) >= 2 else 0.0
        return {
            "id": self.dataset_id,
            "title": self.title,
            "kind": self.source_kind,
            "samples": len(self.watts),
            "active_samples": len(active),
            "duration_s": round(dur, 1),
            "has_secondary": any(v is not None for v in self.secondary_watts),
            "has_hr": any(v is not None for v in self.heart),
            "has_cadence": any(v is not None for v in self.cadence),
            "avg_w": round(sum(active) / len(active), 1) if active else 0.0,
            "max_w": round(max(active), 1) if active else 0.0,
            "iso_start": self.iso_start,
            "meta": self.meta,
        }


@dataclass
class SaunaSession:
    start_iso: str
    end_iso: str
    start_ts: float
    end_ts: float
    duration_s: float
    kwh: float
    usd: float
    volts: Optional[float]
    amps: Optional[float]
    estimated: bool
    note: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "start_iso": self.start_iso,
            "end_iso": self.end_iso,
            "start_ts": self.start_ts,
            "duration_s": round(self.duration_s, 1),
            "duration_min": round(self.duration_s / 60.0, 1),
            "kwh": round(self.kwh, 3),
            "usd": round(self.usd, 2),
            "volts": self.volts,
            "amps": self.amps,
            "estimated": self.estimated,
            "note": self.note,
        }


import re

_FRAC_RE = re.compile(r"\.(\d+)([+\-Z]|$)")


def _parse_iso(value: str) -> Optional[datetime]:
    if not value:
        return None
    s = value.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    # Python 3.9 fromisoformat requires 0, 3, or 6 fractional-second digits.
    m = _FRAC_RE.search(s)
    if m:
        frac = m.group(1)
        if len(frac) not in (3, 6):
            norm_frac = (frac + "000000")[:6]
            s = s[:m.start(1)] + norm_frac + s[m.end(1):]
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def _to_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    s = str(value).strip()
    if not s or s.lower() in {"none", "null", "nan", "na", "-"}:
        return None
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def trim_idle_edges(
    times: List[float],
    watts: List[Optional[float]],
    extras: Dict[str, List[Optional[float]]],
    min_active_w: float = 20.0,
    pad_samples: int = 8,
    max_trailing_zero_s: float = 90.0,
) -> Tuple[List[float], List[float], Dict[str, List[Optional[float]]], int]:
    """Strip leading/trailing overnight idle tails where watts stay null or zero.

    Returns (trimmed_times, trimmed_watts, trimmed_extras, dropped_count).
    """
    n = len(watts)
    if n == 0:
        return [], [], {k: [] for k in extras}, 0

    active_idx = [i for i, w in enumerate(watts) if w is not None and w >= min_active_w]
    if not active_idx:
        return [], [], {k: [] for k in extras}, n

    lo = max(0, active_idx[0] - pad_samples)
    hi = min(n, active_idx[-1] + pad_samples + 1)

    # Also detect huge trailing zero block after a ride ended.
    last_active_t = times[active_idx[-1]]
    while hi - 1 > active_idx[-1] and times[hi - 1] - last_active_t > max_trailing_zero_s:
        hi -= 1

    t0 = times[lo]
    new_t = [round(times[i] - t0, 3) for i in range(lo, hi)]
    new_w = [float(watts[i]) if watts[i] is not None else 0.0 for i in range(lo, hi)]
    new_ex = {k: vals[lo:hi] for k, vals in extras.items()}
    dropped = n - (hi - lo)
    return new_t, new_w, new_ex, dropped


def parse_single_power_csv(text: str, dataset_id: str, title: str) -> RideSeries:
    """Parse timestamped single-power CSVs (e.g., rally_race_*.csv or generic exports)."""
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("CSV has no header row")
    cols = {c.strip().lower(): c for c in reader.fieldnames}

    t_col = next((cols[k] for k in ("timestamp", "timestamp_utc", "time", "date", "t", "seconds") if k in cols), None)
    w_col = next((cols[k] for k in ("watts", "power", "pedal_w", "direct_pedal_w", "p") if k in cols), None)
    s_col = next((cols[k] for k in ("core_w", "trainer_w", "kickr_w", "secondary_watts") if k in cols), None)
    w3_col = cols.get("watts_3s") or cols.get("p3")
    w30_col = cols.get("watts_30s") or cols.get("p30")
    cad_col = next((cols[k] for k in ("cadence", "rpm", "cad") if k in cols), None)
    hr_col = next((cols[k] for k in ("heart", "hr", "heart_rate", "bpm") if k in cols), None)
    bal_col = cols.get("balance_pct") or cols.get("balance")

    if w_col is None:
        raise ValueError(f"No power column found in headers: {reader.fieldnames}")

    raw_t: List[float] = []
    raw_w: List[Optional[float]] = []
    raw_sec: List[Optional[float]] = []
    raw_w3: List[Optional[float]] = []
    raw_w30: List[Optional[float]] = []
    raw_cad: List[Optional[float]] = []
    raw_hr: List[Optional[float]] = []
    raw_bal: List[Optional[float]] = []

    base_dt: Optional[datetime] = None
    first_iso: Optional[str] = None

    for idx, row in enumerate(reader):
        if t_col:
            tv = (row.get(t_col) or "").strip()
            dt = _parse_iso(tv)
            if dt is not None:
                if base_dt is None:
                    base_dt = dt
                    first_iso = dt.isoformat()
                t_sec = (dt - base_dt).total_seconds()
            else:
                nf = _to_float(tv)
                t_sec = nf if nf is not None else float(idx)
        else:
            t_sec = float(idx)

        w_val = _to_float(row.get(w_col))
        if w_val is not None and (w_val < 0 or w_val > 2500):
            w_val = None

        raw_t.append(t_sec)
        raw_w.append(w_val)
        raw_sec.append(_to_float(row.get(s_col)) if s_col else None)
        raw_w3.append(_to_float(row.get(w3_col)) if w3_col else None)
        raw_w30.append(_to_float(row.get(w30_col)) if w30_col else None)
        raw_cad.append(_to_float(row.get(cad_col)) if cad_col else None)
        raw_hr.append(_to_float(row.get(hr_col)) if hr_col else None)
        raw_bal.append(_to_float(row.get(bal_col)) if bal_col else None)

    extras = {
        "secondary": raw_sec,
        "w3": raw_w3,
        "w30": raw_w30,
        "cad": raw_cad,
        "hr": raw_hr,
        "bal": raw_bal,
    }
    trimmed_t, trimmed_w, trimmed_ex, dropped = trim_idle_edges(raw_t, raw_w, extras)
    kind = "dual_ble" if s_col and any(v is not None for v in trimmed_ex["secondary"]) else "single_power"
    return RideSeries(
        dataset_id=dataset_id,
        title=title,
        source_kind=kind,
        timestamps=trimmed_t,
        iso_start=first_iso,
        watts=trimmed_w,
        secondary_watts=trimmed_ex["secondary"],
        watts_3s=trimmed_ex["w3"],
        watts_30s=trimmed_ex["w30"],
        cadence=trimmed_ex["cad"],
        heart=trimmed_ex["hr"],
        balance_pct=trimmed_ex["bal"],
        meta={"raw_rows": len(raw_w), "dropped_idle_rows": dropped},
    )


def _classify_dual_source(name: str) -> str:
    low = name.lower()
    if any(k in low for k in ("rally", "pedal", "assioma", "vector", "garmin")):
        return "primary"
    if any(k in low for k in ("kickr", "core", "trainer", "tacx", "zwift")):
        return "secondary"
    return "unknown"


def parse_interleaved_dual_csv(text: str, dataset_id: str, title: str, bin_s: float = 1.0) -> RideSeries:
    """Parse interleaved BLE event CSVs with columns (timestamp_utc, source, watts).

    Bins each source independently into 1-second buckets so paired points are aligned
    on a uniform grid without naive forward-fill distortion.
    """
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("Empty dual-source CSV")
    cols = {c.strip().lower(): c for c in reader.fieldnames}
    t_col = cols.get("timestamp_utc") or cols.get("timestamp") or cols.get("time")
    src_col = cols.get("source") or cols.get("sensor") or cols.get("device")
    w_col = cols.get("watts") or cols.get("power")
    if not (t_col and src_col and w_col):
        raise ValueError(f"Expected timestamp/source/watts columns, got {reader.fieldnames}")

    events: List[Tuple[float, str, float]] = []
    sources_seen: Dict[str, int] = {}
    base_dt: Optional[datetime] = None
    first_iso: Optional[str] = None

    for row in reader:
        dt = _parse_iso(row.get(t_col) or "")
        w = _to_float(row.get(w_col))
        src = (row.get(src_col) or "").strip()
        if dt is None or w is None or not src or w < 0 or w > 2500:
            continue
        if base_dt is None:
            base_dt = dt
            first_iso = dt.isoformat()
        t_sec = (dt - base_dt).total_seconds()
        events.append((t_sec, src, w))
        sources_seen[src] = sources_seen.get(src, 0) + 1

    if not events:
        raise ValueError("No valid dual-source samples parsed")

    # Assign primary (pedal) and secondary (trainer) roles cleanly.
    sorted_srcs = sorted(sources_seen.keys(), key=lambda s: -sources_seen[s])
    primary_name: Optional[str] = None
    secondary_name: Optional[str] = None
    for s in sorted_srcs:
        role = _classify_dual_source(s)
        if role == "primary" and primary_name is None:
            primary_name = s
        elif role == "secondary" and secondary_name is None:
            secondary_name = s
    if primary_name is None:
        primary_name = sorted_srcs[0]
    if secondary_name is None and len(sorted_srcs) > 1:
        secondary_name = next(s for s in sorted_srcs if s != primary_name)

    p_bins: Dict[int, List[float]] = {}
    s_bins: Dict[int, List[float]] = {}
    max_bin = 0
    for t_sec, src, w in events:
        b = int(math.floor(t_sec / bin_s))
        if b > max_bin:
            max_bin = b
        if src == primary_name:
            p_bins.setdefault(b, []).append(w)
        elif src == secondary_name:
            s_bins.setdefault(b, []).append(w)

    ts: List[float] = []
    pw: List[float] = []
    sw: List[Optional[float]] = []
    paired_count = 0
    for b in range(max_bin + 1):
        pv = p_bins.get(b)
        sv = s_bins.get(b)
        if pv is None and sv is None:
            continue
        ts.append(round(b * bin_s, 2))
        p_avg = round(sum(pv) / len(pv), 2) if pv else 0.0
        s_avg = round(sum(sv) / len(sv), 2) if sv else None
        if pv and sv:
            paired_count += 1
        pw.append(p_avg if pv else (s_avg or 0.0))
        sw.append(s_avg if pv else None)

    return RideSeries(
        dataset_id=dataset_id,
        title=title,
        source_kind="dual_ble",
        timestamps=ts,
        iso_start=first_iso,
        watts=pw,
        secondary_watts=sw,
        meta={
            "primary_source": primary_name,
            "secondary_source": secondary_name,
            "raw_events": len(events),
            "paired_bins": paired_count,
            "bin_s": bin_s,
            "sources_seen": sources_seen,
        },
    )


def parse_compare_runs_jsonl(path: pathlib.Path) -> List[RideSeries]:
    """Read training-hub compare_runs.jsonl with sign-flip-safe role assignment."""
    runs: List[RideSeries] = []
    if not path.exists():
        return runs
    for idx, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        samples = obj.get("samples") or []
        if not samples:
            continue
        labels = obj.get("labels") or {}
        tunnel_lbl = str(labels.get("tunnel") or obj.get("tunnel_source") or "tunnel").lower()
        direct_lbl = str(labels.get("direct") or obj.get("direct_source") or "direct").lower()
        # Swapped when tunnel carried KICKR and direct carried Rally pedals.
        swapped = ("kickr" in tunnel_lbl or "core" in tunnel_lbl) and ("pedal" in direct_lbl or "rally" in direct_lbl)

        ts: List[float] = []
        pw: List[float] = []
        sw: List[Optional[float]] = []
        hr: List[Optional[float]] = []
        cad: List[Optional[float]] = []
        t0: Optional[float] = None
        for s_idx, s in enumerate(samples):
            st = _to_float(s.get("t"))
            if st is None:
                st = float(s_idx)
            if t0 is None:
                t0 = st
            tw = _to_float(s.get("tunnel_w"))
            dw = _to_float(s.get("direct_w") if "direct_w" in s else s.get("core_w"))
            if swapped:
                pedal_v, core_v = dw, tw
            else:
                pedal_v, core_v = tw, dw
            if pedal_v is None and core_v is None:
                continue
            ts.append(round(st - t0, 2))
            pw.append(pedal_v if pedal_v is not None else (core_v or 0.0))
            sw.append(core_v)
            hr.append(_to_float(s.get("heart") or s.get("hr")))
            cad.append(_to_float(s.get("cadence") or s.get("rpm")))

        if len(ts) < 5:
            continue
        factor = _to_float(obj.get("brake_factor") or obj.get("factor"))
        started = str(obj.get("started_at") or obj.get("at") or f"run-{idx}")
        label_str = f"Compare #{idx} ({started[:10]})"
        if factor is not None:
            label_str += f" [f={factor:.3f}]"
        runs.append(
            RideSeries(
                dataset_id=f"compare_{idx:02d}",
                title=label_str,
                source_kind="compare_run",
                timestamps=ts,
                iso_start=started,
                watts=pw,
                secondary_watts=sw,
                cadence=cad,
                heart=hr,
                meta={
                    "run_index": idx,
                    "brake_factor": factor,
                    "swapped_fixed": swapped,
                    "tunnel_label": tunnel_lbl,
                    "direct_label": direct_lbl,
                    "note": obj.get("note") or "",
                },
            )
        )
    return runs


def parse_sauna_jsonl(path: pathlib.Path) -> List[SaunaSession]:
    """Read hq_sauna_sessions.jsonl (read-only) into completed SaunaSession records."""
    if not path.exists():
        return []
    sessions: List[SaunaSession] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if obj.get("event") != "off":
            continue
        on_iso = str(obj.get("on_at") or "")
        off_iso = str(obj.get("off_at") or "")
        dt_on = _parse_iso(on_iso)
        dt_off = _parse_iso(off_iso)
        if dt_on is None or dt_off is None:
            continue
        dur = _to_float(obj.get("duration_sec"))
        if dur is None:
            dur = max(0.0, (dt_off - dt_on).total_seconds())
        kwh = _to_float(obj.get("kwh")) or 0.0
        usd = _to_float(obj.get("usd")) or 0.0
        note = str(obj.get("note") or "")
        sessions.append(
            SaunaSession(
                start_iso=on_iso,
                end_iso=off_iso,
                start_ts=dt_on.timestamp(),
                end_ts=dt_off.timestamp(),
                duration_s=dur,
                kwh=kwh,
                usd=usd,
                volts=_to_float(obj.get("volts")),
                amps=_to_float(obj.get("amps")),
                estimated="estimated" in note.lower(),
                note=note,
            )
        )
    sessions.sort(key=lambda s: s.start_ts)
    return sessions


def auto_parse_csv(text: str, dataset_id: str, title: str) -> RideSeries:
    """Detect whether CSV is interleaved dual-BLE or tabular single/dual power."""
    first_line = next((ln for ln in text.splitlines() if ln.strip()), "")
    low = first_line.lower()
    if "source" in low and ("watts" in low or "power" in low):
        return parse_interleaved_dual_csv(text, dataset_id, title)
    return parse_single_power_csv(text, dataset_id, title)


def build_synthetic_dual_demo(seed: int = 42) -> RideSeries:
    """Deterministic realistic dual-power ride for offline testing and demos."""
    import random

    rng = random.Random(seed)
    ts: List[float] = []
    pw: List[float] = []
    sw: List[Optional[float]] = []
    hr: List[Optional[float]] = []
    cad: List[Optional[float]] = []

    # 15-minute stepped + rolling interval session with a realistic -22W offset + 1.07x slope + 1s lag
    prev_pedal = 120.0
    hr_val = 112.0
    for t in range(900):
        if t < 180:
            base = 130.0 + 0.15 * t
        elif t < 300:
            base = 185.0 + 8.0 * math.sin(t / 9.0)
        elif t < 390:
            base = 245.0 + 12.0 * math.sin(t / 7.0)
        elif t < 480:
            base = 140.0
        elif t < 600:
            base = 295.0 + 15.0 * math.sin(t / 6.0)
        elif t < 720:
            base = 330.0 if (t // 20) % 2 == 0 else 190.0
        else:
            base = 165.0 - 0.3 * (t - 720)
        pedal = max(60.0, base + rng.gauss(0, 6.0))
        # Trainer tracks pedal with affine error + mild thermal drift + 1s lag
        drift = 0.008 * t
        trainer = max(0.0, -22.0 + 1.07 * prev_pedal + drift + rng.gauss(0, 3.2))
        prev_pedal = pedal
        target_hr = 100.0 + 0.24 * pedal
        hr_val += 0.04 * (target_hr - hr_val)
        rpm = 78.0 + 0.055 * pedal + rng.gauss(0, 1.4)

        ts.append(float(t))
        pw.append(round(pedal, 1))
        sw.append(round(trainer, 1))
        hr.append(round(hr_val, 1))
        cad.append(round(rpm, 1))

    return RideSeries(
        dataset_id="synthetic_demo",
        title="Synthetic Stepped Dual-Power Calibration (900s)",
        source_kind="synthetic",
        timestamps=ts,
        iso_start="2026-12-18T18:00:00+00:00",
        watts=pw,
        secondary_watts=sw,
        cadence=cad,
        heart=hr,
        meta={"true_offset_w": -22.0, "true_slope": 1.07, "true_lag_s": 1, "true_drift_w_per_s": 0.008},
    )


def discover_local_datasets(workspace_root: pathlib.Path, shared_root: pathlib.Path) -> Dict[str, Any]:
    """Safely discover available read-only telemetry, sauna, and binary files."""
    rides: Dict[str, RideSeries] = {}

    candidates = [
        ("rally_race_20261208", "Rally Race · 2026-12-08", shared_root / "rally_race_2026-12-08.csv"),
        (
            "core_ble_baseline",
            "KICKR CORE 7A68 Baseline · Dec 11 07:16",
            workspace_root / "kickr-core-7a68-direct-ble-baseline-2026-12-11.csv",
        ),
        (
            "core_ble_followup",
            "KICKR CORE 7A68 Follow-up · Dec 11 07:33",
            workspace_root / "kickr-core-7a68-direct-ble-followup-2026-12-11.csv",
        ),
        (
            "kickr_rally_0805",
            "KICKR vs Rally · Dec 11 08:05",
            workspace_root / "kickr-rally-direct-ble-20261211-080501.csv",
        ),
    ]
    for ds_id, label, path in candidates:
        if path.exists() and path.is_file():
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
                series = auto_parse_csv(text, ds_id, label)
                if series.watts:
                    series.meta["source_file"] = path.name
                    rides[ds_id] = series
            except Exception:
                continue

    compare_path = workspace_root / "training-hub" / "compare_runs.jsonl"
    for run in parse_compare_runs_jsonl(compare_path):
        rides[run.dataset_id] = run

    # Always include synthetic demo for clean offline verification.
    demo = build_synthetic_dual_demo()
    rides[demo.dataset_id] = demo

    sauna_sessions = parse_sauna_jsonl(shared_root / "hq_sauna_sessions.jsonl")
    fw_path = workspace_root / "fw-re" / "flash_template.bin"
    binary_sources = []
    if fw_path.exists() and fw_path.is_file():
        binary_sources.append({
            "id": "kickr_fw_1536",
            "title": "KICKR CORE Firmware Image (512 KB, read-only)",
            "size": fw_path.stat().st_size,
            "path": fw_path,
        })

    return {
        "rides": rides,
        "sauna": sauna_sessions,
        "binaries": binary_sources,
    }


def extract_pairs(series: RideSeries, min_watts: float = 40.0) -> Tuple[List[float], List[float], List[float]]:
    """Return aligned (times, primary_watts, secondary_watts) where both sensors are active."""
    t_out: List[float] = []
    p_out: List[float] = []
    s_out: List[float] = []
    for t, p, s in zip(series.timestamps, series.watts, series.secondary_watts):
        if p is not None and s is not None and p >= min_watts and s >= 10.0:
            t_out.append(float(t))
            p_out.append(float(p))
            s_out.append(float(s))
    return t_out, p_out, s_out


def resample_uniform(times: List[float], values: List[float], dt: float = 1.0) -> Tuple[List[float], List[float]]:
    """Linearly resample an irregular series onto a uniform grid of step dt."""
    if len(times) < 2:
        return list(times), list(values)
    t_start = times[0]
    t_end = times[-1]
    if t_end <= t_start:
        return [t_start], [values[0]]
    n = int(math.floor((t_end - t_start) / dt)) + 1
    n = min(n, 20000)
    out_t: List[float] = []
    out_v: List[float] = []
    j = 0
    last_i = len(times) - 1
    for k in range(n):
        tq = t_start + k * dt
        while j < last_i and times[j + 1] < tq:
            j += 1
        if j >= last_i:
            v = values[last_i]
        else:
            t0, t1 = times[j], times[j + 1]
            span = t1 - t0
            frac = (tq - t0) / span if span > 1e-9 else 0.0
            v = values[j] + frac * (values[j + 1] - values[j])
        out_t.append(round(tq, 3))
        out_v.append(v)
    return out_t, out_v
