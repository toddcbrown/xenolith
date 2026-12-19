"""XENOLITH local HTTP API and static asset server (pure Python stdlib)."""

from __future__ import annotations

import base64
import json
import mimetypes
import pathlib
import re
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional

from . import __codename__, __version__
from .ingest import RideSeries, auto_parse_csv, discover_local_datasets, extract_pairs
from .metrology import analyze_dual_power
from .oracle import run_oracle_analysis, save_checkin
from .physics import builtin_courses, optimize_course_pacing, parse_gpx_to_segments
from .physiology import (
    analyze_physiology,
    generate_zwo_calibration_workout,
    generate_zwo_pacing_workout,
    model_thermal_and_training_load,
)
from .signal_lab import (
    analyze_binary_blob,
    build_xenoglyph_spec,
    compute_psd,
    recurrence_matrix,
    render_xenoglyph_svg,
    takens_embedding,
)

THEME_PALETTES = {
    "monolith": {"bg": "#121212", "fg": "#f5f5f0", "dim": "#6e6e6e"},
    "phosphor": {"bg": "#0b0d09", "fg": "#e8c477", "dim": "#6e5d38"},
    "abyss": {"bg": "#091014", "fg": "#a6e6f5", "dim": "#476a75"},
    "paper": {"bg": "#f2f0ea", "fg": "#181818", "dim": "#8b877e"},
}

SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_\-]{1,64}$")


class XenolithState:
    def __init__(self, app_root: pathlib.Path, workspace_root: pathlib.Path, shared_root: pathlib.Path):
        self.app_root = app_root
        self.static_dir = app_root / "static"
        self.workspace_root = workspace_root
        self.shared_root = shared_root
        self.started_at = time.time()
        self.discovered = discover_local_datasets(workspace_root, shared_root)
        self.rides: Dict[str, RideSeries] = self.discovered["rides"]
        self.sauna_sessions = [s.to_dict() for s in self.discovered["sauna"]]
        self.binaries = {b["id"]: b for b in self.discovered["binaries"]}
        self.courses = builtin_courses()
        self._binary_cache: Dict[str, Dict[str, Any]] = {}
        self._oracle_cache: Optional[Dict[str, Any]] = None
        self._upload_counter = 0

    def get_oracle(self, refresh: bool = False) -> Dict[str, Any]:
        if refresh or self._oracle_cache is None:
            self._oracle_cache = run_oracle_analysis(self.workspace_root, self.app_root, self.sauna_sessions)
        return self._oracle_cache

    def next_upload_id(self, prefix: str) -> str:
        self._upload_counter += 1
        return f"{prefix}_{self._upload_counter:03d}"

    def list_datasets(self) -> Dict[str, Any]:
        # Put richest/most interesting rides first
        order = [
            "rally_race_20261208",
            "core_ble_followup",
            "core_ble_baseline",
            "synthetic_demo",
            "kickr_rally_0805",
        ]
        ordered_ids = [i for i in order if i in self.rides] + sorted(
            i for i in self.rides if i not in order
        )
        return {
            "rides": [self.rides[i].to_summary() for i in ordered_ids],
            "binaries": [
                {"id": b["id"], "title": b["title"], "size": b["size"]}
                for b in self.binaries.values()
            ],
            "sauna_count": len(self.sauna_sessions),
            "courses": [
                {"id": c["id"], "name": c["name"], "total_m": c["total_m"], "segments": len(c["segments"])}
                for c in self.courses.values()
            ],
        }

    def analyze_ride_bundle(
        self,
        dataset_id: str,
        window_s: float = 10.0,
        override_cp: Optional[float] = None,
        override_wp: Optional[float] = None,
    ) -> Dict[str, Any]:
        series = self.rides.get(dataset_id)
        if series is None:
            raise KeyError(f"Unknown dataset: {dataset_id}")

        # Cap huge arrays smoothly for browser rendering while preserving full stats
        watts = [float(w or 0.0) for w in series.watts]
        phys = analyze_physiology(watts, override_cp=override_cp, override_wp=override_wp)
        psd = compute_psd(watts, fs_hz=1.0)
        takens = takens_embedding(watts, max_points=620)
        rqa = recurrence_matrix(watts, size=72)
        glyph = build_xenoglyph_spec(
            title=series.title,
            avg_w=phys.get("avg_w", 0.0),
            max_w=phys.get("max_w", 1.0),
            np_w=phys.get("np_w", 0.0),
            chaos_index=phys.get("entropy", {}).get("chaos_index", 0.5),
            spectral_entropy=psd.get("spectral_entropy", 0.5),
            rr=rqa.get("rr", 0.15),
            det=rqa.get("det", 0.5),
            phase_radius=takens.get("phase_radius", 1.2),
        )

        # Downsample timeline for UI scrubber if very long
        n = len(watts)
        stride = max(1, n // 900)
        timeline = []
        wb_diff = phys["wbal"]["skiba_diff"]
        wb_int = phys["wbal"]["skiba_integral"]
        wb_bart = phys["wbal"]["bartram"]
        for i in range(0, n, stride):
            timeline.append({
                "t": round(series.timestamps[i], 1) if i < len(series.timestamps) else float(i),
                "w": round(watts[i], 1),
                "sw": round(series.secondary_watts[i], 1) if i < len(series.secondary_watts) and series.secondary_watts[i] is not None else None,
                "hr": round(series.heart[i], 1) if i < len(series.heart) and series.heart[i] is not None else None,
                "cad": round(series.cadence[i], 1) if i < len(series.cadence) and series.cadence[i] is not None else None,
                "wb_diff": round(wb_diff[i] / 1000.0, 2),
                "wb_int": round(wb_int[i] / 1000.0, 2),
                "wb_bart": round(wb_bart[i] / 1000.0, 2),
            })

        # Strip full-length arrays from payload (timeline carries downsampled W'bal)
        phys_compact = dict(phys)
        phys_compact["wbal"] = {
            "skiba_diff_min_kj": phys["wbal"]["skiba_diff_min_kj"],
            "skiba_int_min_kj": phys["wbal"]["skiba_int_min_kj"],
            "bartram_min_kj": phys["wbal"]["bartram_min_kj"],
        }

        metrology = None
        if any(v is not None for v in series.secondary_watts):
            pt, pp, ps = extract_pairs(series, min_watts=40.0)
            if len(pp) >= 12:
                metrology = analyze_dual_power(pt, pp, ps, window_s=max(2.0, min(60.0, window_s)))

        return {
            "ok": True,
            "summary": series.to_summary(),
            "physiology": phys_compact,
            "psd": psd,
            "takens": takens,
            "recurrence": rqa,
            "xenoglyph": glyph,
            "metrology": metrology,
            "timeline": timeline,
        }

    def get_binary_analysis(self, binary_id: str) -> Dict[str, Any]:
        if binary_id in self._binary_cache:
            return self._binary_cache[binary_id]
        info = self.binaries.get(binary_id)
        if info is None:
            raise KeyError(f"Unknown binary: {binary_id}")
        if "data" in info:
            raw = info["data"]
        else:
            raw = pathlib.Path(info["path"]).read_bytes()
        res = analyze_binary_blob(raw, info["title"])
        res["id"] = binary_id
        self._binary_cache[binary_id] = res
        return res


def make_handler(state: XenolithState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            # Keep stdout quiet except startup banner
            return

        def _send_json(self, payload: Any, status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_text(self, text: str, content_type: str, filename: Optional[str] = None, status: int = 200) -> None:
            body = text.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            if filename:
                safe_name = re.sub(r"[^a-zA-Z0-9._\-]", "_", filename)
                self.send_header("Content-Disposition", f'attachment; filename="{safe_name}"')
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self, max_bytes: int = 6 * 1024 * 1024) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0 or length > max_bytes:
                raise ValueError(f"Invalid payload size: {length}")
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            try:
                if path == "/api/health":
                    self._send_json({
                        "ok": True,
                        "app": "XENOLITH",
                        "version": __version__,
                        "codename": __codename__,
                        "uptime_s": round(time.time() - state.started_at, 1),
                        "rides": len(state.rides),
                        "sauna_sessions": len(state.sauna_sessions),
                        "binaries": len(state.binaries),
                        "courses": len(state.courses),
                    })
                    return

                if path == "/api/datasets":
                    self._send_json(state.list_datasets())
                    return

                if path == "/api/courses":
                    self._send_json({"ok": True, "courses": list(state.courses.values())})
                    return

                if path.startswith("/api/ride/"):
                    ds_id = urllib.parse.unquote(path[len("/api/ride/"):])
                    if not SAFE_ID_RE.match(ds_id):
                        self._send_json({"ok": False, "error": "Invalid dataset id"}, 400)
                        return
                    win = float(qs.get("window", ["10"])[0])
                    cp_q = qs.get("cp", [None])[0]
                    wp_q = qs.get("wp", [None])[0]
                    bundle = state.analyze_ride_bundle(
                        ds_id,
                        window_s=win,
                        override_cp=float(cp_q) if cp_q else None,
                        override_wp=float(wp_q) if wp_q else None,
                    )
                    self._send_json(bundle)
                    return

                if path.startswith("/api/metrology/"):
                    ds_id = urllib.parse.unquote(path[len("/api/metrology/"):])
                    if not SAFE_ID_RE.match(ds_id) or ds_id not in state.rides:
                        self._send_json({"ok": False, "error": "Unknown dataset"}, 404)
                        return
                    win = float(qs.get("window", ["10"])[0])
                    pt, pp, ps = extract_pairs(state.rides[ds_id], min_watts=40.0)
                    self._send_json(analyze_dual_power(pt, pp, ps, window_s=max(2.0, min(60.0, win))))
                    return

                if path == "/api/thermal":
                    self._send_json(model_thermal_and_training_load(state.sauna_sessions))
                    return

                if path == "/api/oracle":
                    refresh = qs.get("refresh", ["0"])[0] == "1"
                    self._send_json(state.get_oracle(refresh=refresh))
                    return

                if path.startswith("/api/binary/"):
                    bin_id = urllib.parse.unquote(path[len("/api/binary/"):])
                    if not SAFE_ID_RE.match(bin_id):
                        self._send_json({"ok": False, "error": "Invalid binary id"}, 400)
                        return
                    self._send_json(state.get_binary_analysis(bin_id))
                    return

                if path == "/api/export/zwo/calibration":
                    ds_id = qs.get("dataset", ["synthetic_demo"])[0]
                    ftp = float(qs.get("ftp", ["250"])[0])
                    targets_q = qs.get("targets", [None])[0]
                    if targets_q:
                        targets = [float(x) for x in targets_q.split(",") if x.strip()]
                    elif ds_id in state.rides:
                        pt, pp, ps = extract_pairs(state.rides[ds_id], min_watts=40.0)
                        if len(pp) >= 12:
                            res = analyze_dual_power(pt, pp, ps)
                            targets = res.get("recommended_targets_w", [140, 200, 260, 310])
                        else:
                            targets = [140, 200, 260, 310]
                    else:
                        targets = [140, 200, 260, 310]
                    xml = generate_zwo_calibration_workout(
                        targets, ftp_w=ftp, name=f"XENOLITH Cal ({ds_id})"
                    )
                    self._send_text(xml, "application/xml; charset=utf-8", f"xenolith-cal-{ds_id}.zwo")
                    return

                if path.startswith("/api/export/xenoglyph/"):
                    ds_id = urllib.parse.unquote(path[len("/api/export/xenoglyph/"):])
                    if not SAFE_ID_RE.match(ds_id) or ds_id not in state.rides:
                        self._send_json({"ok": False, "error": "Unknown dataset"}, 404)
                        return
                    theme = qs.get("theme", ["monolith"])[0]
                    pal = THEME_PALETTES.get(theme, THEME_PALETTES["monolith"])
                    bundle = state.analyze_ride_bundle(ds_id)
                    svg = render_xenoglyph_svg(bundle["xenoglyph"], size=640, fg=pal["fg"], bg=pal["bg"], dim=pal["dim"])
                    self._send_text(svg, "image/svg+xml; charset=utf-8", f"xenoglyph-{ds_id}.svg")
                    return

                # Serve static frontend files safely
                rel = "index.html" if path in ("/", "/index.html") else path.lstrip("/")
                target = (state.static_dir / rel).resolve()
                if not str(target).startswith(str(state.static_dir.resolve())) or not target.is_file():
                    self._send_json({"ok": False, "error": "Not found"}, 404)
                    return
                ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
                data = target.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", f"{ctype}; charset=utf-8" if ctype.startswith(("text/", "application/javascript", "application/json")) else ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
            except KeyError as exc:
                self._send_json({"ok": False, "error": str(exc)}, 404)
            except Exception as exc:
                self._send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, 400)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            try:
                body = self._read_json_body()

                if path == "/api/upload/csv":
                    text = str(body.get("content") or "")
                    name = str(body.get("filename") or "uploaded.csv")[:80]
                    if not text.strip():
                        raise ValueError("Empty CSV content")
                    ds_id = state.next_upload_id("upload")
                    series = auto_parse_csv(text, ds_id, f"Uploaded · {name}")
                    if not series.watts:
                        raise ValueError("No valid power samples found in CSV")
                    state.rides[ds_id] = series
                    self._send_json({"ok": True, "dataset": series.to_summary()})
                    return

                if path == "/api/upload/gpx":
                    text = str(body.get("content") or "")
                    name = str(body.get("filename") or "route.gpx")[:80]
                    course = parse_gpx_to_segments(text)
                    cid = state.next_upload_id("gpx")
                    course["id"] = cid
                    course["name"] = f"GPX · {name}"
                    state.courses[cid] = course
                    self._send_json({"ok": True, "course": course})
                    return

                if path == "/api/upload/binary":
                    b64 = str(body.get("data_b64") or "")
                    name = str(body.get("filename") or "blob.bin")[:80]
                    raw = base64.b64decode(b64)
                    if len(raw) > 4 * 1024 * 1024:
                        raise ValueError("Binary exceeds 4 MB browser analysis cap")
                    bid = state.next_upload_id("bin")
                    state.binaries[bid] = {"id": bid, "title": f"Uploaded · {name}", "size": len(raw), "data": raw}
                    res = state.get_binary_analysis(bid)
                    self._send_json(res)
                    return

                if path == "/api/twinsim":
                    course_id = str(body.get("course_id") or "wasatch_canyon")
                    custom_segs = body.get("custom_segments")
                    if isinstance(custom_segs, list) and len(custom_segs) >= 2:
                        segs = custom_segs
                    elif course_id in state.courses:
                        segs = state.courses[course_id]["segments"]
                    else:
                        raise KeyError(f"Unknown course: {course_id}")

                    res = optimize_course_pacing(
                        segs,
                        mass_kg=float(body.get("mass_kg", 82.0)),
                        cda=float(body.get("cda", 0.30)),
                        crr=float(body.get("crr", 0.004)),
                        cp_w=float(body.get("cp_w", 250.0)),
                        w_prime_j=float(body.get("w_prime_j", 18000.0)),
                        target_power_w=float(body["target_power_w"]) if body.get("target_power_w") else None,
                        temp_c=float(body.get("temp_c", 20.0)),
                        wind_offset_mps=float(body.get("wind_offset_mps", 0.0)),
                        altitude_acclimatized=bool(body.get("altitude_acclimatized", False)),
                    )
                    res["course_id"] = course_id
                    self._send_json(res)
                    return

                if path == "/api/thermal":
                    planned = body.get("planned") or []
                    if not isinstance(planned, list):
                        raise ValueError("planned must be a list")
                    self._send_json(model_thermal_and_training_load(state.sauna_sessions, planned_items=planned))
                    return

                if path == "/api/oracle/checkin":
                    checkin_path = state.app_root / "data" / "checkins.jsonl"
                    rec = save_checkin(checkin_path, body)
                    self._send_json({"ok": True, "checkin": rec, "oracle": state.get_oracle(refresh=True)})
                    return

                if path == "/api/export/zwo/pacing":
                    segs = body.get("segments") or []
                    ftp = float(body.get("ftp_w", 250.0))
                    name = str(body.get("name") or "XENOLITH Optimal Pacing")
                    xml = generate_zwo_pacing_workout(segs, ftp_w=ftp, name=name)
                    self._send_text(xml, "application/xml; charset=utf-8", "xenolith-optimal-pacing.zwo")
                    return

                self._send_json({"ok": False, "error": "Unknown POST endpoint"}, 404)
            except KeyError as exc:
                self._send_json({"ok": False, "error": str(exc)}, 404)
            except Exception as exc:
                self._send_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, 400)

    return Handler


def run_server(
    host: str = "127.0.0.1",
    port: int = 8790,
    app_root: Optional[pathlib.Path] = None,
    workspace_root: Optional[pathlib.Path] = None,
    shared_root: Optional[pathlib.Path] = None,
) -> None:
    app_r = app_root or pathlib.Path(__file__).resolve().parent.parent
    ws_r = workspace_root or app_r.parent
    sh_r = shared_root or pathlib.Path("/Users/toddbrown/OpenBot/Shared")
    state = XenolithState(app_r, ws_r, sh_r)
    server = ThreadingHTTPServer((host, port), make_handler(state))
    print(f"XENOLITH v{__version__} ({__codename__}) listening on http://{host}:{port}/")
    print(f"  rides={len(state.rides)} sauna={len(state.sauna_sessions)} binaries={len(state.binaries)} courses={len(state.courses)}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
