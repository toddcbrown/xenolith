"""Comprehensive verification suite for XENOLITH.

Tests mathematical invariants (Parseval FFT, cubic solver round-trip, W'bal bounds,
optimal pacing beats flat watts, BIC selects true synthetic model M0/M1/M2/M3,
lag finder recovers known offset, valid XML .zwo exports, entropy bounds,
security path-traversal guards) plus read-only checks on discovered local datasets.
"""

import json
import math
import pathlib
import random
import threading
import unittest
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from http.server import ThreadingHTTPServer

from xenolith.ingest import (
    build_synthetic_dual_demo,
    discover_local_datasets,
    extract_pairs,
    parse_interleaved_dual_csv,
    parse_single_power_csv,
)
from xenolith.metrology import analyze_dual_power, apply_lag_alignment, find_optimal_lag
from xenolith.physics import (
    air_density_isa,
    altitude_cp_factor,
    builtin_courses,
    optimize_course_pacing,
    parse_gpx_to_segments,
    power_for_speed,
    solve_speed_for_power,
)
from xenolith.physiology import (
    analyze_physiology,
    compute_wbal_series,
    generate_zwo_calibration_workout,
    generate_zwo_pacing_workout,
    model_thermal_and_training_load,
)
from xenolith.oracle import (
    _extract_one_stream_features,
    build_true_grit_and_decision,
    fit_banister_personal,
)
from xenolith.server import XenolithState, make_handler
from xenolith.signal_lab import (
    analyze_binary_blob,
    build_xenoglyph_spec,
    compute_psd,
    fft_radix2,
    recurrence_matrix,
    render_xenoglyph_svg,
    shannon_entropy_bytes,
    takens_embedding,
)

APP_ROOT = pathlib.Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = APP_ROOT.parent
SHARED_ROOT = pathlib.Path("/Users/toddbrown/OpenBot/Shared")


class TestMetrology(unittest.TestCase):
    def test_lag_recovery_exact_shift(self):
        rng = random.Random(7)
        times = [float(t) for t in range(180)]
        primary = [180.0 + 70.0 * math.sin(t / 7.0) + rng.gauss(0, 2.0) for t in range(180)]
        # Shift secondary so it trails primary by +2 seconds
        secondary = [primary[max(0, t - 2)] * 1.04 - 15.0 for t in range(180)]
        lag = find_optimal_lag(times, primary, secondary, max_lag_s=6)
        self.assertEqual(lag["best_lag_s"], 2)
        self.assertGreater(lag["best_corr"], 0.85)
        at, ap, as_ = apply_lag_alignment(times, primary, secondary, lag["best_lag_s"])
        self.assertGreater(len(ap), 150)

    def test_model_shootout_picks_pure_ratio_m0(self):
        rng = random.Random(11)
        ts = [float(t) for t in range(300)]
        xs = [110.0 + 0.8 * t for t in range(300)]
        ys = [1.08 * x + rng.gauss(0, 1.5) for x in xs]
        res = analyze_dual_power(ts, xs, ys, window_s=5.0)
        self.assertTrue(res["ok"])
        self.assertEqual(res["winner_id"], "M0")

    def test_model_shootout_picks_affine_m1(self):
        rng = random.Random(13)
        ts = [float(t) for t in range(300)]
        xs = [110.0 + 0.8 * t for t in range(300)]
        ys = [-28.0 + 1.12 * x + rng.gauss(0, 1.5) for x in xs]
        res = analyze_dual_power(ts, xs, ys, window_s=5.0)
        self.assertTrue(res["ok"])
        self.assertEqual(res["winner_id"], "M1")
        m1 = next(m for m in res["models"] if m["id"] == "M1")
        self.assertAlmostEqual(m1["params"]["offset_w"], -28.0, delta=4.0)
        self.assertAlmostEqual(m1["params"]["slope"], 1.12, delta=0.03)
        self.assertGreater(len(res["linearization_trap"]), 5)

    def test_synthetic_demo_detects_lag_and_drift_or_affine(self):
        demo = build_synthetic_dual_demo()
        t, p, s = extract_pairs(demo)
        res = analyze_dual_power(t, p, s, window_s=10.0)
        self.assertTrue(res["ok"])
        self.assertEqual(res["lag"]["best_lag_s"], 1)
        self.assertIn(res["winner_id"], ("M1", "M3"))


class TestPhysiology(unittest.TestCase):
    def test_wbal_bounds_and_bartram_faster_recovery(self):
        # 60s hard surge above CP, then 180s recovery below CP
        watts = [340.0] * 60 + [150.0] * 180
        wb_skiba = compute_wbal_series(watts, cp_w=250.0, w_prime_j=18000.0, mode="skiba_diff")
        wb_int = compute_wbal_series(watts, cp_w=250.0, w_prime_j=18000.0, mode="skiba_integral")
        wb_bart = compute_wbal_series(watts, cp_w=250.0, w_prime_j=18000.0, mode="bartram")
        for arr in (wb_skiba, wb_int, wb_bart):
            self.assertTrue(all(0.0 <= v <= 18000.0 for v in arr))
        # At end of surge (index 59), all drop ~5400 J (90 W * 60 s)
        self.assertAlmostEqual(wb_skiba[59], 12600.0, delta=200.0)
        # Bartram elite kinetics recover faster than standard Skiba
        self.assertGreater(wb_bart[-1], wb_skiba[-1])

    def test_zwo_exports_are_valid_xml(self):
        xml = generate_zwo_calibration_workout([140, 200, 260, 310], ftp_w=250)
        root = ET.fromstring(xml)
        self.assertEqual(root.tag, "workout_file")
        self.assertTrue(len(root.findall(".//SteadyState")) >= 4)

        pxml = generate_zwo_pacing_workout(
            [{"time_s": 60, "power_w": 270, "grade_pct": 6.5}, {"time_s": 90, "power_w": 180, "grade_pct": -2.0}],
            ftp_w=250,
        )
        proot = ET.fromstring(pxml)
        self.assertEqual(proot.tag, "workout_file")

    def test_thermal_ledger_and_what_if(self):
        sessions = [
            {"start_ts": 1766000000.0, "duration_min": 28.0, "kwh": 2.1, "usd": 0.25},
        ]
        res = model_thermal_and_training_load(
            sessions,
            planned_items=[{"kind": "sauna", "day_offset": 1, "value": 30.0}, {"kind": "ride", "day_offset": 1, "value": 80.0}],
        )
        self.assertTrue(res["ok"])
        self.assertGreater(res["summary"]["projected_heat_14d"], 0.0)
        self.assertEqual(len(res["timeline"]), 56)

    def test_sauna_exposure_ignores_forgotten_shutoffs_and_glitches(self):
        base = 1766000000.0
        # 1) Forgotten shutoff invariance: 95m vs 180m heater run -> identical 45m est exposure
        a = model_thermal_and_training_load([{"start_ts": base, "end_ts": base + 95 * 60, "duration_min": 95.0, "kwh": 10.0, "usd": 1.0}])
        b = model_thermal_and_training_load([{"start_ts": base, "end_ts": base + 180 * 60, "duration_min": 180.0, "kwh": 20.0, "usd": 2.0}])
        self.assertEqual(a["summary"]["est_total_exposure_hours"], b["summary"]["est_total_exposure_hours"])
        self.assertEqual(a["summary"]["current_heat_index"], b["summary"]["current_heat_index"])
        # 2) Flicker drop (<20m) + continuation merge (gap <= 5m)
        mixed = model_thermal_and_training_load([
            {"start_ts": base, "end_ts": base + 12, "duration_min": 0.2, "kwh": 0.01, "usd": 0.0},
            {"start_ts": base + 3600, "end_ts": base + 3600 + 120 * 60, "duration_min": 120.0, "kwh": 12.0, "usd": 1.0},
            {"start_ts": base + 3600 + 120 * 60 + 5, "end_ts": base + 3600 + 165 * 60, "duration_min": 45.0, "kwh": 4.5, "usd": 0.4},
        ])
        self.assertEqual(mixed["summary"]["raw_off_events"], 3)
        self.assertEqual(mixed["summary"]["skipped_short_events"], 1)
        self.assertEqual(mixed["summary"]["merged_continuations"], 1)
        self.assertEqual(mixed["summary"]["session_count"], 1)
        self.assertEqual(mixed["sessions"][0]["est_exposure_min"], 45.0)


class TestOracle(unittest.TestCase):
    def test_stream_feature_decoupling_and_ef(self):
        # 60-min steady ride: 200 W constant; HR rises 140 -> 154 bpm in second half (~10% drift)
        rows = ["time,watts,cadence,heartrate"]
        for t in range(3600):
            hr = 140 if t < 2100 else 154
            rows.append(f"{t},200,88,{hr}")
        feat = _extract_one_stream_features("synth_steady", "\n".join(rows), cp_ref=261.0)
        self.assertIsNotNone(feat)
        self.assertTrue(feat["is_steady"])
        self.assertGreater(feat["decoupling_pct"], 5.0)
        self.assertAlmostEqual(feat["np_w"], 200.0, delta=1.0)
        self.assertEqual(feat["matches_105"], 0)

    def test_banister_reports_honest_textbook_benchmark(self):
        dates = []
        tss = []
        eftp = []
        import datetime
        d = datetime.date(2020, 3, 2)
        for i in range(2100):
            dates.append(d.isoformat())
            t = 80.0 if i % 2 == 0 else 0.0
            tss.append(t)
            eftp.append(240.0 + (10.0 if d.isoformat() >= "2025-01-01" else 0.0))
            d += datetime.timedelta(days=1)
        res = fit_banister_personal(dates, tss, eftp, split_date="2025-01-01")
        self.assertTrue(res["ok"])
        self.assertEqual(res["textbook_42_7"]["tau1"], 42.0)
        self.assertEqual(res["textbook_42_7"]["tau2"], 7.0)
        self.assertIn("naive_train_mean", res)

    def test_decision_engine_respects_cough_gate(self):
        well = {"2026-12-19": {"ctl": 50.0, "atl": 58.0, "eftp": 277.0, "sleep_h": 7.0, "rhr": 62.0, "hrv": 19.0}}
        res = build_true_grit_and_decision(
            well,
            events=[],
            checkins_by_date={"2026-12-19": {"date": "2026-12-19", "cough": 2}},
            today_iso="2026-12-19",
        )
        self.assertEqual(res["recommendation"], "REST")

    def test_full_physiology_entropy_and_matches(self):
        watts = [180.0] * 120 + [320.0] * 30 + [150.0] * 90 + [335.0] * 25 + [170.0] * 120
        res = analyze_physiology(watts, override_cp=250.0, override_wp=18000.0)
        self.assertTrue(res["ok"])
        self.assertEqual(res["match_count"], 2)
        self.assertGreater(res["entropy"]["transition_entropy_bits"], 0.0)
        self.assertEqual(len(res["entropy"]["markov"]), 7)


class TestPhysics(unittest.TestCase):
    def test_cubic_solver_roundtrip(self):
        rho, _ = air_density_isa(1420.0, temp_c=18.0)
        self.assertLess(rho, 1.15)  # thinner air in Utah!
        self.assertLess(altitude_cp_factor(1420.0), 1.0)
        for grade in (-0.05, 0.0, 0.04, 0.09):
            for wind in (-4.0, 0.0, 4.0):
                p_in = 260.0
                v = solve_speed_for_power(p_in, grade, 82.0, 0.30, 0.004, rho, wind)
                p_out = power_for_speed(v, grade, 82.0, 0.30, 0.004, rho, wind)
                self.assertAlmostEqual(p_in, p_out, delta=0.5)

    def test_optimal_pacing_beats_flat_on_hilly_course(self):
        courses = builtin_courses()
        res = optimize_course_pacing(courses["rolling_crit"]["segments"], mass_kg=82.0, cp_w=250.0)
        self.assertTrue(res["ok"])
        self.assertGreater(res["seconds_saved"], 0.0)
        self.assertFalse(res["optimal"]["blew_up"])

    def test_optimal_pacing_beats_flat_on_windy_tt(self):
        courses = builtin_courses()
        res = optimize_course_pacing(courses["windy_tt"]["segments"], mass_kg=80.0, cp_w=260.0)
        self.assertTrue(res["ok"])
        self.assertGreaterEqual(res["seconds_saved"], 0.0)

    def test_gpx_parser(self):
        gpx = """<?xml version="1.0"?>
        <gpx version="1.1"><trk><trkseg>
          <trkpt lat="40.7600" lon="-111.8900"><ele>1300</ele></trkpt>
          <trkpt lat="40.7630" lon="-111.8860"><ele>1340</ele></trkpt>
          <trkpt lat="40.7660" lon="-111.8820"><ele>1395</ele></trkpt>
          <trkpt lat="40.7690" lon="-111.8780"><ele>1420</ele></trkpt>
          <trkpt lat="40.7720" lon="-111.8740"><ele>1410</ele></trkpt>
        </trkseg></trk></gpx>"""
        parsed = parse_gpx_to_segments(gpx)
        self.assertGreater(parsed["total_m"], 1000.0)
        self.assertGreaterEqual(len(parsed["segments"]), 4)


class TestSignalLab(unittest.TestCase):
    def test_fft_parseval_and_dominant_frequency(self):
        n = 256
        sig = [math.sin(2.0 * math.pi * 8 * i / n) for i in range(n)]
        spec = fft_radix2([complex(v, 0.0) for v in sig])
        e_time = sum(v * v for v in sig)
        e_freq = sum(abs(c) ** 2 for c in spec) / n
        self.assertAlmostEqual(e_time, e_freq, delta=1e-6)
        # Peak bin should be 8 and n-8
        peak = max(range(n // 2), key=lambda k: abs(spec[k]))
        self.assertEqual(peak, 8)

    def test_psd_takens_rqa_xenoglyph(self):
        sig = [200.0 + 60.0 * math.sin(2.0 * math.pi * t / 25.0) for t in range(300)]
        psd = compute_psd(sig, fs_hz=1.0)
        self.assertAlmostEqual(psd["dominant_period_s"], 25.0, delta=3.0)
        tak = takens_embedding(sig)
        self.assertGreater(len(tak["points"]), 50)
        rqa = recurrence_matrix(sig, size=48)
        self.assertGreater(rqa["det"], 0.4)
        glyph = build_xenoglyph_spec("Test", 200.0, 260.0, 212.0, 0.3, psd["spectral_entropy"], rqa["rr"], rqa["det"], tak["phase_radius"])
        svg = render_xenoglyph_svg(glyph)
        root = ET.fromstring(svg)
        self.assertTrue(root.tag.endswith("svg"))

    def test_binary_entropy_bounds_and_classification(self):
        self.assertAlmostEqual(shannon_entropy_bytes(bytes([0xFF]) * 512), 0.0, delta=1e-6)
        rng = random.Random(99)
        rand_bytes = bytes(rng.getrandbits(8) for _ in range(4096))
        self.assertGreater(shannon_entropy_bytes(rand_bytes), 7.8)
        blob = bytes([0xFF]) * 2048 + b"Hello firmware telemetry string! " * 64 + rand_bytes
        res = analyze_binary_blob(blob, "test.bin", block_size=1024)
        self.assertTrue(res["ok"])
        self.assertIn("erased_ff", res["region_counts"])
        self.assertIn("compressed_or_crypto", res["region_counts"])
        self.assertEqual(len(res["bigram"]), 64)


class TestIngestAndServer(unittest.TestCase):
    def test_idle_tail_trimming_on_single_csv(self):
        csv_text = "timestamp,watts\n"
        for t in range(30):
            csv_text += f"2026-12-08T18:00:{t:02d},180\n"
        for t in range(30, 500):
            m, s = divmod(t, 60)
            csv_text += f"2026-12-08T18:{m:02d}:{s:02d},0\n"
        series = parse_single_power_csv(csv_text, "trim_test", "Trim Test")
        self.assertLess(len(series.watts), 50)
        self.assertGreater(series.meta["dropped_idle_rows"], 400)

    def test_interleaved_dual_csv(self):
        csv_text = "timestamp_utc,source,watts\n"
        for i in range(40):
            csv_text += f"2026-12-11T14:00:{i:02d}.1+00:00,Rally,200\n"
            csv_text += f"2026-12-11T14:00:{i:02d}.4+00:00,KICKR CORE,182\n"
        series = parse_interleaved_dual_csv(csv_text, "dual", "Dual")
        self.assertEqual(series.meta["paired_bins"], 40)

    def test_http_api_end_to_end_and_security(self):
        state = XenolithState(APP_ROOT, WORKSPACE_ROOT, SHARED_ROOT)
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
        port = server.server_address[1]
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        base = f"http://127.0.0.1:{port}"
        try:
            health = json.loads(urllib.request.urlopen(f"{base}/api/health").read())
            self.assertTrue(health["ok"])
            self.assertGreaterEqual(health["rides"], 1)

            bundle = json.loads(urllib.request.urlopen(f"{base}/api/ride/synthetic_demo").read())
            self.assertTrue(bundle["ok"])
            self.assertTrue(bundle["metrology"]["ok"])

            # Path traversal must be rejected
            for bad in ("/../../etc/passwd", "/api/ride/../secret", "/api/binary/../../run.py"):
                try:
                    urllib.request.urlopen(base + bad)
                    self.fail(f"Expected HTTP error for {bad}")
                except urllib.error.HTTPError as err:
                    self.assertIn(err.code, (400, 404))

            # SVG & ZWO exports
            svg = urllib.request.urlopen(f"{base}/api/export/xenoglyph/synthetic_demo").read().decode()
            self.assertIn("<svg", svg)
            zwo = urllib.request.urlopen(f"{base}/api/export/zwo/calibration?dataset=synthetic_demo&ftp=250").read().decode()
            self.assertIn("<workout_file>", zwo)

            # TwinSim POST
            req = urllib.request.Request(
                f"{base}/api/twinsim",
                data=json.dumps({"course_id": "wasatch_canyon", "mass_kg": 82, "cp_w": 250}).encode(),
                headers={"Content-Type": "application/json"},
            )
            twin = json.loads(urllib.request.urlopen(req).read())
            self.assertTrue(twin["ok"])
            self.assertGreater(twin["seconds_saved"], 0.0)
        finally:
            server.shutdown()
            server.server_close()

    def test_real_local_discovery_read_only(self):
        disc = discover_local_datasets(WORKSPACE_ROOT, SHARED_ROOT)
        self.assertIn("synthetic_demo", disc["rides"])
        if "core_ble_followup" in disc["rides"]:
            t, p, s = extract_pairs(disc["rides"]["core_ble_followup"])
            res = analyze_dual_power(t, p, s, window_s=15.0)
            self.assertTrue(res["ok"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
