# XENOLITH (`MONOLITH-IV`)

A zero-dependency local **Physiology × Metrology × Physics × Generative-Sound × Signal-Science Observatory** designed as a non-human telemetry instrument. Strictly read-only against existing local files; runs locally on `http://127.0.0.1:8790/`.

## What it replaces / combines (zero subscriptions)

1. **ATTRAKTOR** — 3D rotating Takens delay-coordinate embedding `[x(t), x(t+τ), x(t+2τ)]` (auto-`τ`), Recurrence Matrix & RQA (`RR`, `DET`, `LAM`), deterministic **Xenoglyph SVG fossil generator**, **triple-model W'bal** (`Skiba Differential`, `Skiba Integral 2012`, `Bartram Elite Power-Law 2018`), match-burn detector, and a pure-math **Web Audio polyphonic synthesizer** (Telemetry Sonifier, Sauna 6 Hz Theta, Deep Focus 14 Hz Beta).
2. **METROLOGY** — Normalized cross-correlation **lag recovery**, 4-model shootout (`M0` ratio, `M1` affine, `M2` piecewise hinge, `M3` thermal/time drift) ranked by `BIC` & K-fold `CV RMSE`, linearization-trap error table, artifact/freeze detection, and one-click **Zwift `.zwo` calibration workout generator** targeting missing watt bands.
3. **TWINSIM** — Aerodynamic & gravitational road-power physics with **ISA barometric altitude air density**, Utah-style altitude CP/FTP drop, headwind/tailwind cubic drag trap, **GPX upload**, iso-energy optimal variable-watt pacing solver under W'bal budget, animated **Ghost Duel**, and `.zwo` pacing export.
4. **THERMAL** — Real Finnish sauna heater ledger (`hq_sauna_sessions.jsonl` read-only) fused into a **Banister CTL/ATL/TSB + Heat Acclimation** model (10–14 day plateau kinetics, plasma-volume expansion estimate, interactive what-if planner), paired with an animated **Sauna Breath Monolith** (`4-4-4-4`, `4-7-8`, `5-5`).
5. **SPECTRUM** — Pure-Python Cooley-Tukey radix-2 **FFT Power Spectral Density**, **7×7 Zone Markov Transition Matrix**, and a read-only **Binary / Firmware Entropy & 64×64 Bigram Terrain Mapper** (auto-detects local `fw-re/flash_template.bin` or analyzes any uploaded local file in RAM up to 4 MB).

## Optical polarities & shortcuts

- Themes: `MONOLITH` (charcoal monochrome `#121212`), `PHOSPHOR` (CRT amber), `ABYSS` (cyan void), `PAPER` (daylight).
- Keys: `1–5` switch views · `/` command palette · `M` toggle Web Audio · `Space` play/pause scrubber.

## Run & Test

```bash
python3 run.py --port 8790
python3 -m unittest discover -s tests -v
```
