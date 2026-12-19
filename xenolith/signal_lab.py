"""Pure-Python DSP, Takens phase-space reconstruction, RQA, Xenoglyphs, and binary terrain.

Includes:
  - Cooley-Tukey radix-2 FFT + Hann-windowed Welch PSD
  - Autocorrelation & automatic Takens delay selection
  - 3D phase-space embedding & Recurrence Quantification Analysis (RR, DET, LAM)
  - Deterministic Xenoglyph SVG signature generator
  - Firmware / binary sliding Shannon entropy + 64x64 Markov bigram terrain classifier
"""

from __future__ import annotations

import cmath
import math
from typing import Any, Dict, List, Optional, Tuple


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def fft_radix2(signal: List[complex]) -> List[complex]:
    """Iterative Cooley-Tukey radix-2 FFT (zero dependencies)."""
    n = len(signal)
    if n == 0:
        return []
    if n & (n - 1) != 0:
        raise ValueError(f"FFT length must be power of 2, got {n}")
    a = list(signal)
    # Bit-reversal permutation
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    # Butterfly stages
    length = 2
    while length <= n:
        half = length >> 1
        ang = -2.0 * math.pi / length
        w_step = cmath.exp(1j * ang)
        for start in range(0, n, length):
            w = 1.0 + 0.0j
            for k in range(half):
                u = a[start + k]
                v = a[start + k + half] * w
                a[start + k] = u + v
                a[start + k + half] = u - v
                w *= w_step
        length <<= 1
    return a


def compute_psd(values: List[float], fs_hz: float = 1.0, max_bins: int = 160) -> Dict[str, Any]:
    """Compute Hann-windowed power spectral density and spectral invariants."""
    n = len(values)
    if n < 16:
        return {"freqs_hz": [], "power": [], "dominant_period_s": None, "spectral_centroid_hz": 0.0, "spectral_entropy": 0.0}
    # Use centered series capped at 2048 samples for crisp speed.
    if n > 2048:
        step = n / 2048.0
        values = [values[int(i * step)] for i in range(2048)]
        fs_hz = fs_hz / step
        n = 2048
    mu = sum(values) / n
    centered = [v - mu for v in values]
    n_fft = _next_pow2(n)
    # Hann window
    windowed = [centered[i] * (0.5 - 0.5 * math.cos(2.0 * math.pi * i / max(1, n - 1))) for i in range(n)]
    padded = [complex(v, 0.0) for v in windowed] + [0j] * (n_fft - n)
    spec = fft_radix2(padded)
    win_norm = sum((0.5 - 0.5 * math.cos(2.0 * math.pi * i / max(1, n - 1))) ** 2 for i in range(n)) or 1.0
    half = n_fft // 2

    freqs = [k * fs_hz / n_fft for k in range(1, half)]
    psd = [(abs(spec[k]) ** 2) / (fs_hz * win_norm) * 2.0 for k in range(1, half)]
    total_p = sum(psd) or 1e-12

    peak_idx = max(range(len(psd)), key=lambda i: psd[i])
    dom_f = freqs[peak_idx]
    dom_period = (1.0 / dom_f) if dom_f > 1e-9 else None
    centroid = sum(f * p for f, p in zip(freqs, psd)) / total_p
    sp_probs = [p / total_p for p in psd if p > 0]
    sp_ent = -sum(p * math.log2(p) for p in sp_probs) / max(1.0, math.log2(len(psd)))

    # Downsample bins log-spaced or linear if huge
    if len(freqs) > max_bins:
        stride = len(freqs) / max_bins
        f_out, p_out = [], []
        for i in range(max_bins):
            lo = int(i * stride)
            hi = max(lo + 1, int((i + 1) * stride))
            f_out.append(round(sum(freqs[lo:hi]) / (hi - lo), 5))
            p_out.append(round(max(psd[lo:hi]), 3))
    else:
        f_out = [round(f, 5) for f in freqs]
        p_out = [round(p, 3) for p in psd]

    return {
        "freqs_hz": f_out,
        "power": p_out,
        "dominant_freq_hz": round(dom_f, 5),
        "dominant_period_s": round(dom_period, 1) if dom_period else None,
        "spectral_centroid_hz": round(centroid, 5),
        "spectral_entropy": round(sp_ent, 4),
    }


def autocorrelation(values: List[float], max_lag: int = 80) -> List[float]:
    """Normalized sample autocorrelation for lags 0..max_lag."""
    n = len(values)
    if n < 4:
        return [1.0]
    max_lag = min(max_lag, n // 3)
    mu = sum(values) / n
    centered = [v - mu for v in values]
    denom = sum(v * v for v in centered)
    if denom < 1e-12:
        return [1.0] + [0.0] * max_lag
    acf = []
    for lag in range(max_lag + 1):
        num = sum(centered[i] * centered[i + lag] for i in range(n - lag))
        acf.append(num / denom)
    return acf


def takens_embedding(
    values: List[float],
    tau: Optional[int] = None,
    max_points: int = 600,
) -> Dict[str, Any]:
    """Build 3D Takens delay-coordinate embedding [x(t), x(t+tau), x(t+2*tau)]."""
    n = len(values)
    if n < 24:
        return {"tau": 1, "points": [], "acf": [], "phase_radius": 0.0}
    # Light 3-sample smoothing reduces micro-noise without destroying geometry
    smooth = [values[0]] + [(values[i - 1] + values[i] + values[i + 1]) / 3.0 for i in range(1, n - 1)] + [values[-1]]
    acf = autocorrelation(smooth, max_lag=min(60, n // 4))
    if tau is None:
        # Pick first drop below 1/e (~0.368) or first local minimum
        tau = 12
        for k in range(2, len(acf) - 1):
            if acf[k] < 0.368 or (acf[k] < acf[k - 1] and acf[k] <= acf[k + 1]):
                tau = k
                break
    tau = max(1, min(tau, n // 4))

    mu = sum(smooth) / n
    sd = math.sqrt(sum((v - mu) ** 2 for v in smooth) / n) or 1.0
    norm = [(v - mu) / sd for v in smooth]

    avail = n - 2 * tau
    step = max(1, avail // max_points) if avail > max_points else 1
    pts = []
    radii = []
    for i in range(0, avail, step):
        x, y, z = norm[i], norm[i + tau], norm[i + 2 * tau]
        r = math.sqrt(x * x + y * y + z * z)
        radii.append(r)
        pts.append([round(x, 3), round(y, 3), round(z, 3), round(i / max(1, avail - 1), 3)])
    return {
        "tau": tau,
        "points": pts,
        "acf": [round(a, 4) for a in acf],
        "phase_radius": round(sum(radii) / len(radii), 3) if radii else 0.0,
    }


def recurrence_matrix(values: List[float], size: int = 72, eps_quantile: float = 0.16) -> Dict[str, Any]:
    """Compute downsampled recurrence plot matrix + RQA (RR, DET, LAM)."""
    n = len(values)
    if n < 12:
        return {"size": 0, "matrix": [], "rr": 0.0, "det": 0.0, "lam": 0.0}
    m = min(size, n)
    step = n / m
    sampled = [sum(values[int(i * step):max(int(i * step) + 1, int((i + 1) * step))]) / max(1, int((i + 1) * step) - int(i * step)) for i in range(m)]
    mu = sum(sampled) / m
    sd = math.sqrt(sum((v - mu) ** 2 for v in sampled) / m) or 1.0
    norm = [(v - mu) / sd for v in sampled]

    # Collect pairwise distances to pick adaptive epsilon threshold
    dists = []
    dist_mat = [[0.0] * m for _ in range(m)]
    for i in range(m):
        for j in range(i + 1, m):
            d = abs(norm[i] - norm[j])
            dist_mat[i][j] = d
            dist_mat[j][i] = d
            dists.append(d)
    dists.sort()
    eps = dists[int(len(dists) * eps_quantile)] if dists else 0.5
    eps = max(0.05, eps)

    mat = [[1 if dist_mat[i][j] <= eps else 0 for j in range(m)] for i in range(m)]
    rec_points = sum(mat[i][j] for i in range(m) for j in range(m) if i != j)
    total_off = m * (m - 1)
    rr = rec_points / total_off if total_off else 0.0

    # Determinism: fraction of off-diagonal recurrence points in diagonals of len >= 2
    diag_pts = 0
    for offset in range(1, m):
        run = 0
        for i in range(m - offset):
            if mat[i][i + offset]:
                run += 1
            else:
                if run >= 2:
                    diag_pts += run
                run = 0
        if run >= 2:
            diag_pts += run
    det = (2.0 * diag_pts) / rec_points if rec_points else 0.0

    # Laminarity: fraction of recurrence points in vertical runs of len >= 2
    vert_pts = 0
    for j in range(m):
        run = 0
        for i in range(m):
            if i != j and mat[i][j]:
                run += 1
            else:
                if run >= 2:
                    vert_pts += run
                run = 0
        if run >= 2:
            vert_pts += run
    lam = vert_pts / rec_points if rec_points else 0.0

    # Pack matrix as compact 0/1 strings for fast JSON transport
    rows = ["".join(str(v) for v in row) for row in mat]
    return {
        "size": m,
        "eps": round(eps, 3),
        "rr": round(min(1.0, rr), 4),
        "det": round(min(1.0, det), 4),
        "lam": round(min(1.0, lam), 4),
        "rows": rows,
    }


def build_xenoglyph_spec(
    title: str,
    avg_w: float,
    max_w: float,
    np_w: float,
    chaos_index: float,
    spectral_entropy: float,
    rr: float,
    det: float,
    phase_radius: float,
) -> Dict[str, Any]:
    """Derive deterministic non-human geometric fossil parameters from ride invariants."""
    # Symmetry fold (3..12) from Determinism
    folds = max(3, min(12, int(round(3 + det * 9))))
    # Harmonic petal order from spectral entropy & intensity factor
    ratio = (np_w / max(1.0, avg_w)) - 1.0
    harmonics = max(2, min(9, int(round(2 + spectral_entropy * 5 + ratio * 4))))
    rings = max(3, min(7, int(round(3 + rr * 8))))
    inner_r = 24.0 + (avg_w / max(1.0, max_w)) * 28.0
    ecc = max(0.08, min(0.85, chaos_index * 0.75 + 0.1))
    twist = (phase_radius - 1.2) * 0.85
    # Generate normalized ring/spoke coordinates so both Canvas and SVG export stay identical
    sig_hex = f"{folds:X}{harmonics:X}{int(avg_w):03X}{int(det * 255):02X}{int(chaos_index * 255):02X}"
    return {
        "title": title,
        "signature": f"XN-{sig_hex}",
        "folds": folds,
        "harmonics": harmonics,
        "rings": rings,
        "inner_r": round(inner_r, 2),
        "eccentricity": round(ecc, 3),
        "twist": round(twist, 3),
        "stats": {
            "avg_w": round(avg_w, 1),
            "np_w": round(np_w, 1),
            "chaos": round(chaos_index, 3),
            "det": round(det, 3),
            "rr": round(rr, 3),
        },
    }


def render_xenoglyph_svg(spec: Dict[str, Any], size: int = 512, fg: str = "#f5f5f0", bg: str = "#121212", dim: str = "#5c5c5c") -> str:
    """Render a crisp, print-ready standalone SVG Xenoglyph fossil artifact."""
    cx = cy = size / 2.0
    scale = size / 300.0
    folds = spec["folds"]
    harm = spec["harmonics"]
    rings = spec["rings"]
    inner = spec["inner_r"] * scale
    ecc = spec["eccentricity"]
    twist = spec["twist"]

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" width="{size}" height="{size}">',
        f'<rect width="{size}" height="{size}" fill="{bg}"/>',
        f'<rect x="18" y="18" width="{size - 36}" height="{size - 36}" fill="none" stroke="{dim}" stroke-width="1"/>',
    ]
    # Registration crosshairs
    parts.append(f'<line x1="{cx}" y1="24" x2="{cx}" y2="{size - 24}" stroke="{dim}" stroke-width="0.6" stroke-dasharray="3,6"/>')
    parts.append(f'<line x1="24" y1="{cy}" x2="{size - 24}" y2="{cy}" stroke="{dim}" stroke-width="0.6" stroke-dasharray="3,6"/>')

    # Concentric harmonic contours
    for r_idx in range(rings):
        t = (r_idx + 1) / rings
        base_r = inner + t * (92.0 * scale)
        pts = []
        steps = 240
        for s in range(steps):
            theta = (2.0 * math.pi * s) / steps
            mod = (
                1.0
                + ecc * 0.24 * math.cos(folds * theta + r_idx * twist)
                + (1.0 - ecc) * 0.12 * math.sin(harm * theta - r_idx * 0.4)
            )
            rr = base_r * mod
            pts.append(f"{cx + rr * math.cos(theta):.1f},{cy + rr * math.sin(theta):.1f}")
        opacity = round(0.32 + 0.65 * t, 2)
        sw = 0.8 + 0.9 * (r_idx == rings - 1)
        parts.append(f'<polygon points="{" ".join(pts)}" fill="none" stroke="{fg}" stroke-opacity="{opacity}" stroke-width="{sw:.1f}"/>')

    # Radial structural spokes
    for k in range(folds * 2):
        ang = (2.0 * math.pi * k) / (folds * 2) + twist * 0.2
        r0 = inner * 0.55
        r1 = inner + (98.0 * scale) * (1.0 if k % 2 == 0 else 0.72)
        x0, y0 = cx + r0 * math.cos(ang), cy + r0 * math.sin(ang)
        x1, y1 = cx + r1 * math.cos(ang), cy + r1 * math.sin(ang)
        parts.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="{fg}" stroke-opacity="0.28" stroke-width="0.8"/>')
        if k % 2 == 0:
            parts.append(f'<circle cx="{x1:.1f}" cy="{y1:.1f}" r="2.2" fill="{fg}"/>')

    # Inner core ring
    parts.append(f'<circle cx="{cx}" cy="{cy}" r="{inner * 0.55:.1f}" fill="none" stroke="{fg}" stroke-width="1.2"/>')
    parts.append(f'<circle cx="{cx}" cy="{cy}" r="3.2" fill="{fg}"/>')

    # Monospace archival label
    sig = spec["signature"]
    st = spec["stats"]
    parts.append(
        f'<text x="30" y="{size - 32}" fill="{fg}" font-family="Courier New, monospace" font-size="11" letter-spacing="2">{sig}</text>'
    )
    parts.append(
        f'<text x="{size - 30}" y="{size - 32}" text-anchor="end" fill="{dim}" font-family="Courier New, monospace" font-size="10">'
        f'NP {st["np_w"]:.0f}W · DET {st["det"]:.2f} · CH {st["chaos"]:.2f}</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def shannon_entropy_bytes(chunk: bytes) -> float:
    """Compute Shannon entropy in bits per byte [0.0, 8.0]."""
    n = len(chunk)
    if n == 0:
        return 0.0
    counts = [0] * 256
    for b in chunk:
        counts[b] += 1
    ent = 0.0
    for c in counts:
        if c:
            p = c / n
            ent -= p * math.log2(p)
    return ent


def classify_entropy_region(ent: float, zero_frac: float, ff_frac: float, ascii_frac: float) -> str:
    """Classify firmware/binary block signature matching RE community heuristics."""
    if ff_frac > 0.85:
        return "erased_ff"
    if zero_frac > 0.85:
        return "zero_pad"
    if ascii_frac > 0.68 and ent < 5.2:
        return "ascii_strings"
    if ent >= 7.2:
        return "compressed_or_crypto"
    if 4.7 <= ent < 7.2:
        return "compiled_code"
    if ent < 3.2:
        return "structured_padding"
    return "tables_or_data"


def analyze_binary_blob(data: bytes, title: str, block_size: int = 2048, max_blocks: int = 256) -> Dict[str, Any]:
    """Build sliding Shannon entropy profile, region map, and 64x64 Markov bigram heatmap."""
    total_len = len(data)
    if total_len == 0:
        return {"ok": False, "error": "Empty binary"}
    # Auto-pick block size to stay responsive on large binaries
    eff_block = max(256, max(block_size, total_len // max_blocks))
    blocks = []
    region_counts: Dict[str, int] = {}
    for offset in range(0, total_len, eff_block):
        chunk = data[offset:offset + eff_block]
        n = len(chunk)
        ent = shannon_entropy_bytes(chunk)
        zero_f = chunk.count(0) / n
        ff_f = chunk.count(0xFF) / n
        ascii_f = sum(1 for b in chunk if 32 <= b <= 126 or b in (9, 10, 13)) / n
        kind = classify_entropy_region(ent, zero_f, ff_f, ascii_f)
        region_counts[kind] = region_counts.get(kind, 0) + 1
        blocks.append({
            "offset": offset,
            "hex_offset": f"0x{offset:06X}",
            "size": n,
            "entropy": round(ent, 3),
            "ascii_frac": round(ascii_f, 3),
            "kind": kind,
        })

    # 64x64 byte-transition bigram density matrix (Greg Conti / CantorDust inspired)
    grid = [[0] * 64 for _ in range(64)]
    stride = max(1, total_len // 120000)
    prev = data[0] >> 2
    for i in range(stride, total_len, stride):
        cur = data[i] >> 2
        grid[prev][cur] += 1
        prev = cur
    max_cell = max(max(row) for row in grid) or 1
    # Log-compressed 0..255 intensity matrix
    denom = math.log1p(max_cell)
    bigram_norm = [[int(round(math.log1p(v) / denom * 255)) for v in row] for row in grid]

    overall_ent = shannon_entropy_bytes(data[:262144])
    return {
        "ok": True,
        "title": title,
        "total_bytes": total_len,
        "block_size": eff_block,
        "block_count": len(blocks),
        "overall_entropy": round(overall_ent, 3),
        "region_counts": region_counts,
        "blocks": blocks,
        "bigram_size": 64,
        "bigram": bigram_norm,
    }
