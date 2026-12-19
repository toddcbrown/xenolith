/* XENOLITH Custom Canvas2D Vector & Telemetry Renderers
 * Zero charting libraries — every pixel is computed deterministically from theme CSS vars.
 */

window.XenolithRender = (function () {
  function theme() {
    const cs = getComputedStyle(document.body);
    return {
      bg: cs.getPropertyValue('--bg-sunk').trim() || '#0d0d0d',
      fg: cs.getPropertyValue('--fg').trim() || '#f5f5f0',
      soft: cs.getPropertyValue('--fg-soft').trim() || '#c9c9c2',
      dim: cs.getPropertyValue('--dim').trim() || '#8c8c8c',
      line: cs.getPropertyValue('--line').trim() || '#2a2a2a',
      ok: cs.getPropertyValue('--ok').trim() || '#88d4ab',
      warn: cs.getPropertyValue('--warn').trim() || '#e0b36a',
      bad: cs.getPropertyValue('--bad').trim() || '#e07a7a',
      traceA: cs.getPropertyValue('--trace-a').trim() || '#f5f5f0',
      traceB: cs.getPropertyValue('--trace-b').trim() || '#9a9a92',
    };
  }

  function clear(canvas, T) {
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = T.bg;
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    return ctx;
  }

  function drawGrid(ctx, W, H, pad, cols, rows, T) {
    ctx.strokeStyle = T.line;
    ctx.lineWidth = 1;
    for (let i = 0; i <= cols; i++) {
      const x = Math.round(pad.l + (i / cols) * (W - pad.l - pad.r)) + 0.5;
      ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, H - pad.b); ctx.stroke();
    }
    for (let j = 0; j <= rows; j++) {
      const y = Math.round(pad.t + (j / rows) * (H - pad.t - pad.b)) + 0.5;
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
    }
  }

  /* 1. 3D Rotating Takens Delay Attractor */
  function drawAttractor(canvas, takens, yaw, pitch, cursorFrac) {
    const T = theme();
    const ctx = clear(canvas, T);
    const W = canvas.width, H = canvas.height;
    const cx = W / 2, cy = H / 2;
    const pts = (takens && takens.points) || [];
    if (pts.length < 4) {
      ctx.fillStyle = T.dim; ctx.font = '12px Courier New, monospace';
      ctx.fillText('Insufficient signal points for phase-space embedding', 24, cy);
      return;
    }

    const cyaw = Math.cos(yaw), syaw = Math.sin(yaw);
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const scale = Math.min(W, H) * 0.215;

    function project(x, y, z) {
      const rx = x * cyaw - z * syaw;
      const rz0 = x * syaw + z * cyaw;
      const ry = y * cp - rz0 * sp;
      const rz = y * sp + rz0 * cp;
      const persp = 4.6 / (4.6 + rz);
      return [cx + rx * scale * persp, cy - ry * scale * persp, rz, persp];
    }

    // Subtle wireframe axes
    const axes = [
      [[-2.1, 0, 0], [2.1, 0, 0], 'x(t)'],
      [[0, -2.1, 0], [0, 2.1, 0], 'x(t+τ)'],
      [[0, 0, -2.1], [0, 0, 2.1], 'x(t+2τ)'],
    ];
    ctx.strokeStyle = T.line;
    ctx.fillStyle = T.dim;
    ctx.font = '10px Courier New, monospace';
    axes.forEach(([a, b, lbl]) => {
      const pa = project(...a), pb = project(...b);
      ctx.beginPath(); ctx.moveTo(pa[0], pa[1]); ctx.lineTo(pb[0], pb[1]); ctx.stroke();
      ctx.fillText(lbl, pb[0] + 4, pb[1] + 3);
    });

    // Trajectory segments with depth + time-age opacity
    const proj = pts.map(p => [...project(p[0], p[1], p[2]), p[3]]);
    ctx.lineWidth = 1.1;
    for (let i = 1; i < proj.length; i++) {
      const a = proj[i - 1], b = proj[i];
      const depthAlpha = Math.max(0.10, Math.min(0.95, 0.58 - b[2] * 0.16));
      const inPlayed = b[4] <= cursorFrac;
      ctx.strokeStyle = T.traceA;
      ctx.globalAlpha = inPlayed ? depthAlpha : depthAlpha * 0.28;
      ctx.beginPath();
      ctx.moveTo(a[0], a[1]);
      ctx.lineTo(b[0], b[1]);
      ctx.stroke();
    }
    ctx.globalAlpha = 1;

    // Live playback reticle on attractor
    const cIdx = Math.max(0, Math.min(proj.length - 1, Math.round(cursorFrac * (proj.length - 1))));
    const cpnt = proj[cIdx];
    ctx.strokeStyle = T.warn;
    ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.arc(cpnt[0], cpnt[1], 10, 0, Math.PI * 2); ctx.stroke();
    ctx.fillStyle = T.warn;
    ctx.beginPath(); ctx.arc(cpnt[0], cpnt[1], 3, 0, Math.PI * 2); ctx.fill();

    // Monolith coordinate stamp
    ctx.fillStyle = T.dim;
    ctx.font = '10px Courier New, monospace';
    ctx.fillText(`YAW ${(yaw * 57.3 % 360).toFixed(0)}°  PITCH ${(pitch * 57.3).toFixed(0)}°  N=${pts.length}`, 12, H - 10);
  }

  /* 2. Recurrence Matrix (alien woven tapestry) */
  function drawRecurrence(canvas, rec) {
    const T = theme();
    const ctx = clear(canvas, T);
    const W = canvas.width, H = canvas.height;
    const rows = (rec && rec.rows) || [];
    const n = rows.length;
    if (!n) return;
    const pad = 10;
    const cell = (W - pad * 2) / n;
    ctx.fillStyle = T.fg;
    for (let i = 0; i < n; i++) {
      const r = rows[i];
      for (let j = 0; j < n; j++) {
        if (r[j] === '1') {
          ctx.globalAlpha = i === j ? 0.95 : 0.72;
          ctx.fillRect(pad + j * cell, pad + (n - 1 - i) * cell, Math.max(1, cell), Math.max(1, cell));
        }
      }
    }
    ctx.globalAlpha = 1;
    ctx.strokeStyle = T.line;
    ctx.strokeRect(pad + 0.5, pad + 0.5, W - pad * 2 - 1, H - pad * 2 - 1);
  }

  /* 3. Xenoglyph Fossil Canvas Renderer */
  function drawXenoglyph(canvas, spec) {
    const T = theme();
    const ctx = clear(canvas, T);
    if (!spec) return;
    const W = canvas.width, H = canvas.height;
    const cx = W / 2, cy = H / 2;
    const scale = W / 300;
    const { folds, harmonics, rings, inner_r, eccentricity, twist } = spec;
    const inner = inner_r * scale;

    // Crosshairs
    ctx.strokeStyle = T.line;
    ctx.setLineDash([2, 5]);
    ctx.beginPath(); ctx.moveTo(cx, 12); ctx.lineTo(cx, H - 12); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(12, cy); ctx.lineTo(W - 12, cy); ctx.stroke();
    ctx.setLineDash([]);

    for (let ri = 0; ri < rings; ri++) {
      const t = (ri + 1) / rings;
      const baseR = inner + t * (90 * scale);
      ctx.beginPath();
      const steps = 200;
      for (let s = 0; s <= steps; s++) {
        const th = (Math.PI * 2 * s) / steps;
        const mod = 1 + eccentricity * 0.24 * Math.cos(folds * th + ri * twist) + (1 - eccentricity) * 0.12 * Math.sin(harmonics * th - ri * 0.4);
        const rr = baseR * mod;
        const x = cx + rr * Math.cos(th), y = cy + rr * Math.sin(th);
        if (s === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.strokeStyle = T.fg;
      ctx.globalAlpha = 0.28 + 0.65 * t;
      ctx.lineWidth = ri === rings - 1 ? 1.5 : 0.9;
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
    for (let k = 0; k < folds * 2; k++) {
      const ang = (Math.PI * 2 * k) / (folds * 2) + twist * 0.2;
      const r0 = inner * 0.52;
      const r1 = inner + (96 * scale) * (k % 2 === 0 ? 1 : 0.72);
      ctx.strokeStyle = T.fg;
      ctx.globalAlpha = 0.24;
      ctx.lineWidth = 0.8;
      ctx.beginPath(); ctx.moveTo(cx + r0 * Math.cos(ang), cy + r0 * Math.sin(ang)); ctx.lineTo(cx + r1 * Math.cos(ang), cy + r1 * Math.sin(ang)); ctx.stroke();
      if (k % 2 === 0) {
        ctx.globalAlpha = 0.95;
        ctx.fillStyle = T.fg;
        ctx.beginPath(); ctx.arc(cx + r1 * Math.cos(ang), cy + r1 * Math.sin(ang), 2, 0, Math.PI * 2); ctx.fill();
      }
    }
    ctx.globalAlpha = 1;
    ctx.strokeStyle = T.fg;
    ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.arc(cx, cy, inner * 0.52, 0, Math.PI * 2); ctx.stroke();
    ctx.fillStyle = T.fg;
    ctx.beginPath(); ctx.arc(cx, cy, 2.8, 0, Math.PI * 2); ctx.fill();
  }

  /* 4. Triple-Model W'bal + Power Timeline */
  function drawWbalTimeline(canvas, timeline, cpW, wpKj, cursorFrac) {
    const T = theme();
    const ctx = clear(canvas, T);
    const W = canvas.width, H = canvas.height;
    const pad = { l: 50, r: 54, t: 18, b: 24 };
    drawGrid(ctx, W, H, pad, 8, 4, T);
    if (!timeline || timeline.length < 2) return;

    const plotW = W - pad.l - pad.r;
    const plotH = H - pad.t - pad.b;
    const maxP = Math.max(300, ...timeline.map(d => d.w)) * 1.08;
    const maxWb = Math.max(8, wpKj || 18);

    const sx = i => pad.l + (i / (timeline.length - 1)) * plotW;
    const syP = v => pad.t + (1 - Math.min(1, v / maxP)) * plotH;
    const syWb = v => pad.t + (1 - Math.min(1, Math.max(0, v / maxWb))) * plotH;

    // Power silhouette
    ctx.strokeStyle = T.dim;
    ctx.globalAlpha = 0.45;
    ctx.lineWidth = 1;
    ctx.beginPath();
    timeline.forEach((d, i) => {
      const x = sx(i), y = syP(d.w);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.globalAlpha = 1;

    // CP line
    if (cpW > 0 && cpW < maxP) {
      ctx.strokeStyle = T.warn;
      ctx.setLineDash([4, 4]);
      const ycp = syP(cpW);
      ctx.beginPath(); ctx.moveTo(pad.l, ycp); ctx.lineTo(W - pad.r, ycp); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = T.warn; ctx.font = '10px Courier New, monospace';
      ctx.fillText(`CP ${Math.round(cpW)}W`, pad.l + 4, ycp - 4);
    }

    // W'bal traces
    const drawWb = (key, color, dash, width) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.setLineDash(dash);
      ctx.beginPath();
      timeline.forEach((d, i) => {
        const x = sx(i), y = syWb(d[key]);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.setLineDash([]);
    };
    drawWb('wb_int', T.dim, [3, 3], 1.2);
    drawWb('wb_bart', T.ok, [], 1.5);
    drawWb('wb_diff', T.fg, [], 1.9);

    // Scrubber cursor
    const cx = pad.l + cursorFrac * plotW;
    ctx.strokeStyle = T.warn;
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(cx, pad.t); ctx.lineTo(cx, H - pad.b); ctx.stroke();

    // Axes labels & legend
    ctx.fillStyle = T.dim; ctx.font = '10px Courier New, monospace';
    ctx.fillText(`${Math.round(maxP)}W`, 6, pad.t + 8);
    ctx.fillText('0W', 6, H - pad.b);
    ctx.fillText(`${maxWb.toFixed(0)}kJ`, W - pad.r + 6, pad.t + 8);
    ctx.fillText('0kJ', W - pad.r + 6, H - pad.b);
    ctx.fillStyle = T.fg; ctx.fillText('— Skiba Diff', pad.l + 80, 12);
    ctx.fillStyle = T.ok; ctx.fillText('— Bartram Elite', pad.l + 185, 12);
    ctx.fillStyle = T.dim; ctx.fillText('--- Skiba Int', pad.l + 305, 12);
  }

  /* 5. Dual-Power Scatter + Model Overlay */
  function drawMetScatter(canvas, met) {
    const T = theme();
    const ctx = clear(canvas, T);
    const W = canvas.width, H = canvas.height;
    const pad = { l: 52, r: 22, t: 22, b: 36 };
    drawGrid(ctx, W, H, pad, 6, 6, T);
    const pts = (met && met.points) || [];
    if (!pts.length) return;

    const vals = pts.flatMap(p => [p.pedal_w, p.core_w]);
    const lo = Math.max(40, Math.floor((Math.min(...vals) - 20) / 25) * 25);
    const hi = Math.ceil((Math.max(...vals) + 20) / 25) * 25;
    const sx = v => pad.l + ((v - lo) / (hi - lo)) * (W - pad.l - pad.r);
    const sy = v => H - pad.b - ((v - lo) / (hi - lo)) * (H - pad.t - pad.b);

    // 1:1 Reference line
    ctx.strokeStyle = T.dim;
    ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(sx(lo), sy(lo)); ctx.lineTo(sx(hi), sy(hi)); ctx.stroke();
    ctx.setLineDash([]);

    // Data points
    pts.forEach(p => {
      const x = sx(p.pedal_w), y = sy(p.core_w);
      ctx.fillStyle = Math.abs(p.delta_w) > 20 ? T.warn : T.fg;
      ctx.globalAlpha = 0.72;
      ctx.fillRect(x - 2.5, y - 2.5, 5, 5);
    });
    ctx.globalAlpha = 1;

    // Overlay M0 (dashed dim) and winning model (solid bright)
    const m0 = met.models.find(m => m.id === 'M0');
    const win = met.models.find(m => m.id === met.winner_id);
    if (m0) {
      ctx.strokeStyle = T.bad;
      ctx.setLineDash([3, 3]);
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(sx(lo), sy(m0.params.slope * lo));
      ctx.lineTo(sx(hi), sy(m0.params.slope * hi));
      ctx.stroke();
      ctx.setLineDash([]);
    }
    if (win) {
      ctx.strokeStyle = T.ok;
      ctx.lineWidth = 2;
      ctx.beginPath();
      for (let i = 0; i <= 40; i++) {
        const xv = lo + (i / 40) * (hi - lo);
        let yv = xv;
        if (win.id === 'M0') yv = win.params.slope * xv;
        else if (win.id === 'M1') yv = win.params.offset_w + win.params.slope * xv;
        else if (win.id === 'M3') yv = win.params.offset_w + win.params.slope * xv + win.params.drift_w_per_min * (pts[Math.floor(pts.length / 2)].t / 60);
        else if (win.id === 'M2') {
          const { offset_w, slope_low, slope_high, knee_w } = win.params;
          yv = offset_w + slope_low * xv + (slope_high - slope_low) * Math.max(0, xv - knee_w);
        }
        if (i === 0) ctx.moveTo(sx(xv), sy(yv)); else ctx.lineTo(sx(xv), sy(yv));
      }
      ctx.stroke();
    }

    ctx.fillStyle = T.dim; ctx.font = '10px Courier New, monospace';
    ctx.fillText(`Pedal W (${lo}–${hi})`, W / 2 - 42, H - 10);
    ctx.fillText('CORE W', 6, pad.t + 6);
    ctx.fillText(`${hi}`, 12, pad.t + 16);
    ctx.fillText(`${lo}`, 12, H - pad.b);
    ctx.fillStyle = T.ok; ctx.fillText(`— Winner (${met.winner_id})`, pad.l + 10, pad.t + 12);
    ctx.fillStyle = T.bad; ctx.fillText('--- M0 Factor Only', pad.l + 145, pad.t + 12);
  }

  function drawLagSpectrum(canvas, lagInfo) {
    const T = theme();
    const ctx = clear(canvas, T);
    const W = canvas.width, H = canvas.height;
    const pad = { l: 38, r: 16, t: 16, b: 24 };
    drawGrid(ctx, W, H, pad, 4, 2, T);
    const sp = (lagInfo && lagInfo.spectrum) || [];
    if (!sp.length) return;
    const barW = (W - pad.l - pad.r) / sp.length;
    const y0 = pad.t + (H - pad.t - pad.b) * 0.72;
    ctx.strokeStyle = T.dim;
    ctx.beginPath(); ctx.moveTo(pad.l, y0); ctx.lineTo(W - pad.r, y0); ctx.stroke();
    sp.forEach((s, i) => {
      const x = pad.l + i * barW + barW * 0.18;
      const h = s.corr * (H - pad.t - pad.b) * 0.65;
      ctx.fillStyle = s.lag_s === lagInfo.best_lag_s ? T.ok : T.dim;
      ctx.fillRect(x, h >= 0 ? y0 - h : y0, Math.max(2, barW * 0.64), Math.abs(h));
      if (i % 2 === 0) {
        ctx.fillStyle = T.dim; ctx.font = '9px Courier New, monospace';
        ctx.fillText(`${s.lag_s}s`, x - 2, H - 8);
      }
    });
  }

  function drawResiduals(canvas, met) {
    const T = theme();
    const ctx = clear(canvas, T);
    const W = canvas.width, H = canvas.height;
    const pad = { l: 38, r: 16, t: 14, b: 20 };
    drawGrid(ctx, W, H, pad, 4, 2, T);
    const win = met && met.models.find(m => m.id === met.winner_id);
    if (!win || !win.residuals || !win.residuals.length) return;
    const res = win.residuals;
    const maxAbs = Math.max(10, ...res.map(Math.abs));
    const yMid = pad.t + (H - pad.t - pad.b) / 2;
    ctx.strokeStyle = T.dim;
    ctx.beginPath(); ctx.moveTo(pad.l, yMid); ctx.lineTo(W - pad.r, yMid); ctx.stroke();
    const step = (W - pad.l - pad.r) / Math.max(1, res.length - 1);
    res.forEach((r, i) => {
      const x = pad.l + i * step;
      const y = yMid - (r / maxAbs) * ((H - pad.t - pad.b) * 0.44);
      ctx.strokeStyle = Math.abs(r) > maxAbs * 0.65 ? T.warn : T.fg;
      ctx.beginPath(); ctx.moveTo(x, yMid); ctx.lineTo(x, y); ctx.stroke();
    });
    ctx.fillStyle = T.dim; ctx.font = '9px Courier New, monospace';
    ctx.fillText(`+${Math.round(maxAbs)}W`, 4, pad.t + 8);
    ctx.fillText(`-${Math.round(maxAbs)}W`, 4, H - pad.b);
  }

  /* 6. TwinSim Course Elevation + Optimal Power + Ghost Duel */
  function drawTwinSim(canvas, simData, duelProgress) {
    const T = theme();
    const ctx = clear(canvas, T);
    const W = canvas.width, H = canvas.height;
    const pad = { l: 50, r: 50, t: 24, b: 28 };
    drawGrid(ctx, W, H, pad, 8, 4, T);
    if (!simData || !simData.optimal) return;
    const optSegs = simData.optimal.segments;
    const flatSegs = simData.flat.segments;
    const maxD = optSegs[optSegs.length - 1].start_m + optSegs[optSegs.length - 1].dist_m;
    const eles = optSegs.map(s => s.ele_m);
    const minE = Math.min(...eles) - 10, maxE = Math.max(...eles) + 15;
    const maxP = Math.max(320, ...optSegs.map(s => s.power_w), ...flatSegs.map(s => s.power_w)) * 1.1;

    const plotW = W - pad.l - pad.r, plotH = H - pad.t - pad.b;
    const sx = d => pad.l + (d / maxD) * plotW;
    const syE = e => H - pad.b - ((e - minE) / Math.max(10, maxE - minE)) * plotH * 0.72;
    const syP = p => pad.t + (1 - Math.min(1, p / maxP)) * plotH;

    // Elevation silhouette fill
    ctx.fillStyle = T.line;
    ctx.globalAlpha = 0.55;
    ctx.beginPath();
    ctx.moveTo(pad.l, H - pad.b);
    optSegs.forEach(s => ctx.lineTo(sx(s.start_m + s.dist_m / 2), syE(s.ele_m)));
    ctx.lineTo(W - pad.r, H - pad.b);
    ctx.closePath();
    ctx.fill();
    ctx.globalAlpha = 1;

    // Constant power line
    ctx.strokeStyle = T.dim;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    flatSegs.forEach((s, i) => {
      const x = sx(s.start_m + s.dist_m / 2), y = syP(s.power_w);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.setLineDash([]);

    // Optimal variable power line
    ctx.strokeStyle = T.ok;
    ctx.lineWidth = 2;
    ctx.beginPath();
    optSegs.forEach((s, i) => {
      const x = sx(s.start_m + s.dist_m / 2), y = syP(s.power_w);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Ghost duel position helper by elapsed time
    const maxTime = Math.max(simData.flat.total_time_s, simData.optimal.total_time_s);
    const curT = duelProgress * maxTime;
    const distAt = segs => {
      let prevT = 0;
      for (const s of segs) {
        if (s.cum_time_s >= curT) {
          const frac = (curT - prevT) / Math.max(0.01, s.time_s);
          return [s.start_m + frac * s.dist_m, s.ele_m];
        }
        prevT = s.cum_time_s;
      }
      const last = segs[segs.length - 1];
      return [last.start_m + last.dist_m, last.ele_m];
    };
    const [dFlat, eFlat] = distAt(flatSegs);
    const [dOpt, eOpt] = distAt(optSegs);
    // Markers
    ctx.fillStyle = T.dim;
    ctx.fillRect(sx(dFlat) - 5, syE(eFlat) - 10, 10, 10);
    ctx.fillStyle = T.ok;
    ctx.beginPath(); ctx.arc(sx(dOpt), syE(eOpt) - 5, 6, 0, Math.PI * 2); ctx.fill();

    ctx.fillStyle = T.dim; ctx.font = '10px Courier New, monospace';
    ctx.fillText(`${Math.round(maxE)}m`, 6, pad.t + 14);
    ctx.fillText(`${Math.round(maxP)}W`, W - pad.r + 6, pad.t + 10);
    ctx.fillText('■ FLAT GHOST', pad.l + 8, pad.t + 12);
    ctx.fillStyle = T.ok; ctx.fillText('● OPTIMAL GHOST', pad.l + 105, pad.t + 12);
    ctx.fillStyle = T.dim; ctx.fillText(`${(maxD / 1000).toFixed(1)} km`, W - pad.r - 45, H - 8);
  }

  /* 7. Thermal & Banister CTL/ATL/TSB + Heat Acclimation */
  function drawThermal(canvas, thermal) {
    const T = theme();
    const ctx = clear(canvas, T);
    const W = canvas.width, H = canvas.height;
    const pad = { l: 44, r: 44, t: 22, b: 26 };
    drawGrid(ctx, W, H, pad, 7, 4, T);
    const tl = (thermal && thermal.timeline) || [];
    if (tl.length < 2) return;
    const plotW = W - pad.l - pad.r, plotH = H - pad.t - pad.b;
    const sx = i => pad.l + (i / (tl.length - 1)) * plotW;
    const sy100 = v => pad.t + (1 - Math.max(0, Math.min(100, v)) / 100) * plotH;
    const syTsb = v => pad.t + (0.5 - Math.max(-40, Math.min(40, v)) / 80) * plotH;

    // Sauna bars
    tl.forEach((d, i) => {
      if (d.sauna_min > 0) {
        const x = sx(i);
        const h = Math.min(1, d.sauna_min / 60) * plotH * 0.45;
        ctx.fillStyle = T.warn;
        ctx.globalAlpha = 0.35;
        ctx.fillRect(x - 3, H - pad.b - h, 6, h);
      }
    });
    ctx.globalAlpha = 1;

    // Today divider
    const todayIdx = tl.findIndex(d => d.day_offset === 0);
    if (todayIdx >= 0) {
      const tx = sx(todayIdx);
      ctx.strokeStyle = T.fg;
      ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(tx, pad.t); ctx.lineTo(tx, H - pad.b); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = T.fg; ctx.font = '10px Courier New, monospace';
      ctx.fillText('TODAY', tx + 4, pad.t + 10);
    }

    const drawLine = (fn, color, w) => {
      ctx.strokeStyle = color; ctx.lineWidth = w;
      ctx.beginPath();
      tl.forEach((d, i) => {
        const x = sx(i), y = fn(d);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
    };
    drawLine(d => sy100(d.ctl), T.dim, 1.4);
    drawLine(d => syTsb(d.tsb), T.ok, 1.6);
    drawLine(d => sy100(d.heat_index), T.warn, 2.2);

    ctx.fillStyle = T.warn; ctx.font = '10px Courier New, monospace'; ctx.fillText('— Heat Index', pad.l + 8, pad.t + 12);
    ctx.fillStyle = T.ok; ctx.fillText('— Form (TSB)', pad.l + 105, pad.t + 12);
    ctx.fillStyle = T.dim; ctx.fillText('— Fitness (CTL)', pad.l + 205, pad.t + 12);
  }

  /* 8. Sauna Breath Monolith Dial */
  function drawBreath(canvas, phaseName, frac, cycleSec) {
    const T = theme();
    const ctx = clear(canvas, T);
    const W = canvas.width, H = canvas.height;
    const cx = W / 2, cy = H / 2;
    const maxR = Math.min(W, H) * 0.39;
    const minR = 46;
    const r = minR + frac * (maxR - minR);

    // Outer reference ring
    ctx.strokeStyle = T.line;
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.arc(cx, cy, maxR, 0, Math.PI * 2); ctx.stroke();
    ctx.beginPath(); ctx.arc(cx, cy, minR, 0, Math.PI * 2); ctx.stroke();

    // Expanding breathing monolith
    for (let k = 0; k < 3; k++) {
      ctx.strokeStyle = T.fg;
      ctx.globalAlpha = 0.25 + 0.35 * (k === 0 ? 1 : 0.4);
      ctx.lineWidth = k === 0 ? 1.8 : 0.8;
      ctx.beginPath(); ctx.arc(cx, cy, Math.max(8, r - k * 14), 0, Math.PI * 2); ctx.stroke();
    }
    ctx.globalAlpha = 1;
    ctx.fillStyle = T.fg;
    ctx.font = 'bold 14px Courier New, monospace';
    ctx.textAlign = 'center';
    ctx.fillText(phaseName.toUpperCase(), cx, cy + 4);
    ctx.font = '11px Courier New, monospace';
    ctx.fillStyle = T.dim;
    ctx.fillText(`${cycleSec.toFixed(1)}s`, cx, cy + 22);
    ctx.textAlign = 'left';
  }

  /* 9. FFT Power Spectrum */
  function drawPsd(canvas, psd) {
    const T = theme();
    const ctx = clear(canvas, T);
    const W = canvas.width, H = canvas.height;
    const pad = { l: 46, r: 16, t: 18, b: 28 };
    drawGrid(ctx, W, H, pad, 8, 4, T);
    if (!psd || !psd.power || !psd.power.length) return;
    const maxLog = Math.max(...psd.power.map(p => Math.log10(p + 1))) || 1;
    const plotW = W - pad.l - pad.r, plotH = H - pad.t - pad.b;
    const bw = plotW / psd.power.length;
    psd.power.forEach((p, i) => {
      const h = (Math.log10(p + 1) / maxLog) * plotH;
      const x = pad.l + i * bw;
      ctx.fillStyle = T.fg;
      ctx.globalAlpha = 0.72;
      ctx.fillRect(x, H - pad.b - h, Math.max(1.5, bw - 0.8), h);
    });
    ctx.globalAlpha = 1;
    ctx.fillStyle = T.dim; ctx.font = '10px Courier New, monospace';
    ctx.fillText(`0 Hz`, pad.l, H - 8);
    ctx.fillText(`${psd.freqs_hz[psd.freqs_hz.length - 1].toFixed(3)} Hz`, W - pad.r - 60, H - 8);
    ctx.fillText('log₁₀ PSD', 4, pad.t + 8);
  }

  /* 10. 7x7 Zone Markov Matrix */
  function drawMarkov(canvas, markov) {
    const T = theme();
    const ctx = clear(canvas, T);
    const W = canvas.width, H = canvas.height;
    const pad = 28;
    const cw = (W - pad - 14) / 7;
    const ch = (H - pad - 14) / 7;
    const labels = ['Z1', 'Z2', 'Z3', 'Z4', 'Z5', 'Z6', 'Z7'];
    ctx.font = '10px Courier New, monospace';
    for (let i = 0; i < 7; i++) {
      ctx.globalAlpha = 1;
      ctx.fillStyle = T.dim;
      ctx.fillText(labels[i], 6, pad + i * ch + ch * 0.6);
      ctx.fillText(labels[i], pad + i * cw + cw * 0.25, H - 6);
      for (let j = 0; j < 7; j++) {
        const p = (markov && markov[i] && markov[i][j]) || 0;
        ctx.fillStyle = T.fg;
        ctx.globalAlpha = 0.05 + p * 0.9;
        ctx.fillRect(pad + j * cw + 1, pad + i * ch + 1, cw - 2, ch - 2);
        if (p >= 0.08) {
          ctx.globalAlpha = 1;
          ctx.fillStyle = p > 0.45 ? T.bg : T.fg;
          ctx.fillText(`${(p * 100).toFixed(0)}`, pad + j * cw + cw * 0.25, pad + i * ch + ch * 0.6);
        }
      }
    }
    ctx.globalAlpha = 1;
  }

  /* 11. Binary Entropy Cliff Profile */
  function drawEntropy(canvas, bin) {
    const T = theme();
    const ctx = clear(canvas, T);
    const W = canvas.width, H = canvas.height;
    const pad = { l: 44, r: 16, t: 18, b: 28 };
    drawGrid(ctx, W, H, pad, 8, 4, T);
    const blocks = (bin && bin.blocks) || [];
    if (!blocks.length) return;
    const plotW = W - pad.l - pad.r, plotH = H - pad.t - pad.b;
    const bw = plotW / blocks.length;

    // Reference thresholds (4.7 code start, 7.2 compressed/crypto)
    const yCode = pad.t + (1 - 4.7 / 8) * plotH;
    const yCrypto = pad.t + (1 - 7.2 / 8) * plotH;
    ctx.strokeStyle = T.dim; ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(pad.l, yCode); ctx.lineTo(W - pad.r, yCode); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(pad.l, yCrypto); ctx.lineTo(W - pad.r, yCrypto); ctx.stroke();
    ctx.setLineDash([]);

    blocks.forEach((b, i) => {
      const h = (b.entropy / 8.0) * plotH;
      let col = T.fg;
      if (b.kind === 'compressed_or_crypto') col = T.bad;
      else if (b.kind === 'compiled_code') col = T.ok;
      else if (b.kind === 'ascii_strings') col = T.warn;
      else if (b.kind === 'erased_ff' || b.kind === 'zero_pad') col = T.line;
      ctx.fillStyle = col;
      ctx.fillRect(pad.l + i * bw, H - pad.b - h, Math.max(1.2, bw - 0.5), h);
    });
    ctx.fillStyle = T.dim; ctx.font = '10px Courier New, monospace';
    ctx.fillText('8.0b', 6, pad.t + 8);
    ctx.fillText('4.7b', 6, yCode + 3);
    ctx.fillText('0.0b', 6, H - pad.b);
    ctx.fillText('0x0', pad.l, H - 8);
    ctx.fillText(`0x${bin.total_bytes.toString(16).toUpperCase()}`, W - pad.r - 58, H - 8);
  }

  /* 12. 64x64 Byte-Transition Bigram Heatmap */
  function drawBigram(canvas, bin) {
    const T = theme();
    const ctx = clear(canvas, T);
    if (!bin || !bin.bigram) return;
    const n = bin.bigram_size || 64;
    const W = canvas.width, H = canvas.height;
    const pad = 10;
    const cw = (W - pad * 2) / n, ch = (H - pad * 2) / n;
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) {
        const v = bin.bigram[y][x];
        if (v > 0) {
          ctx.fillStyle = T.fg;
          ctx.globalAlpha = v / 255;
          ctx.fillRect(pad + x * cw, pad + y * ch, Math.ceil(cw), Math.ceil(ch));
        }
      }
    }
    ctx.globalAlpha = 1;
    ctx.strokeStyle = T.line;
    ctx.strokeRect(pad + 0.5, pad + 0.5, W - pad * 2 - 1, H - pad * 2 - 1);
  }

  /* 13. ORACLE: Walk-Forward Banister Curve */
  function drawOracleBanister(canvas, ban) {
    const T = theme();
    const ctx = clear(canvas, T);
    if (!ban || !ban.ok || !ban.curve || !ban.curve.length) {
      ctx.fillStyle = T.dim; ctx.font = '12px Courier New, monospace';
      ctx.fillText('Insufficient history for Banister curve.', 20, 40);
      return;
    }
    const W = canvas.width, H = canvas.height;
    const pad = { l: 48, r: 16, t: 22, b: 28 };
    drawGrid(ctx, W, H, pad, 6, 4, T);
    const pts = ban.curve;
    const allY = pts.flatMap(p => [p.actual, p.personal, p.textbook]);
    const minY = Math.floor((Math.min(...allY) - 6) / 5) * 5;
    const maxY = Math.ceil((Math.max(...allY) + 6) / 5) * 5;
    const plotW = W - pad.l - pad.r, plotH = H - pad.t - pad.b;
    const xAt = i => pad.l + (i / Math.max(1, pts.length - 1)) * plotW;
    const yAt = v => pad.t + (1 - (v - minY) / Math.max(1, maxY - minY)) * plotH;

    // Split line (2025-01-01 holdout boundary)
    const splitIdx = pts.findIndex(p => p.date >= (ban.split_date || '2025-01-01'));
    if (splitIdx > 0) {
      const sx = xAt(splitIdx);
      ctx.save(); ctx.setLineDash([4, 4]); ctx.strokeStyle = T.warn; ctx.globalAlpha = 0.7;
      ctx.beginPath(); ctx.moveTo(sx, pad.t); ctx.lineTo(sx, H - pad.b); ctx.stroke();
      ctx.restore();
      ctx.fillStyle = T.warn; ctx.font = '10px Courier New, monospace';
      ctx.fillText('HOLDOUT →', sx + 4, pad.t + 11);
    }

    const trace = (key, color, width, dash) => {
      ctx.save(); if (dash) ctx.setLineDash(dash);
      ctx.strokeStyle = color; ctx.lineWidth = width; ctx.beginPath();
      pts.forEach((p, i) => {
        const x = xAt(i), y = yAt(p[key]);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke(); ctx.restore();
    };
    trace('textbook', T.dim, 1.3, [3, 3]);
    trace('personal', T.warn, 1.6, null);
    trace('actual', T.fg, 2.0, null);

    // Axis ticks + legend
    ctx.fillStyle = T.dim; ctx.font = '10px Courier New, monospace';
    ctx.fillText(`${maxY}W`, 4, pad.t + 6);
    ctx.fillText(`${minY}W`, 4, H - pad.b);
    ctx.fillText(pts[0].date, pad.l, H - 8);
    ctx.fillText(pts[pts.length - 1].date, W - pad.r - 68, H - 8);
    ctx.fillStyle = T.fg; ctx.fillText('— Actual eFTP', pad.l + 6, 13);
    ctx.fillStyle = T.warn; ctx.fillText('— Personal fit', pad.l + 110, 13);
    ctx.fillStyle = T.dim; ctx.fillText('·· 42/7', pad.l + 218, 13);
  }

  /* 14. ORACLE: Readiness Actual vs Out-of-Fold Predicted EF */
  function drawOracleReadiness(canvas, rd) {
    const T = theme();
    const ctx = clear(canvas, T);
    if (!rd || !rd.ok || !rd.scatter || !rd.scatter.length) {
      ctx.fillStyle = T.dim; ctx.font = '12px Courier New, monospace';
      ctx.fillText('Insufficient ride samples for EF scatter.', 20, 40);
      return;
    }
    const W = canvas.width, H = canvas.height;
    const pad = { l: 44, r: 16, t: 18, b: 28 };
    drawGrid(ctx, W, H, pad, 5, 4, T);
    const pts = rd.scatter;
    const vals = pts.flatMap(p => [p.actual, p.pred]);
    const lo = Math.min(...vals) - 0.05;
    const hi = Math.max(...vals) + 0.05;
    const plotW = W - pad.l - pad.r, plotH = H - pad.t - pad.b;
    const xAt = v => pad.l + ((v - lo) / Math.max(0.01, hi - lo)) * plotW;
    const yAt = v => pad.t + (1 - (v - lo) / Math.max(0.01, hi - lo)) * plotH;

    // 1:1 diagonal reference
    ctx.save(); ctx.setLineDash([4, 4]); ctx.strokeStyle = T.dim; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(xAt(lo), yAt(lo)); ctx.lineTo(xAt(hi), yAt(hi)); ctx.stroke();
    ctx.restore();

    pts.forEach((p, idx) => {
      const alpha = 0.35 + (idx / pts.length) * 0.6;
      ctx.fillStyle = idx >= pts.length - 10 ? T.warn : T.fg;
      ctx.globalAlpha = alpha;
      ctx.beginPath(); ctx.arc(xAt(p.pred), yAt(p.actual), 3.3, 0, Math.PI * 2); ctx.fill();
    });
    ctx.globalAlpha = 1;
    ctx.fillStyle = T.dim; ctx.font = '10px Courier New, monospace';
    ctx.fillText('Predicted EF (OOF)', W / 2 - 48, H - 8);
    ctx.fillText(`${hi.toFixed(2)}`, 6, pad.t + 8);
    ctx.fillText(`${lo.toFixed(2)}`, 6, H - pad.b);
    ctx.fillStyle = T.fg; ctx.fillText('Actual EF', pad.l + 6, pad.t + 12);
    ctx.fillStyle = T.warn; ctx.fillText('● last 10 rides', W - pad.r - 105, pad.t + 12);
  }

  return {
    drawAttractor,
    drawRecurrence,
    drawXenoglyph,
    drawWbalTimeline,
    drawMetScatter,
    drawLagSpectrum,
    drawResiduals,
    drawTwinSim,
    drawThermal,
    drawBreath,
    drawPsd,
    drawMarkov,
    drawEntropy,
    drawBigram,
    drawOracleBanister,
    drawOracleReadiness,
  };
})();
