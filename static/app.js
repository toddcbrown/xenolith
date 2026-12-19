/* XENOLITH Frontend Reactive Controller */

(function () {
  const $ = id => document.getElementById(id);
  const state = {
    view: 'attraktor',
    datasets: null,
    activeId: null,
    bundle: null,
    thermal: null,
    planned: [],
    twin: null,
    binary: null,
    oracle: null,
    // animation state
    yaw: 0.55,
    pitch: 0.35,
    orbit: true,
    playing: false,
    cursorFrac: 0.65,
    duelPlaying: false,
    duelFrac: 0.0,
    breathActive: false,
    breathElapsed: 0,
    lastTs: 0,
  };

  function fmtTime(sec) {
    const s = Math.max(0, Math.round(sec || 0));
    const m = Math.floor(s / 60), r = s % 60;
    return `${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}`;
  }

  async function api(url, opts) {
    const res = await fetch(url, opts);
    const data = await res.json();
    if (!res.ok || data.ok === false) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  function setStatus(msg) {
    $('statusBeacon').textContent = msg;
  }

  function switchView(name) {
    state.view = name;
    document.querySelectorAll('.nav button').forEach(b => b.classList.toggle('active', b.dataset.view === name));
    document.querySelectorAll('.view').forEach(v => v.classList.toggle('active', v.id === `view-${name}`));
    if (name === 'oracle' && !state.oracle) loadOracle(false);
    redrawActive();
  }

  function setTheme(theme) {
    document.body.dataset.theme = theme;
    $('themeSelect').value = theme;
    try { localStorage.setItem('xenolith_theme', theme); } catch (_) {}
    redrawActive();
  }

  async function loadDatasets(selectId) {
    const data = await api('/api/datasets');
    state.datasets = data;

    const sel = $('datasetSelect');
    sel.innerHTML = '';
    data.rides.forEach(r => {
      const opt = document.createElement('option');
      opt.value = r.id;
      opt.textContent = `${r.title}${r.has_secondary ? ' [2P]' : ''}`;
      sel.appendChild(opt);
    });

    const cSel = $('courseSelect');
    cSel.innerHTML = '';
    data.courses.forEach(c => {
      const opt = document.createElement('option');
      opt.value = c.id;
      opt.textContent = c.name;
      cSel.appendChild(opt);
    });

    const bSel = $('binarySelect');
    bSel.innerHTML = '';
    if (!data.binaries.length) {
      const opt = document.createElement('option');
      opt.value = '';
      opt.textContent = 'No local firmware image';
      bSel.appendChild(opt);
    } else {
      data.binaries.forEach(b => {
        const opt = document.createElement('option');
        opt.value = b.id;
        opt.textContent = b.title;
        bSel.appendChild(opt);
      });
    }

    const pick = selectId || (data.rides[0] && data.rides[0].id);
    if (pick) {
      sel.value = pick;
      await loadRide(pick);
    }
    if (data.binaries.length && !state.binary) {
      await loadBinary(data.binaries[0].id);
    }
  }

  async function loadRide(id) {
    setStatus(`LOADING ${id.toUpperCase()}…`);
    state.activeId = id;
    const win = $('metWindow').value || '10';
    try {
      const bundle = await api(`/api/ride/${encodeURIComponent(id)}?window=${win}`);
      state.bundle = bundle;
      renderAllRide();
      setStatus(`ACTIVE // ${bundle.summary.samples} PTS`);
    } catch (e) {
      setStatus(`ERR // ${e.message}`);
    }
  }

  function renderAllRide() {
    const B = state.bundle;
    if (!B) return;
    const P = B.physiology, CP = P.cp_model, E = P.entropy, R = B.recurrence, G = B.xenoglyph;

    $('kpiNp').textContent = `${Math.round(P.np_w)} W`;
    $('kpiVi').textContent = `VI ${P.vi.toFixed(2)} · IF ${P.if.toFixed(2)}`;
    $('kpiCp').textContent = `${Math.round(CP.active_cp_w)} W`;
    $('kpiWp').textContent = `W' ${(CP.active_w_prime_j / 1000).toFixed(1)} kJ (${CP.source})`;
    $('kpiWb').textContent = `${P.wbal.skiba_diff_min_kj.toFixed(1)} kJ`;
    $('kpiWbSub').textContent = `Bartram ${P.wbal.bartram_min_kj.toFixed(1)} · Int ${P.wbal.skiba_int_min_kj.toFixed(1)}`;
    $('kpiChaos').textContent = E.chaos_index.toFixed(2);
    $('kpiEnt').textContent = `H ${E.transition_entropy_bits.toFixed(2)} bits`;
    $('kpiMatches').textContent = `${P.match_count}`;
    $('kpiTss').textContent = `TSS ${P.tss.toFixed(0)} · ${P.work_kj.toFixed(0)} kJ`;
    $('kpiDet').textContent = `${(R.det * 100).toFixed(0)}%`;
    $('kpiSig').textContent = G.signature;

    $('attrMeta').textContent = `τ = ${B.takens.tau}s · r = ${B.takens.phase_radius.toFixed(2)} · ${B.summary.duration_s.toFixed(0)}s`;
    $('rqaMeta').textContent = `RR ${(R.rr * 100).toFixed(1)}% · DET ${(R.det * 100).toFixed(1)}% · LAM ${(R.lam * 100).toFixed(1)}%`;
    $('glyphMeta').textContent = `${G.signature} · ${G.folds}-FOLD · H${G.harmonics}`;
    $('psdMeta').textContent = `Peak period: ${B.psd.dominant_period_s ? B.psd.dominant_period_s + 's' : '—'} · Centroid: ${B.psd.spectral_centroid_hz.toFixed(4)} Hz`;
    $('markovMeta').textContent = `H(Z|Z) = ${E.transition_entropy_bits.toFixed(2)} bits`;

    // Matches table
    const tbody = $('matchesTable').querySelector('tbody');
    tbody.innerHTML = '';
    $('matchSummary').textContent = `${P.matches.length} surges`;
    if (!P.matches.length) {
      tbody.innerHTML = '<tr><td colspan="6" style="color:var(--dim)">No sustained surges &gt;105% CP</td></tr>';
    } else {
      P.matches.slice(0, 24).forEach((m, idx) => {
        const tr = document.createElement('tr');
        tr.innerHTML = `<td>${idx + 1}</td><td class="num">${fmtTime(m.start_s)}</td><td class="num">${m.duration_s}s</td><td class="num">${m.avg_w}</td><td class="num">${m.peak_w}</td><td class="num">${m.work_kj}</td>`;
        tbody.appendChild(tr);
      });
    }

    renderMetrology();
    redrawActive();
  }

  function renderMetrology() {
    const M = state.bundle && state.bundle.metrology;
    if (!M || !M.ok) {
      $('metrologyEmpty').style.display = 'block';
      $('metrologyBody').style.display = 'none';
      return;
    }
    $('metrologyEmpty').style.display = 'none';
    $('metrologyBody').style.display = 'block';
    $('metVerdict').textContent = M.verdict;
    $('metLagMeta').textContent = `Lag: ${M.lag.best_lag_s >= 0 ? '+' : ''}${M.lag.best_lag_s}s (r=${M.lag.best_corr.toFixed(2)}) · ${M.binned_pairs} bins`;
    $('metArtifactMeta').textContent = M.artifacts.flags.length ? M.artifacts.flags.join(' · ') : 'clean signal';
    $('metTargetHint').textContent = `Recommended .zwo targets: ${M.recommended_targets_w.map(w => w + 'W').join(', ')}`;

    const mt = $('metModelsTable').querySelector('tbody');
    mt.innerHTML = '';
    M.models.slice().sort((a, b) => a.bic - b.bic).forEach(m => {
      const tr = document.createElement('tr');
      if (m.id === M.winner_id) tr.className = 'winner';
      tr.innerHTML = `<td>${m.id}${m.id === M.winner_id ? ' ★' : ''}</td><td>${m.equation}</td><td class="num">${m.rmse_w.toFixed(1)}</td><td class="num">${m.cv_rmse_w.toFixed(1)}</td><td class="num">${m.r2.toFixed(3)}</td><td class="num">${m.bic.toFixed(1)}</td>`;
      mt.appendChild(tr);
    });

    const tt = $('metTrapTable').querySelector('tbody');
    tt.innerHTML = '';
    (M.linearization_trap || []).forEach(r => {
      const tr = document.createElement('tr');
      const cls = Math.abs(r.error_w) > 8 ? 'tag-bad' : Math.abs(r.error_w) > 4 ? 'tag-warn' : 'tag-ok';
      tr.innerHTML = `<td class="num">${r.pedal_w}</td><td class="num">${r.raw_core_w.toFixed(1)}</td><td class="num">${r.naive_slope_w.toFixed(1)}</td><td class="num"><span class="tag ${cls}">${r.error_w >= 0 ? '+' : ''}${r.error_w.toFixed(1)}</span></td><td class="num">${r.error_pct >= 0 ? '+' : ''}${r.error_pct.toFixed(1)}%</td>`;
      tt.appendChild(tr);
    });

    const bt = $('metBandsTable').querySelector('tbody');
    bt.innerHTML = '';
    M.bands.forEach(b => {
      const tr = document.createElement('tr');
      const st = b.coverage_ok ? '<span class="tag tag-ok">OK</span>' : '<span class="tag tag-warn">GAP</span>';
      tr.innerHTML = `<td>${b.band}</td><td class="num">${b.lo}-${b.hi}</td><td class="num">${b.count}</td><td class="num">${b.pedal_w ?? '—'}</td><td class="num">${b.core_w ?? '—'}</td><td class="num">${b.delta_w != null ? (b.delta_w >= 0 ? '+' : '') + b.delta_w.toFixed(1) : '—'}</td><td class="num">${b.delta_pct != null ? (b.delta_pct >= 0 ? '+' : '') + b.delta_pct.toFixed(1) + '%' : '—'}</td><td>${st}</td>`;
      bt.appendChild(tr);
    });
  }

  async function runTwinSim() {
    const payload = {
      course_id: $('courseSelect').value || 'wasatch_canyon',
      mass_kg: Number($('simMass').value),
      cda: Number($('simCda').value),
      crr: Number($('simCrr').value),
      cp_w: Number($('simCp').value),
      target_power_w: Number($('simTarget').value),
      wind_offset_mps: Number($('simWind').value),
      temp_c: Number($('simTemp').value),
      altitude_acclimatized: $('simAcclim').checked,
    };
    try {
      const data = await api('/api/twinsim', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      state.twin = data;
      const env = data.environment;
      $('twinEnvMeta').textContent = `ρ ${env.air_density_kg_m3} kg/m³ · ${env.avg_elevation_m}m (${env.aero_reduction_pct}% less aero)`;
      $('savedBadge').textContent = data.flat.blew_up
        ? 'Altitude CP exceeded'
        : `${data.seconds_saved >= 0 ? '+' : ''}${data.seconds_saved.toFixed(1)}s saved`;
      $('savedBadge').className = `tag ${data.flat.blew_up ? 'tag-bad' : data.seconds_saved > 0 ? 'tag-ok' : 'tag-warn'}`;
      $('twinSummary').textContent =
        `Flat: ${fmtTime(data.flat.total_time_s)} (${data.flat.avg_power_w}W, min W' ${data.flat.min_wbal_kj}kJ)  ·  ` +
        `Optimal: ${fmtTime(data.optimal.total_time_s)} (${data.optimal.avg_power_w}W, min W' ${data.optimal.min_wbal_kj}kJ)  ·  ` +
        `Δ = ${data.seconds_saved.toFixed(1)}s (${data.pct_faster.toFixed(2)}%)  ·  Alt CP factor: ${env.altitude_cp_factor}×` +
        (data.flat.blew_up ? '  [!] Target exceeds altitude-adjusted CP — lower Target Avg for optimal split.' : '');
      state.duelFrac = 0;
      redrawActive();
    } catch (e) {
      setStatus(`SIM ERR // ${e.message}`);
    }
  }

  async function loadThermal() {
    const data = await api('/api/thermal', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ planned: state.planned }),
    });
    state.thermal = data;
    const S = data.summary;
    $('thCount').textContent = `${S.session_count}`;
    $('th14d').textContent = `Last 14d: ${S.last_14d_sessions} · ${S.est_total_exposure_hours}h est (${S.raw_off_events} raw)`;
    $('thHrs').textContent = `${S.total_heater_hours} h`;
    $('thCost').textContent = `${S.total_kwh} kWh · $${S.total_usd}`;
    $('thHeat').textContent = `${S.current_heat_index}`;
    $('thPlasma').textContent = `Est +${S.est_plasma_gain_pct}% plasma`;
    $('thTsb').textContent = `${S.current_tsb >= 0 ? '+' : ''}${S.current_tsb}`;
    $('thCtl').textContent = `CTL ${S.current_ctl} · ATL ${S.current_atl}`;
    $('thProjHeat').textContent = `${S.projected_heat_14d}`;
    $('thProjTsb').textContent = `TSB ${S.projected_tsb_14d >= 0 ? '+' : ''}${S.projected_tsb_14d}`;

    const tb = $('saunaTable').querySelector('tbody');
    tb.innerHTML = '';
    data.sessions.slice().reverse().forEach(s => {
      const tr = document.createElement('tr');
      const exp = s.est_exposure_min != null ? `${s.est_exposure_min}m` : '—';
      const note = s.exposure_note || (s.estimated ? 'est' : 'logged');
      tr.innerHTML = `<td>${(s.start_iso || '').slice(0, 16).replace('T', ' ')}</td><td class="num">${s.duration_min}m</td><td class="num">${exp}</td><td class="num">${s.kwh}</td><td class="num">$${Number(s.usd || 0).toFixed(2)}</td><td>${note}</td>`;
      tb.appendChild(tr);
    });
    redrawActive();
  }

  async function loadBinary(id) {
    if (!id) return;
    try {
      const data = await api(`/api/binary/${encodeURIComponent(id)}`);
      state.binary = data;
      const rc = data.region_counts || {};
      const parts = Object.entries(rc).map(([k, v]) => `${k}:${v}`).join(' · ');
      $('binaryMeta').textContent = `${data.title} · ${(data.total_bytes / 1024).toFixed(0)} KB · H=${data.overall_entropy}b · ${parts}`;
      redrawActive();
    } catch (e) {
      $('binaryMeta').textContent = `Binary error: ${e.message}`;
    }
  }

  function renderOracle(data) {
    state.oracle = data;
    if (!data || !data.ok) {
      $('orBanisterVerdict').textContent = (data && data.error) || 'ORACLE data unavailable.';
      return;
    }
    const D = data.decision || {};
    const S = D.state || {};
    const B = data.banister || {};
    const R = data.readiness || {};
    const M = data.meta || {};

    $('orTgDays').textContent = `${D.true_grit_days ?? '—'}d`;
    $('orGiDays').textContent = `Girona ${D.girona_days ?? '—'}d`;
    $('orEftp').textContent = S.eftp_w != null ? `${S.eftp_w} W` : '—';
    $('orWeight').textContent = S.weight_lb != null ? `${S.weight_lb} lb (${S.weight_date || ''})` : '—';
    $('orTsb').textContent = S.tsb != null ? `${S.tsb >= 0 ? '+' : ''}${S.tsb}` : '—';
    $('orCtlAtl').textContent = `CTL ${S.ctl ?? '—'} · ATL ${S.atl ?? '—'}`;
    $('orStreams').textContent = `${M.rides_2026_with_streams ?? 0}`;
    $('orSteady').textContent = `${M.steady_rides_2026 ?? 0} steady rides`;
    $('orDrift').textContent = R.median_decoupling_pct != null ? `${R.median_decoupling_pct > 0 ? '+' : ''}${R.median_decoupling_pct}%` : '—';
    $('orEf').textContent = `Avg EF ${R.avg_ef ?? '—'}`;
    $('orCvR2').textContent = R.cv_metrics ? `R² ${R.cv_metrics.r2.toFixed(2)}` : '—';
    $('orCvGain').textContent = R.rmse_improvement_pct != null ? `${R.rmse_improvement_pct >= 0 ? '+' : ''}${R.rmse_improvement_pct}% vs mean` : '—';

    $('orBanisterVerdict').textContent = B.verdict || '—';
    $('orGateState').textContent = `Sleep EWMA ${S.sleep_ewma_h ?? '—'}h · RHR ${S.rhr_bpm ?? '—'} · HRV ${S.hrv_ms ?? '—'}ms`;
    $('orDecisionWhy').textContent = D.why || '—';

    const optWrap = $('orOptions');
    optWrap.innerHTML = '';
    (D.options || []).forEach(o => {
      const div = document.createElement('div');
      div.className = 'verdict';
      div.style.borderColor = o.recommended ? 'var(--warn)' : 'var(--line)';
      div.innerHTML = `<div class="row-spread"><span class="label label-bright">${o.recommended ? '★ ' : ''}${o.title}</span><span class="meta">${o.recommended ? 'RECOMMENDED' : 'LEGAL ALT'}</span></div><div class="meta mt" style="margin-top:3px;">${o.rule_note}</div>`;
      optWrap.appendChild(div);
    });

    const mtb = $('orModalityTable').querySelector('tbody');
    mtb.innerHTML = '';
    ((data.modality && data.modality.rows) || []).forEach(r => {
      const tr = document.createElement('tr');
      const w10 = r.w_per_10_ctl_pts != null ? `${r.w_per_10_ctl_pts > 0 ? '+' : ''}${r.w_per_10_ctl_pts}` : '—';
      tr.innerHTML = `<td>${r.modality}</td><td class="num">${r.active_days}</td><td class="num">${r.tss_share_pct}%</td><td class="num">${r.std_beta_w > 0 ? '+' : ''}${r.std_beta_w}</td><td class="num">${w10}</td>`;
      mtb.appendChild(tr);
    });

    const wtb = $('orWkgTable').querySelector('tbody');
    wtb.innerHTML = '';
    (D.wkg_matrix || []).forEach(row => {
      const tr = document.createElement('tr');
      const cells = row.cells.map(c => `<td class="num" style="${c.hits_4 || c.wkg >= 4.0 ? 'color:var(--ok);font-weight:bold;' : ''}">${c.wkg.toFixed(2)}</td>`).join('');
      tr.innerHTML = `<td>${row.watts} W</td>${cells}`;
      wtb.appendChild(tr);
    });

    const utb = $('orUpcomingTable').querySelector('tbody');
    utb.innerHTML = '';
    (D.upcoming || []).forEach(u => {
      const tr = document.createElement('tr');
      tr.innerHTML = `<td>${u.date.slice(5)}</td><td>${u.name}</td><td class="num">${u.load ?? '—'}</td>`;
      utb.appendChild(tr);
    });

    $('orReadinessMeta').textContent = R.ok ? `n=${R.n_rides} · α=${R.cv_alpha} · RMSE ${R.cv_metrics.rmse.toFixed(3)} vs ${R.naive_metrics.rmse.toFixed(3)}` : 'Blocked 5-fold CV';
    $('orReadinessVerdict').textContent = R.verdict || '—';

    const ftb = $('orFeatureTable').querySelector('tbody');
    ftb.innerHTML = '';
    (R.features || []).forEach(f => {
      const tr = document.createElement('tr');
      tr.innerHTML = `<td>${f.label}</td><td class="num">${f.std_weight > 0 ? '+' : ''}${f.std_weight.toFixed(4)}</td><td class="num">${f.coverage_pct}% (${f.coverage_n})</td><td>${f.status}</td>`;
      ftb.appendChild(tr);
    });

    const cb = $('orCoverageBars');
    cb.innerHTML = '';
    (data.coverage || []).forEach(c => {
      const row = document.createElement('div');
      row.innerHTML = `<div class="row-spread meta"><span>${c.metric}</span><span>${c.pct}% · ${c.detail}</span></div><div style="height:5px;background:var(--line);border-radius:2px;overflow:hidden;"><div style="height:100%;width:${Math.min(100, c.pct)}%;background:${c.pct >= 70 ? 'var(--ok)' : (c.pct >= 35 ? 'var(--warn)' : 'var(--bad)')};"></div></div>`;
      cb.appendChild(row);
    });

    const ctb = $('orCheckinTable').querySelector('tbody');
    ctb.innerHTML = '';
    (data.checkins || []).forEach(c => {
      const tr = document.createElement('tr');
      tr.innerHTML = `<td>${c.date.slice(5)}</td><td class="num">${c.rpe ?? '—'}</td><td class="num">${c.legs_feel ?? '—'}</td><td>${c.fuel_level || '—'}</td><td>${c.icu_shift ? 'Y' : '—'}</td><td>${c.note || ''}</td>`;
      ctb.appendChild(tr);
    });

    const stb = $('orStreamsTable').querySelector('tbody');
    stb.innerHTML = '';
    (data.recent_streams || []).forEach(r => {
      const tr = document.createElement('tr');
      const dr = r.decoupling_pct != null ? `${r.decoupling_pct > 0 ? '+' : ''}${r.decoupling_pct.toFixed(1)}%` : (r.is_steady ? '0%' : '—');
      const cf = r.cad_fade_pct != null ? `${r.cad_fade_pct > 0 ? '+' : ''}${r.cad_fade_pct.toFixed(1)}%` : '—';
      tr.innerHTML = `<td>${r.date.slice(5)}</td><td>${(r.name || '').slice(0, 32)}</td><td class="num">${r.np_w ?? '—'}</td><td class="num">${r.avg_hr ?? '—'}</td><td class="num">${r.vi ?? '—'}</td><td class="num">${r.ef ?? '—'}</td><td class="num">${dr}</td><td class="num">${cf}</td><td class="num">${r.matches_105 ?? '—'}</td><td class="num">${r.min_wbal_pct != null ? r.min_wbal_pct + '%' : '—'}</td><td class="num">${r.avg_temp_c ?? '—'}</td>`;
      stb.appendChild(tr);
    });
    redrawActive();
  }

  async function loadOracle(refresh) {
    try {
      setStatus('ORACLE // FITTING N-OF-1 MODELS…');
      const data = await api(`/api/oracle${refresh ? '?refresh=1' : ''}`);
      renderOracle(data);
      setStatus(`ORACLE // ${data.meta.rides_2026_with_streams} STREAMS READY`);
    } catch (e) {
      $('orBanisterVerdict').textContent = `Oracle error: ${e.message}`;
      setStatus(`ORACLE ERROR`);
    }
  }

  function redrawActive() {
    const R = window.XenolithRender;
    const B = state.bundle;
    if (state.view === 'attraktor' && B) {
      R.drawAttractor($('attractorCanvas'), B.takens, state.yaw, state.pitch, state.cursorFrac);
      R.drawRecurrence($('recurrenceCanvas'), B.recurrence);
      R.drawXenoglyph($('glyphCanvas'), B.xenoglyph);
      R.drawWbalTimeline($('wbalCanvas'), B.timeline, B.physiology.cp_model.active_cp_w, B.physiology.cp_model.active_w_prime_j / 1000, state.cursorFrac);
    } else if (state.view === 'metrology' && B && B.metrology && B.metrology.ok) {
      R.drawMetScatter($('metScatterCanvas'), B.metrology);
      R.drawLagSpectrum($('metLagCanvas'), B.metrology.lag);
      R.drawResiduals($('metResidCanvas'), B.metrology);
    } else if (state.view === 'twinsim' && state.twin) {
      R.drawTwinSim($('twinCanvas'), state.twin, state.duelFrac);
    } else if (state.view === 'thermal' && state.thermal) {
      R.drawThermal($('thermalCanvas'), state.thermal);
      const bp = getBreathState();
      R.drawBreath($('breathCanvas'), bp.label, bp.frac, bp.rem);
    } else if (state.view === 'spectrum') {
      if (B) {
        R.drawPsd($('psdCanvas'), B.psd);
        R.drawMarkov($('markovCanvas'), B.physiology.entropy.markov);
      }
      if (state.binary) {
        R.drawEntropy($('entropyCanvas'), state.binary);
        R.drawBigram($('bigramCanvas'), state.binary);
      }
    } else if (state.view === 'oracle' && state.oracle) {
      R.drawOracleBanister($('orBanisterCanvas'), state.oracle.banister);
      R.drawOracleReadiness($('orReadinessCanvas'), state.oracle.readiness);
    }
  }

  function getBreathState() {
    const pat = $('breathPattern').value;
    const seq = pat === 'calm' ? [['Inhale', 4, 1], ['Hold', 7, 1], ['Exhale', 8, 0]]
      : pat === 'coh' ? [['Inhale', 5, 1], ['Exhale', 5, 0]]
      : [['Inhale', 4, 1], ['Hold', 4, 1], ['Exhale', 4, 0], ['Hold', 4, 0]];
    const total = seq.reduce((a, b) => a + b[1], 0);
    let t = state.breathElapsed % total;
    let prevFrac = 0;
    for (const [label, dur, target] of seq) {
      if (t <= dur) {
        const u = t / dur;
        const frac = label === 'Hold' ? target : (prevFrac + (target - prevFrac) * (0.5 - 0.5 * Math.cos(Math.PI * u)));
        return { label, frac, rem: dur - t };
      }
      prevFrac = target;
      t -= dur;
    }
    return { label: 'Ready', frac: 0.2, rem: 0 };
  }

  function tick(ts) {
    const dt = state.lastTs ? Math.min(0.1, (ts - state.lastTs) / 1000) : 0.016;
    state.lastTs = ts;

    if (state.view === 'attraktor' && state.bundle) {
      let dirty = false;
      if (state.orbit) { state.yaw += dt * 0.22; dirty = true; }
      if (state.playing) {
        state.cursorFrac = (state.cursorFrac + dt * 0.045) % 1;
        $('scrubSlider').value = Math.round(state.cursorFrac * 100);
        dirty = true;
      }
      const tl = state.bundle.timeline;
      if (tl && tl.length) {
        const idx = Math.min(tl.length - 1, Math.round(state.cursorFrac * (tl.length - 1)));
        const pt = tl[idx];
        $('scrubReadout').textContent = `${fmtTime(pt.t)} · ${Math.round(pt.w)} W`;
        const wpKj = state.bundle.physiology.cp_model.active_w_prime_j / 1000;
        window.XenolithSynth.updateTelemetry(pt.w, state.bundle.physiology.cp_model.active_cp_w, pt.wb_diff / Math.max(1, wpKj));
      }
      if (dirty) {
        window.XenolithRender.drawAttractor($('attractorCanvas'), state.bundle.takens, state.yaw, state.pitch, state.cursorFrac);
        window.XenolithRender.drawWbalTimeline($('wbalCanvas'), state.bundle.timeline, state.bundle.physiology.cp_model.active_cp_w, state.bundle.physiology.cp_model.active_w_prime_j / 1000, state.cursorFrac);
      }
    }

    if (state.view === 'twinsim' && state.duelPlaying && state.twin) {
      state.duelFrac = Math.min(1, state.duelFrac + dt * 0.085);
      window.XenolithRender.drawTwinSim($('twinCanvas'), state.twin, state.duelFrac);
      if (state.duelFrac >= 1) {
        state.duelPlaying = false;
        $('duelPlayBtn').textContent = 'Run Ghost Duel';
      }
    }

    if (state.view === 'thermal' && state.breathActive) {
      state.breathElapsed += dt;
      const bp = getBreathState();
      window.XenolithRender.drawBreath($('breathCanvas'), bp.label, bp.frac, bp.rem);
    }

    requestAnimationFrame(tick);
  }

  /* File Upload Helpers */
  async function handleCsvFile(file) {
    if (!file) return;
    const text = await file.text();
    try {
      const res = await api('/api/upload/csv', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ filename: file.name, content: text }),
      });
      $('uploadStatus').textContent = `Loaded ${res.dataset.title} (${res.dataset.samples} samples).`;
      await loadDatasets(res.dataset.id);
    } catch (e) {
      $('uploadStatus').textContent = `Upload failed: ${e.message}`;
    }
  }

  async function handleGpxFile(file) {
    if (!file) return;
    const text = await file.text();
    try {
      const res = await api('/api/upload/gpx', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ filename: file.name, content: text }),
      });
      await loadDatasets(state.activeId);
      $('courseSelect').value = res.course.id;
      await runTwinSim();
    } catch (e) {
      setStatus(`GPX ERR // ${e.message}`);
    }
  }

  async function handleBinFile(file) {
    if (!file) return;
    const buf = new Uint8Array(await file.arrayBuffer());
    let binStr = '';
    for (let i = 0; i < buf.length; i++) binStr += String.fromCharCode(buf[i]);
    const b64 = btoa(binStr);
    try {
      const res = await api('/api/upload/binary', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ filename: file.name, data_b64: b64 }),
      });
      state.binary = res;
      const opt = document.createElement('option');
      opt.value = res.id; opt.textContent = res.title;
      $('binarySelect').appendChild(opt);
      $('binarySelect').value = res.id;
      $('binaryMeta').textContent = `${res.title} · ${(res.total_bytes / 1024).toFixed(1)} KB · H=${res.overall_entropy}b`;
      redrawActive();
    } catch (e) {
      $('binaryMeta').textContent = `Binary inspect failed: ${e.message}`;
    }
  }

  /* Command Palette */
  function buildPaletteItems() {
    const items = [
      { label: 'View: Attraktor (Phase-Space)', k: '1', act: () => switchView('attraktor') },
      { label: 'View: Metrology (Dual-Power Forensics)', k: '2', act: () => switchView('metrology') },
      { label: 'View: TwinSim (Optimal Pacing)', k: '3', act: () => switchView('twinsim') },
      { label: 'View: Thermal (Sauna × Banister)', k: '4', act: () => switchView('thermal') },
      { label: 'View: Spectrum (FFT + Binary Terrain)', k: '5', act: () => switchView('spectrum') },
      { label: 'View: Oracle (N-of-1 ML Lab)', k: '6', act: () => switchView('oracle') },
      { label: 'Audio: Toggle Synthesizer', k: 'M', act: () => $('audioToggleBtn').click() },
      { label: 'Polarity: MONOLITH (Charcoal)', k: '', act: () => setTheme('monolith') },
      { label: 'Polarity: PHOSPHOR (Amber CRT)', k: '', act: () => setTheme('phosphor') },
      { label: 'Polarity: ABYSS (Cyan Void)', k: '', act: () => setTheme('abyss') },
      { label: 'Polarity: PAPER (Daylight)', k: '', act: () => setTheme('paper') },
      { label: 'Export: Download Xenoglyph SVG', k: '', act: () => $('glyphExportBtn').click() },
      { label: 'Export: Download Calibration .zwo', k: '', act: () => $('zwoCalBtn').click() },
    ];
    if (state.datasets) {
      state.datasets.rides.slice(0, 10).forEach(r => {
        items.push({ label: `Dataset: ${r.title}`, k: '', act: () => { $('datasetSelect').value = r.id; loadRide(r.id); } });
      });
    }
    return items;
  }

  function openPalette() {
    $('paletteBackdrop').classList.add('open');
    $('paletteInput').value = '';
    renderPaletteList('');
    $('paletteInput').focus();
  }
  function closePalette() { $('paletteBackdrop').classList.remove('open'); }
  function renderPaletteList(q) {
    const list = $('paletteList');
    list.innerHTML = '';
    const low = q.trim().toLowerCase();
    buildPaletteItems().filter(i => !low || i.label.toLowerCase().includes(low)).forEach((item, idx) => {
      const div = document.createElement('div');
      div.className = 'palette-item' + (idx === 0 ? ' sel' : '');
      div.innerHTML = `<span>${item.label}</span><span style="opacity:.55">${item.k}</span>`;
      div.onclick = () => { closePalette(); item.act(); };
      list.appendChild(div);
    });
  }

  /* Bind Events */
  document.querySelectorAll('.nav button').forEach(b => b.addEventListener('click', () => switchView(b.dataset.view)));
  $('datasetSelect').onchange = e => loadRide(e.target.value);
  $('themeSelect').onchange = e => setTheme(e.target.value);
  $('metWindow').onchange = () => loadRide(state.activeId);

  $('playToggleBtn').onclick = () => {
    state.playing = !state.playing;
    $('playToggleBtn').textContent = state.playing ? 'Pause' : 'Play';
    $('playToggleBtn').classList.toggle('active', state.playing);
  };
  $('spinToggleBtn').onclick = () => {
    state.orbit = !state.orbit;
    $('spinToggleBtn').classList.toggle('active', state.orbit);
  };
  $('scrubSlider').oninput = e => {
    state.cursorFrac = Number(e.target.value) / 100;
    redrawActive();
  };

  $('audioToggleBtn').onclick = () => {
    const on = window.XenolithSynth.toggle();
    $('audioToggleBtn').textContent = on ? 'Audio On' : 'Audio Off';
    $('audioToggleBtn').classList.toggle('active', on);
  };
  $('synthMode').onchange = e => window.XenolithSynth.setMode(e.target.value);
  $('synthGain').oninput = e => {
    $('synthGainVal').textContent = `${e.target.value}%`;
    window.XenolithSynth.setGain(Number(e.target.value) / 100);
  };

  $('glyphExportBtn').onclick = () => {
    if (!state.activeId) return;
    window.location.href = `/api/export/xenoglyph/${encodeURIComponent(state.activeId)}?theme=${encodeURIComponent(document.body.dataset.theme || 'monolith')}`;
  };
  $('zwoCalBtn').onclick = () => {
    if (!state.activeId) return;
    const ftp = (state.bundle && state.bundle.physiology.cp_model.active_cp_w) || 250;
    window.location.href = `/api/export/zwo/calibration?dataset=${encodeURIComponent(state.activeId)}&ftp=${Math.round(ftp)}`;
  };
  $('zwoPaceBtn').onclick = async () => {
    if (!state.twin || !state.twin.optimal) return;
    const res = await fetch('/api/export/zwo/pacing', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ segments: state.twin.optimal.segments, ftp_w: Number($('simCp').value) }),
    });
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a'); a.href = url; a.download = 'xenolith-optimal-pacing.zwo'; a.click();
    URL.revokeObjectURL(url);
  };

  // TwinSim controls
  [
    ['simMass', 'simMassVal', v => `${v} kg`],
    ['simCda', 'simCdaVal', v => Number(v).toFixed(2)],
    ['simCrr', 'simCrrVal', v => Number(v).toFixed(4)],
    ['simCp', 'simCpVal', v => `${v} W`],
    ['simTarget', 'simTargetVal', v => `${v} W`],
    ['simWind', 'simWindVal', v => `${Number(v).toFixed(1)} m/s`],
    ['simTemp', 'simTempVal', v => `${v} °C`],
  ].forEach(([id, vid, fmt]) => {
    $(id).oninput = e => { $(vid).textContent = fmt(e.target.value); };
  });
  $('simRunBtn').onclick = runTwinSim;
  $('courseSelect').onchange = runTwinSim;
  $('duelPlayBtn').onclick = () => {
    if (state.duelFrac >= 1) state.duelFrac = 0;
    state.duelPlaying = !state.duelPlaying;
    $('duelPlayBtn').textContent = state.duelPlaying ? 'Pause Duel' : 'Run Ghost Duel';
  };
  $('duelResetBtn').onclick = () => { state.duelPlaying = false; state.duelFrac = 0; $('duelPlayBtn').textContent = 'Run Ghost Duel'; redrawActive(); };

  // Thermal controls
  document.querySelectorAll('[data-plan]').forEach(btn => {
    btn.onclick = () => {
      const [kind, off, val] = btn.dataset.plan.split(':');
      state.planned.push({ kind, day_offset: Number(off), value: Number(val) });
      loadThermal();
    };
  });
  $('planClearBtn').onclick = () => { state.planned = []; loadThermal(); };
  $('breathToggleBtn').onclick = () => {
    state.breathActive = !state.breathActive;
    $('breathToggleBtn').textContent = state.breathActive ? 'Stop' : 'Start';
    $('breathToggleBtn').classList.toggle('active', state.breathActive);
  };

  // Drag/drop uploads
  const dz = $('csvDropzone');
  dz.onclick = () => $('csvFileInput').click();
  $('csvFileInput').onchange = e => handleCsvFile(e.target.files[0]);
  dz.ondragover = e => { e.preventDefault(); dz.classList.add('drag'); };
  dz.ondragleave = () => dz.classList.remove('drag');
  dz.ondrop = e => { e.preventDefault(); dz.classList.remove('drag'); handleCsvFile(e.dataTransfer.files[0]); };

  $('gpxUploadBtn').onclick = () => $('gpxFileInput').click();
  $('gpxFileInput').onchange = e => handleGpxFile(e.target.files[0]);
  $('binUploadBtn').onclick = () => $('binFileInput').click();
  $('binFileInput').onchange = e => handleBinFile(e.target.files[0]);
  $('binarySelect').onchange = e => loadBinary(e.target.value);

  // Palette bindings
  $('paletteBtn').onclick = openPalette;
  $('paletteBackdrop').onclick = e => { if (e.target === $('paletteBackdrop')) closePalette(); };
  $('paletteInput').oninput = e => renderPaletteList(e.target.value);
  $('paletteInput').onkeydown = e => {
    if (e.key === 'Escape') closePalette();
    if (e.key === 'Enter') {
      const first = $('paletteList').querySelector('.palette-item');
      if (first) first.click();
    }
  };

  // Drag to manually rotate 3D attractor
  let dragging = false, lx = 0, ly = 0;
  const ac = $('attractorCanvas');
  ac.onmousedown = e => { dragging = true; lx = e.clientX; ly = e.clientY; state.orbit = false; $('spinToggleBtn').classList.remove('active'); };
  window.addEventListener('mouseup', () => { dragging = false; });
  window.addEventListener('mousemove', e => {
    if (!dragging) return;
    state.yaw += (e.clientX - lx) * 0.01;
    state.pitch = Math.max(-1.2, Math.min(1.2, state.pitch + (e.clientY - ly) * 0.01));
    lx = e.clientX; ly = e.clientY;
    redrawActive();
  });

  // Global keyboard shortcuts
  window.addEventListener('keydown', e => {
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
    if (e.key === '/') { e.preventDefault(); openPalette(); }
    else if (e.key === '1') switchView('attraktor');
    else if (e.key === '2') switchView('metrology');
    else if (e.key === '3') switchView('twinsim');
    else if (e.key === '4') switchView('thermal');
    else if (e.key === '5') switchView('spectrum');
    else if (e.key === '6') switchView('oracle');
    else if (e.key === 'm' || e.key === 'M') $('audioToggleBtn').click();
    else if (e.key === ' ') { e.preventDefault(); $('playToggleBtn').click(); }
    else if (e.key === 'Escape') closePalette();
  });

  $('orRefreshBtn').onclick = () => loadOracle(true);
  $('orCheckinForm').onsubmit = async e => {
    e.preventDefault();
    const payload = {
      date: $('ciDate').value,
      rpe: $('ciRpe').value || null,
      legs_feel: $('ciLegs').value || null,
      carbs_g_hr: $('ciCarbs').value || null,
      fuel_level: $('ciFuel').value || null,
      cough: Number($('ciCough').value || 0),
      weight_lb: $('ciWeight').value || null,
      sauna_actual_min: $('ciSauna').value || null,
      icu_shift: $('ciShift').checked,
      note: $('ciNote').value || '',
    };
    try {
      const res = await api('/api/oracle/checkin', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      renderOracle(res.oracle);
      $('orCheckinMeta').textContent = `Saved ${res.checkin.date} · model refit`;
      $('ciNote').value = '';
    } catch (err) {
      $('orCheckinMeta').textContent = `Save error: ${err.message}`;
    }
  };

  // Boot
  (async function boot() {
    try {
      const saved = localStorage.getItem('xenolith_theme');
      if (saved) setTheme(saved);
    } catch (_) {}
    await loadDatasets();
    $('scrubSlider').value = Math.round(state.cursorFrac * 100);
    await runTwinSim();
    await loadThermal();
    loadOracle(false);
    requestAnimationFrame(tick);
  })();
})();
