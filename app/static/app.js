(() => {
  "use strict";

  const state = {
    history: [],
    summary: null,
    playbackIdx: 0,
    playing: false,
    rafId: null,
    lastFrameMs: 0,
    ws: null,
  };

  // DOM References
  const form = document.getElementById("sim-form");
  const scenarioSelect = document.getElementById("scenario-select");
  const orbitSelect = document.getElementById("orbit-select");
  const controllerSelect = document.getElementById("controller-select");
  const estimatorSelect = document.getElementById("estimator-select");
  const modelSelect = document.getElementById("model-select");
  const noiseSlider = document.getElementById("noise-slider");
  const accelSlider = document.getElementById("accel-slider");
  const distSlider = document.getElementById("dist-slider");
  const ekfToggle = document.getElementById("ekf-toggle");
  const j2Toggle = document.getElementById("j2-toggle");
  const glitchToggle = document.getElementById("glitch-toggle");
  const noiseVal = document.getElementById("noise-val");
  const accelVal = document.getElementById("accel-val");
  const distVal = document.getElementById("dist-val");
  const simFeedback = document.getElementById("sim-feedback");

  const runLiveBtn = document.getElementById("run-live-btn");
  const compareBtn = document.getElementById("compare-btn");
  const mcBtn = document.getElementById("mc-btn");
  const exportCsvBtn = document.getElementById("export-csv-btn");
  const missionStatus = document.getElementById("mission-status");

  const kpiPos = document.getElementById("kpi-pos");
  const kpiVel = document.getElementById("kpi-vel");
  const kpiDv = document.getElementById("kpi-dv");
  const kpiEkf = document.getElementById("kpi-ekf");
  const kpiFdir = document.getElementById("kpi-fdir");
  const kpiCorr = document.getElementById("kpi-corr");

  const canvas = document.getElementById("orbit-canvas");
  const ctx = canvas.getContext("2d");
  const playbackSlider = document.getElementById("playback-slider");
  const playbackReadout = document.getElementById("playback-readout");
  const playPauseBtn = document.getElementById("play-pause-btn");

  const rangeChartHost = document.getElementById("range-chart-host");
  const ekfChartHost = document.getElementById("ekf-chart-host");
  const dvChartHost = document.getElementById("dv-chart-host");
  const phaseChartHost = document.getElementById("phase-chart-host");
  const nisChartHost = document.getElementById("nis-chart-host");
  const compareTbody = document.getElementById("compare-tbody");
  const compareChartHost = document.getElementById("compare-chart-host");
  const mcKpisEl = document.getElementById("mc-kpis");
  const mcChartHost = document.getElementById("mc-chart-host");

  function syncSliderCSS(el) {
    el.style.setProperty("--attr-min", el.min || "0");
    el.style.setProperty("--attr-max", el.max || "100");
    el.style.setProperty("--control-value", el.value);
  }

  [noiseSlider, accelSlider, distSlider, playbackSlider].forEach((el) => {
    syncSliderCSS(el);
    el.addEventListener("input", () => syncSliderCSS(el));
  });

  noiseSlider.addEventListener("input", () => {
    noiseVal.textContent = `${Number(noiseSlider.value).toFixed(1)} m`;
    noiseSlider.setAttribute("aria-valuetext", `${Number(noiseSlider.value).toFixed(1)} meters`);
  });
  accelSlider.addEventListener("input", () => {
    accelVal.textContent = `${Number(accelSlider.value).toFixed(3)} m/s²`;
    accelSlider.setAttribute("aria-valuetext", `${Number(accelSlider.value).toFixed(3)} meters per second squared`);
  });
  distSlider.addEventListener("input", () => {
    distVal.textContent = `${Number(distSlider.value).toFixed(4)} m/s²`;
    distSlider.setAttribute("aria-valuetext", `${Number(distSlider.value).toFixed(4)} meters per second squared`);
  });

  // Tabs (focusgroup fallback + hidden="until-found")
  const tabs = [...document.querySelectorAll('.tablist [role="tab"]')];
  const panels = [...document.querySelectorAll('.tab-panels > [role="tabpanel"]')];

  function selectTab(targetTab, focusTab = false) {
    tabs.forEach((tab, idx) => {
      const active = tab === targetTab;
      tab.setAttribute("aria-selected", String(active));
      tab.toggleAttribute("focusgroupstart", active);
      const panel = panels[idx];
      if (active) {
        panel.removeAttribute("hidden");
        panel.setAttribute("tabindex", "0");
      } else {
        panel.setAttribute("hidden", "until-found");
        panel.removeAttribute("tabindex");
      }
    });
    if (focusTab) targetTab.focus();
  }

  tabs.forEach((tab, idx) => {
    tab.addEventListener("click", () => selectTab(tab));
    if (!Object.hasOwn(HTMLElement.prototype, "focusGroup")) {
      tab.addEventListener("keydown", (e) => {
        if (e.key === "ArrowRight") {
          e.preventDefault();
          selectTab(tabs[(idx + 1) % tabs.length], true);
        } else if (e.key === "ArrowLeft") {
          e.preventDefault();
          selectTab(tabs[(idx - 1 + tabs.length) % tabs.length], true);
        }
      });
    }
  });
  panels.forEach((panel, idx) => panel.addEventListener("beforematch", () => selectTab(tabs[idx])));

  function setStatus(text, kind = "") {
    missionStatus.textContent = text;
    missionStatus.className = "status-pill" + (kind ? ` is-${kind}` : "");
  }

  function setFeedback(text, kind = "") {
    simFeedback.textContent = text;
    simFeedback.className = "form-feedback" + (kind ? ` is-${kind}` : "");
  }

  function getPayload() {
    return {
      scenario_key: scenarioSelect.value || "vbar_approach",
      orbit_key: orbitSelect.value || "iss_leo",
      controller_type: controllerSelect.value,
      estimator_type: estimatorSelect.value,
      dynamics_model: modelSelect.value,
      enable_j2_drag: j2Toggle.checked,
      inject_glitches: glitchToggle.checked,
      range_sigma_m: Number(noiseSlider.value),
      max_accel: Number(accelSlider.value),
      disturbance_accel: Number(distSlider.value),
      use_ekf: ekfToggle.checked,
      seed: 42,
    };
  }

  async function apiPost(url, payload) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || `Request failed (${res.status})`);
    return data;
  }

  function renderSummary(s) {
    if (!s) return;
    kpiPos.textContent = `${s.final_pos_error_m.toFixed(3)} m`;
    kpiVel.textContent = `${s.final_vel_error_ms.toFixed(4)} m/s`;
    kpiDv.textContent = `${s.total_delta_v_ms.toFixed(2)} m/s (${s.propellant_used_kg.toFixed(1)} kg)`;
    kpiEkf.textContent = `${s.noise_reduction_pct.toFixed(1)}% (${s.estimator_type})`;
    kpiFdir.textContent = `${s.nis_rejected_count} spikes`;
    kpiCorr.textContent = `${s.corridor_violation_steps} steps`;
    setStatus(s.docked ? "DOCKED" : "OFF-NOMINAL", s.docked ? "ok" : "warn");
  }

  function drawTrajectoryCanvas(uptoIdx) {
    const pts = state.history;
    const w = canvas.width;
    const h = canvas.height;
    const isDark = window.matchMedia("(prefers-color-scheme: dark)").matches;

    ctx.fillStyle = isDark ? "#070b12" : "#f8fafc";
    ctx.fillRect(0, 0, w, h);

    if (!pts.length) return;
    const slice = pts.slice(0, Math.max(1, Math.min(uptoIdx + 1, pts.length)));

    // Compute bounds over entire trajectory so scale doesn't jump during playback
    const allY = pts.map((p) => p.y).concat([0]);
    const allX = pts.map((p) => p.x).concat([0]);
    const minY = Math.min(...allY) - 25;
    const maxY = Math.max(...allY) + 35;
    const minX = Math.min(...allX) - 25;
    const maxX = Math.max(...allX) + 25;

    const pad = 42;
    const scaleX = (w - pad * 2) / Math.max(1, maxY - minY);
    const scaleY = (h - pad * 2) / Math.max(1, maxX - minX);
    const scale = Math.min(scaleX, scaleY);

    const cx = w / 2 - ((minY + maxY) / 2) * scale;
    const cy = h / 2 + ((minX + maxX) / 2) * scale;

    // Horizontal axis = V-bar (y), Vertical axis = R-bar (x, positive up away from Earth)
    const px = (yVal) => cx + yVal * scale;
    const py = (xVal) => cy - xVal * scale;

    // Gridlines
    ctx.strokeStyle = isDark ? "rgba(148,163,184,0.12)" : "rgba(15,23,42,0.08)";
    ctx.lineWidth = 1;
    for (let gx = 0; gx < w; gx += 60) {
      ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, h); ctx.stroke();
    }
    for (let gy = 0; gy < h; gy += 60) {
      ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(w, gy); ctx.stroke();
    }

    // Keep-Out Sphere
    const kos = state.summary?.kos_radius_m || 200;
    const kosR = kos * scale;
    if (kosR > 8 && kosR < Math.max(w, h) * 1.5) {
      ctx.strokeStyle = isDark ? "rgba(251,113,133,0.45)" : "rgba(185,28,28,0.35)";
      ctx.setLineDash([6, 5]);
      ctx.beginPath();
      ctx.arc(px(0), py(0), kosR, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Approach Corridor Cone (±15 deg)
    const axis = state.summary?.dock_axis || "vbar";
    const coneLen = Math.min(kos, 220);
    const spread = Math.tan((15 * Math.PI) / 180) * coneLen;
    ctx.fillStyle = isDark ? "rgba(56,189,248,0.09)" : "rgba(2,132,199,0.09)";
    ctx.beginPath();
    ctx.moveTo(px(0), py(0));
    if (axis === "rbar") {
      ctx.lineTo(px(-spread), py(-coneLen));
      ctx.lineTo(px(spread), py(-coneLen));
    } else {
      ctx.lineTo(px(-coneLen), py(spread));
      ctx.lineTo(px(-coneLen), py(-spread));
    }
    ctx.closePath();
    ctx.fill();

    // Axes Labels
    ctx.fillStyle = isDark ? "#94a3b8" : "#475569";
    ctx.font = "12px ui-monospace, monospace";
    ctx.fillText("V-bar (Along-Track y, m) →", w - 210, h - 12);
    ctx.fillText("↑ R-bar (Radial x, m)", 14, 20);

    // Raw noisy sensor dots
    ctx.fillStyle = isDark ? "rgba(248,113,113,0.45)" : "rgba(220,38,38,0.35)";
    for (let i = 0; i < slice.length; i += Math.max(1, Math.floor(slice.length / 180))) {
      ctx.fillRect(px(slice[i].raw_y) - 1.5, py(slice[i].raw_x) - 1.5, 3, 3);
    }

    // EKF estimated trajectory
    ctx.strokeStyle = isDark ? "#38bdf8" : "#0284c7";
    ctx.lineWidth = 1.6;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    slice.forEach((p, i) => {
      if (i === 0) ctx.moveTo(px(p.est_y), py(p.est_x));
      else ctx.lineTo(px(p.est_y), py(p.est_x));
    });
    ctx.stroke();
    ctx.setLineDash([]);

    // True trajectory
    ctx.strokeStyle = isDark ? "#2dd4bf" : "#0f766e";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    slice.forEach((p, i) => {
      if (i === 0) ctx.moveTo(px(p.y), py(p.x));
      else ctx.lineTo(px(p.y), py(p.x));
    });
    ctx.stroke();

    // Target station at origin
    ctx.fillStyle = isDark ? "#f8fafc" : "#0f172a";
    ctx.beginPath();
    ctx.arc(px(0), py(0), 6, 0, Math.PI * 2);
    ctx.fill();
    ctx.font = "bold 11px ui-monospace, monospace";
    ctx.fillText("TARGET (0,0)", px(0) + 10, py(0) - 8);

    // Current chaser spacecraft + thrust vector
    const cur = slice[slice.length - 1];
    const sx = px(cur.y);
    const sy = py(cur.x);

    const vecScale = 750;
    if (Math.hypot(cur.ux, cur.uy) > 0.0002) {
      ctx.strokeStyle = "#f59e0b";
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(sx, sy);
      ctx.lineTo(sx + cur.uy * vecScale, sy - cur.ux * vecScale);
      ctx.stroke();
    }

    ctx.fillStyle = isDark ? "#38bdf8" : "#0284c7";
    ctx.beginPath();
    ctx.arc(sx, sy, 5.5, 0, Math.PI * 2);
    ctx.fill();

    playbackReadout.textContent = `t = ${cur.t.toFixed(1)} s | Range = ${cur.range_m.toFixed(2)} m | Speed = ${cur.speed_ms.toFixed(3)} m/s`;
  }

  function renderSvgLineChart(host, seriesList, yLabelFormatter) {
    host.replaceChildren();
    if (!seriesList.length || !seriesList[0].points.length) return;

    const svgNS = "http://www.w3.org/2000/svg";
    const w = 440;
    const h = 200;
    const padL = 46;
    const padR = 14;
    const padT = 16;
    const padB = 26;

    const allX = seriesList.flatMap((s) => s.points.map((p) => p[0]));
    const allY = seriesList.flatMap((s) => s.points.map((p) => p[1]));
    const minX = Math.min(...allX);
    const maxX = Math.max(...allX);
    const minY = Math.min(0, ...allY);
    const maxY = Math.max(...allY, 0.01);
    const spanX = Math.max(1e-6, maxX - minX);
    const spanY = Math.max(1e-6, maxY - minY);

    const xFor = (x) => padL + ((x - minX) / spanX) * (w - padL - padR);
    const yFor = (y) => h - padB - ((y - minY) / spanY) * (h - padT - padB);

    const svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);

    const grid = document.createElementNS(svgNS, "line");
    grid.setAttribute("x1", String(padL));
    grid.setAttribute("x2", String(w - padR));
    grid.setAttribute("y1", String(h - padB));
    grid.setAttribute("y2", String(h - padB));
    grid.setAttribute("stroke", "gray");
    grid.setAttribute("stroke-opacity", "0.4");
    svg.append(grid);

    seriesList.forEach((s) => {
      const d = s.points
        .map((p, i) => `${i === 0 ? "M" : "L"} ${xFor(p[0]).toFixed(1)} ${yFor(p[1]).toFixed(1)}`)
        .join(" ");
      const path = document.createElementNS(svgNS, "path");
      path.setAttribute("d", d);
      path.setAttribute("fill", "none");
      path.setAttribute("stroke", s.color);
      path.setAttribute("stroke-width", "2");
      if (s.dash) path.setAttribute("stroke-dasharray", s.dash);
      svg.append(path);
    });

    const tMax = document.createElementNS(svgNS, "text");
    tMax.setAttribute("x", "4");
    tMax.setAttribute("y", String(padT + 4));
    tMax.setAttribute("fill", "currentColor");
    tMax.setAttribute("font-size", "10");
    tMax.textContent = yLabelFormatter(maxY);

    const tMin = document.createElementNS(svgNS, "text");
    tMin.setAttribute("x", "4");
    tMin.setAttribute("y", String(h - padB));
    tMin.setAttribute("fill", "currentColor");
    tMin.setAttribute("font-size", "10");
    tMin.textContent = yLabelFormatter(minY);

    const tEnd = document.createElementNS(svgNS, "text");
    tEnd.setAttribute("x", String(w - 58));
    tEnd.setAttribute("y", String(h - 6));
    tEnd.setAttribute("fill", "currentColor");
    tEnd.setAttribute("font-size", "10");
    tEnd.textContent = `${maxX.toFixed(0)} s`;

    svg.append(tMax, tMin, tEnd);
    host.append(svg);
  }

  function renderTelemetryCharts() {
    const pts = state.history;
    if (!pts.length) return;
    renderSvgLineChart(
      rangeChartHost,
      [{ color: "#2dd4bf", points: pts.map((p) => [p.t, p.range_m]) }],
      (v) => `${v.toFixed(0)}m`
    );
    renderSvgLineChart(
      ekfChartHost,
      [
        { color: "#38bdf8", points: pts.map((p) => [p.t, p.ekf_err_m]) },
        { color: "#f59e0b", dash: "4 3", points: pts.map((p) => [p.t, p.sigma3_m]) },
      ],
      (v) => `${v.toFixed(2)}m`
    );
    renderSvgLineChart(
      dvChartHost,
      [{ color: "#a78bfa", points: pts.map((p) => [p.t, p.delta_v]) }],
      (v) => `${v.toFixed(2)}`
    );
    renderSvgLineChart(
      phaseChartHost,
      [{ color: "#fb923c", points: pts.map((p) => [p.range_m, p.range_rate_ms]) }],
      (v) => `${v.toFixed(2)}`
    );
    renderSvgLineChart(
      nisChartHost,
      [
        { color: "#38bdf8", points: pts.map((p) => [p.t, Math.min(p.nis, 60)]) },
        { color: "#fb7185", dash: "4 3", points: [[pts[0].t, 25], [pts[pts.length - 1].t, 25]] },
      ],
      (v) => `${v.toFixed(0)}`
    );
  }

  function setPlayback(idx) {
    state.playbackIdx = Math.max(0, Math.min(idx, Math.max(0, state.history.length - 1)));
    playbackSlider.value = String(state.playbackIdx);
    playbackSlider.setAttribute("aria-valuetext", `Step ${state.playbackIdx}`);
    syncSliderCSS(playbackSlider);
    drawTrajectoryCanvas(state.playbackIdx);
  }

  function stopPlayback() {
    state.playing = false;
    if (state.rafId) cancelAnimationFrame(state.rafId);
    state.rafId = null;
  }

  function tickPlayback(nowMs) {
    if (!state.playing) return;
    if (nowMs - state.lastFrameMs >= 22) {
      state.lastFrameMs = nowMs;
      const stepInc = Math.max(1, Math.floor(state.history.length / 180));
      if (state.playbackIdx + stepInc < state.history.length) {
        setPlayback(state.playbackIdx + stepInc);
      } else {
        setPlayback(state.history.length - 1);
        stopPlayback();
        return;
      }
    }
    state.rafId = requestAnimationFrame(tickPlayback);
  }

  playbackSlider.addEventListener("input", () => {
    stopPlayback();
    setPlayback(Number(playbackSlider.value));
  });

  playPauseBtn.addEventListener("click", () => {
    if (!state.history.length) return;
    if (state.playing) {
      stopPlayback();
    } else {
      if (state.playbackIdx >= state.history.length - 1) state.playbackIdx = 0;
      state.playing = true;
      state.lastFrameMs = 0;
      state.rafId = requestAnimationFrame(tickPlayback);
    }
  });

  function runLiveSimulation() {
    stopPlayback();
    if (state.ws) { state.ws.close(); state.ws = null; }
    state.history = [];
    setStatus("STREAMING", "");
    setFeedback("Streaming closed-loop telemetry over WebSocket…");
    runLiveBtn.disabled = true;

    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${window.location.host}/ws/simulate`);
    state.ws = ws;

    ws.onopen = () => ws.send(JSON.stringify(getPayload()));
    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === "frame") {
        state.history.push(msg.point);
        playbackSlider.max = String(Math.max(1, state.history.length - 1));
        setPlayback(state.history.length - 1);
      } else if (msg.type === "complete") {
        state.summary = msg.summary;
        state.history = msg.history;
        playbackSlider.max = String(Math.max(1, state.history.length - 1));
        setPlayback(state.history.length - 1);
        renderSummary(msg.summary);
        renderTelemetryCharts();
        setFeedback(`Complete: ${msg.summary.controller} finished (${msg.summary.total_delta_v_ms.toFixed(2)} m/s Δv).`, "ok");
        runLiveBtn.disabled = false;
        ws.close();
      } else if (msg.type === "error") {
        setStatus("ERROR", "warn");
        setFeedback(msg.detail, "error");
        runLiveBtn.disabled = false;
      }
    };
    ws.onerror = async () => {
      // Fallback to REST if WebSocket fails
      try {
        const res = await apiPost("/api/simulate", getPayload());
        state.summary = res.summary;
        state.history = res.history;
        playbackSlider.max = String(Math.max(1, state.history.length - 1));
        setPlayback(state.history.length - 1);
        renderSummary(res.summary);
        renderTelemetryCharts();
        setFeedback("Simulation complete.", "ok");
      } catch (err) {
        setFeedback(err.message, "error");
      } finally {
        runLiveBtn.disabled = false;
      }
    };
  }

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    runLiveSimulation();
  });

  compareBtn.addEventListener("click", async () => {
    compareBtn.disabled = true;
    setFeedback("Benchmarking MPC vs LQR vs PID vs CW Two-Impulse…");
    try {
      const data = await apiPost("/api/compare", getPayload());
      compareTbody.replaceChildren();
      (data.comparisons || []).forEach((c) => {
        const tr = document.createElement("tr");
        const cells = [
          c.controller,
          c.docked ? "Yes" : "No",
          c.final_pos_error_m.toFixed(4),
          c.final_vel_error_ms.toFixed(4),
          c.total_delta_v_ms.toFixed(3),
          `${c.noise_reduction_pct.toFixed(1)}%`,
          c.propellant_used_kg.toFixed(2),
          String(c.corridor_violation_steps),
          `${c.saturation_pct.toFixed(1)}%`,
        ];
        cells.forEach((txt, i) => {
          const td = document.createElement("td");
          if (i >= 2) td.className = "num";
          td.textContent = txt;
          tr.append(td);
        });
        compareTbody.append(tr);
      });

      const traj = data.trajectories;
      renderSvgLineChart(
        compareChartHost,
        [
          { color: "#a78bfa", points: traj.mpc.map((p) => [p.t, p.range_m]) },
          { color: "#2dd4bf", points: traj.lqr.map((p) => [p.t, p.range_m]) },
          { color: "#f59e0b", dash: "5 3", points: traj.pid.map((p) => [p.t, p.range_m]) },
          { color: "#38bdf8", dash: "2 2", points: traj.two_impulse.map((p) => [p.t, p.range_m]) },
        ],
        (v) => `${v.toFixed(0)}m`
      );
      selectTab(document.getElementById("tab-compare"));
      setFeedback("4-way comparison complete (Purple=MPC, Teal=LQR, Amber=PID, Blue=CW Two-Impulse).", "ok");
    } catch (err) {
      setFeedback(err.message, "error");
    } finally {
      compareBtn.disabled = false;
    }
  });

  mcBtn.addEventListener("click", async () => {
    mcBtn.disabled = true;
    setFeedback("Running 80 randomized Monte Carlo dispersion trials…");
    try {
      const data = await apiPost("/api/monte-carlo", { ...getPayload(), trials: 80 });
      mcKpisEl.replaceChildren();
      [
        ["Success Rate", `${data.success_rate_pct.toFixed(1)}%`],
        ["Trials", String(data.trials)],
        ["Mean / P95 Pos Err", `${data.pos_error_mean_m.toFixed(2)} / ${data.pos_error_p95_m.toFixed(2)} m`],
        ["Mean / P95 Δv", `${data.delta_v_mean_ms.toFixed(2)} / ${data.delta_v_p95_ms.toFixed(2)} m/s`],
      ].forEach(([lbl, val]) => {
        const div = document.createElement("div");
        div.className = "mc-box";
        const sp = document.createElement("span"); sp.textContent = lbl;
        const st = document.createElement("strong"); st.textContent = val;
        div.append(sp, st);
        mcKpisEl.append(div);
      });

      // Render dispersion scatter plot SVG
      mcChartHost.replaceChildren();
      const svgNS = "http://www.w3.org/2000/svg";
      const size = 460;
      const half = size / 2;
      const maxErr = Math.max(1.0, ...data.samples.map((s) => Math.max(Math.abs(s.final_x), Math.abs(s.final_y)))) * 1.25;
      const scale = (half - 34) / maxErr;

      const svg = document.createElementNS(svgNS, "svg");
      svg.setAttribute("viewBox", `0 0 ${size} ${size}`);

      const ring = document.createElementNS(svgNS, "circle");
      ring.setAttribute("cx", String(half));
      ring.setAttribute("cy", String(half));
      ring.setAttribute("r", (0.5 * scale).toFixed(1));
      ring.setAttribute("fill", "none");
      ring.setAttribute("stroke", "#2dd4bf");
      ring.setAttribute("stroke-dasharray", "4 3");
      svg.append(ring);

      const axH = document.createElementNS(svgNS, "line");
      axH.setAttribute("x1", "16"); axH.setAttribute("x2", String(size - 16));
      axH.setAttribute("y1", String(half)); axH.setAttribute("y2", String(half));
      axH.setAttribute("stroke", "gray"); axH.setAttribute("stroke-opacity", "0.35");
      const axV = document.createElementNS(svgNS, "line");
      axV.setAttribute("y1", "16"); axV.setAttribute("y2", String(size - 16));
      axV.setAttribute("x1", String(half)); axV.setAttribute("x2", String(half));
      axV.setAttribute("stroke", "gray"); axV.setAttribute("stroke-opacity", "0.35");
      svg.append(axH, axV);

      data.samples.forEach((s) => {
        const dot = document.createElementNS(svgNS, "circle");
        dot.setAttribute("cx", (half + s.final_y * scale).toFixed(1));
        dot.setAttribute("cy", (half - s.final_x * scale).toFixed(1));
        dot.setAttribute("r", "3.8");
        dot.setAttribute("fill", s.docked ? "#2dd4bf" : "#fb7185");
        dot.setAttribute("fill-opacity", "0.85");
        svg.append(dot);
      });
      mcChartHost.append(svg);

      selectTab(document.getElementById("tab-montecarlo"));
      setFeedback(`Monte Carlo complete: ${data.success_rate_pct.toFixed(1)}% docking success across ${data.trials} trials.`, "ok");
    } catch (err) {
      setFeedback(err.message, "error");
    } finally {
      mcBtn.disabled = false;
    }
  });

  exportCsvBtn.addEventListener("click", async () => {
    try {
      const res = await fetch("/api/export/telemetry.csv", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(getPayload()),
      });
      if (!res.ok) throw new Error(`Export failed (${res.status})`);
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `apogeedock_${scenarioSelect.value}_${controllerSelect.value}.csv`;
      a.click();
      URL.revokeObjectURL(url);
    } catch {
      setFeedback("CSV export failed.", "error");
    }
  });

  let scenarioOrbitMap = {};
  scenarioSelect.addEventListener("change", () => {
    const matchedOrbit = scenarioOrbitMap[scenarioSelect.value];
    if (matchedOrbit) orbitSelect.value = matchedOrbit;
  });

  async function init() {
    try {
      const data = await fetch("/api/presets").then((r) => r.json());
      scenarioSelect.replaceChildren();
      scenarioOrbitMap = {};
      data.scenarios.forEach((s) => {
        scenarioOrbitMap[s.key] = s.orbit_key;
        const opt = document.createElement("option");
        opt.value = s.key;
        opt.textContent = s.name;
        scenarioSelect.append(opt);
      });
      orbitSelect.replaceChildren();
      data.orbits.forEach((o) => {
        const opt = document.createElement("option");
        opt.value = o.key;
        opt.textContent = o.name;
        orbitSelect.append(opt);
      });
      runLiveSimulation();
    } catch {
      setFeedback("Could not load mission presets.", "error");
    }
  }

  init();
})();
