import {
  solveCoupledLine,
  verifyAdjointVsFD,
  synthesizeImpedanceTarget,
} from "/solver2d.js?v=__SOLVER_HASH__";

const COLORS = {
  night950: "#0b0e13",
  night900: "#10141b",
  night800: "#161b24",
  night700: "#232a36",
  fog400: "#8d97a5",
  fog200: "#c6cdd6",
  orange: "#ffa028",
  orangeDim: "#cc7d1a",
  cyan: "#3ee0e8",
  cyanDim: "#2aa8b0",
  red: "#ff4d4d",
  white: "#ffffff",
};

const reducedMotion = () =>
  window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function setupHiDPICanvas(canvas) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = canvas.getBoundingClientRect();
  const cssW = rect.width > 20 ? rect.width : Number(canvas.getAttribute("width")) || 420;
  const attrW = Number(canvas.getAttribute("width")) || 420;
  const attrH = Number(canvas.getAttribute("height")) || 320;
  let cssH = Math.round(cssW * (attrH / attrW));
  if (cssW < 460) {
    if (canvas.id === "canvas-tline-field") cssH = 190;
    else if (canvas.id === "canvas-tline-conv") cssH = 238;
    canvas.style.height = `${cssH}px`;
  } else if (canvas.style.height) {
    canvas.style.height = "";
  }
  const pxW = Math.round(cssW * dpr);
  const pxH = Math.round(cssH * dpr);
  if (canvas.width !== pxW || canvas.height !== pxH) {
    canvas.width = pxW;
    canvas.height = pxH;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: cssW, h: cssH };
}

function evalStepCurve(points, xVal, initialVal) {
  let cur = initialVal;
  for (let i = 0; i < points.length; i++) {
    if (points[i][0] <= xVal) {
      cur = points[i][1];
    } else {
      break;
    }
  }
  return cur;
}

function interpPiecewise(pts, x) {
  if (!pts || pts.length === 0) return 0;
  if (x <= pts[0][0]) return pts[0][1];
  if (x >= pts[pts.length - 1][0]) return pts[pts.length - 1][1];
  for (let i = 0; i < pts.length - 1; i++) {
    const x0 = pts[i][0], x1 = pts[i + 1][0];
    if (x >= x0 && x <= x1) {
      const t = (x - x0) / Math.max(x1 - x0, 1e-12);
      return pts[i][1] * (1 - t) + pts[i + 1][1] * t;
    }
  }
  return pts[pts.length - 1][1];
}

function drawArrow(ctx, x0, y0, x1, y1, color, headLen = 5.5, lw = 1.5) {
  const dx = x1 - x0;
  const dy = y1 - y0;
  const len = Math.hypot(dx, dy);
  if (len < 1.2) return;
  const ang = Math.atan2(dy, dx);
  const hl = Math.min(headLen, 0.55 * len);
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = lw;
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.lineTo(x1, y1);
  ctx.stroke();

  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x1 - hl * Math.cos(ang - 0.45), y1 - hl * Math.sin(ang - 0.45));
  ctx.lineTo(x1 - hl * Math.cos(ang + 0.45), y1 - hl * Math.sin(ang + 0.45));
  ctx.closePath();
  ctx.fill();
}

// ============================================================================
// APPLICATION STATE
// ============================================================================
const state = {
  wb: null,
  activeMode: "mode-01",
  capstone: "patch", // "patch" | "motor"

  // Capstone A (Conformal Patch)
  patchSolve: 35,
  patchMaxSolve: 400,
  patchDesign: "design_a", // "design_a" | "design_c"
  patchPalaceOverlay: false,
  patchPlayTimer: null,

  // Capstone B (Nonlinear PM Motor)
  motorSpace: "S18", // "S18" | "S8"
  motorStart: "theta0",
  motorWall: 32,
  motorPlayTimer: null,

  // Tab 01 (Live 2D T-Line Adjoint Synthesizer - default active)
  tlineTopo: "microstrip", // "microstrip" | "gcpw"
  tlineViewMode: "odd", // "odd" | "even"
  tlineSubTab: "sliders", // "sliders" | "jacobian" | "cli"
  tlineParams: { w: 225.0, s: 265.0, t: 18.0, h: 100.0, eps_r: 4.2 },
  tlineTarget: { zDiff: 100.0, zComm: 28.0 },
  tlineHistory: [],
  tlineConvergeTimer: null,
  tlineLayoutBox: null, // cached transform for canvas dragging

  // Tab 03 (Oracle Ledger)
  ledgerFilter: "all",
};

// ============================================================================
// MODE SWITCHER
// ============================================================================
function setMode(modeId) {
  stopAllTimers();
  state.activeMode = modeId;
  document.querySelectorAll(".mode-tab").forEach((btn) => {
    const active = btn.dataset.mode === modeId;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  });
  document.querySelectorAll(".mode-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === modeId);
  });

  if (modeId === "mode-01") updateTLine(true);
  if (modeId === "mode-02") renderRaceMode();
  if (modeId === "mode-03") renderMode03();
}

function stopAllTimers() {
  if (state.patchPlayTimer) {
    clearInterval(state.patchPlayTimer);
    state.patchPlayTimer = null;
    const b = document.getElementById("patch-play-btn");
    if (b) b.textContent = "▶ REPLAY";
  }
  if (state.motorPlayTimer) {
    clearInterval(state.motorPlayTimer);
    state.motorPlayTimer = null;
    const b = document.getElementById("motor-play-btn");
    if (b) b.textContent = "▶ REPLAY";
  }
  if (state.tlineConvergeTimer) {
    clearInterval(state.tlineConvergeTimer);
    state.tlineConvergeTimer = null;
  }
}

// ============================================================================
// TAB 02 // CAPSTONE A - 38-PARAMETER CONFORMAL PATCH ANTENNA
// ============================================================================
function getPatchStateAtSolve(cp, solve) {
  const steps = cp.adjoint_steps;
  let active = steps[0];
  for (const st of steps) {
    if (st.solves <= solve) active = st;
    else break;
  }
  if (solve < steps[0].solves) {
    active = { ...steps[0], solves: solve, alpha: 0.0 };
  }

  // Fastest gradient-free value at `solve`
  let bestGfAtSolve = cp.adjoint_steps[0].worst_db;
  for (const gfc of cp.gf_curves) {
    const v = evalStepCurve(gfc.points, solve, cp.adjoint_steps[0].worst_db);
    if (v < bestGfAtSolve) bestGfAtSolve = v;
  }

  const fdAtSolve = evalStepCurve(cp.fd_curve, solve, cp.adjoint_steps[0].worst_db);
  return { active, bestGfAtSolve, fdAtSolve };
}

function renderCapstoneA() {
  const cp = state.wb.conformal_patch;
  const solve = state.patchSolve;
  const { active, bestGfAtSolve, fdAtSolve } = getPatchStateAtSolve(cp, solve);

  const solveStr = `SOLVE ${String(solve).padStart(4, "0")}`;
  document.getElementById("patch-solve-readout").textContent = solveStr;
  document.getElementById("tele-patch-solve").textContent = solveStr;
  document.getElementById("tele-patch-iter").textContent =
    `ITER ${String(active.iter).padStart(2, "0")} · min vol ratio ${active.min_vol_ratio.toFixed(3)} (≥0.250)`;

  const adjEl = document.getElementById("tele-patch-adj-db");
  const statusEl = document.getElementById("tele-patch-spec-status");
  adjEl.textContent = `${active.best_db.toFixed(2).replace("-", "−")} dB`;

  // Strict neon-red rule: red ONLY when out of spec (> -9.5 dB)
  if (active.best_db <= -10.0) {
    adjEl.className = "tele-val cyan";
    statusEl.textContent = "FULL −10.0 dB BAND SPEC LOCKED (SOLVE 0060)";
    statusEl.style.color = COLORS.cyan;
  } else if (active.best_db <= -9.5) {
    adjEl.className = "tele-val orange";
    statusEl.textContent = "−9.5 dB TARGET CROSSED AT SOLVE 0035";
    statusEl.style.color = COLORS.orange;
  } else {
    adjEl.className = "tele-val red";
    statusEl.textContent = "OUT OF SPEC (> −9.5 dB IN 2.40–2.48 GHz BAND)";
    statusEl.style.color = COLORS.red;
  }

  const gfEl = document.getElementById("tele-patch-gf-db");
  gfEl.textContent = `${bestGfAtSolve.toFixed(2).replace("-", "−")} dB`;
  gfEl.className = bestGfAtSolve <= -9.5 ? "tele-val cyan" : "tele-val";

  const fdEl = document.getElementById("tele-patch-fd-db");
  fdEl.textContent = `${fdAtSolve.toFixed(2).replace("-", "−")} dB`;
  fdEl.className = fdAtSolve <= -9.5 ? "tele-val cyan" : "tele-val";

  document.querySelectorAll("[data-jump-solve]").forEach((btn) => {
    btn.classList.toggle("active", Number(btn.dataset.jumpSolve) === solve);
  });

  drawPatchShapeCanvas(cp, active);
  drawPatchS11Canvas(cp, active);
  drawPatchRaceCanvas(cp, solve);
}

function drawPatchShapeCanvas(cp, active) {
  const canvas = document.getElementById("canvas-patch-shape");
  const { ctx, w, h } = setupHiDPICanvas(canvas);
  ctx.fillStyle = COLORS.night950;
  ctx.fillRect(0, 0, w, h);

  const geo = cp.geometry[state.patchDesign];
  const alpha = state.patchDesign === "design_c" ? 1.0 : active.alpha;

  // World coordinate bounds in (s, y) mm: substrate is [-31, 31] x [-26.5, 26.5]
  const worldW = 70.0;
  const worldH = 58.0;
  const scale = Math.min((w - 44) / worldW, (h - 44) / worldH);
  const cx = w * 0.5;
  const cy = h * 0.5 + 2;
  const toX = (s) => cx + s * scale;
  const toY = (y) => cy - y * scale;

  // Background grid every 10 mm
  ctx.strokeStyle = COLORS.night800;
  ctx.lineWidth = 1;
  for (let s = -30; s <= 30; s += 10) {
    ctx.beginPath();
    ctx.moveTo(toX(s), toY(-27));
    ctx.lineTo(toX(s), toY(27));
    ctx.stroke();
  }
  for (let y = -20; y <= 20; y += 10) {
    ctx.beginPath();
    ctx.moveTo(toX(-32), toY(y));
    ctx.lineTo(toX(32), toY(y));
    ctx.stroke();
  }

  // Fixed curved FR-4 board (62 x 53 mm)
  const subW = 62.0, subL = 53.0;
  ctx.fillStyle = COLORS.night900;
  ctx.strokeStyle = COLORS.night700;
  ctx.lineWidth = 1.2;
  ctx.fillRect(toX(-subW / 2), toY(subL / 2), subW * scale, subL * scale);
  ctx.strokeRect(toX(-subW / 2), toY(subL / 2), subW * scale, subL * scale);

  // Initial dashed copper patch (38 x 29 mm)
  const ini = geo.outline_initial;
  ctx.save();
  ctx.strokeStyle = COLORS.fog400;
  ctx.lineWidth = 1.1;
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ini.forEach((pt, idx) => {
    const px = toX(pt[0]), py = toY(pt[1]);
    if (idx === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  });
  ctx.closePath();
  ctx.stroke();
  ctx.restore();

  // Morphed copper outline
  const fin = geo.outline_final;
  ctx.beginPath();
  for (let i = 0; i < ini.length; i++) {
    const s = ini[i][0] * (1 - alpha) + fin[i][0] * alpha;
    const y = ini[i][1] * (1 - alpha) + fin[i][1] * alpha;
    if (i === 0) ctx.moveTo(toX(s), toY(y));
    else ctx.lineTo(toX(s), toY(y));
  }
  ctx.closePath();
  ctx.fillStyle = "rgba(62, 224, 232, 0.12)";
  ctx.fill();
  ctx.strokeStyle = COLORS.cyan;
  ctx.lineWidth = 2.1;
  ctx.stroke();

  // 38 Per-Parameter Adjoint Sensitivity Vectors (32 edge B-splines + 4 corners + 2 feed)
  const dv = geo.design_vector;
  const g0 = cp.adjoint_steps[0].grad_norm;
  const gradFactor =
    state.patchDesign === "design_c"
      ? 0.55
      : Math.max(0.28, Math.min(1.15, Math.sqrt(active.grad_norm / Math.max(g0, 1e-9))));

  const W0 = 38.0, L0 = 29.0;
  // Edges: [0..7] +y, [8..15] -y, [16..23] +s, [24..31] -s
  for (let k = 0; k < 8; k++) {
    const t = (k + 0.5) / 8.0;
    const sPos = -W0 / 2 + t * W0;
    const yPos = -L0 / 2 + t * L0;

    // +y edge (outward normal +y)
    const cYp = dv[k];
    const yEdgeTop = L0 / 2 + alpha * cYp;
    const lenYp = Math.max(-7.5, Math.min(7.5, cYp * 4.5 * gradFactor));
    drawArrow(ctx, toX(sPos), toY(yEdgeTop), toX(sPos), toY(yEdgeTop + lenYp), COLORS.orange, 4.5, 1.25);

    // -y edge (outward normal -y)
    const cYm = dv[8 + k];
    const yEdgeBot = -L0 / 2 - alpha * cYm;
    const lenYm = Math.max(-7.5, Math.min(7.5, cYm * 4.5 * gradFactor));
    drawArrow(ctx, toX(sPos), toY(yEdgeBot), toX(sPos), toY(yEdgeBot - lenYm), COLORS.orange, 4.5, 1.25);

    // +s edge (outward normal +s)
    const cSp = dv[16 + k];
    const sEdgeR = W0 / 2 + alpha * cSp * 0.72;
    const lenSp = Math.max(-8.0, Math.min(8.0, (Math.abs(cSp) > 0.5 ? cSp * 1.15 : cSp * 6.0) * gradFactor));
    drawArrow(ctx, toX(sEdgeR), toY(yPos), toX(sEdgeR + lenSp), toY(yPos), COLORS.orange, 4.5, 1.25);

    // -s edge (outward normal -s)
    const cSm = dv[24 + k];
    const sEdgeL = -W0 / 2 - alpha * cSm * 0.72;
    const lenSm = Math.max(-8.0, Math.min(8.0, (Math.abs(cSm) > 0.5 ? cSm * 1.15 : cSm * 6.0) * gradFactor));
    drawArrow(ctx, toX(sEdgeL), toY(yPos), toX(sEdgeL - lenSm), toY(yPos), COLORS.orange, 4.5, 1.25);
  }

  // 4 Corner bisector DOFs [32..35]: (s_hi, y_hi), (s_lo, y_hi), (s_hi, y_lo), (s_lo, y_lo)
  const corners = [
    [1, 1, dv[32]],
    [-1, 1, dv[33]],
    [1, -1, dv[34]],
    [-1, -1, dv[35]],
  ];
  for (const [sx, sy, cv] of corners) {
    const bx = sx * (W0 / 2 + alpha * cv * 0.6);
    const by = sy * (L0 / 2 + alpha * cv * 0.6);
    const d = Math.max(-6.5, Math.min(6.5, cv * 4.2 * gradFactor));
    drawArrow(ctx, toX(bx), toY(by), toX(bx + sx * d * 0.707), toY(by + sy * d * 0.707), COLORS.cyan, 5, 1.4);
  }

  // Moving Probe Port (2 feed DOFs: inset & probe width)
  const feedY = geo.feed_y_initial * (1 - alpha) + geo.feed_y_final * alpha;
  const probeW = geo.probe_w_initial * (1 - alpha) + geo.probe_w_final * alpha;
  const insetCur = geo.inset_initial * (1 - alpha) + geo.inset_final * alpha;

  ctx.fillStyle = COLORS.orange;
  ctx.fillRect(toX(-1.1), toY(feedY + probeW / 2), 2.2 * scale, Math.max(2, probeW * scale));
  // Feed sensitivity vector
  const feedShift = (geo.feed_y_final - geo.feed_y_initial) * 2.2 * gradFactor;
  if (Math.abs(feedShift) > 0.25) {
    drawArrow(ctx, toX(0), toY(feedY), toX(0), toY(feedY + feedShift), COLORS.orange, 5, 1.6);
  }

  // Annotations
  ctx.font = "10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillStyle = COLORS.fog400;
  ctx.textAlign = "left";
  ctx.fillText("FR-4 R=100mm (sagitta 1.8mm)", 10, 16);
  ctx.fillStyle = COLORS.orange;
  ctx.fillText(
    w < 380
      ? `inset ${insetCur.toFixed(2)}mm · w_p ${probeW.toFixed(2)}mm`
      : `probe inset ${insetCur.toFixed(2)}mm · w_p ${probeW.toFixed(2)}mm`,
    10,
    h - 10
  );
  ctx.fillStyle = COLORS.cyan;
  ctx.textAlign = "right";
  ctx.fillText(w < 380 ? "s × y (mm)" : "s (arc mm) × y (axis mm)", w - 10, h - 10);
}

function drawPatchS11Canvas(cp, active) {
  const canvas = document.getElementById("canvas-patch-s11");
  const { ctx, w, h } = setupHiDPICanvas(canvas);
  ctx.fillStyle = COLORS.night950;
  ctx.fillRect(0, 0, w, h);

  const pad = { l: 42, r: 14, t: 18, b: 32 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;

  const fMin = 2.24, fMax = 2.60;
  const dbMin = -25.0, dbMax = 0.0;
  const toX = (f) => pad.l + ((f - fMin) / (fMax - fMin)) * pw;
  const toY = (db) => pad.t + ((dbMax - Math.max(dbMin, Math.min(dbMax, db))) / (dbMax - dbMin)) * ph;

  // ISM Band shading [2.400, 2.4835] GHz
  const xIsm0 = toX(2.400);
  const xIsm1 = toX(2.4835);
  ctx.fillStyle = "rgba(62, 224, 232, 0.07)";
  ctx.fillRect(xIsm0, pad.t, xIsm1 - xIsm0, ph);
  ctx.strokeStyle = "rgba(62, 224, 232, 0.25)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(xIsm0, pad.t);
  ctx.lineTo(xIsm0, pad.t + ph);
  ctx.moveTo(xIsm1, pad.t);
  ctx.lineTo(xIsm1, pad.t + ph);
  ctx.stroke();

  // Gridlines
  ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "right";
  for (const db of [0, -5, -10, -15, -20, -25]) {
    const yy = toY(db);
    ctx.strokeStyle = db === -10 ? COLORS.orangeDim : COLORS.night800;
    ctx.lineWidth = db === -10 ? 1.2 : 1;
    ctx.save();
    if (db === -10) ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.moveTo(pad.l, yy);
    ctx.lineTo(pad.l + pw, yy);
    ctx.stroke();
    ctx.restore();
    ctx.fillStyle = db === -10 ? COLORS.orange : COLORS.fog400;
    ctx.fillText(`${db}`.replace("-", "−"), pad.l - 6, yy + 3.5);
  }

  // -9.5 dB level line
  ctx.save();
  ctx.strokeStyle = "rgba(255, 160, 40, 0.45)";
  ctx.setLineDash([2, 3]);
  ctx.beginPath();
  ctx.moveTo(xIsm0, toY(-9.5));
  ctx.lineTo(xIsm1, toY(-9.5));
  ctx.stroke();
  ctx.restore();

  ctx.textAlign = "center";
  ctx.fillStyle = COLORS.fog400;
  for (const fg of [2.25, 2.35, 2.45, 2.55]) {
    const xx = toX(fg);
    ctx.fillText(fg.toFixed(2), xx, pad.t + ph + 15);
  }
  ctx.fillText("Frequency (GHz) · ISM 2.400–2.4835", pad.l + pw * 0.5, h - 4);

  // Initial unmatched curve (dip ~ 2.33 GHz)
  const initPts = cp.s11_sweeps.initial_l1;
  const optPts = cp.s11_sweeps.opt_design_a_l1;

  ctx.save();
  ctx.strokeStyle = COLORS.fog400;
  ctx.lineWidth = 1.2;
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  initPts.forEach(([f, db], i) => {
    if (f < fMin || f > fMax) return;
    if (i === 0) ctx.moveTo(toX(f), toY(db));
    else ctx.lineTo(toX(f), toY(db));
  });
  ctx.stroke();
  ctx.restore();

  // Live interpolated response between initial (dip 2.328 GHz) and L1 optimum (dip 2.442 GHz)
  // Using resonator shift + Q/coupling morph anchored so worst-of-band matches active.best_db!
  const alpha = state.patchDesign === "design_c" ? 1.0 : active.alpha;
  const fGrid = [];
  for (let f = fMin; f <= fMax + 1e-6; f += 0.004) fGrid.push(f);

  const shiftInit = 0.114 * alpha; // shifts initial 2.328 GHz resonance toward 2.442 GHz
  const shiftOpt = -0.114 * (1 - alpha);

  ctx.strokeStyle = COLORS.cyan;
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  fGrid.forEach((f, idx) => {
    const db0 = interpPiecewise(initPts, f - shiftInit);
    const db1 = interpPiecewise(optPts, f - shiftOpt);
    const db = db0 * (1 - alpha) + db1 * alpha;
    if (idx === 0) ctx.moveTo(toX(f), toY(db));
    else ctx.lineTo(toX(f), toY(db));
  });
  ctx.stroke();

  // Optional AWS Palace p=3 & Palace p=2 (0.2 mm rim) verification overlay
  if (state.patchPalaceOverlay || state.patchDesign === "design_c") {
    const p3 = cp.s11_sweeps.design_c_palace_p3;
    ctx.strokeStyle = COLORS.orange;
    ctx.lineWidth = 1.9;
    ctx.beginPath();
    p3.forEach(([f, db], idx) => {
      if (idx === 0) ctx.moveTo(toX(f), toY(db));
      else ctx.lineTo(toX(f), toY(db));
    });
    ctx.stroke();

    const p2r = cp.s11_sweeps.design_c_palace_p2_rim020;
    ctx.save();
    ctx.strokeStyle = COLORS.fog200;
    ctx.lineWidth = 1.25;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    p2r.forEach(([f, db], idx) => {
      if (idx === 0) ctx.moveTo(toX(f), toY(db));
      else ctx.lineTo(toX(f), toY(db));
    });
    ctx.stroke();
    ctx.restore();
  }

  // Mark worst-of-band status at ISM band edge
  const worstDb = state.patchDesign === "design_c" ? -10.35 : active.best_db;
  const markerColor = worstDb <= -9.5 ? COLORS.cyan : COLORS.red;
  const edgeF = alpha < 0.35 ? 2.4835 : 2.400;
  ctx.fillStyle = markerColor;
  ctx.beginPath();
  ctx.arc(toX(edgeF), toY(worstDb), 4.2, 0, Math.PI * 2);
  ctx.fill();

  ctx.font = "10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "left";
  ctx.fillStyle = COLORS.cyan;
  ctx.fillText("ISM", xIsm0 + 4, pad.t + 12);
  if (state.patchPalaceOverlay || state.patchDesign === "design_c") {
    ctx.fillStyle = COLORS.orange;
    ctx.fillText("── Palace p=3 (Design C)", pad.l + 6, pad.t + ph - 20);
    ctx.fillStyle = COLORS.fog200;
    ctx.fillText("-- Palace p=2 0.2mm rim", pad.l + 6, pad.t + ph - 7);
  } else {
    ctx.fillStyle = markerColor;
    ctx.fillText(
      `worst: ${worstDb.toFixed(2).replace("-", "−")} dB`,
      pad.l + 6,
      pad.t + ph - 8
    );
  }
}

function drawPatchRaceCanvas(cp, solve) {
  const canvas = document.getElementById("canvas-patch-race");
  const { ctx, w, h } = setupHiDPICanvas(canvas);
  ctx.fillStyle = COLORS.night950;
  ctx.fillRect(0, 0, w, h);

  const pad = { l: 38, r: 12, t: 16, b: 28 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;

  const maxX = state.patchMaxSolve;
  const dbMin = -11.0, dbMax = -0.8;
  const toX = (s) => pad.l + (Math.min(maxX, Math.max(0, s)) / maxX) * pw;
  const toY = (db) => pad.t + ((dbMax - Math.max(dbMin, Math.min(dbMax, db))) / (dbMax - dbMin)) * ph;

  // Target line -9.5 dB
  ctx.save();
  ctx.strokeStyle = COLORS.orangeDim;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.moveTo(pad.l, toY(-9.5));
  ctx.lineTo(pad.l + pw, toY(-9.5));
  ctx.stroke();
  ctx.restore();

  ctx.font = "9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "right";
  const targetDb = -9.5;
  const yTarget = toY(targetDb);
  for (const db of [-2, -6, -10]) {
    if (Math.abs(toY(db) - yTarget) < 11) continue;
    ctx.fillStyle = COLORS.fog400;
    ctx.fillText(`${db}`.replace("-", "−"), pad.l - 4, toY(db) + 3);
  }
  ctx.fillStyle = COLORS.orange;
  ctx.fillText(`${targetDb}`.replace("-", "−"), pad.l - 4, yTarget + 3);

  ctx.textAlign = "center";
  const xTicks = maxX <= 400 ? [0, 35, 100, 200, 300, 385] : [0, 35, 385, 750, 1100, 1365];
  const x35 = toX(35);
  for (const xt of xTicks) {
    if (xt !== 35 && Math.abs(toX(xt) - x35) < 18) continue;
    ctx.fillStyle = xt === 35 ? COLORS.orange : xt === 385 ? COLORS.cyan : COLORS.fog400;
    ctx.fillText(String(xt), toX(xt), pad.t + ph + 14);
  }

  function plotStepSeries(pts, color, lw, dashed = false) {
    if (!pts.length) return;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = lw;
    if (dashed) ctx.setLineDash([4, 3]);
    ctx.beginPath();
    let prevY = toY(pts[0][1]);
    ctx.moveTo(toX(pts[0][0]), prevY);
    for (let i = 1; i < pts.length; i++) {
      const xx = toX(pts[i][0]);
      const yy = toY(pts[i][1]);
      ctx.lineTo(xx, prevY);
      ctx.lineTo(xx, yy);
      prevY = yy;
      if (pts[i][0] > maxX) break;
    }
    ctx.lineTo(toX(maxX), prevY);
    ctx.stroke();
    ctx.restore();
  }

  // Gradient-free baselines
  const gfColors = [COLORS.cyan, COLORS.cyanDim, COLORS.fog400, COLORS.night700, COLORS.orangeDim];
  cp.gf_curves.forEach((gfc, idx) => {
    plotStepSeries(gfc.points, gfColors[idx % gfColors.length], idx === 0 ? 1.6 : 1.0, idx > 1);
  });

  // FD L-BFGS
  plotStepSeries(cp.fd_curve, COLORS.fog400, 1.3, true);

  // Adjoint L-BFGS (lead orange)
  const adjPts = cp.adjoint_steps.map((s) => [s.solves, s.best_db]);
  plotStepSeries(adjPts, COLORS.orange, 2.4, false);

  // Milestone dots at -9.5 dB
  const milestones = [
    [35, COLORS.orange],
    [385, COLORS.cyan],
  ];
  if (maxX > 1365) milestones.push([1365, COLORS.fog200]);
  for (const [ms, col] of milestones) {
    if (ms <= maxX) {
      ctx.fillStyle = col;
      ctx.beginPath();
      ctx.arc(toX(ms), toY(-9.5), 3.8, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Current scrubber vertical cursor
  const curX = toX(solve);
  ctx.strokeStyle = "rgba(255, 255, 255, 0.55)";
  ctx.lineWidth = 1.1;
  ctx.beginPath();
  ctx.moveTo(curX, pad.t);
  ctx.lineTo(curX, pad.t + ph);
  ctx.stroke();

  // Legend with crisp night-950 backing plate in open upper-right region (y ~ -2.4..-5.2 dB)
  const legendW = 166;
  const legendH = 42;
  const lx = Math.max(pad.l + 6, pad.l + pw - legendW - 4);
  const ly = Math.round(toY(-2.4));
  ctx.fillStyle = "rgba(11, 14, 19, 0.94)";
  ctx.strokeStyle = COLORS.night700;
  ctx.lineWidth = 1;
  ctx.fillRect(lx, ly, legendW, legendH);
  ctx.strokeRect(lx, ly, legendW, legendH);

  ctx.textAlign = "left";
  ctx.fillStyle = COLORS.orange;
  ctx.fillText("── Adjoint L-BFGS (35)", lx + 7, ly + 13);
  ctx.fillStyle = COLORS.cyan;
  ctx.fillText("── Fastest CMA-ES (385)", lx + 7, ly + 25);
  ctx.fillStyle = COLORS.fog400;
  ctx.fillText("-- FD L-BFGS (1,365)", lx + 7, ly + 37);
}

// ============================================================================
// TAB 02 // CAPSTONE B - NONLINEAR PM MOTOR TORQUE-RIPPLE
// ============================================================================
function renderCapstoneB() {
  const mot = state.wb.nonlinear_motor;
  const sp = state.motorSpace;
  const st = state.motorStart;
  const wall = state.motorWall;
  const tr = mot.traces[sp][st];

  document.getElementById("motor-wall-readout").textContent = `${wall.toFixed(1)} UNITS`;
  document.getElementById("motor-race-meta").textContent = `${sp} · Start ${st.toUpperCase()}`;

  const gmEl = document.getElementById("tele-motor-gm");
  const gmSub = document.getElementById("tele-motor-gm-sub");
  if (sp === "S18") {
    gmEl.textContent = `${mot.headline.s18_geomean_ratio.toFixed(2)}×`;
    gmSub.textContent = "S18 T₉₉ (99% ripple drop · 4/4 uncensored pairs)";
  } else {
    gmEl.textContent = `${mot.headline.s8_geomean_ratio.toFixed(2)}×`;
    gmSub.textContent = "S8 T₉₀ (90% ripple drop · 5/5 pairs)";
  }

  const adjRel = evalStepCurve(tr.adjoint_l1.points, wall, 1.0);
  const cobRel = evalStepCurve(tr.cobyqa_l1.points, wall, 1.0);
  const primaryThresh = sp === "S18" ? 0.01 : 0.1;

  const adjEl = document.getElementById("tele-motor-adj");
  adjEl.textContent = adjRel.toFixed(4);
  adjEl.className = adjRel <= primaryThresh ? "tele-val cyan" : "tele-val red";

  const cobEl = document.getElementById("tele-motor-cobyqa");
  cobEl.textContent = cobRel.toFixed(4);
  cobEl.className = cobRel <= primaryThresh ? "tele-val cyan" : "tele-val";

  drawMotorGeomAndWaveform(mot, adjRel);
  drawMotorRaceCanvas(mot, tr, sp, wall);
  drawMotorDecompCanvas(mot, sp);
}

function drawMotorGeomAndWaveform(mot, adjRel) {
  const canvas = document.getElementById("canvas-motor-geom");
  const { ctx, w, h } = setupHiDPICanvas(canvas);
  ctx.fillStyle = COLORS.night950;
  ctx.fillRect(0, 0, w, h);

  // Split canvas: Top 62% = 60° PM Sector + 55 Spline CPs; Bottom 38% = Loaded Torque Waveform T(theta)
  const topH = Math.round(h * 0.61);

  // --- TOP: 60° Sector (angles 60° to 120°, r in [16, 67.5] mm) ---
  const scale = Math.min((w - 28) / 72.0, (topH - 18) / 55.0);
  const cx = w * 0.5;
  const cy = topH + 11.0 * scale;
  const toX = (x) => cx + x * scale;
  const toY = (y) => cy - y * scale;

  const a0 = (60 * Math.PI) / 180;
  const a1 = (120 * Math.PI) / 180;

  function fillAnnularSector(rIn, rOut, fill, stroke) {
    ctx.beginPath();
    for (let i = 0; i <= 40; i++) {
      const a = a0 + ((a1 - a0) * i) / 40;
      const x = rOut * Math.cos(a), y = rOut * Math.sin(a);
      if (i === 0) ctx.moveTo(toX(x), toY(y));
      else ctx.lineTo(toX(x), toY(y));
    }
    for (let i = 40; i >= 0; i--) {
      const a = a0 + ((a1 - a0) * i) / 40;
      const x = rIn * Math.cos(a), y = rIn * Math.sin(a);
      ctx.lineTo(toX(x), toY(y));
    }
    ctx.closePath();
    ctx.fillStyle = fill;
    ctx.fill();
    if (stroke) {
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 1.0;
      ctx.stroke();
    }
  }

  // Stator core (r = 45..67.5 mm) & Rotor core (r = 16..44 mm)
  fillAnnularSector(45.0, 67.5, COLORS.night800, COLORS.night700);
  fillAnnularSector(16.2, 44.0, COLORS.night900, COLORS.night700);

  // Stator winding slots (6 slots across 60° sector at 65, 75, 85, 95, 105, 115 deg)
  ctx.fillStyle = "rgba(255, 160, 40, 0.14)";
  ctx.strokeStyle = "rgba(255, 160, 40, 0.38)";
  for (const deg of [65, 75, 85, 95, 105, 115]) {
    const ar = (deg * Math.PI) / 180;
    const da = 0.042;
    ctx.beginPath();
    ctx.moveTo(toX(46.2 * Math.cos(ar - da)), toY(46.2 * Math.sin(ar - da)));
    ctx.lineTo(toX(59.25 * Math.cos(ar - da)), toY(59.25 * Math.sin(ar - da)));
    ctx.lineTo(toX(59.25 * Math.cos(ar + da)), toY(59.25 * Math.sin(ar + da)));
    ctx.lineTo(toX(46.2 * Math.cos(ar + da)), toY(46.2 * Math.sin(ar + da)));
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  }

  // Air-gap harmonic coupling circle (r = 44.5 mm, order 93)
  ctx.save();
  ctx.strokeStyle = COLORS.cyanDim;
  ctx.setLineDash([3, 3]);
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let i = 0; i <= 40; i++) {
    const a = a0 + ((a1 - a0) * i) / 40;
    const x = 44.5 * Math.cos(a), y = 44.5 * Math.sin(a);
    if (i === 0) ctx.moveTo(toX(x), toY(y));
    else ctx.lineTo(toX(x), toY(y));
  }
  ctx.stroke();
  ctx.restore();

  // Buried NdFeB permanent magnet [-9.5, 9.5] x [30, 37] mm
  ctx.fillStyle = "rgba(62, 224, 232, 0.22)";
  ctx.strokeStyle = COLORS.cyan;
  ctx.lineWidth = 1.3;
  ctx.fillRect(toX(-9.5), toY(37.0), 19.0 * scale, 7.0 * scale);
  ctx.strokeRect(toX(-9.5), toY(37.0), 19.0 * scale, 7.0 * scale);

  // Morph progress alpha in [0, 1] from current ripple reduction
  const morphAlpha = Math.min(1.0, Math.max(0.0, 1.0 - Math.sqrt(Math.min(1.0, adjRel))));

  // Plot all 55 real spline control points from cp_table.json
  for (const cp of mot.control_points) {
    const isRotor = cp.part === "rotor";
    const visExag = 3.2; // visual amplification of sub-mm spline shaping
    const px = cp.x0 + morphAlpha * cp.offset_mm * cp.dx * visExag;
    const py = cp.y0 + morphAlpha * cp.offset_mm * cp.dy * visExag;
    ctx.fillStyle = isRotor ? COLORS.orange : COLORS.cyan;
    ctx.beginPath();
    ctx.arc(toX(px), toY(py), isRotor ? 2.4 : 2.1, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillStyle = COLORS.orange;
  ctx.textAlign = "left";
  ctx.fillText("● Rotor CPs (CPR1–7)", 10, 15);
  ctx.fillStyle = COLORS.cyan;
  ctx.textAlign = "right";
  ctx.fillText("● Stator CPs & NdFeB Magnet", w - 10, 15);

  // Divider
  ctx.strokeStyle = COLORS.night700;
  ctx.beginPath();
  ctx.moveTo(0, topH);
  ctx.lineTo(w, topH);
  ctx.stroke();

  // --- BOTTOM: 20-Angle Arkkio Loaded Torque Waveform T(theta) ---
  const pad = { l: 42, r: 12, t: topH + 18, b: 18 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;

  const initW = mot.waveforms.initial_full_load_nm;
  const optW = mot.waveforms.optimized_full_load_nm;
  const tMin = 1.38, tMax = 1.54;
  const wx = (i) => pad.l + (i / (initW.length - 1)) * pw;
  const wy = (t) => pad.t + ((tMax - Math.max(tMin, Math.min(tMax, t))) / (tMax - tMin)) * ph;

  // Mean floor line
  const yFloor = wy(mot.waveforms.mean_floor_nm);
  ctx.save();
  ctx.strokeStyle = COLORS.night700;
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(pad.l, yFloor);
  ctx.lineTo(pad.l + pw, yFloor);
  ctx.stroke();
  ctx.restore();

  // Initial ripple wave (dashed)
  ctx.save();
  ctx.strokeStyle = COLORS.fog400;
  ctx.lineWidth = 1.2;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  initW.forEach((tv, i) => {
    if (i === 0) ctx.moveTo(wx(i), wy(tv));
    else ctx.lineTo(wx(i), wy(tv));
  });
  ctx.stroke();
  ctx.restore();

  // Current ripple wave (morphed toward optimized flat torque)
  const blend = Math.min(1.0, Math.max(0.0, 1.0 - Math.sqrt(Math.min(1.0, adjRel))));
  ctx.strokeStyle = COLORS.cyan;
  ctx.lineWidth = 2.1;
  ctx.beginPath();
  initW.forEach((tv, i) => {
    const curT = tv * (1 - blend) + optW[i] * blend;
    if (i === 0) ctx.moveTo(wx(i), wy(curT));
    else ctx.lineTo(wx(i), wy(curT));
  });
  ctx.stroke();

  ctx.fillStyle = COLORS.fog400;
  ctx.textAlign = "left";
  ctx.fillText("T(θ) N·m (full load): -- initial  ── adjoint opt", pad.l, topH + 13);
  ctx.textAlign = "right";
  ctx.fillText("1.52", pad.l - 4, wy(1.52) + 3);
  ctx.fillText("1.44", pad.l - 4, wy(1.44) + 3);
}

function drawMotorRaceCanvas(mot, tr, sp, wall) {
  const canvas = document.getElementById("canvas-motor-race");
  const { ctx, w, h } = setupHiDPICanvas(canvas);
  ctx.fillStyle = COLORS.night950;
  ctx.fillRect(0, 0, w, h);

  const pad = { l: 44, r: 16, t: 18, b: 30 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;

  const logMin = Math.log10(0.003);
  const logMax = Math.log10(1.4);
  const toX = (fe) => pad.l + (Math.min(120, Math.max(0, fe)) / 120.0) * pw;
  const toY = (rel) => {
    const lv = Math.log10(Math.max(0.003, Math.min(1.4, rel)));
    return pad.t + ((logMax - lv) / (logMax - logMin)) * ph;
  };

  // Target thresholds T50 (0.5), T90 (0.1), T99 (0.01)
  ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
  for (const [val, lab, hi] of [
    [0.5, "T₅₀", false],
    [0.1, "T₉₀", sp === "S8"],
    [0.01, "T₉₉", sp === "S18"],
  ]) {
    const yy = toY(val);
    ctx.save();
    ctx.strokeStyle = hi ? COLORS.orangeDim : COLORS.night700;
    ctx.lineWidth = hi ? 1.2 : 1;
    if (hi) ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(pad.l, yy);
    ctx.lineTo(pad.l + pw, yy);
    ctx.stroke();
    ctx.restore();
    ctx.fillStyle = hi ? COLORS.orange : COLORS.fog400;
    ctx.textAlign = "right";
    ctx.fillText(lab, pad.l - 6, yy + 3);
  }

  ctx.textAlign = "center";
  ctx.fillStyle = COLORS.fog400;
  for (const xt of [0, 30, 60, 90, 120]) {
    ctx.fillText(String(xt), toX(xt), pad.t + ph + 15);
  }
  ctx.fillText("Single-Core Wall-Time Units (budget = 120)", pad.l + pw * 0.5, h - 4);

  function drawLogStep(series, color, lw, dashed = false) {
    if (!series || !series.points.length) return;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = lw;
    if (dashed) ctx.setLineDash([4, 3]);
    ctx.beginPath();
    let prevY = toY(1.0);
    ctx.moveTo(toX(0), prevY);
    for (const [x, y] of series.points) {
      const xx = toX(x), yy = toY(y);
      ctx.lineTo(xx, prevY);
      ctx.lineTo(xx, yy);
      prevY = yy;
    }
    ctx.lineTo(toX(series.end_fe), prevY);
    ctx.stroke();
    ctx.restore();
  }

  drawLogStep(tr.rbf_l1, COLORS.night700, 1.1, true);
  drawLogStep(tr.fd_cold, COLORS.fog400, 1.3, true);
  drawLogStep(tr.fd_warm, COLORS.cyanDim, 1.3, true);
  drawLogStep(tr.cobyqa_l1, COLORS.cyan, 1.8, false);
  drawLogStep(tr.adjoint_l1, COLORS.orange, 2.4, false);

  // Scrubber cursor
  const cx = toX(wall);
  ctx.strokeStyle = "rgba(255,255,255,0.55)";
  ctx.lineWidth = 1.1;
  ctx.beginPath();
  ctx.moveTo(cx, pad.t);
  ctx.lineTo(cx, pad.t + ph);
  ctx.stroke();

  // Legend with night-950 backing plate
  const lx = pad.l + pw - 148;
  const ly = pad.t + 6;
  ctx.fillStyle = "rgba(11, 14, 19, 0.88)";
  ctx.strokeStyle = COLORS.night700;
  ctx.lineWidth = 1;
  ctx.fillRect(lx, ly, 142, 42);
  ctx.strokeRect(lx, ly, 142, 42);

  ctx.textAlign = "left";
  ctx.fillStyle = COLORS.orange;
  ctx.fillText("── SLSQP + Adjoint", lx + 7, ly + 13);
  ctx.fillStyle = COLORS.cyan;
  ctx.fillText("── COBYQA (no grad)", lx + 7, ly + 25);
  ctx.fillStyle = COLORS.cyanDim;
  ctx.fillText("-- FD-warm / FD-cold", lx + 7, ly + 37);
}

function drawMotorDecompCanvas(mot, sp) {
  const canvas = document.getElementById("canvas-motor-decomp");
  const { ctx, w, h } = setupHiDPICanvas(canvas);
  ctx.fillStyle = COLORS.night950;
  ctx.fillRect(0, 0, w, h);

  const arms = mot.decomposition[sp];
  const maxTot = Math.max(...arms.map((a) => a.total_units)) * 1.24;
  const pad = { l: 124, r: 14, t: 22, b: 28 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;
  const rowH = ph / arms.length;

  const shortArmLabel = {
    Ap: "Adjoint SLSQP",
    W: "FD-warm SLSQP",
    F: "FD-cold SLSQP",
    B: "COBYQA (no grad)",
  };
  ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
  arms.forEach((arm, idx) => {
    const yc = pad.t + idx * rowH + rowH * 0.5;
    const bh = Math.min(22, rowH * 0.58);
    ctx.fillStyle = idx === 0 ? COLORS.orange : COLORS.fog200;
    ctx.textAlign = "right";
    ctx.fillText(shortArmLabel[arm.id] || arm.label, pad.l - 8, yc + 3.5);

    let xCur = pad.l;
    const wVal = (arm.val_units / maxTot) * pw;
    const wGrad = (arm.grad_units / maxTot) * pw;
    const wRest = (arm.rest_units / maxTot) * pw;

    // Fine L2 validation share
    ctx.fillStyle = COLORS.cyanDim;
    ctx.fillRect(xCur, yc - bh / 2, wVal, bh);
    xCur += wVal;

    // Gradient share (neon-orange!)
    ctx.fillStyle = COLORS.orange;
    ctx.fillRect(xCur, yc - bh / 2, wGrad, bh);
    xCur += wGrad;

    // Coarse forward & mesh motion
    ctx.fillStyle = COLORS.night700;
    ctx.fillRect(xCur, yc - bh / 2, wRest, bh);
    xCur += wRest;

    ctx.fillStyle = COLORS.fog200;
    ctx.textAlign = "left";
    const shareTxt = arm.id === "B" ? `${arm.total_units.toFixed(1)}u` : `${arm.total_units.toFixed(1)}u (${arm.grad_share_pct}% grad)`;
    ctx.fillText(shareTxt, xCur + 5, yc + 3.5);
  });

  // Legend at bottom
  ctx.textAlign = "left";
  ctx.fillStyle = COLORS.cyanDim;
  ctx.fillText("■ L2 Validation", pad.l - 110, h - 8);
  ctx.fillStyle = COLORS.orange;
  ctx.fillText("■ Gradient Cost", pad.l + 4, h - 8);
  ctx.fillStyle = COLORS.fog400;
  ctx.fillText("■ Coarse Forward", pad.l + 118, h - 8);
}

function renderRaceMode() {
  if (!state.wb) return;
  const isPatch = state.capstone === "patch";
  document.getElementById("capstone-a-view").style.display = isPatch ? "block" : "none";
  document.getElementById("capstone-b-view").style.display = isPatch ? "none" : "block";
  document.getElementById("cap-btn-patch").classList.toggle("active", isPatch);
  document.getElementById("cap-btn-motor").classList.toggle("active", !isPatch);

  const doiBox = document.getElementById("cap-doi-link");
  if (isPatch) {
    doiBox.innerHTML =
      `DOI: <a href="https://doi.org/10.5281/zenodo.21480891" target="_blank" rel="noreferrer">10.5281/zenodo.21480891</a> · <code>benchmarks/patch_antenna_conformal/</code>`;
    renderCapstoneA();
  } else {
    doiBox.innerHTML =
      `DOI: <a href="https://doi.org/10.5281/zenodo.23580547" target="_blank" rel="noreferrer">10.5281/zenodo.23580547</a> · traces <a href="https://doi.org/10.5281/zenodo.23580550" target="_blank" rel="noreferrer">10.5281/zenodo.23580550</a>`;
    renderCapstoneB();
  }
}

// ============================================================================
// MODE 02 // LIVE 2D TRANSMISSION-LINE ADJOINT SYNTHESIZER
// ============================================================================
function syncTLineInputs() {
  const p = state.tlineParams;
  const tg = state.tlineTarget;
  const pairs = [
    ["w", p.w, 1],
    ["s", p.s, 1],
    ["t", p.t, 1],
    ["h", p.h, 1],
    ["eps", p.eps_r, 2],
  ];
  for (const [k, v, dec] of pairs) {
    document.getElementById(`rng-${k}`).value = String(v);
    document.getElementById(`inp-${k}`).value = v.toFixed(dec);
  }
  document.getElementById("rng-target-zdiff").value = String(tg.zDiff);
  document.getElementById("inp-target-zdiff").value = tg.zDiff.toFixed(1);
  document.getElementById("rng-target-zcomm").value = String(tg.zComm);
  document.getElementById("inp-target-zcomm").value = tg.zComm.toFixed(1);
}

function updateTLine(runFdVerification = true) {
  syncTLineInputs();
  const res = solveCoupledLine(state.tlineParams, state.tlineTopo, true);

  const errDiff = res.zDiff - state.tlineTarget.zDiff;
  const errComm = res.zComm - state.tlineTarget.zComm;

  const zdEl = document.getElementById("tline-read-zdiff");
  const zcEl = document.getElementById("tline-read-zcomm");
  zdEl.textContent = `${res.zDiff.toFixed(2)} Ω`;
  zcEl.textContent = `${res.zComm.toFixed(2)} Ω`;

  // Neon-red reserved strictly for out-of-spec mismatch (> 1.0 Ohm off target)
  zdEl.className = Math.abs(errDiff) <= 0.5 ? "tele-val cyan" : Math.abs(errDiff) <= 2.0 ? "tele-val orange" : "tele-val red";
  zcEl.className = Math.abs(errComm) <= 0.5 ? "tele-val cyan" : Math.abs(errComm) <= 2.0 ? "tele-val orange" : "tele-val red";

  document.getElementById("tline-read-epsodd").textContent =
    `(ε_eff ${res.epsEffOdd.toFixed(2)} · Δ ${errDiff >= 0 ? "+" : "−"}${Math.abs(errDiff).toFixed(2)} Ω)`;
  document.getElementById("tline-read-epseven").textContent =
    `(ε_eff ${res.epsEffEven.toFixed(2)} · Δ ${errComm >= 0 ? "+" : "−"}${Math.abs(errComm).toFixed(2)} Ω)`;

  const timeTxt = res.elapsedMs < 0.2 ? "< 1.0 ms" : `${res.elapsedMs.toFixed(1)} ms`;
  document.getElementById("tline-solver-stats").textContent =
    `4× P1 Laplace (${res.nFreeOdd} DOFs, ${res.nTrisHalf} tris/half) · Float64 Cholesky + ∂K/∂p in ${timeTxt}`;

  drawTLineFieldCanvas(res);
  drawTLineResponseAndConvergence(res);

  if (runFdVerification) {
    const fdCheck = verifyAdjointVsFD(state.tlineParams, state.tlineTopo);
    renderTLineJacobianTable(fdCheck);
  }
  renderTLineCliSpec(res);
}

function drawTLineResponseAndConvergence(res) {
  const canvas = document.getElementById("canvas-tline-conv");
  if (!canvas) return;
  const { ctx, w, h } = setupHiDPICanvas(canvas);
  ctx.fillStyle = COLORS.night950;
  ctx.fillRect(0, 0, w, h);
  ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";

  const stacked = w < 460;
  const mid = stacked ? w : Math.floor(w * 0.52);
  const splitY = stacked ? Math.floor(h * 0.5) : h;

  // --- SUBPLOT 1: 25 mm Coupled Line Return Loss |S_dd11(f)| & |S_cc11(f)| (1..40 GHz) ---
  const padL = stacked
    ? { l: 34, r: 12, t: 24, b: 20 }
    : { l: 38, r: 12, t: 25, b: 24 };
  const pw1 = mid - padL.l - padL.r;
  const ph1 = splitY - padL.t - padL.b;
  const fMin = 1.0, fMax = 40.0;
  const dbMin = -50.0, dbMax = 0.0;
  const x1 = (f) => padL.l + ((f - fMin) / (fMax - fMin)) * pw1;
  const y1 = (db) => padL.t + ((dbMax - Math.max(dbMin, Math.min(dbMax, db))) / (dbMax - dbMin)) * ph1;

  for (const db of [0, -15, -25, -40]) {
    const yy = y1(db);
    ctx.save();
    ctx.strokeStyle = db === -25 ? COLORS.orangeDim : COLORS.night800;
    if (db === -25) ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(padL.l, yy);
    ctx.lineTo(padL.l + pw1, yy);
    ctx.stroke();
    ctx.restore();
    ctx.fillStyle = db === -25 ? COLORS.orange : COLORS.fog400;
    ctx.textAlign = "right";
    ctx.fillText(`${db}`.replace("-", "−"), padL.l - 4, yy + 3);
  }

  ctx.fillStyle = COLORS.fog400;
  ctx.textAlign = "center";
  for (const fg of [1, 10, 20, 30, 40]) {
    ctx.fillText(`${fg}G`, x1(fg), padL.t + ph1 + 13);
  }

  // Exact quasi-TEM 2-port input reflection of length L = 25 mm section into Z_target
  const lenM = 0.025;
  const c0 = 299792458.0;
  function s11Db(zLine, zRef, epsEff, fGhz) {
    const betaL = (2.0 * Math.PI * fGhz * 1e9 * Math.sqrt(epsEff) * lenM) / c0;
    const s = Math.sin(betaL);
    const c = Math.cos(betaL);
    const num = Math.abs((zLine * zLine - zRef * zRef) * s);
    const denRe = 2.0 * zLine * zRef * c;
    const denIm = (zLine * zLine + zRef * zRef) * s;
    const mag = num / Math.max(Math.hypot(denRe, denIm), 1e-15);
    return 20.0 * Math.log10(Math.max(mag, 1e-5));
  }

  const plotS11 = (zLine, zRef, epsEff, col, dashed) => {
    ctx.save();
    ctx.strokeStyle = col;
    ctx.lineWidth = dashed ? 1.5 : 2.0;
    if (dashed) ctx.setLineDash([4, 3]);
    ctx.beginPath();
    for (let i = 0; i <= 100; i++) {
      const fg = fMin + ((fMax - fMin) * i) / 100;
      const db = s11Db(zLine, zRef, epsEff, fg);
      if (i === 0) ctx.moveTo(x1(fg), y1(db));
      else ctx.lineTo(x1(fg), y1(db));
    }
    ctx.stroke();
    ctx.restore();
  };

  plotS11(res.zComm, state.tlineTarget.zComm, res.epsEffEven, COLORS.cyan, true);
  plotS11(res.zDiff, state.tlineTarget.zDiff, res.epsEffOdd, COLORS.orange, false);

  const leg1A = "── |S_dd11|";
  const leg1B = "-- |S_cc11| (L=25mm)";
  const leg1W = Math.ceil(78 + ctx.measureText(leg1B).width + 6);
  ctx.fillStyle = COLORS.night950;
  ctx.fillRect(padL.l, 2, Math.min(pw1, leg1W), 16);
  ctx.textAlign = "left";
  ctx.fillStyle = COLORS.orange;
  ctx.fillText(leg1A, padL.l + 2, 13);
  ctx.fillStyle = COLORS.cyan;
  ctx.fillText(leg1B, padL.l + 78, 13);

  // Divider (horizontal when stacked, vertical on desktop)
  ctx.strokeStyle = COLORS.night700;
  ctx.beginPath();
  if (stacked) {
    ctx.moveTo(8, splitY);
    ctx.lineTo(w - 8, splitY);
  } else {
    ctx.moveTo(mid, 8);
    ctx.lineTo(mid, h - 8);
  }
  ctx.stroke();

  // --- SUBPLOT 2: L-BFGS-B Adjoint Convergence log10 ||dZ|| vs Step ---
  const traj =
    state.tlineHistory.length > 0
      ? state.tlineHistory
      : synthesizeImpedanceTarget(
          state.tlineParams,
          state.tlineTarget.zDiff,
          state.tlineTarget.zComm,
          state.tlineTopo
        );
  const isLiveRun = state.tlineHistory.length > 0;

  const topOff = stacked ? splitY : 0;
  const padR = stacked
    ? { l: 38, r: 12, t: topOff + 25, b: 19 }
    : { l: mid + 40, r: 14, t: 25, b: 24 };
  const pw2 = w - padR.l - padR.r;
  const ph2 = h - padR.t - padR.b;
  const maxStep = Math.max(5, traj.length - 1);
  const logLo = -2.5, logHi = 1.6;
  const x2 = (st) => padR.l + (st / maxStep) * pw2;
  const y2 = (err) => {
    const lv = Math.log10(Math.max(10 ** logLo, Math.min(10 ** logHi, err)));
    return padR.t + ((logHi - lv) / (logHi - logLo)) * ph2;
  };

  for (const [ev, lbl, hi] of [
    [10.0, "10Ω", false],
    [1.0, "1Ω", false],
    [0.05, "0.05Ω", true],
  ]) {
    const yy = y2(ev);
    ctx.save();
    ctx.strokeStyle = hi ? COLORS.cyanDim : COLORS.night800;
    if (hi) ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(padR.l, yy);
    ctx.lineTo(padR.l + pw2, yy);
    ctx.stroke();
    ctx.restore();
    ctx.fillStyle = hi ? COLORS.cyan : COLORS.fog400;
    ctx.textAlign = "right";
    ctx.fillText(lbl, padR.l - 4, yy + 3);
  }

  ctx.fillStyle = COLORS.fog400;
  ctx.textAlign = "center";
  for (let s = 0; s <= maxStep; s++) {
    ctx.fillText(`k=${s}`, x2(s), padR.t + ph2 + 13);
  }

  ctx.save();
  ctx.strokeStyle = isLiveRun ? COLORS.orange : COLORS.cyanDim;
  ctx.lineWidth = isLiveRun ? 2.1 : 1.5;
  if (!isLiveRun) ctx.setLineDash([4, 3]);
  ctx.beginPath();
  traj.forEach((pt, idx) => {
    const err = Math.hypot(pt.zDiff - state.tlineTarget.zDiff, pt.zComm - state.tlineTarget.zComm);
    if (idx === 0) ctx.moveTo(x2(pt.step), y2(err));
    else ctx.lineTo(x2(pt.step), y2(err));
  });
  ctx.stroke();
  ctx.restore();

  traj.forEach((pt, idx) => {
    const err = Math.hypot(pt.zDiff - state.tlineTarget.zDiff, pt.zComm - state.tlineTarget.zComm);
    ctx.fillStyle = isLiveRun
      ? idx === traj.length - 1 && err < 0.05
        ? COLORS.cyan
        : COLORS.orange
      : idx === 0
      ? COLORS.orange
      : COLORS.cyanDim;
    ctx.beginPath();
    ctx.arc(x2(pt.step), y2(err), idx === 0 || isLiveRun ? 3.4 : 2.5, 0, Math.PI * 2);
    ctx.fill();
  });

  const leg2Txt = isLiveRun
    ? "── L-BFGS-B ‖ΔZ‖ (converged)"
    : "-- Projected L-BFGS-B ‖ΔZ‖ (● cur)";
  const leg2W = Math.ceil(ctx.measureText(leg2Txt).width + 8);
  ctx.fillStyle = COLORS.night950;
  ctx.fillRect(padR.l, topOff + 3, Math.min(pw2, leg2W), 16);
  ctx.textAlign = "left";
  ctx.fillStyle = isLiveRun ? COLORS.orange : COLORS.fog200;
  ctx.fillText(leg2Txt, padR.l + 2, topOff + 14);
}

function renderTLineJacobianTable(fdCheck) {
  const units = { w: "Ω/µm", s: "Ω/µm", t: "Ω/µm", h: "Ω/µm", eps_r: "Ω/1" };
  const labels = { w: "w (width)", s: "s (gap)", t: "t (copper)", h: "h (height)", eps_r: "ε_r (sub)" };
  const tbody = document.getElementById("tline-jacobian-tbody");
  tbody.innerHTML = fdCheck.rows
    .map((r) => {
      const worst = Math.max(r.relErrDiff, r.relErrComm);
      const u = units[r.param];
      const fmt = (x) => `${x >= 0 ? "+" : "−"}${Math.abs(x).toFixed(5)} ${u}`;
      return `<tr>
        <td style="color:var(--fog-200)">${labels[r.param]}</td>
        <td style="color:var(--neon-orange)">${fmt(r.adjDiff)}</td>
        <td>${fmt(r.fdDiff)}</td>
        <td style="color:var(--neon-cyan)">${fmt(r.adjComm)}</td>
        <td style="color:var(--neon-cyan)">${worst.toExponential(2)}</td>
      </tr>`;
    })
    .join("");

  const badge = document.getElementById("tline-fd-badge");
  const pass = fdCheck.maxRelErr < 1e-7;
  badge.textContent = pass
    ? `MAX REL ERR ${fdCheck.maxRelErr.toExponential(2)} (< 1e-7 PASS)`
    : `MAX REL ERR ${fdCheck.maxRelErr.toExponential(2)}`;
  badge.className = pass ? "pill pill-cyan" : "pill pill-red";
}

function drawTLineFieldCanvas(res) {
  const canvas = document.getElementById("canvas-tline-field");
  const { ctx, w: cw, h: ch } = setupHiDPICanvas(canvas);
  ctx.fillStyle = COLORS.night950;
  ctx.fillRect(0, 0, cw, ch);

  const p = state.tlineParams;
  const f = res.field;
  const isOdd = state.tlineViewMode === "odd";
  const phiArr = isOdd ? f.phiOdd : f.phiEven;
  const leftSign = isOdd ? -1.0 : 1.0;

  // Viewport window in um: [-X_view, +X_view] x [0, Y_view]
  const xView = Math.max(260, p.s * 0.5 + p.w + (f.isGcpw ? p.s + 150 : 2.1 * p.h + 90));
  const yView = Math.max(180, p.h + p.t + 2.3 * p.h + 70);

  const pad = { l: 16, r: 16, t: 16, b: 26 };
  const plotW = cw - pad.l - pad.r;
  const plotH = ch - pad.t - pad.b;
  const scale = Math.min(plotW / (2 * xView), plotH / yView);
  const cx = pad.l + plotW * 0.5;
  const by = pad.t + plotH;

  const toX = (xUm) => cx + xUm * scale;
  const toY = (yUm) => by - yUm * scale;
  state.tlineLayoutBox = { cx, by, scale };

  // Helper: sample potential phi and |E| at (|x|, y) on the graded rectilinear mesh
  function sampleMesh(absX, yUm) {
    const xs = f.xs, ys = f.ys, ny = f.ny;
    if (absX < 0 || absX > xs[xs.length - 1] || yUm < 0 || yUm > ys[ys.length - 1]) {
      return { phi: 0, ex: 0, ey: 0 };
    }
    let ix = 0;
    while (ix < xs.length - 2 && xs[ix + 1] < absX) ix++;
    let iy = 0;
    while (iy < ys.length - 2 && ys[iy + 1] < yUm) iy++;

    const tx = (absX - xs[ix]) / Math.max(xs[ix + 1] - xs[ix], 1e-9);
    const ty = (yUm - ys[iy]) / Math.max(ys[iy + 1] - ys[iy], 1e-9);

    const p00 = phiArr[ix * ny + iy];
    const p10 = phiArr[(ix + 1) * ny + iy];
    const p01 = phiArr[ix * ny + iy + 1];
    const p11 = phiArr[(ix + 1) * ny + iy + 1];

    const phi =
      (1 - tx) * (1 - ty) * p00 +
      tx * (1 - ty) * p10 +
      (1 - tx) * ty * p01 +
      tx * ty * p11;

    const dx = Math.max(xs[ix + 1] - xs[ix], 1e-6);
    const dy = Math.max(ys[iy + 1] - ys[iy], 1e-6);
    const ex = -((1 - ty) * (p10 - p00) + ty * (p11 - p01)) / dx;
    const ey = -((1 - tx) * (p01 - p00) + tx * (p11 - p10)) / dy;
    return { phi, ex, ey };
  }

  // Render nocturnal |E| intensity + equipotential isolines via pixel cell grid (3px cells for speed & sharpness)
  const cell = 3;
  const eRef = 1.35 / Math.max(p.h, 25); // reference field V/um
  const xPx0 = Math.max(pad.l, Math.floor(toX(-xView)));
  const xPx1 = Math.min(cw - pad.r, Math.ceil(toX(xView)));
  const yPx0 = Math.max(pad.t, Math.floor(toY(yView)));
  const yPx1 = Math.min(by, Math.ceil(toY(0)));

  for (let py = yPx0; py < yPx1; py += cell) {
    const yUm = (by - (py + 0.5 * cell)) / scale;
    for (let px = xPx0; px < xPx1; px += cell) {
      const xUm = (px + 0.5 * cell - cx) / scale;
      const sgn = xUm >= 0 ? 1.0 : leftSign;
      const samp = sampleMesh(Math.abs(xUm), yUm);
      const eMag = Math.hypot(samp.ex, samp.ey);
      const normE = Math.min(1.0, Math.pow(eMag / eRef, 0.58));
      const signedPhi = sgn * samp.phi;

      // Check equipotential band (crisp contour lines every 0.16 V)
      const band = Math.abs(((Math.abs(signedPhi) * 6.0 + 0.5) % 1.0) - 0.5);
      const isIso = Math.abs(signedPhi) > 0.04 && Math.abs(signedPhi) < 0.97 && band < 0.055;

      const tInt = 0.80 * Math.pow(normE, 1.32);
      let r = 11, g = 14, b = 19;
      if (signedPhi >= 0) {
        // +1V conductor field: pure night-950 (#0b0e13) -> neon-orange (#ffa028)
        r = Math.round(11 + tInt * (255 - 11));
        g = Math.round(14 + tInt * (160 - 14));
        b = Math.round(19 + tInt * (40 - 19));
      } else {
        // -1V conductor field: pure night-950 (#0b0e13) -> neon-cyan (#3ee0e8)
        r = Math.round(11 + tInt * (62 - 11));
        g = Math.round(14 + tInt * (224 - 14));
        b = Math.round(19 + tInt * (232 - 19));
      }

      if (isIso) {
        r = Math.min(255, r + 58);
        g = Math.min(255, g + 68);
        b = Math.min(255, b + 72);
      }
      ctx.fillStyle = `rgb(${r},${g},${b})`;
      ctx.fillRect(px, py, cell, cell);
    }
  }

  // Dielectric substrate outline (0 <= y <= h)
  ctx.strokeStyle = "rgba(62, 224, 232, 0.45)";
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(xPx0, toY(p.h));
  ctx.lineTo(xPx1, toY(p.h));
  ctx.stroke();

  // Bottom ground plane (y = 0)
  ctx.fillStyle = COLORS.fog400;
  ctx.fillRect(xPx0, by, xPx1 - xPx0, 4);

  // Left and Right Signal Copper Traces
  const drawCopper = (xLeftUm, widthUm, label, isPositive) => {
    const rx = toX(xLeftUm);
    const ry = toY(p.h + p.t);
    const rw = widthUm * scale;
    const rh = Math.max(3, p.t * scale);
    ctx.fillStyle = isPositive ? COLORS.orange : COLORS.cyan;
    ctx.fillRect(rx, ry, rw, rh);
    ctx.strokeStyle = COLORS.white;
    ctx.lineWidth = 1.0;
    ctx.strokeRect(rx, ry, rw, rh);
    if (rw > 26) {
      ctx.font = "bold 10px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = COLORS.night950;
      ctx.textAlign = "center";
      ctx.fillText(label, rx + rw * 0.5, ry + rh * 0.5 + 3.5);
    }
  };

  drawCopper(0.5 * p.s, p.w, "+1V", true);
  drawCopper(-0.5 * p.s - p.w, p.w, isOdd ? "−1V" : "+1V", !isOdd);

  // Coplanar Ground Planes if GCPW
  if (f.isGcpw) {
    const gStart = 1.5 * p.s + p.w;
    if (gStart < xView) {
      const gw = xView - gStart;
      const ry = toY(p.h + p.t);
      const rh = Math.max(3, p.t * scale);
      ctx.fillStyle = COLORS.night700;
      ctx.fillRect(toX(gStart), ry, gw * scale, rh);
      ctx.fillRect(toX(-xView), ry, gw * scale, rh);
      ctx.strokeStyle = COLORS.fog200;
      ctx.strokeRect(toX(gStart), ry, gw * scale, rh);
      ctx.strokeRect(toX(-xView), ry, gw * scale, rh);
    }
  }

  // Shape Adjoint Sensitivity Arrows on Right Trace Edges
  const yMidTrace = toY(p.h + 0.5 * p.t);
  const xIn = toX(0.5 * p.s);
  const xOut = toX(0.5 * p.s + p.w);
  drawArrow(ctx, xOut, yMidTrace - 12, xOut + 18, yMidTrace - 12, COLORS.orange, 4.5, 1.4);
  drawArrow(ctx, xIn, yMidTrace - 12, xIn - 16, yMidTrace - 12, COLORS.cyan, 4.5, 1.4);

  // Symmetry centerline x = 0
  ctx.save();
  ctx.strokeStyle = isOdd ? "rgba(255, 160, 40, 0.55)" : "rgba(62, 224, 232, 0.55)";
  ctx.setLineDash([3, 4]);
  ctx.beginPath();
  ctx.moveTo(cx, pad.t);
  ctx.lineTo(cx, by);
  ctx.stroke();
  ctx.restore();

  // Dimension labels (subtle night-950 pill in upper-left corner so field contours never slice text)
  ctx.font = "10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
  const subLabel = `ε_r = ${p.eps_r.toFixed(2)} · h = ${p.h.toFixed(0)} µm`;
  const subW = Math.ceil(ctx.measureText(subLabel).width) + 12;
  const subH = 18;
  const subBoxX = xPx0 + 4;
  const subBoxY = cw < 460 ? pad.t + 18 : pad.t + 2;
  ctx.fillStyle = "rgba(11, 14, 19, 0.94)";
  ctx.strokeStyle = COLORS.night700;
  ctx.lineWidth = 1;
  ctx.fillRect(subBoxX, subBoxY, subW, subH);
  ctx.strokeRect(subBoxX, subBoxY, subW, subH);
  ctx.fillStyle = COLORS.fog200;
  ctx.textAlign = "left";
  ctx.fillText(subLabel, subBoxX + 6, subBoxY + 12.5);
  ctx.fillStyle = isOdd ? COLORS.orange : COLORS.cyan;
  ctx.textAlign = "center";
  ctx.fillText(
    isOdd ? "x=0 PEC symmetry (Odd)" : "x=0 PMC symmetry (Even)",
    cx,
    pad.t + 12
  );
  ctx.fillStyle = COLORS.fog400;
  ctx.fillText(`s = ${p.s.toFixed(1)} µm · w = ${p.w.toFixed(1)} µm · t = ${p.t.toFixed(1)} µm`, cx, ch - 7);
}

function renderTLineHistoryTable() {
  const tbody = document.getElementById("tline-history-tbody");
  if (!state.tlineHistory.length) {
    tbody.innerHTML = `<tr><td colspan="6" style="text-align:center;color:var(--fog-400)">Click [ CONVERGE L-BFGS-B ] to run discrete-adjoint inverse design</td></tr>`;
    return;
  }
  tbody.innerHTML = state.tlineHistory
    .map((h) => {
      const done = Math.hypot(h.zDiff - state.tlineTarget.zDiff, h.zComm - state.tlineTarget.zComm) < 0.05;
      return `<tr>
        <td style="color:${done ? COLORS.cyan : COLORS.orange}">STEP ${String(h.step).padStart(2, "0")}</td>
        <td>${h.params.w.toFixed(2)}</td>
        <td>${h.params.s.toFixed(2)}</td>
        <td style="color:var(--neon-cyan)">${h.zDiff.toFixed(2)}</td>
        <td style="color:var(--neon-cyan)">${h.zComm.toFixed(2)}</td>
        <td>${h.gradNorm.toExponential(2)}</td>
      </tr>`;
    })
    .join("");
}

function renderTLineCliSpec(res) {
  const p = state.tlineParams;
  const tg = state.tlineTarget;
  const wM = (p.w * 1e-6).toExponential(4);
  const sM = (p.s * 1e-6).toExponential(4);
  const hM = (p.h * 1e-6).toExponential(4);
  const tM = (p.t * 1e-6).toExponential(4);

  const specObj = {
    schema_version: 1,
    mesh: { path: "diff_pair.msh", length_unit_m: 1.0 },
    materials: [{ physical_group: "substrate", eps_r: [Number(p.eps_r.toFixed(3)), -0.004] }],
    boundary_conditions: { pec: ["ground_plane", "trace_pos", "trace_neg", "shield_box"] },
    wave_ports: [
      { physical_group: "port_in", n_modes: 2, impedance_definition: "power_current" },
      { physical_group: "port_out", n_modes: 2, impedance_definition: "power_current" },
    ],
    frequencies: { unit: "ghz", values: [10.0] },
    sensitivity: {
      parameters: [
        { name: "trace_width_m", kind: "shape", physical_groups: ["trace_pos", "trace_neg"] },
        { name: "pair_gap_m", kind: "shape", physical_groups: ["trace_pos", "trace_neg"] },
      ],
      observables: [
        { kind: "port_z0_re", port: "port_in", mode: 0 },
        { kind: "port_z0_re", port: "port_in", mode: 1 },
      ],
    },
    optimize: {
      variables: [
        { parameter: "trace_width_m", lower: 2.0e-5, upper: 6.0e-4, initial: Number(wM), scale: 5.0e-5 },
        { parameter: "pair_gap_m", lower: 2.0e-5, upper: 6.5e-4, initial: Number(sM), scale: 5.0e-5 },
      ],
      objective: [
        { observable: "real(z0[port_in, mode 0])", mode: "equal", target: Number((0.5 * tg.zDiff).toFixed(2)), aggregate: "sum_sq" },
        { observable: "real(z0[port_in, mode 1])", mode: "equal", target: Number((2.0 * tg.zComm).toFixed(2)), aggregate: "sum_sq" },
      ],
      min_volume_ratio: 0.2,
      stop: { max_iter: 25, pg_tol: 1e-6 },
    },
  };

  const comment = `# Stackup: h=${hM} m, t=${tM} m, eps_r=${p.eps_r.toFixed(2)} (${state.tlineTopo})\n# 2D Quasi-TEM preview: Z_diff=${res.zDiff.toFixed(2)} Ω, Z_comm=${res.zComm.toFixed(2)} Ω\ngeode check diff_pair_opt.json && geode optimize diff_pair_opt.json -o report.json\n\n`;
  document.getElementById("tline-cli-spec").textContent =
    comment + JSON.stringify(specObj, null, 2);
}

function runTLineConvergence() {
  stopAllTimers();
  const hist = synthesizeImpedanceTarget(
    state.tlineParams,
    state.tlineTarget.zDiff,
    state.tlineTarget.zComm,
    state.tlineTopo
  );

  state.tlineHistory = [];
  const statusEl = document.getElementById("tline-conv-status");

  if (reducedMotion()) {
    state.tlineHistory = hist;
    const last = hist[hist.length - 1];
    state.tlineParams = { ...last.params };
    renderTLineHistoryTable();
    updateTLine(true);
    statusEl.textContent = `Converged in ${hist.length - 1} steps (‖ΔZ‖ = ${Math.hypot(last.zDiff - state.tlineTarget.zDiff, last.zComm - state.tlineTarget.zComm).toFixed(3)} Ω)`;
    return;
  }

  let idx = 0;
  const applyStep = () => {
    const item = hist[idx];
    state.tlineHistory = hist.slice(0, idx + 1);
    state.tlineParams = { ...item.params };
    renderTLineHistoryTable();
    updateTLine(idx === hist.length - 1);
    const resid = Math.hypot(item.zDiff - state.tlineTarget.zDiff, item.zComm - state.tlineTarget.zComm);
    statusEl.textContent =
      idx < hist.length - 1
        ? `L-BFGS-B STEP ${String(idx).padStart(2, "0")} · ‖ΔZ‖ = ${resid.toFixed(2)} Ω`
        : `CONVERGED AT STEP ${String(idx).padStart(2, "0")} · ‖ΔZ‖ = ${resid.toFixed(3)} Ω`;
    idx++;
    if (idx >= hist.length) {
      clearInterval(state.tlineConvergeTimer);
      state.tlineConvergeTimer = null;
    }
  };
  applyStep();
  if (hist.length > 1) {
    state.tlineConvergeTimer = setInterval(applyStep, 130); // Hard-cut step cadence, zero ease
  }
}

// ============================================================================
// MODE 03 // AWS PALACE & ORACLE LEDGER
// ============================================================================
function renderMode03() {
  if (!state.wb) return;
  const container = document.getElementById("ledger-cards-container");
  const items = state.wb.oracle_ledger.filter(
    (it) => state.ledgerFilter === "all" || it.category === state.ledgerFilter
  );

  container.innerHTML = items
    .map((it, idx) => {
      const wideClass = idx === 0 && state.ledgerFilter === "all" ? "ledger-card-wide" : "";
      const provHtml = it.doi
        ? `<a href="https://doi.org/${it.doi}" target="_blank" rel="noreferrer">${it.doi} ↗</a>`
        : `<code>${it.commit}</code>`;
      const badgeCls = it.category === "palace" ? "pill-orange" : "pill-cyan";
      return `<article class="panel-dark ${wideClass}">
        <div class="panel-header">
          <span class="panel-title">${it.title}</span>
          <span class="pill ${badgeCls}">${it.badge}</span>
        </div>
        <div class="ledger-metric-row">
          <span class="ledger-big">${it.headline_metric}</span>
          <span class="mono" style="font-size:12px;color:var(--fog-200)">${it.headline_sub}</span>
        </div>
        <table class="ledger-meta-table">
          <tr><td>DISCRETIZATION</td><td>${it.scale}</td></tr>
          <tr><td>ORACLE</td><td>${it.oracle}</td></tr>
          <tr><td>PROVENANCE</td><td>${provHtml} · <code>${it.artifact}</code> (sha <code>${it.artifact_sha}</code>)</td></tr>
        </table>
        <div class="canvas-wrap" style="margin-bottom:10px">
          <canvas id="ledger-canvas-${it.id}" width="${wideClass ? 860 : 540}" height="215"></canvas>
        </div>
        <div class="caveat-box" style="margin-top:0">
          <strong>SCOPE &amp; MODEL CAVEATS</strong>
          <ul class="caveat-list">
            ${it.caveats.map((c) => `<li>${c}</li>`).join("")}
          </ul>
        </div>
      </article>`;
    })
    .join("");

  // Render each tearsheet chart
  items.forEach((it) => {
    const cv = document.getElementById(`ledger-canvas-${it.id}`);
    if (cv) drawLedgerChart(cv, it);
  });
}

function drawLedgerChart(canvas, item) {
  const { ctx, w, h } = setupHiDPICanvas(canvas);
  ctx.fillStyle = COLORS.night950;
  ctx.fillRect(0, 0, w, h);
  ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";

  if (item.chart_kind === "transmon") {
    // Left half: 6 physical modes parity bar chart; Right half: qubit resolution ladder (h, h/2, h/4, static cap)
    const mid = Math.floor(w * 0.54);
    const modes = item.data.modes;
    const padL = 148, padR = 16, padT = 24, padB = 24;
    const bw = mid - padL - padR;
    const rowH = (h - padT - padB) / modes.length;

    ctx.fillStyle = COLORS.fog400;
    ctx.textAlign = "left";
    ctx.fillText("SAME-INPUT-MESH PARITY vs AWS PALACE (|Δf|/f %)", 12, 15);

    modes.forEach((m, i) => {
      const yc = padT + i * rowH + rowH * 0.5;
      ctx.fillStyle = m.kind === "qubit" ? COLORS.orange : COLORS.fog200;
      ctx.textAlign = "right";
      const shortName = m.name.replace(" (p = 0.9942)", "").replace(" cavity", "");
      ctx.fillText(shortName, padL - 8, yc + 3.5);

      const barLen = Math.max(3, (m.rel_err_pct / 0.04) * bw);
      ctx.fillStyle = m.kind === "qubit" ? COLORS.orange : COLORS.cyan;
      ctx.fillRect(padL, yc - 5, barLen, 10);

      ctx.fillStyle = COLORS.fog200;
      ctx.textAlign = "left";
      ctx.fillText(
        `${m.geode_ghz.toFixed(4)} GHz (${m.rel_err_pct}%)`,
        padL + barLen + 6,
        yc + 3.5
      );
    });

    // Right half: Resolution ladder on initial qubit
    const lad = item.data.ladder_initial_qubit;
    const rx0 = mid + 46, rx1 = w - 32;
    const ry0 = 26, ry1 = h - 28;
    const fLo = 3.3, fHi = 4.6;
    const ly = (f) => ry0 + ((fHi - f) / (fHi - fLo)) * (ry1 - ry0);
    const cols = ["h", "h/2", "h/4", "h→0", "C_isl cap"];
    const lx = (i) => rx0 + (i / (cols.length - 1)) * (rx1 - rx0);

    ctx.strokeStyle = COLORS.night700;
    ctx.beginPath();
    ctx.moveTo(mid + 6, 10);
    ctx.lineTo(mid + 6, h - 10);
    ctx.stroke();

    ctx.fillStyle = COLORS.fog400;
    ctx.textAlign = "left";
    ctx.fillText("INITIAL QUBIT CONVERGENCE LADDER (GHz)", mid + 18, 15);

    // Published 4.14 GHz dashed line
    ctx.save();
    ctx.strokeStyle = COLORS.orangeDim;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(rx0, ly(lad.published_ghz));
    ctx.lineTo(rx1, ly(lad.published_ghz));
    ctx.stroke();
    ctx.restore();
    ctx.fillStyle = COLORS.orange;
    ctx.fillText("pub 4.14", rx0 + 2, ly(lad.published_ghz) - 4);

    // Palace p=1 (h, h/2, h/4)
    ctx.strokeStyle = COLORS.cyan;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    lad.palace_p1_h_h2_h4.forEach((f, i) => {
      if (i === 0) ctx.moveTo(lx(i), ly(f));
      else ctx.lineTo(lx(i), ly(f));
    });
    ctx.stroke();
    lad.palace_p1_h_h2_h4.forEach((f, i) => {
      ctx.fillStyle = COLORS.cyan;
      ctx.beginPath();
      ctx.arc(lx(i), ly(f), 3.5, 0, Math.PI * 2);
      ctx.fill();
    });

    // geode-fem p=1 crosses on h, h/2
    lad.geode_p1_h_h2.forEach((f, i) => {
      const x = lx(i), y = ly(f);
      ctx.strokeStyle = COLORS.orange;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.moveTo(x - 4.5, y - 4.5);
      ctx.lineTo(x + 4.5, y + 4.5);
      ctx.moveTo(x + 4.5, y - 4.5);
      ctx.lineTo(x - 4.5, y + 4.5);
      ctx.stroke();
    });

    // Extrapolated & Static Cap
    ctx.fillStyle = COLORS.white;
    ctx.beginPath();
    ctx.arc(lx(3), ly(lad.extrapolated_ghz), 4, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = COLORS.orange;
    ctx.beginPath();
    ctx.arc(lx(4), ly(lad.static_cap_ghz), 4, 0, Math.PI * 2);
    ctx.fill();

    ctx.textAlign = "center";
    ctx.fillStyle = COLORS.fog400;
    cols.forEach((c, i) => ctx.fillText(c, lx(i), h - 8));
    ctx.textAlign = "right";
    for (const fv of [3.5, 4.0, 4.5]) {
      ctx.fillText(fv.toFixed(1), rx0 - 6, ly(fv) + 3);
    }
    return;
  }

  if (item.chart_kind === "inductor") {
    const pts = item.data.points.filter((p) => p.l_nh > 0 && p.f_ghz <= 26);
    const pad = { l: 50, r: 44, t: 22, b: 26 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;
    const fMax = Math.max(...pts.map((p) => p.f_ghz));
    const lMin = Math.min(item.data.l0_mohan_nh, ...pts.map((p) => p.l_nh)) * 0.88;
    const lMax = Math.max(item.data.l0_mom_nh, ...pts.map((p) => p.l_nh)) * 1.08;
    const qMax = Math.max(...pts.map((p) => p.q)) * 1.12;

    const toX = (f) => pad.l + (f / fMax) * pw;
    const toYL = (l) => pad.t + ((lMax - l) / (lMax - lMin)) * ph;
    const toYQ = (q) => pad.t + ((qMax - q) / qMax) * ph;

    // MoM & Mohan oracle lines
    for (const [val, col, lab] of [
      [item.data.l0_mom_nh, COLORS.orange, `MoM PEEC ${item.data.l0_mom_nh.toFixed(3)} nH`],
      [item.data.l0_mohan_nh, COLORS.fog400, `Mohan ${item.data.l0_mohan_nh.toFixed(3)} nH`],
    ]) {
      ctx.save();
      ctx.strokeStyle = col;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(pad.l, toYL(val));
      ctx.lineTo(pad.l + pw, toYL(val));
      ctx.stroke();
      ctx.restore();
      ctx.fillStyle = col;
      ctx.textAlign = "left";
      ctx.fillText(lab, pad.l + 6, toYL(val) - 4);
    }

    // FEM L(f) curve
    ctx.strokeStyle = COLORS.cyan;
    ctx.lineWidth = 2.1;
    ctx.beginPath();
    pts.forEach((p, i) => {
      if (i === 0) ctx.moveTo(toX(p.f_ghz), toYL(p.l_nh));
      else ctx.lineTo(toX(p.f_ghz), toYL(p.l_nh));
    });
    ctx.stroke();

    // FEM Q(f) curve
    ctx.save();
    ctx.strokeStyle = COLORS.orange;
    ctx.lineWidth = 1.5;
    ctx.setLineDash([2, 2]);
    ctx.beginPath();
    pts.forEach((p, i) => {
      if (i === 0) ctx.moveTo(toX(p.f_ghz), toYQ(p.q));
      else ctx.lineTo(toX(p.f_ghz), toYQ(p.q));
    });
    ctx.stroke();
    ctx.restore();

    ctx.fillStyle = COLORS.cyan;
    ctx.textAlign = "right";
    ctx.fillText(lMax.toFixed(2) + " nH", pad.l - 4, pad.t + 8);
    ctx.fillText(lMin.toFixed(2) + " nH", pad.l - 4, pad.t + ph);
    ctx.fillStyle = COLORS.orange;
    ctx.textAlign = "left";
    ctx.fillText(`Q=${qMax.toFixed(0)}`, pad.l + pw + 4, pad.t + 8);
    ctx.fillStyle = COLORS.fog400;
    ctx.textAlign = "center";
    ctx.fillText(`Frequency 0.1–${fMax} GHz (SRF = ${item.data.srf_ghz} GHz) · ── L(f)  -- Q(f)`, pad.l + pw * 0.5, h - 6);
    return;
  }

  if (item.chart_kind === "mie") {
    const drv = item.data.driven;
    const pad = { l: 42, r: 16, t: 22, b: 26 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;
    const toX = (ka) => pad.l + ((ka - 0.9) / 2.25) * pw;
    const toY = (q) => pad.t + ((3.7 - q) / 3.7) * ph;

    // Analytic curve
    ctx.strokeStyle = COLORS.orange;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    drv.forEach((p, i) => {
      if (i === 0) ctx.moveTo(toX(p.ka), toY(p.q_ext_analytic));
      else ctx.lineTo(toX(p.ka), toY(p.q_ext_analytic));
    });
    ctx.stroke();

    // Fine FEM points
    drv.forEach((p) => {
      ctx.fillStyle = COLORS.cyan;
      ctx.beginPath();
      ctx.arc(toX(p.ka), toY(p.q_ext_fine), 4.0, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = COLORS.fog400;
      ctx.lineWidth = 1.2;
      ctx.strokeRect(toX(p.ka) - 3, toY(p.q_ext_coarse) - 3, 6, 6);
    });

    ctx.fillStyle = COLORS.fog200;
    ctx.textAlign = "left";
    ctx.fillText("── Analytic Mie Q_ext(ka)   ● Fine 5.9k-node FEM   □ Coarse 774-node", pad.l, 15);
    ctx.fillStyle = COLORS.fog400;
    ctx.textAlign = "center";
    drv.forEach((p) => ctx.fillText(`ka=${p.ka.toFixed(1)} (${p.rel_err_fine_pct}%)`, toX(p.ka), h - 7));
    return;
  }

  if (item.chart_kind === "motor_torque") {
    const pts = item.data.points;
    const pad = { l: 44, r: 16, t: 22, b: 26 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;
    const toX = (deg) => pad.l + (deg / 180.0) * pw;
    const toY = (t) => pad.t + ((21.0 - t) / 42.0) * ph;

    ctx.strokeStyle = COLORS.night700;
    ctx.beginPath();
    ctx.moveTo(pad.l, toY(0));
    ctx.lineTo(pad.l + pw, toY(0));
    ctx.stroke();

    // Analytic cosine wave
    ctx.strokeStyle = COLORS.orange;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    pts.forEach((p, i) => {
      if (i === 0) ctx.moveTo(toX(p.theta_deg), toY(p.t_analytic));
      else ctx.lineTo(toX(p.theta_deg), toY(p.t_analytic));
    });
    ctx.stroke();

    // FEM Arkkio dots
    pts.forEach((p, i) => {
      if (i % 2 === 0) {
        ctx.fillStyle = COLORS.cyan;
        ctx.beginPath();
        ctx.arc(toX(p.theta_deg), toY(p.t_arkkio), 3.0, 0, Math.PI * 2);
        ctx.fill();
      }
    });

    ctx.fillStyle = COLORS.fog200;
    ctx.textAlign = "left";
    ctx.fillText("── Exact Analytic Interaction Torque   ● FEM Arkkio (0.713% L2)", pad.l, 15);
    ctx.fillStyle = COLORS.fog400;
    ctx.textAlign = "right";
    ctx.fillText("+18.7", pad.l - 5, toY(18.66) + 3);
    ctx.fillText("0.0", pad.l - 5, toY(0) + 3);
    ctx.fillText("−18.7", pad.l - 5, toY(-18.66) + 3);
    ctx.textAlign = "center";
    ctx.fillText("Rotor Mechanical Angle θ_r (0° → 180°, p = 2 pole pairs)", pad.l + pw * 0.5, h - 7);
  }
}

// ============================================================================
// INITIALIZATION & EVENT BINDINGS
// ============================================================================
function populateStaticLists() {
  const cp = state.wb.conformal_patch;
  document.getElementById("patch-scaling-tbody").innerHTML = cp.scaling
    .map(
      (r) => `<tr>
        <td>n = ${r.n_params}</td>
        <td style="color:var(--neon-orange);font-weight:700">${r.adjoint_solves_9p5}</td>
        <td>${r.best_gf_solves_9p5}</td>
        <td style="color:var(--neon-cyan)">${r.ratio_9p5.toFixed(1)}×</td>
      </tr>`
    )
    .join("");

  document.getElementById("patch-caveats-list").innerHTML = cp.caveats
    .map((c) => `<li>${c}</li>`)
    .join("");

  document.getElementById("motor-caveats-list").innerHTML = state.wb.nonlinear_motor.caveats
    .map((c) => `<li>${c}</li>`)
    .join("");
}

function bindEvents() {
  // Mode tabs
  document.querySelectorAll(".mode-tab").forEach((btn) => {
    btn.addEventListener("click", () => setMode(btn.dataset.mode));
  });

  // Capstone A / B switcher (Tab 02)
  document.getElementById("cap-btn-patch").addEventListener("click", () => {
    stopAllTimers();
    state.capstone = "patch";
    renderRaceMode();
  });
  document.getElementById("cap-btn-motor").addEventListener("click", () => {
    stopAllTimers();
    state.capstone = "motor";
    renderRaceMode();
  });

  // Capstone A controls
  const patchSlider = document.getElementById("patch-solve-slider");
  patchSlider.addEventListener("input", () => {
    stopAllTimers();
    state.patchSolve = Number(patchSlider.value);
    renderCapstoneA();
  });

  document.getElementById("patch-step-prev").addEventListener("click", () => {
    stopAllTimers();
    state.patchSolve = Math.max(0, state.patchSolve - 5);
    patchSlider.value = String(state.patchSolve);
    renderCapstoneA();
  });
  document.getElementById("patch-step-next").addEventListener("click", () => {
    stopAllTimers();
    state.patchSolve = Math.min(state.patchMaxSolve, state.patchSolve + 5);
    patchSlider.value = String(state.patchSolve);
    renderCapstoneA();
  });

  document.querySelectorAll("[data-jump-solve]").forEach((btn) => {
    btn.addEventListener("click", () => {
      stopAllTimers();
      const target = Number(btn.dataset.jumpSolve);
      if (target > state.patchMaxSolve) {
        state.patchMaxSolve = 1500;
        patchSlider.max = "1500";
      }
      state.patchSolve = target;
      patchSlider.value = String(target);
      renderCapstoneA();
    });
  });

  document.getElementById("patch-range-400").addEventListener("click", (e) => {
    state.patchMaxSolve = 400;
    patchSlider.max = "400";
    if (state.patchSolve > 400) state.patchSolve = 400;
    patchSlider.value = String(state.patchSolve);
    e.currentTarget.classList.add("active");
    document.getElementById("patch-range-1500").classList.remove("active");
    renderCapstoneA();
  });
  document.getElementById("patch-range-1500").addEventListener("click", (e) => {
    state.patchMaxSolve = 1500;
    patchSlider.max = "1500";
    e.currentTarget.classList.add("active");
    document.getElementById("patch-range-400").classList.remove("active");
    renderCapstoneA();
  });

  document.getElementById("patch-play-btn").addEventListener("click", (e) => {
    if (state.patchPlayTimer) {
      stopAllTimers();
      return;
    }
    if (state.patchSolve >= state.patchMaxSolve) state.patchSolve = 0;
    e.currentTarget.textContent = "■ STOP";
    const stepSize = state.patchMaxSolve > 400 ? 25 : 5;
    state.patchPlayTimer = setInterval(() => {
      state.patchSolve = Math.min(state.patchMaxSolve, state.patchSolve + stepSize);
      patchSlider.value = String(state.patchSolve);
      renderCapstoneA();
      if (state.patchSolve >= state.patchMaxSolve) stopAllTimers();
    }, reducedMotion() ? 40 : 125);
  });

  document.getElementById("geo-btn-a").addEventListener("click", () => {
    state.patchDesign = "design_a";
    document.getElementById("geo-btn-a").classList.add("active");
    document.getElementById("geo-btn-c").classList.remove("active");
    renderCapstoneA();
  });
  document.getElementById("geo-btn-c").addEventListener("click", () => {
    state.patchDesign = "design_c";
    document.getElementById("geo-btn-c").classList.add("active");
    document.getElementById("geo-btn-a").classList.remove("active");
    renderCapstoneA();
  });

  document.getElementById("palace-overlay-btn").addEventListener("click", (e) => {
    state.patchPalaceOverlay = !state.patchPalaceOverlay;
    e.currentTarget.classList.toggle("active", state.patchPalaceOverlay);
    renderCapstoneA();
  });

  // Capstone B controls
  document.getElementById("motor-space-s18").addEventListener("click", () => {
    state.motorSpace = "S18";
    document.getElementById("motor-space-s18").classList.add("active");
    document.getElementById("motor-space-s8").classList.remove("active");
    renderCapstoneB();
  });
  document.getElementById("motor-space-s8").addEventListener("click", () => {
    state.motorSpace = "S8";
    document.getElementById("motor-space-s8").classList.add("active");
    document.getElementById("motor-space-s18").classList.remove("active");
    renderCapstoneB();
  });

  document.querySelectorAll("[data-motor-start]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.motorStart = btn.dataset.motorStart;
      document.querySelectorAll("[data-motor-start]").forEach((b) =>
        b.classList.toggle("active", b === btn)
      );
      renderCapstoneB();
    });
  });

  const motorSlider = document.getElementById("motor-wall-slider");
  motorSlider.addEventListener("input", () => {
    stopAllTimers();
    state.motorWall = Number(motorSlider.value);
    renderCapstoneB();
  });

  document.getElementById("motor-play-btn").addEventListener("click", (e) => {
    if (state.motorPlayTimer) {
      stopAllTimers();
      return;
    }
    if (state.motorWall >= 120) state.motorWall = 0;
    e.currentTarget.textContent = "■ STOP";
    state.motorPlayTimer = setInterval(() => {
      state.motorWall = Math.min(120, state.motorWall + 3);
      motorSlider.value = String(state.motorWall);
      renderCapstoneB();
      if (state.motorWall >= 120) stopAllTimers();
    }, 120);
  });

  // Tab 01 right-column sub-tabs
  document.querySelectorAll("[data-tline-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const tab = btn.dataset.tlineTab;
      state.tlineSubTab = tab;
      document.querySelectorAll("[data-tline-tab]").forEach((b) => {
        const act = b === btn;
        b.classList.toggle("active", act);
        b.setAttribute("aria-selected", act ? "true" : "false");
      });
      ["sliders", "jacobian", "cli"].forEach((k) => {
        const panel = document.getElementById(`tline-panel-${k}`);
        if (panel) panel.classList.toggle("active", k === tab);
      });
    });
  });

  // Tab 01 controls
  document.getElementById("tline-topo-ms").addEventListener("click", () => {
    state.tlineTopo = "microstrip";
    document.getElementById("tline-topo-ms").classList.add("active");
    document.getElementById("tline-topo-gcpw").classList.remove("active");
    updateTLine(true);
  });
  document.getElementById("tline-topo-gcpw").addEventListener("click", () => {
    state.tlineTopo = "gcpw";
    document.getElementById("tline-topo-gcpw").classList.add("active");
    document.getElementById("tline-topo-ms").classList.remove("active");
    updateTLine(true);
  });

  document.getElementById("tline-mode-odd").addEventListener("click", () => {
    state.tlineViewMode = "odd";
    document.getElementById("tline-mode-odd").classList.add("active");
    document.getElementById("tline-mode-even").classList.remove("active");
    updateTLine(false);
  });
  document.getElementById("tline-mode-even").addEventListener("click", () => {
    state.tlineViewMode = "even";
    document.getElementById("tline-mode-even").classList.add("active");
    document.getElementById("tline-mode-odd").classList.remove("active");
    updateTLine(false);
  });

  const bindPair = (idKey, obj, prop, minV, maxV) => {
    const rng = document.getElementById(`rng-${idKey}`);
    const inp = document.getElementById(`inp-${idKey}`);
    rng.addEventListener("input", () => {
      stopAllTimers();
      obj[prop] = Number(rng.value);
      updateTLine(true);
    });
    inp.addEventListener("change", () => {
      stopAllTimers();
      const val = Number(inp.value);
      if (Number.isFinite(val)) {
        obj[prop] = Math.min(maxV, Math.max(minV, val));
        updateTLine(true);
      }
    });
  };

  bindPair("w", state.tlineParams, "w", 20, 600);
  bindPair("s", state.tlineParams, "s", 20, 650);
  bindPair("t", state.tlineParams, "t", 2, 70);
  bindPair("h", state.tlineParams, "h", 30, 400);
  bindPair("eps", state.tlineParams, "eps_r", 2.0, 11.9);
  bindPair("target-zdiff", state.tlineTarget, "zDiff", 60, 135);
  bindPair("target-zcomm", state.tlineTarget, "zComm", 18, 44);

  document.querySelectorAll("[data-tline-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      stopAllTimers();
      const pr = btn.dataset.tlinePreset;
      if (pr === "usb4") {
        state.tlineTarget = { zDiff: 100.0, zComm: 28.0 };
        state.tlineParams = { ...state.tlineParams, h: 100, eps_r: 4.2, t: 18 };
      } else if (pr === "pcie5") {
        state.tlineTarget = { zDiff: 85.0, zComm: 25.0 };
        state.tlineParams = { ...state.tlineParams, h: 95, eps_r: 3.6, t: 18 };
      } else if (pr === "tight") {
        state.tlineTarget = { zDiff: 90.0, zComm: 31.0 };
        state.tlineParams = { ...state.tlineParams, h: 110, eps_r: 4.2, t: 18 };
      }
      updateTLine(true);
    });
  });

  document.getElementById("btn-converge-lbfgs").addEventListener("click", runTLineConvergence);
  document.getElementById("btn-perturb-tline").addEventListener("click", () => {
    stopAllTimers();
    state.tlineParams.w = 245.0;
    state.tlineParams.s = 310.0;
    state.tlineHistory = [];
    renderTLineHistoryTable();
    updateTLine(true);
  });

  // Direct pointer drag on 2D cross-section canvas (drag inner edge -> gap s, outer edge -> width w)
  const fieldCanvas = document.getElementById("canvas-tline-field");
  let dragKind = null;
  fieldCanvas.addEventListener("pointerdown", (ev) => {
    if (!state.tlineLayoutBox) return;
    stopAllTimers();
    const rect = fieldCanvas.getBoundingClientRect();
    const xUm = Math.abs((ev.clientX - rect.left - state.tlineLayoutBox.cx) / state.tlineLayoutBox.scale);
    const innerEdge = 0.5 * state.tlineParams.s;
    const outerEdge = innerEdge + state.tlineParams.w;
    dragKind = Math.abs(xUm - innerEdge) < Math.abs(xUm - outerEdge) ? "s" : "w";
    fieldCanvas.setPointerCapture(ev.pointerId);
  });
  fieldCanvas.addEventListener("pointermove", (ev) => {
    if (!dragKind || !state.tlineLayoutBox) return;
    const rect = fieldCanvas.getBoundingClientRect();
    const xUm = Math.max(12, Math.abs((ev.clientX - rect.left - state.tlineLayoutBox.cx) / state.tlineLayoutBox.scale));
    if (dragKind === "s") {
      state.tlineParams.s = Math.min(550, Math.max(25, Math.round(2.0 * xUm)));
    } else {
      const nw = xUm - 0.5 * state.tlineParams.s;
      state.tlineParams.w = Math.min(500, Math.max(25, Math.round(nw)));
    }
    updateTLine(false);
  });
  const endDrag = () => {
    if (dragKind) {
      dragKind = null;
      updateTLine(true);
    }
  };
  fieldCanvas.addEventListener("pointerup", endDrag);
  fieldCanvas.addEventListener("pointercancel", endDrag);

  document.getElementById("btn-copy-cli").addEventListener("click", async (e) => {
    const btn = e.currentTarget;
    const text = document.getElementById("tline-cli-spec").textContent;
    try {
      await navigator.clipboard.writeText(text);
      btn.textContent = "[ COPIED ]";
      setTimeout(() => {
        btn.textContent = "[ COPY SPEC ]";
      }, 1400);
    } catch {
      btn.textContent = "[ SELECT & COPY ]";
    }
  });

  // Mode 03 filters
  document.querySelectorAll("[data-ledger-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.ledgerFilter = btn.dataset.ledgerFilter;
      document.querySelectorAll("[data-ledger-filter]").forEach((b) =>
        b.classList.toggle("active", b === btn)
      );
      renderMode03();
    });
  });

  // Keyboard shortcuts (1/2/3 modes, Left/Right solve scrubber)
  window.addEventListener("keydown", (ev) => {
    if (ev.target && (ev.target.tagName === "INPUT" || ev.target.tagName === "TEXTAREA")) return;
    if (ev.key === "1") setMode("mode-01");
    else if (ev.key === "2") setMode("mode-02");
    else if (ev.key === "3") setMode("mode-03");
    else if (state.activeMode === "mode-02" && state.capstone === "patch") {
      if (ev.key === "ArrowLeft") {
        ev.preventDefault();
        document.getElementById("patch-step-prev").click();
      } else if (ev.key === "ArrowRight") {
        ev.preventDefault();
        document.getElementById("patch-step-next").click();
      }
    }
  });

  window.addEventListener("resize", () => {
    if (state.activeMode === "mode-01") updateTLine(false);
    else if (state.activeMode === "mode-02") renderRaceMode();
    else if (state.activeMode === "mode-03") renderMode03();
  });
}

function applyUrlHash() {
  const h = (window.location.hash || "").toLowerCase();
  if (h === "#synth" || h === "#mode-01") {
    setMode("mode-01");
  } else if (h === "#ledger" || h === "#palace" || h === "#mode-03") {
    setMode("mode-03");
  } else if (h === "#motor") {
    state.capstone = "motor";
    setMode("mode-02");
  } else if (h === "#race" || h === "#mode-02") {
    state.capstone = "patch";
    setMode("mode-02");
  }
}

async function init() {
  const resp = await fetch("/data/workbench.json?v=__WORKBENCH_HASH__");
  state.wb = await resp.json();
  populateStaticLists();
  renderTLineHistoryTable();
  bindEvents();
  window.addEventListener("hashchange", applyUrlHash);
  if (window.location.hash) {
    applyUrlHash();
  } else {
    updateTLine(true);
  }
}

init();
