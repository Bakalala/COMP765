// E0: replay exactly what the browser does for a model shot on the seed-0 export.
// Search seed rule (app.js planShot): 1000 + shots taken so far, LCG random, cem(model,"latent",latentAt(ball)).
// Run: node trace_shot.mjs   -> writes ../results/gate_browser_trace.json
import { createRequire } from "node:module";
import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

const require = createRequire(import.meta.url);
const golf = require("./golf.js");
const P = require("./planner.js");
const here = (name) => fileURLToPath(new URL(name, import.meta.url));
const window = {};
vm.runInNewContext(readFileSync(here("model_data.js"), "utf8"), { window });
vm.runInNewContext(readFileSync(here("gate_reflected_data.js"), "utf8"), { window });

const MAX_SHOTS = 10;
const r = (v, d = 5) => Number(Number(v).toFixed(d));
const pt = (p) => [r(p[0]), r(p[1])];

function lcg(seed) {
  return () => ((seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 2 ** 32);
}

function sqd(a, b) { let s = 0; for (let i = 0; i < b.length; i++) s += (a[i] - b[i]) ** 2; return s; }
const scoreAt = (model, x, y) => sqd(P.latentAt(model, x, y), model.goal);

function predictedScore(model, x, y, ax, ay) {
  const out = new Float64Array(model.dim);
  P.predict(model, P.latentAt(model, x, y), ax, ay, out);
  return { score: sqd(out, model.goal), forecast: P.decode(model, out) };
}

function modelShot(model, course, x, y, shotsTaken) {
  const random = lcg(1000 + shotsTaken);
  const search = P.cem(model, "latent", P.latentAt(model, x, y), { random });
  const rounds = [];
  let step = search.next();
  while (!step.done) {
    if (step.value.elites) {
      rounds.push({
        round: step.value.iteration, best_score: step.value.bestCost,
        candidate_forecasts: step.value.elites.map(([p]) => pt(p)),
      });
    }
    step = search.next();
  }
  const { actions, imagined } = step.value;
  const [ax, ay] = actions;
  const chosen = predictedScore(model, x, y, ax, ay);
  const sim = golf.simulate(course, x, y, ax, ay, true);
  const forecast = imagined[0];
  return {
    search_seed: 1000 + shotsTaken,
    from: pt([x, y]), goal_score_start: scoreAt(model, x, y),
    action: [r(ax, 4), r(ay, 4)], power: r(Math.hypot(ax, ay), 4),
    angle_deg_up_is_positive: r(-Math.atan2(ay, ax) * 180 / Math.PI, 2),
    rounds,
    chosen_forecast: pt(forecast), predicted_score: chosen.score,
    path: sim.xs.map((v, i) => [r(v), r(sim.ys[i])]),
    stop: pt([sim.x, sim.y]), sunk: sim.sunk,
    miss: sim.sunk ? null : Math.hypot(forecast[0] - sim.x, forecast[1] - sim.y),
    goal_score_stop: scoreAt(model, sim.x, sim.y),
    _end: [sim.x, sim.y],
  };
}

function episode(model, course) {
  const shots = [];
  let [x, y] = course.start;
  for (let n = 0; n < MAX_SHOTS; n++) {
    const shot = modelShot(model, course, x, y, n);
    [x, y] = shot._end;
    delete shot._end;
    shot.shot = n + 1;
    shots.push(shot);
    if (shot.sunk) break;
  }
  return { sunk: shots.at(-1).sunk, strokes: shots.length, shots };
}

function teeGrid(model, course) {
  const [x, y] = course.start;
  const cells = [];
  for (let a = 0; a < 72; a++) {
    for (let p = 1; p <= 10; p++) {
      const angle = (a * 5 * Math.PI) / 180, power = p / 10;
      const ax = power * Math.cos(angle), ay = power * Math.sin(angle);
      const pred = predictedScore(model, x, y, ax, ay);
      const sim = golf.simulate(course, x, y, ax, ay);
      cells.push({
        angle_deg: a * 5, power, predicted_score: pred.score, forecast: pt(pred.forecast),
        actual_stop: pt([sim.x, sim.y]), sunk: sim.sunk, true_outcome_score: scoreAt(model, sim.x, sim.y),
      });
    }
  }
  return cells;
}

function spearman(a, b) {
  const rank = (v) => { const o = v.map((_, i) => i).sort((i, j) => v[i] - v[j]); const k = Array(v.length); o.forEach((i, n) => { k[i] = n; }); return k; };
  const ra = rank(a), rb = rank(b), n = a.length, m = (n - 1) / 2;
  let c = 0, va = 0, vb = 0;
  for (let i = 0; i < n; i++) { c += (ra[i] - m) * (rb[i] - m); va += (ra[i] - m) ** 2; vb += (rb[i] - m) ** 2; }
  return c / Math.sqrt(va * vb);
}

// Original-layout positions; the flipped board uses the same positions mirrored in y.
const REFERENCE = {
  tee: [0.15, 0.5], against_wall_cup_height: [0.45, 0.5], upper_left: [0.3, 0.15],
  in_gap: [0.5, 0.2], just_through_gap: [0.6, 0.2], right_of_wall_cup_height: [0.55, 0.5],
  beside_cup: [0.8, 0.5], cup: [0.85, 0.5],
};

function board(name, model, course, flipY) {
  const grid = teeGrid(model, course);
  const best = [...grid].sort((a, b) => a.predicted_score - b.predicted_score).slice(0, 6);
  return {
    layout: name,
    figure: {
      start: course.start, hole: course.hole, hole_radius: golf.HOLE_RADIUS,
      walls: course.walls, borders: course.solid.slice(0, 4),
    },
    reference_scores: Object.fromEntries(Object.entries(REFERENCE).map(([k, [x, y0]]) => { const y = flipY ? r(1 - y0) : y0; return [k, { pos: [x, y], score: scoreAt(model, x, y) }]; })),
    episode: episode(model, course),
    tee_grid: {
      description: "72 angles (0..355 deg, y down, so 270 is up) x 10 powers (0.1..1.0) from the tee",
      spearman_predicted_vs_true: spearman(grid.map((c) => c.predicted_score), grid.map((c) => c.true_outcome_score)),
      best_six_by_predicted_score: best, cells: grid,
    },
  };
}

const entries = window.PUTT_MODEL.courses;
const original = await P.unpack(entries.gate);
const flipped = await P.unpack({ ...window.PUTT_GATE_REFLECTED, predictor: entries.gate.predictor });
const out = {
  note: "Node replay of the browser model shot, seed-0 export. Search seed = 1000 + shots taken. Scores are squared embedding distance to the cached cup embedding.",
  original_gate: board("gate", original, golf.COURSES.gate, false),
  flipped_gate: board("gate_reflected", flipped, golf.COURSES.gate_reflected, true),
};
writeFileSync(here("../results/gate_browser_trace.json"), JSON.stringify(out));
for (const key of ["original_gate", "flipped_gate"]) {
  const b = out[key];
  console.log(key, b.episode.sunk ? `sunk in ${b.episode.strokes}` : `not sunk in ${b.episode.strokes}`, `spearman ${b.tee_grid.spearman_predicted_vs_true.toFixed(3)}`);
  for (const s of b.episode.shots) {
    console.log(` #${s.shot} from ${s.from} action ${s.action} fc ${s.chosen_forecast} stop ${s.stop} score ${s.goal_score_start.toFixed(2)}->${s.predicted_score.toFixed(2)} stop-score ${s.goal_score_stop.toFixed(2)} miss ${s.miss?.toFixed(4)}`);
  }
  console.log(" refs", Object.entries(b.reference_scores).map(([k, v]) => `${k}=${v.score.toFixed(1)}`).join(" "));
}
