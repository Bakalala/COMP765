// Reproduce the browser export's landing and Gate planning checks with Node.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import vm from "node:vm";
import golf from "./golf.js";
import planner from "./planner.js";

const window = {};
vm.runInNewContext(readFileSync(new URL("./model_data.js", import.meta.url), "utf8"), { window });
const entries = window.PUTT_MODEL.courses;
const nShots = 256, budget = 10;

function seededRandom(seed) {
  return () => {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    return seed / 2 ** 32;
  };
}

function median(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

function percent(n) {
  return `${(100 * n).toFixed(1)}%`;
}

function landingCheck(course, model) {
  const random = seededRandom(765);
  const learned = [], stationary = [];
  while (learned.length < nShots) {
    const x = random(), y = random();
    if (!golf.isFree(course, x, y)) continue;
    const angle = 2 * Math.PI * random(), power = Math.sqrt(random());
    const ax = power * Math.cos(angle), ay = power * Math.sin(angle);
    const [px, py] = planner.predictLanding(model, x, y, ax, ay);
    const actual = golf.simulate(course, x, y, ax, ay);
    learned.push(Math.hypot(px - actual.x, py - actual.y));
    stationary.push(Math.hypot(x - actual.x, y - actual.y));
  }
  const result = { learned: median(learned), stationary: median(stationary) };
  console.log(`${course.name}: median landing miss on ${nShots} shots: `
    + `${percent(result.learned)} learned vs ${percent(result.stationary)} stays put`);
  assert.ok(result.learned < result.stationary, `${course.name}: learned predictor should beat persistence`);
}

function aim(course, x, y) {
  const dx = course.hole[0] - x, dy = course.hole[1] - y;
  const distance = Math.hypot(dx, dy);
  const power = Math.min(Math.sqrt(2 * golf.FRICTION * distance) / golf.MAX_SPEED, 1);
  return [power * dx / Math.max(distance, 1e-9), power * dy / Math.max(distance, 1e-9)];
}

function play(course, start, choose, observe) {
  let [x, y] = start;
  for (let shot = 1; shot <= budget; shot++) {
    const [ax, ay] = choose(x, y, shot);
    const result = golf.simulate(course, x, y, ax, ay);
    observe?.(result, shot);
    if (result.sunk) return true;
    x = result.x;
    y = result.y;
  }
  return false;
}

function gateCheck(course, model) {
  const randomStart = seededRandom(695);
  const starts = [course.start];
  // Draw on the left of the barrier with the direct line to the hole blocked.
  while (starts.length < 12) {
    const x = 0.06 + 0.4 * randomStart(), y = 0.28 + 0.66 * randomStart();
    if (golf.isFree(course, x, y)) starts.push([x, y]);
  }
  let sunkModel = 0, sunkAim = 0;
  for (const [episode, start] of starts.entries()) {
    const random = seededRandom(1000 + episode);
    let firstPlan;
    sunkModel += Number(play(course, start, (x, y, shot) => {
      const latent = planner.latentAt(model, x, y);
      const search = planner.cem(model, "latent", latent, { shown: 0, random });
      let step = search.next();
      while (!step.done) step = search.next();
      const { actions, imagined } = step.value;
      if (episode === 0 && shot === 1) firstPlan = { actions, predicted: imagined[0] };
      return actions;
    }, (actual, shot) => {
      if (episode === 0 && shot === 1) {
        const coords = (values) => Array.from(values, (v) => Number(v.toFixed(4)));
        console.log(JSON.stringify({
          gateTee: coords(start), action: coords(firstPlan.actions),
          predicted: coords(firstPlan.predicted), actual: coords([actual.x, actual.y]),
        }));
      }
    }));
    sunkAim += Number(play(course, start, (x, y) => aim(course, x, y)));
  }
  console.log(`Gate in ${budget} shots: learned planner ${sunkModel}/${starts.length}, direct aim ${sunkAim}/${starts.length}`);
  assert.ok(sunkModel > sunkAim, "the exported Gate planner should beat direct aim on these starts");
}

for (const name of ["gate", "slalom", "pocket"]) {
  assert.ok(entries[name], `missing browser model for ${name}`);
  const model = await planner.unpack(entries[name]);
  const course = golf.COURSES[name];
  landingCheck(course, model);
  if (name === "gate") gateCheck(course, model);
}

vm.runInNewContext(readFileSync(new URL("./gate_reflected_data.js", import.meta.url), "utf8"), { window });
const reflected = window.PUTT_GATE_REFLECTED;
assert.ok(reflected, "missing reflected Gate image encodings");
assert.notEqual(reflected.latents.q, entries.gate.latents.q, "the two layouts must have different encodings");
const course = golf.COURSES.gate_reflected;
const { grid } = reflected;
const mask = Array.from({ length: grid * grid }, (_, cell) =>
  Number(golf.isFree(course, (cell % grid + 0.5) / grid, (Math.floor(cell / grid) + 0.5) / grid)));
assert.deepEqual(Array.from(reflected.free), mask, "reflected image cache must match the simulated layout");
const model = await planner.unpack({ ...reflected, predictor: entries.gate.predictor });
const search = planner.cem(model, "latent", planner.latentAt(model, ...course.start),
  { shown: 0, random: seededRandom(1000) });
let step = search.next();
while (!step.done) step = search.next();
const { actions, imagined } = step.value;
const actual = golf.simulate(course, ...course.start, ...actions);
assert.ok([...actions, ...imagined[0], actual.x, actual.y].every(Number.isFinite));
console.log("Flipped Gate: the original Gate predictor plans with the reflected observation and goal cache.");

// E0 trace: the browser's three-shot Original Gate episode and first Flipped Gate shot, to 1e-4.
const close = (got, want, label) => assert.ok(Math.abs(got - want) < 1e-4, `${label}: ${got} vs ${want}`);
function traceShot(model, course, x, y, shotsTaken) {
  const random = seededRandom(1000 + shotsTaken); // same rule as app.js planShot
  const search = planner.cem(model, "latent", planner.latentAt(model, x, y), { random });
  let step = search.next();
  while (!step.done) step = search.next();
  const { actions, imagined } = step.value;
  const out = new Float64Array(model.dim);
  planner.predict(model, planner.latentAt(model, x, y), actions[0], actions[1], out);
  let predicted = 0;
  for (let d = 0; d < out.length; d++) predicted += (out[d] - model.goal[d]) ** 2;
  const start = planner.latentAt(model, x, y);
  let startScore = 0;
  for (let d = 0; d < start.length; d++) startScore += (start[d] - model.goal[d]) ** 2;
  const result = golf.simulate(course, x, y, actions[0], actions[1]);
  return { action: [...actions], forecast: imagined[0], predicted, startScore, result };
}
const want = [
  { action: [0.4482, -0.8939], forecast: [0.5104, 0.2188], stop: [0.5072, 0.2065], startScore: 53.66, predicted: 19.95 },
  { action: [0.3469, -0.9155], forecast: [0.7188, 0.4271], stop: [0.7594, 0.4501], startScore: 24.32, predicted: 0.80 },
  { action: [0.6459, 0.1304], forecast: [0.8229, 0.4896], stop: [0.85, 0.5], startScore: 1.06, predicted: 0.12 },
];
const gateModel = await planner.unpack(entries.gate);
let [bx, by] = golf.COURSES.gate.start;
want.forEach((w, i) => {
  const t = traceShot(gateModel, golf.COURSES.gate, bx, by, i);
  // Reference values are rounded to 4 decimals (scores to 2), so allow that rounding on top of 1e-4.
  t.action.forEach((v, k) => close(v, w.action[k], `Original shot ${i + 1} action`));
  t.forecast.forEach((v, k) => close(v, w.forecast[k], `Original shot ${i + 1} forecast`));
  [t.result.x, t.result.y].forEach((v, k) => close(v, w.stop[k], `Original shot ${i + 1} stop`));
  assert.ok(Math.abs(t.startScore - w.startScore) < 0.005 && Math.abs(t.predicted - w.predicted) < 0.005,
    `Original shot ${i + 1} scores ${t.startScore.toFixed(3)} / ${t.predicted.toFixed(3)}`);
  assert.equal(t.result.sunk, i === 2, `Original shot ${i + 1} sunk`);
  bx = t.result.x; by = t.result.y;
});
console.log("Original Gate trace: 3 shots, sunk on shot 3 (matches the browser export).");
const flippedModel = await planner.unpack({ ...reflected, predictor: entries.gate.predictor });
const f = traceShot(flippedModel, golf.COURSES.gate_reflected, ...golf.COURSES.gate_reflected.start, 0);
[[f.action, [0.4399, -0.898], "action"], [f.forecast, [0.4479, 0.1979], "forecast"],
  [[f.result.x, f.result.y], [0.4404, 0.2636], "stop"]].forEach(([got, exp, label]) =>
  got.forEach((v, k) => close(v, exp[k], `Flipped shot 1 ${label}`)));
assert.ok(Math.abs(f.startScore - 52.37) < 0.005 && Math.abs(f.predicted - 21.71) < 0.005, "Flipped shot 1 scores");
console.log("Flipped Gate trace: shot 1 matches.");
