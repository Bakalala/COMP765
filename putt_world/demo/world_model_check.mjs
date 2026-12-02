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
