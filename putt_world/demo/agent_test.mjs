// Plays full episodes with the exact planner the page uses, to confirm the agent sinks.
// Run: node agent_test.mjs (after export_demo.py).
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import vm from "node:vm";
import assert from "node:assert/strict";

const require = createRequire(import.meta.url);
const golf = require("./golf.js");
const planner = require("./planner.js");
const window = {};
vm.runInNewContext(readFileSync(fileURLToPath(new URL("model_data.js", import.meta.url)), "utf8"), { window });

// Kept small so the whole run stays under the 30 s budget (one CEM search is about 1 s in Node).
// Episodes per [latent, graph] mode, from the tee, seeded search (1000 + episode), so the printout
// repeats. Pocket is skipped here: it is slow and unfinished by design; evaluate.py covers it.
const EPISODES = { open: [1, 1], gate: [2, 1], slalom: [1, 1] }, MAX_SHOTS = 6, BUDGET_S = 30;
const began = performance.now();
const lcg = (seed) => () => ((seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 2 ** 32);
console.log(`Agent test: tee starts, up to ${MAX_SHOTS} shots, seeded search (pocket skipped).`);
for (const [name, entry] of Object.entries(window.PUTT_MODEL.courses)) {
  if (!EPISODES[name]) continue;
  const model = await planner.unpack(entry);
  const course = golf.COURSES[name];
  for (const [m, mode] of ["latent", "graph"].entries()) {
    const episodes = EPISODES[name][m];
    let sunk = 0, shots = 0;
    for (let episode = 0; episode < episodes; episode++) {
      let [x, y] = course.start;
      const random = lcg(1000 + episode);
      for (let shot = 1; shot <= MAX_SHOTS; shot++) {
        const search = planner.cem(model, mode, planner.latentAt(model, x, y), { shown: 0, random });
        let step = search.next();
        while (!step.done) step = search.next();
        const [ax, ay] = step.value.actions;
        const result = golf.simulate(course, x, y, ax, ay);
        x = result.x; y = result.y;
        if (result.sunk) { sunk++; shots += shot; break; }
      }
    }
    if (name === "gate") assert.equal(sunk, episodes, `gate ${mode} should sink every tee episode`);
    console.log(name.padEnd(8), mode.padEnd(7), `sunk ${sunk}/${episodes}`, sunk ? `mean shots ${(shots / sunk).toFixed(1)}` : "");
  }
}
const seconds = (performance.now() - began) / 1000;
console.log(`done in ${seconds.toFixed(1)} s (budget ${BUDGET_S} s)`);
if (seconds > BUDGET_S) { console.error("FAIL: over time budget"); process.exit(1); }
