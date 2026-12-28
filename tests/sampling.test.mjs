// The settings of web/sampling.js, without a browser. Run: node --test tests/sampling.test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const source = readFileSync(new URL("../web/sampling.js", import.meta.url), "utf8").replace(/^export /gm, "");
const { offered, settled } = new Function(`${source}; return { offered, settled };`)();
const TURBO = [8, 1, "euler", "simple"], SLOW = [20, 1, "euler", "simple"], MINE = [9, 1, "euler", "beta"];
const edit = (kept, turbo, now, found = "qwen") => settled(kept, { flow: "edit", found, turbo, now });

test("in EDIT the switch always writes the same two settings with Qwen", () => {
  const kept = { malaombraWithTurbo: true, malaombraSampling: [30, 1, "euler", "simple"] }; // saved by an older panel
  assert.deepEqual(edit(kept, false, MINE), SLOW);
  assert.deepEqual(edit(kept, true, MINE), TURBO);
  assert.deepEqual(edit(kept, false, TURBO), SLOW);
});

test("only a few samplers and schedulers are offered, and one that a workflow already has stays", () => {
  const all = ["simple", "sgm_uniform", "karras", "beta", "normal"];
  assert.deepEqual(offered("scheduler", all, "beta"), ["simple", "beta"]);
  assert.deepEqual(offered("scheduler", all, "karras"), ["simple", "karras", "beta"]);
  const samplers = ["euler", "euler_cfg_pp", "euler_ancestral", "heun", "cfgpp_ud10_ab", "uni_pc"];
  assert.deepEqual(offered("sampler_name", samplers, "euler"), ["euler", "euler_ancestral", "cfgpp_ud10_ab"]);
  assert.deepEqual(offered("sampler_name", samplers, "heun"), ["euler", "euler_ancestral", "heun", "cfgpp_ud10_ab"]);
  assert.deepEqual(offered("steps", [1, 2], 1), [1, 2]);
});

test("fields changed by hand stay while nothing is switched", () => {
  assert.equal(edit({ malaombraWithTurbo: true }, true, MINE), null);
  assert.equal(edit({}, false, MINE), null);
});

test("H3 Image has its own settings, and Qwen finds again the ones it had", () => {
  const kept = { malaombraWithTurbo: true };
  assert.deepEqual(edit(kept, true, MINE, "h3_image"), [6, 1, "euler", "simple"]);
  assert.deepEqual(edit(kept, true, [7, 1, "euler", "simple"]), MINE);
  assert.deepEqual(edit(kept, true, MINE, "h3_image"), [7, 1, "euler", "simple"]);
  assert.deepEqual(edit(kept, false, MINE), SLOW);
});

test("GENERATE keeps its settings, and yours come back without turbo", () => {
  const kept = {}, generate = (turbo, now, found) => settled(kept, { flow: "generate", found, turbo, now });
  assert.deepEqual(generate(true, MINE, "krea"), [4, 1, "euler", "beta"]);
  assert.deepEqual(generate(false, [4, 1, "euler", "beta"], "krea"), MINE);
  assert.deepEqual(generate(false, MINE, "qwen"), [30, 1, "euler", "simple"]);
  assert.deepEqual(generate(true, MINE, "qwen"), [6, 1, "euler", "simple"]);
});
