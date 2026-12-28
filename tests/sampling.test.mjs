// The settings of web/sampling.js, without a browser. Run: node --test tests/sampling.test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const source = readFileSync(new URL("../web/sampling.js", import.meta.url), "utf8").replace(/^export /gm, "");
const { settled } = new Function(`${source}; return { settled };`)();
const TURBO = [8, 1, "euler", "simple"], SLOW = [20, 1, "euler", "simple"], MINE = [9, 1, "euler", "beta"];
const edit = (kept, turbo, now, found = "qwen") => settled(kept, { flow: "edit", found, turbo, now });

test("in EDIT the switch always writes the same two settings with Qwen", () => {
  const kept = { malaombraWithTurbo: true, malaombraSampling: [30, 1, "euler", "simple"] }; // saved by an older panel
  assert.deepEqual(edit(kept, false, MINE), SLOW);
  assert.deepEqual(edit(kept, true, MINE), TURBO);
  assert.deepEqual(edit(kept, false, TURBO), SLOW);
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
