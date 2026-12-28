// The rules of web/again.js, without a browser. Run: node --test tests/again.test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const source = readFileSync(new URL("../web/again.js", import.meta.url), "utf8").replace(/^export /gm, "");
const { again } = new Function(`${source}; return { again };`)();
const step = (class_type, inputs = {}) => ({ class_type, inputs });

test("the steps that make the picture run again, not the models and the texts, and not the other flows", () => {
  const job = {
    1: step("CheckpointLoaderSimple", { name: "a" }), 2: step("CLIPTextEncode", { clip: ["1", 1], text: "x" }),
    "9:3": step("KSampler", { model: ["1", 0], positive: ["2", 0], seed: 5, steps: 8 }), "9:4": step("VAEDecode", { samples: ["9:3", 0], vae: ["1", 2] }),
    10: step("MalaombraStudioResult", { image: ["9:4", 0] }), 11: step("KSampler", { seed: 5 }), 12: step("MalaombraStudioResult", { image: ["11", 0] }),
  };
  assert.equal(again(job, [10], "now"), 1);
  assert.deepEqual(Object.entries(job).filter(([, one]) => "again" in one.inputs).map(([id]) => id), ["9:3"]);
  assert.equal(job["9:3"].inputs.again, "now");
});

test("a seed that comes from another node counts too, and so do the steps without a seed", () => {
  const job = {
    1: step("LoadImage"), 2: step("MalaombraFreeMemory", { image: ["1", 0] }), 3: step("SeedVR2VideoUpscaler", { image: ["2", 0], seed: ["7", 0] }), 7: step("PrimitiveInt", { value: 3 }),
    4: step("MalaombraRtxEnlarge", { image: ["1", 0] }), 5: step("MalaombraEnlargeMethod", { faithful: ["3", 0], sharp: ["4", 0] }),
  };
  assert.equal(again(job, ["5"], 1), 3);
  assert.equal("again" in job[1].inputs || "again" in job[7].inputs, false);
});

test("a job without that flow, or with a ring in it, does not stop anything", () => {
  assert.equal(again({}, [3], 1), 0);
  assert.equal(again({ 1: step("A", { x: ["2", 0] }), 2: step("KSampler", { seed: 1, y: ["1", 0] }) }, [1], 1), 1);
});
