// What web/presets.js keeps of a preset, without a browser. Run: node --test tests/presets.test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const source = readFileSync(new URL("../web/presets.js", import.meta.url), "utf8").replace(/^import .*$/gm, "").replace(/^export /gm, "");
let model = "qwen", kept = {};
const { learnTexts, readPresets, presets, beginsLike, savedFields, changedPreset, remaining } = new Function("app", "ask", "setValue", "value", "widget", "modelOf", "ICONS", "rowButtons",
  `${source}; return { learnTexts, readPresets, presets, beginsLike, savedFields, changedPreset, remaining };`)({}, async () => ({ presets: kept }), null, null, null, () => model, {}, null);
const CLOSE = "Create one close-up studio portrait of the person", SWAP = "head_swap: start with <image1>", H3_SWAP = "The head of the person in <image2>";
learnTexts({ qwen: { none: "", close: CLOSE, swap: SWAP }, h3_image: { none: "", close: CLOSE, swap: H3_SWAP } });
const fields = { shape: "9:16 portrait", size: "1536 px", width: 864, height: 1536, batch: 1, denoise: 1 };

test("models with the same text keep having one, the others have their own", () => {
  assert.deepEqual(changedPreset("close", "qwen", "Mine", fields, fields), { texts: { qwen: "Mine", h3_image: "Mine" }, fields: {} });
  assert.deepEqual(changedPreset("swap", "h3_image", "Mine", fields, fields).texts, { h3_image: "Mine" });
  assert.deepEqual(changedPreset("close", "qwen", CLOSE, fields, fields).texts, {});
});
test("only the fields that were changed are kept, and the pixels only when they are the shape", () => {
  assert.deepEqual(changedPreset("close", "qwen", CLOSE, fields, { ...fields, size: "1024 px", width: 576, height: 1024, denoise: 0.9 }).fields, { size: "1024 px", denoise: 0.9 });
  assert.deepEqual(changedPreset("close", "qwen", CLOSE, fields, { ...fields, shape: "width × height", width: 700 }).fields, { shape: "width × height", width: 700 });
});
test("what was saved counts, and an empty text brings back the original", async () => {
  kept = { close: { texts: { qwen: "Mine", h3_image: "Mine" }, fields: { denoise: 0.9 } }, swap: { texts: { h3_image: "Other" } } };
  await readPresets();
  assert.equal(presets().close, "Mine");
  assert.equal(presets().swap, SWAP);
  model = "h3_image";
  assert.equal(presets().swap, "Other");
  assert.deepEqual(savedFields("close"), { denoise: 0.9 });
  assert.ok(beginsLike("Mine, on a wall", "close") && beginsLike(`${CLOSE} and more`, "close") && !beginsLike("A red hat", "close"));
  assert.deepEqual(changedPreset("close", "h3_image", "Mine 2", fields, { ...fields, batch: 3 }), { texts: { qwen: "Mine 2", h3_image: "Mine 2" }, fields: { denoise: 0.9, batch: 3 } });
  assert.deepEqual(changedPreset("close", "h3_image", "", fields, fields), { texts: {}, fields: {} });
});
test("a preset that was removed is no longer in the list", async () => {
  kept = { close: { removed: true }, swap: { fields: { denoise: 0.9 } } };
  await readPresets();
  assert.deepEqual(remaining(["none", "close", "swap"]), ["none", "swap"]);
  assert.equal(savedFields("close"), undefined);
});
