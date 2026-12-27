// The prompt templates of web/template.js, without a browser. Run: node --test tests/template.test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const source = readFileSync(new URL("../web/template.js", import.meta.url), "utf8").replace(/^import .*$/gm, "").replace(/^export /gm, "");
const make = new Function("modelOf", "value", "setValue", "widget", "el", "overCanvas", `${source}; return { templateOf, followModel };`);
let model, prompt;
const { templateOf, followModel } = make(() => model, () => prompt, (_, __, next) => { prompt = next; });
const names = (text) => [...text.matchAll(/<image\d>/g)].join(" ");

test("the pictures have the numbers of the selection", () => {
  model = "qwen";
  assert.equal(names(templateOf("edit", 2, 1)), "<image1>");
  model = "h3_image";
  assert.equal(names(templateOf("edit", 2, 1)), "<image2> <image1> <image2>");
  assert.equal(names(templateOf("edit", 1, 3)), "<image1> <image3> <image1>");
  assert.equal(names(templateOf("edit")), "<image1> <image1> <image1>");
});
test("a template that nobody changed becomes the one of the new model", async () => {
  model = "qwen";
  prompt = templateOf("edit", 2, 1);
  model = "h3_image";
  followModel({}, "edit", () => templateOf("edit", 2, 1));
  await null;
  assert.equal(prompt, templateOf("edit", 2, 1));
  assert.ok(prompt.includes("<Subject 1>"));
});
test("what the user wrote stays", async () => {
  for (const mine of ["A red hat", `${templateOf("edit")} And a hat.`, ""]) {
    prompt = mine;
    for (model of ["qwen", "h3_image", undefined]) {
      followModel({}, "edit", () => "lost", { qwen: { swap: "Old words." }, h3_image: { swap: "New words." } });
      await null;
      assert.equal(prompt, mine);
    }
  }
});
test("a preset follows the model with what was added to it", async () => {
  prompt = "Old words. Keep the hat.";
  model = "h3_image";
  followModel({}, "edit", () => "lost", { qwen: { swap: "Old words.", same: "" }, h3_image: { swap: "New words.", same: "" } });
  await null;
  assert.equal(prompt, "New words. Keep the hat.");
});
