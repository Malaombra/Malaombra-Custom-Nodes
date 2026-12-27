// The rows of web/loras.js, without a browser. Run: node --test tests/loras.test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const source = readFileSync(new URL("../web/loras.js", import.meta.url), "utf8").replace(/^import .*$/gm, "").replace(/^export /gm, "");
const { found, changed, matches } = new Function(`${source}; return { found, changed, matches };`)();
const files = [{ name: "a/one.safetensors", mark: "1" }, { name: "b/two.safetensors", mark: "2", words: "red coat" }];

test("a LoRA has a row only while something of it was touched", () => {
  let rows = changed([], files[0], { enabled: true });
  assert.deepEqual(rows, [{ strength: 1, enabled: true, name: "a/one.safetensors", mark: "1" }]);
  rows = changed(changed(rows, files[1], { strength: 0.5 }), files[0], { enabled: false });
  assert.deepEqual(rows, [{ strength: 0.5, enabled: false, name: "b/two.safetensors", mark: "2" }]);
  assert.equal(changed(rows, files[1], { enabled: true })[0].strength, 0.5);
  assert.deepEqual(changed(rows, files[1], { strength: 1 }), []);
});
test("a file that was renamed or moved is found again", () => {
  const row = (name, mark) => ({ name, mark, strength: 1, enabled: true });
  assert.equal(found([row("a/old name.safetensors", "1")], files)[0].name, files[0].name);
  assert.equal(found([row("z\\two.safetensors")], files)[0].name, files[1].name);
  assert.equal(found([row("gone.safetensors", "9")], files)[0].name, "gone.safetensors");
  const same = [row(files[0].name, "9")];
  assert.equal(found(same, files)[0], same[0]);
});
test("the search reads the name, the folder and the trigger words", () => {
  const which = (text) => files.filter((file) => matches(file, text)).map((file) => file.mark);
  assert.deepEqual([which(""), which("RED two"), which("b/"), which("one red")], [["1", "2"], ["2"], ["2"], []]);
});
