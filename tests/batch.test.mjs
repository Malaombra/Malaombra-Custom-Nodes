import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

const source = (await readFile(new URL("../web/batch.js", import.meta.url), "utf8")).replace(/^import .*$/gm, "");
const { jobFor, wordsOf } = await import(`data:text/javascript,${encodeURIComponent(`const copy=(data)=>JSON.parse(JSON.stringify(data)),lasting=(s)=>s+" s",usual=(t)=>t[0];${source}`)}`);

test("the job of a picture has its own request and size, and only the steps it needs", () => {
  const job = { 1: { class_type: "MalaombraImageStudio", inputs: { request: "old" } }, "5:2": { class_type: "MalaombraEnlargeSize", inputs: { image: ["1", 2], upscale: "× 2", up_to: "2K" } },
    "8:2": { class_type: "MalaombraEnlargeSize", inputs: { upscale: "× 2" } }, 9: { class_type: "MalaombraBatchEnlarge", inputs: { image: ["5:2", 0], request: "" } } };
  const made = jobFor(job, { bench: 1, maker: 5, node: 9, id: "b", at: 3, factor: "× 4", to: "4K" });
  assert.deepEqual(Object.keys(made).sort(), ["1", "5:2", "9"]);
  assert.deepEqual(JSON.parse(made[1].inputs.request), { flow: "upscale", batch: { batch: "b", at: 3 } });
  assert.deepEqual([made["5:2"].inputs.upscale, made["5:2"].inputs.up_to], ["× 4", "4K"]);
  assert.deepEqual(JSON.parse(made[9].inputs.request), { batch: "b", at: 3 });
  assert.equal(job[1].inputs.request, "old");
  assert.throws(() => jobFor(job, { bench: 1, maker: 7, node: 9 }), /not complete/);
});

test("the words of a batch", () => {
  const now = { id: "b", to: "2K (2048 px)", total: 5, done: 2, waiting: 3, stopped: false, skipped: 1, unread: 0, times: [10] };
  assert.deepEqual(wordsOf(now), { kind: "work", text: "2 of 5 · about 30 s to go · 1 skipped, already 2K" });
  assert.deepEqual(wordsOf({ ...now, waiting: 0 }), { kind: "bad", text: "2 of 5 · 3 did not work · 1 skipped, already 2K" });
  assert.deepEqual(wordsOf({ ...now, waiting: 0, stopped: true }), { kind: "", text: "2 of 5 · stopped · 1 skipped, already 2K" });
  assert.deepEqual(wordsOf({ ...now, waiting: 0, done: 5 }), { kind: "", text: "5 of 5 · done · 1 skipped, already 2K" });
  assert.deepEqual(wordsOf({}), { text: "" });
});
