// The rules of web/grid_plan.js, without a browser. Run: node --test tests/grid.test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const source = readFileSync(new URL("../web/grid_plan.js", import.meta.url), "utf8").replace(/^export /gm, "");
const { cells, chosen, closer, lasting, moved, namesOf, numbers, sidesOf, usual } = new Function(`${source}; return { cells, chosen, closer, lasting, moved, namesOf, numbers, sidesOf, usual };`)();

test("the numbers of a side are read as they are written", () => {
  assert.deepEqual(numbers("8, 12; 20 8 x", { min: 1, max: 15 }), [8, 12]);
  assert.deepEqual(numbers("6 6.5", { whole: true }), [6]);
  assert.deepEqual(numbers("0.9,.95"), [0.9, 0.95]);
  assert.deepEqual(numbers(""), []);
});

test("the marked names are copied as they are written in the lists, all of them without marks", () => {
  const made = { columns: { field: "scheduler", label: "scheduler", values: ["simple", "beta"] }, rows: { field: "sampler_name", label: "sampler", values: ["euler", "dpmpp_2m", "lcm"] } };
  assert.equal(namesOf(made, new Set(["rows 2", "rows 0"])), "sampler: euler, lcm");
  assert.equal(namesOf(made, new Set(["columns 1", "rows 1"])), "scheduler: beta\nsampler: dpmpp_2m");
  assert.equal(namesOf(made, new Set()), "scheduler: simple, beta\nsampler: euler, dpmpp_2m, lcm");
  assert.equal(namesOf({ columns: { field: "turbo", label: "turbo", values: [true, false] }, rows: { field: "", label: "", values: [""] } }, new Set()), "turbo: on, off");
});

test("a field that does not count now is not tried", () => {
  assert.deepEqual(sidesOf({ columns: "scheduler", rows: "turbo" }, ["turbo"]), { columns: "scheduler", rows: "" });
  assert.deepEqual(sidesOf({ columns: "cfg", rows: "steps" }, ["cfg", "turbo"]), { columns: "", rows: "steps" });
  assert.deepEqual(sidesOf({ columns: "seed", rows: "seed" }, []), { columns: "seed", rows: "" });
});

test("a list has all its values until some are chosen, and keeps its order", () => {
  assert.deepEqual(chosen(["a", "b", "c"], null), ["a", "b", "c"]);
  assert.deepEqual(chosen(["a", "b", "c"], ["c", "a", "gone"]), ["a", "c"]);
  assert.deepEqual(chosen(["a"], []), []);
});

test("each cell has the values of its column and its row", () => {
  const columns = { field: "scheduler", values: ["simple", "beta"] }, rows = { field: "steps", values: [8, 20] };
  assert.deepEqual(cells(columns, rows)[1], { column: 1, row: 0, values: { steps: 8, scheduler: "beta" } });
  assert.equal(cells(columns, rows).length, 4);
  assert.deepEqual(cells(columns, { field: "", values: [""] }).map((one) => one.values), [{ scheduler: "simple" }, { scheduler: "beta" }]);
});

test("the lens keeps the point under the mouse, and never leaves the picture", () => {
  const near = closer({ zoom: 1, x: 0, y: 0 }, 2, 0.5, 0.25);
  assert.deepEqual(near, { zoom: 2, x: -0.5, y: -0.25 });
  assert.deepEqual(closer(near, 0.1, 0.9, 0.9), { zoom: 1, x: 0, y: 0 });
  assert.deepEqual(moved(near, 5, -5), { zoom: 2, x: 0, y: -1 });
});

test("the time to go is in words", () => {
  assert.deepEqual([usual([9, 1, 2, undefined]), usual([])], [2, null]);
  assert.deepEqual([lasting(40), lasting(600), lasting(7200)], ["40 s", "10 min", "2.0 h"]);
});
