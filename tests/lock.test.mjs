// What the padlock of a group closes, without a browser. Run: node --test tests/lock.test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const source = readFileSync(new URL("../web/lock.js", import.meta.url), "utf8").replace(/^import .*$/gm, "").replace(/^export /gm, "");
const { onPadlock, lockGroup } = new Function("app", `${source}; return { onPadlock, lockGroup };`)({ registerExtension() {} });
const thing = (extra = {}) => ({ pinned: false, pin(on) { this.pinned = on; }, ...extra });
const box = (...children) => thing({ pos: [100, 200], size: [400, 300], children: new Set(children), looked: 0, recomputeInsideNodes() { this.looked += 1; } });

test("only the top right corner is the padlock", () => {
  for (const [at, is] of [[[499, 201], true], [[471, 229], true], [[469, 210], false], [[499, 231], false], [[501, 210], false], [[499, 199], false]]) assert.equal(onPadlock(box(), at), is, String(at));
});
test("a group is closed with its nodes and the groups inside, and opened with them", () => {
  const near = thing(), far = thing(), link = {}, inner = box(far), outer = box(near, inner, link), other = thing();
  inner.children.add(outer); // whatever happens it ends
  lockGroup(outer);
  assert.deepEqual([outer, inner, near, far, other].map((one) => one.pinned), [true, true, true, true, false]);
  assert.ok(outer.looked && inner.looked); // what is inside is looked at now, not when the group was last moved
  lockGroup(inner);
  assert.deepEqual([outer.pinned, near.pinned, inner.pinned, far.pinned].slice(2), [false, false]);
});
