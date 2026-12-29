import test from "node:test";
import assert from "node:assert/strict";
import { readFile, readdir } from "node:fs/promises";

const web = new URL("../web/", import.meta.url);
const source = (name) => readFile(new URL(name, web), "utf8");

/** The names that a file gives to the others. */
const exported = (text) => new Set([
  ...[...text.matchAll(/^export\s+(?:async\s+)?(?:const|let|function\*?|class)\s+([\w$]+)/gm)].map((found) => found[1]),
  ...[...text.matchAll(/^export\s*\{([^}]*)\}/gm)].flatMap((found) => found[1].split(",").map((name) => name.trim().split(/\s+as\s+/).pop())),
]);

test("every name that a file takes from another one is there: or the browser drops the file, and its nodes lose their panels", async () => {
  const files = (await readdir(web)).filter((name) => name.endsWith(".js"));
  const missing = [];
  let seen = 0;
  for (const file of files) {
    for (const [, names, from] of (await source(file)).matchAll(/import\s*\{([^}]*)\}\s*from\s*"\.\/([^"]+)"/g)) {
      const given = exported(await source(from));
      for (const name of names.split(",").map((one) => one.trim().split(/\s+as\s+/)[0]).filter(Boolean)) {
        seen++;
        if (!given.has(name)) missing.push(`${file}: ${name} from ${from}`);
      }
    }
  }
  assert.ok(seen > 20, "the imports were read");
  assert.deepEqual(missing, []);
});
