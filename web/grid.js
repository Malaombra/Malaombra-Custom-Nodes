import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { ask, el, panel, value, widget } from "./common.js";
import { cells, chosen, lasting, named, numbers, sidesOf, usual } from "./grid_plan.js";
import { openGrid } from "./grid_view.js";

export const GRID = "MalaombraTestGrid";
/** The fields of EDIT that a grid can change, with the name that they have there. */
const FIELDS = { scheduler: "scheduler", sampler_name: "sampler", steps: "steps", cfg: "cfg", denoise: "denoise", seed: "seed", turbo: "turbo" };
const WHOLE = ["steps", "seed"], NOTHING = "";
const EXACT = "as the edit", SMALLER = [768, 1024, 1536].map((side) => `${side} px`);
const START = { columns: "scheduler", rows: "sampler_name", size: SMALLER[1], picks: {} };
const LATER = 1e12; // the place in the queue: after everything that is asked for from the other nodes

/** What is in the folder of the tests, the newest first. */
export const tests = { stamp: "", list: [], ready: false };
export async function readTests() {
  const answer = await ask(`tests?${new URLSearchParams({ stamp: tests.stamp })}`);
  if (answer.tests) tests.list = answer.tests;
  Object.assign(tests, { stamp: answer.stamp, ready: true });
}
const jobs = new Map(); // job of ComfyUI -> its cell, while the page is open
let turn = 0, current = "";
/** Whether ComfyUI is working for a grid: how that goes is said here, not on the flows. */
export const testing = (id = current) => jobs.has(id);

/**
 * The panel of the node. `on` is EDIT: maker() its node, unable() the fields that do not count now, stop() why it cannot start, about(fields, most)
 * the settings that stay the same, in words, start({ most, cells, send }) that prepares each cell and sends it, use(values) that writes them.
 */
export function setupGrid(node, on) {
  const kept = () => { try { return { ...START, ...JSON.parse(value(node, "grid") || "{}") }; } catch { return { ...START }; } };
  const keep = (next) => { app.graph.beforeChange?.(node); widget(node, "grid").value = JSON.stringify({ ...kept(), ...next }); app.graph.afterChange?.(node); refresh(); };
  const pick = (field, next) => keep({ picks: { ...kept().picks, [field]: next } });
  const mine = () => (node.properties ||= {});

  const sides = el("div", { className: "mlb-bar mlb-oneline" }), lists = el("div", { className: "mlb-picks" }), sum = el("span", { className: "mlb-about mlb-wrap" });
  const make = el("button", { type: "button", className: "main" }), state = el("div", { className: "mlb-state" });
  const past = el("select", { title: "The tests that were made. They are in the folder Tests of the Image Studio", on: { change: () => { mine().malaombraTest = past.value; past.blur(); refresh(); } } });
  const open = el("button", { type: "button", textContent: "Open the grid", on: { click: () => { const id = shown()?.id; openGrid(() => tests.list.find((test) => test.id === id), { use: on.use }); } } });
  const gone = el("button", { type: "button", textContent: "Delete", title: "This test goes to the Recycle Bin, with its pictures", on: { click: () => act(async () => {
    const test = shown();
    if (!test || !await app.extensionManager.dialog.confirm({ title: "Delete this test?", type: "delete", message: `${title(test)}\n\nIts pictures go to the Recycle Bin.` })) return;
    await ask("tests/remove", { id: test.id });
    await readTests();
  }) } });
  panel(node, 330, el("div", { className: "mlb mlb-card" }, sides, lists, sum, make, state, el("div", { className: "mlb-bar mlb-oneline" }, past, open, gone)));

  let busy = false, problem = "", painted = "", asked = 0, halted = false;
  const say = (text, kind = "") => { state.textContent = state.title = text; state.className = `mlb-state ${kind}`; };
  async function act(action) {
    if (busy) return;
    busy = true;
    problem = "";
    refresh();
    try { await action(); } catch (error) { problem = `Error: ${error.message || error}`; } finally { busy = false; refresh(); }
  }
  const shown = () => tests.list.find((test) => test.id === mine().malaombraTest) || tests.list[0];
  const running = () => tests.list.find((test) => test.waiting);
  const size = (test) => test.columns.values.length * test.rows.values.length;
  const title = (test) => `${new Date(test.time).toLocaleString([], { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" })} · ${[test.rows.label, test.columns.label].filter(Boolean).join(" × ")} · ${size(test)}`;

  /** One side: its field and the values that are chosen. */
  function side(field) {
    const maker = on.maker(), item = maker && field && widget(maker, field);
    if (!item) return { field: NOTHING, label: "", values: [""] };
    const { picks } = kept(), all = field === "turbo" ? [true, false] : item.options?.values;
    if (Array.isArray(all)) return { field, label: FIELDS[field], all, values: chosen(all, picks[field]) };
    const text = picks[field] ?? String(item.value);
    return { field, label: FIELDS[field], text, values: numbers(text, { min: item.options?.min, max: item.options?.max, whole: WHOLE.includes(field) }) };
  }
  const plan = () => { const { columns, rows } = sidesOf(kept(), on.unable()); return { columns: side(columns), rows: side(rows), most: parseInt(kept().size) || 0 }; };

  function showSides(now, off) {
    const maker = on.maker(), fields = Object.keys(FIELDS).filter((field) => maker && widget(maker, field) && !off.includes(field));
    const choice = (name, label, options, tip) => {
      const box = el("select", { on: { change: () => { box.blur(); keep({ ...(name === "columns" && box.value === now.rows ? { rows: now.columns } : {}), [name]: box.value }); } } }, ...options.map(([key, textContent]) => el("option", { value: key, textContent, selected: key === now[name] })));
      return el("label", { className: "mlb-set", title: tip }, label, box);
    };
    const all = (other) => [...fields.filter((field) => field !== other).map((field) => [field, FIELDS[field]]), [NOTHING, "nothing"]];
    sides.replaceChildren(choice("columns", "columns", all(), "What changes from one column to the next"), choice("rows", "rows", all(now.columns), "What changes from one row to the next"),
      choice("size", "long side", [EXACT, ...SMALLER].map((one) => [one, one]), "Smaller pictures are much faster. Fine detail, like the skin, is best judged at the size of the edit"));
  }
  function listOf({ field, label, all, text, values }) {
    if (!field) return [];
    const head = el("div", { className: "mlb-bar" }, el("b", { textContent: all ? `${label}: ${values.length} of ${all.length}` : label }));
    if (!all) {
      const box = el("input", { type: "text", value: text, placeholder: "8, 12, 20", title: "The values, with a comma between them", on: { change: () => { pick(field, box.value); }, keydown: (event) => { if (event.key === "Enter") box.blur(); } } });
      head.append(box);
      return [head];
    }
    if (all.length > 3) head.append(el("button", { type: "button", textContent: "all", on: { click: () => pick(field, null) } }), el("button", { type: "button", textContent: "none", on: { click: () => pick(field, []) } }));
    const chip = (one) => el("button", { type: "button", className: `mlb-chip${values.includes(one) ? " on" : ""}`, textContent: named(one),
      on: { click: () => pick(field, all.filter((other) => values.includes(other) !== (other === one))) } });
    return [head, el("div", { className: "mlb-bar" }, ...all.map(chip))];
  }

  async function start(now) {
    const columns = now.columns, rows = now.rows, clean = ({ field, label, values }) => ({ field, label, values });
    const { id } = await ask("tests/new", { columns: clean(columns), rows: clean(rows), note: on.about([columns.field, rows.field], now.most) });
    mine().malaombraTest = id;
    asked = cells(columns, rows).length;
    halted = false;
    refresh();
    try {
      await on.start({ most: now.most, cells: cells(columns, rows), async send({ column, row }) {
        if (halted) return;
        widget(node, "request").value = JSON.stringify({ grid: id, column, row });
        const { output } = await app.graphToPrompt();
        // without the workflow: with a hundred jobs ComfyUI would keep a hundred copies of it
        const { prompt_id: job } = await api.queuePrompt(LATER + ++turn, { output, workflow: {} }, { partialExecutionTargets: [String(node.id)] });
        jobs.set(job, { id, column, row });
        asked--;
        if (asked % 10 === 0) refresh();
      } });
      if (halted) await ask("tests/stop", { id });
    } catch (error) {
      await ask("tests/stop", { id }).catch(() => {});
      throw error;
    } finally {
      widget(node, "request").value = "";
      asked = 0;
      await readTests();
    }
  }
  make.addEventListener("click", () => {
    if (asked) { halted = true; return; }
    const now = running(); act(now ? async () => { await ask("tests/stop", { id: now.id }); await readTests(); } : () => start(plan()));
  });

  function refresh() {
    const settings = kept(), now = plan(), test = shown(), going = running(), halt = on.stop(), count = now.columns.values.length * now.rows.values.length, off = on.unable();
    const key = JSON.stringify([settings, now, on.maker()?.id, off]);
    if (key !== painted && !(lists.contains(document.activeElement) && document.activeElement.tagName === "INPUT")) {
      painted = key;
      const top = lists.scrollTop;
      showSides({ ...settings, ...sidesOf(settings, off) }, off);
      lists.replaceChildren(...listOf(now.columns), ...listOf(now.rows));
      lists.scrollTop = top;
    }
    const done = (one) => Object.values(one.cells).filter((cell) => cell.version), failed = (one) => Object.values(one.cells).filter((cell) => cell.problem).length;
    sum.textContent = halt || (count ? `${count} picture${count > 1 ? "s" : ""}, all with ${on.about([now.columns.field, now.rows.field], now.most)}` : "Choose at least one value for each side");
    make.textContent = asked ? `Stop · ${asked} still to ask for` : going ? "Stop" : "Make the grid";
    make.classList.toggle("main", !going && !asked);
    make.disabled = !asked && (busy || !going && Boolean(halt || !count));
    if (problem) say(problem, "bad");
    else if (going) {
      const each = usual(done(going).map((cell) => cell.seconds));
      say(`${done(going).length + failed(going)} of ${size(going)}${each ? ` · about ${lasting(each * going.waiting)} to go` : ""} · what you start meanwhile goes first`, "work");
    } else say(test ? `${done(test).length} of ${size(test)} pictures${failed(test) ? ` · ${failed(test)} did not work` : ""}` : "");
    const names = JSON.stringify(tests.list.map((one) => one.id));
    if (past.dataset.names !== names) {
      past.dataset.names = names;
      past.replaceChildren(...tests.list.map((one) => el("option", { value: one.id, textContent: title(one) })));
    }
    past.value = test?.id || "";
    for (const item of [past, open, gone]) item.hidden = !test;
  }
  node.studioRefresh = refresh;
  refresh();
}

/** Listens to ComfyUI: `changed` is called when a grid has something new. */
export function watchTests(changed) {
  api.addEventListener("execution_start", ({ detail }) => { current = detail?.prompt_id || ""; });
  api.addEventListener("execution_error", async ({ detail }) => {
    const cell = jobs.get(detail?.prompt_id);
    if (cell) await ask("tests/failed", { ...cell, message: detail.exception_message }).catch(() => {});
  });
  async function look() {
    if (document.visibilityState !== "visible" || !app.graph?._nodes?.some((node) => node.type === GRID)) return;
    const before = tests.stamp;
    await readTests();
    if (tests.stamp !== before) changed();
  }
  setInterval(() => look().catch(() => {}), 2500);
}
