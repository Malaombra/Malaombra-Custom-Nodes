import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { ask, copy, el, panel, value, widget } from "./common.js";
import { lasting, usual } from "./grid_plan.js";
import { jobOf, sendLater } from "./later.js";
import { drawing } from "./row.js";

export const BATCH = "MalaombraBatchEnlarge";
let last = {}; // how the last batch goes, as the server says it

/** Only the steps that lead to `end`: a big folder makes many jobs, and each one keeps its steps. */
function needed(steps, end) {
  const kept = {}, next = [String(end)];
  while (next.length) {
    const id = next.pop();
    if (kept[id] || !steps[id]) continue;
    kept[id] = steps[id];
    for (const one of Object.values(steps[id].inputs)) if (Array.isArray(one) && one.length === 2 && String(one[0]) in steps) next.push(String(one[0]));
  }
  return kept;
}
/** The job of one picture: the bench opens it from the folder, and ENLARGE makes it as large as it was chosen. `job` is the workflow as ComfyUI receives it. */
export function jobFor(job, { bench, maker, node, id, at, factor, to }) {
  const output = needed(copy(job), node), size = Object.entries(output).find(([key, step]) => key.startsWith(`${maker}:`) && step.class_type === "MalaombraEnlargeSize")?.[1];
  if (!output[bench] || !size) throw new Error("ENLARGE is not complete in this workflow");
  output[bench].inputs.request = JSON.stringify({ flow: "upscale", batch: { batch: id, at } });
  Object.assign(size.inputs, { upscale: factor, up_to: to });
  output[node].inputs.request = JSON.stringify({ batch: id, at });
  return output;
}
/** How a batch goes, in words. `left` are the pictures that were not sent yet. */
export function wordsOf({ id, to, total, done, waiting, stopped, skipped, unread, times }, left = 0) {
  if (!id) return { text: "" };
  const going = waiting + left > 0 && !stopped, missing = total - done, size = to.split(" ")[0];
  const each = going && usual(times);
  return { kind: going ? "work" : missing && !stopped ? "bad" : "", text: [`${done} of ${total}`, each && `about ${lasting(each * (total - done))} to go`, !going && (stopped ? "stopped" : missing ? `${missing} did not work` : "done"),
    skipped && `${skipped} skipped, already ${size}`, unread && `${unread} cannot be opened`].filter(Boolean).join(" · ") };
}

/** The panel of the node. `on` is ENLARGE: limits its sizes, stop() why it cannot start, method() how it enlarges, start(send) that prepares the job. */
export function setupBatch(node, on) {
  const START = { path: "", to: on.limits[0] };
  const kept = () => { try { return { ...START, ...JSON.parse(value(node, "folder") || "{}") }; } catch { return { ...START }; } };
  const keep = (next) => { app.graph.beforeChange?.(node); widget(node, "folder").value = JSON.stringify({ ...kept(), ...next }); app.graph.afterChange?.(node); refresh(); };
  let busy = false, problem = "", left = 0, halted = false;
  async function act(action) {
    if (busy) return;
    busy = true;
    problem = "";
    refresh();
    try { await action(); } catch (error) { problem = `Error: ${error.message || error}`; } finally { busy = false; refresh(); }
  }
  const path = el("input", { type: "text", spellcheck: false, placeholder: "the folder of the pictures", on: { change: () => keep({ path: path.value.trim() }), keydown: (event) => { if (event.key === "Enter") path.blur(); } } });
  const pick = el("button", { type: "button", className: "mlb-icon", title: "Choose the folder", on: { click: () => act(async () => { const { folder } = await ask("batch/choose", { start: kept().path }); if (folder) keep({ path: folder }); }) } }, drawing("folder"));
  const to = el("select", { title: "The long side of the results. Pictures that already have it are skipped", on: { change: () => { to.blur(); keep({ to: to.value }); } } }, ...on.limits.map((one) => el("option", { value: one, textContent: one })));
  const make = el("button", { type: "button", className: "main" }), about = el("span", { className: "mlb-about mlb-wrap" }), state = el("div", { className: "mlb-state" });
  const open = el("button", { type: "button", textContent: "Open the results", on: { click: () => act(() => ask("batch/open", { id: last.id || "" })) } });
  panel(node, 200, el("div", { className: "mlb mlb-card" }, el("div", { className: "mlb-bar mlb-oneline mlb-path" }, path, pick), el("label", { className: "mlb-set" }, "up to", to), about, make, state, open));

  const read = async () => { last = await ask("batch"); };
  const going = () => left > 0 || last.waiting > 0 && !last.stopped;
  async function start() {
    const { path: folder, to: size } = kept();
    const { id, factors } = await ask("batch/new", { folder, to: size });
    halted = false;
    node.studioWhy = "";
    left = factors.length;
    await read();
    refresh();
    try {
      await on.start(async (job, places) => {
        for (const [at, factor] of factors.entries()) {
          if (halted) return;
          await sendLater(node, jobFor(job, { ...places, node: node.id, id, at, factor, to: size }), { id });
          left--;
          if (left % 10 === 0) refresh();
        }
      });
      if (halted) await ask("batch/stop", { id });
    } catch (error) {
      await ask("batch/stop", { id }).catch(() => {});
      throw error;
    } finally {
      left = 0;
      await read();
    }
  }
  make.addEventListener("click", () => {
    if (left) { halted = true; return; }
    act(going() ? async () => { await ask("batch/stop", { id: last.id }); await read(); } : start);
  });
  api.addEventListener("execution_error", ({ detail }) => { if (jobOf(detail?.prompt_id)?.type === BATCH) node.studioWhy = String(detail.exception_message || "").trim().slice(0, 90); });

  function refresh() {
    const now = kept(), halt = on.stop(), run = going(), said = problem ? { text: problem, kind: "bad" } : wordsOf(last, left);
    if (document.activeElement !== path) path.value = path.title = now.path;
    to.value = now.to;
    about.textContent = halt || on.method();
    make.textContent = run ? "Stop" : "Enlarge the folder";
    make.classList.toggle("main", !run);
    make.disabled = !left && (busy || !run && Boolean(halt || !now.path));
    state.textContent = said.text + (said.kind === "bad" && !problem && node.studioWhy ? `: ${node.studioWhy}` : "");
    state.title = state.textContent;
    state.className = `mlb-state ${said.kind || ""}`;
  }
  node.studioRefresh = refresh;
  node.studioRead = () => read().then(refresh, () => {});
  refresh();
}

/** Asks how the batch goes while the node is in the workflow. */
export function watchBatch() {
  const look = () => { if (document.visibilityState === "visible") for (const node of app.graph?._nodes || []) if (node.type === BATCH) node.studioRead?.(); };
  look();
  setInterval(look, 2500);
}
