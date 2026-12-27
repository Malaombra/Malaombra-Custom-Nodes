/** The LoRA List: every installed LoRA that its flow can use, with its strength, its switch and its trigger words. */
import { ask, el, panel, setValue, value } from "./common.js";
import { loraModels } from "./models.js";

const LIMIT = 64 * 1024 * 1024; // of the list of layers, that is at the beginning of the file
const FIRST = { generate: "krea", edit: "qwen", detailer: "krea", video: "h3" }; // the model of the lists made before each model had its own
let reading = null, installed = null; // { files: [{ name, family, type, mark, words }], models and pictures: { family: name }, types: { stage: type } }
const readFiles = () => reading ||= ask("loras").then((answer) => installed = answer, (error) => { reading = null; throw error; });
const lists = new Set(); // the nodes that show a list
/** The files changed: every list shows the new ones by itself. */
export function readLorasAgain() {
  reading = null;
  for (const node of lists) if (node.graph) node.studioRefresh(true); else lists.delete(node);
}
const isTurbo = (name) => /turbo/i.test(name);
const last = (name) => name.split(/[\\/]/).pop();
const short = (name) => last(name).replace(/\.safetensors$/, "");
const query = (values) => new URLSearchParams(values);

/** The first bytes of a safetensors file: they say which model it was made for, without sending gigabytes. */
async function beginning(file) {
  if (!/\.safetensors$/i.test(file.name)) throw new Error("Only .safetensors files can be added");
  if (file.size < 10) throw new Error("This file is empty");
  const length = Number(new DataView(await file.slice(0, 8).arrayBuffer()).getBigUint64(0, true));
  if (length > LIMIT) throw new Error("This is not a safetensors file");
  return file.slice(0, 8 + length);
}

// -- the rows: only the LoRAs that were touched are in the workflow, the others are read from the folder ------------------

const parsed = (text) => { try { return JSON.parse(text || "[]"); } catch { return []; } };
/** A file that was moved or renamed is still the same one: by its content, or by its name when no other file has it. */
export function found(rows, files) {
  return rows.map((row) => {
    if (files.some((file) => file.name === row.name)) return row;
    const same = [files.filter((file) => row.mark && file.mark === row.mark), files.filter((file) => last(file.name) === last(row.name))].find((some) => some.length === 1);
    return same ? { ...row, name: same[0].name } : row;
  });
}
/** The rows after a change of one LoRA. One that is off with its normal strength needs no row. */
export function changed(rows, file, part) {
  const old = rows.find((row) => row.name === file.name), next = { strength: 1, enabled: false, ...old, ...part, name: file.name, ...(file.mark ? { mark: file.mark } : {}) };
  const kept = next.enabled || next.strength !== 1 ? [next] : [];
  return old ? rows.flatMap((row) => row === old ? kept : [row]) : [...rows, ...kept];
}
/** Every word that is searched is in the name, in the folder or in the trigger words. */
export const matches = (file, text) => text.toLowerCase().split(/\s+/).every((word) => `${file.name} ${file.words || ""}`.toLowerCase().includes(word));

/** Every model has a list of its own. The one of the main model of the flow is in `rows`, the others in the properties. */
const stageOf = (node) => value(node, "stage") || "";
const listFor = (node, model) => model === loraModels(stageOf(node))[0] ? parsed(value(node, "rows")) : parsed(node.properties?.malaombraLoras?.[model]);
/** The trigger words that a list adds to the prompt now. */
export function wordsOf(graph, stage, model) {
  const node = installed && graph?._nodes?.find((one) => one.type === "MalaombraStudioLoras" && stageOf(one) === stage);
  const on = node ? listFor(node, model).filter((row) => row.enabled && Number(row.strength)) : [];
  return [...new Set(on.flatMap((row) => (installed.files.find((file) => file.name === row.name)?.words || "").split(", ")).filter(Boolean))];
}

export function setupLoras(node) {
  const list = el("div", { className: "mlb-rows" }), state = el("div", { className: "mlb-state" }), whose = el("span", { className: "mlb-about" });
  const search = el("input", { type: "text", placeholder: "Search a LoRA", on: { input: () => paint() } });
  const active = el("button", { type: "button", title: "Shows only the LoRAs that are on", on: { click: () => { onlyActive = !onlyActive; paint(); } } });
  const tabs = el("div", { className: "mlb-bar mlb-tabs" });
  const cards = new Map(), opened = new Set(); // name -> its card; those that are open
  let onlyActive = false, tab = null, order = "", painting = 0, busy = false;
  const stage = () => stageOf(node), main = () => loraModels(stage())[0];
  /** The model of the list on show: that of the flow, or the tab that was chosen. */
  const model = () => loraModels(stage()).includes(tab) ? tab : main();
  const tell = (text, kind = "") => { state.textContent = state.title = text; state.className = `mlb-state ${kind}`; };
  const attempt = (action) => async () => { try { await action(); } catch (error) { tell(error.message, "bad"); } };
  const nameOf = (family) => stage() !== "video" && installed.pictures[family] || installed.models[family] || "";

  /** When the main model of the flow changes, its list comes back. What the other models of the flow use goes to the server too. */
  const follow = () => {
    const now = main(), kept = (node.properties ||= {}), before = kept.malaombraLorasFor || FIRST[stage()], all = kept.malaombraLoras ||= {};
    if (now && kept.malaombraLorasFor !== now) {
      kept.malaombraLorasFor = now;
      if (before && before !== now) {
        all[before] = value(node, "rows") || "[]";
        tell("");
        setValue(node, "rows", all[now] || "[]");
      }
    }
    setValue(node, "others", JSON.stringify(Object.fromEntries(loraModels(stage()).slice(1).map((other) => [other, parsed(all[other])]))));
  };
  /** Files that were moved or renamed get their new name in the lists of all the models, also in those that are not on show. */
  const heal = () => {
    const better = (text) => { const rows = parsed(text), now = JSON.stringify(found(rows, installed.files)); return now === JSON.stringify(rows) ? null : now; };
    const all = node.properties.malaombraLoras, here = better(value(node, "rows"));
    if (here) setValue(node, "rows", here);
    let some = Boolean(here);
    for (const one in all) { const now = better(all[one]); if (now) { all[one] = now; some = true; } }
    if (some) { follow(); node.graph?.change?.(); }
  };
  const read = () => listFor(node, model());
  const write = (rows) => {
    if (model() === main()) setValue(node, "rows", JSON.stringify(rows));
    else node.properties.malaombraLoras[model()] = JSON.stringify(rows);
    follow();
    node.graph?.change?.();
    paint();
  };

  /** Pictures and video of one model can have the same layers: then the folder says what a file is for. */
  const fits = (file) => { const { models, types } = installed; return (!models[model()] || !file.family || file.family === model()) && (!file.type || !types[stage()] || (file.type === "video") === (types[stage()] === "video")); };
  const wrongFor = (file) => fits(file) ? "" : file.family === model() ? `it is for ${file.type === "video" ? "video" : "pictures"}` : `not for ${nameOf(model())}`;

  /** The card of a LoRA stays the same while it is on the page, so the field where somebody writes is never taken away. */
  function cardOf(name) {
    if (cards.has(name)) return cards.get(name);
    let file = { name }, unsaved = null; // words that the server did not take: they stay in the field
    const change = (part) => write(changed(read(), file, part));
    const open = el("button", { type: "button", className: "mlb-name", on: { click: () => { opened.has(name) ? opened.delete(name) : opened.add(name); paint(); } } });
    const strength = el("input", { type: "number", step: 0.05, min: -5, max: 5, title: "Strength", on: { change: () => change({ strength: Number(strength.value) || 0 }) } });
    const on = el("input", { type: "checkbox", on: { change: () => change({ enabled: on.checked }) } });
    const words = el("textarea", { rows: 2, placeholder: "Trigger words, with a comma between them", title: "They go in the prompt by themselves while the LoRA is on. They are kept with the LoRA, for every workflow",
      on: { change: attempt(async () => {
        unsaved = words.value;
        const kept = (await ask("loras/words", { name, words: words.value })).words;
        unsaved = null;
        file.words = kept;
        words.value = kept;
        tell(kept ? `Trigger words saved for ${short(name)}` : `${short(name)} has no trigger words now`);
        for (const other of lists) other.studioRefresh(true);
      }) } });
    const inside = el("div", { className: "mlb-inside" }, el("label", {}, on, " active"), words);
    const box = el("div", {}, el("div", { className: "mlb-top" }, open, strength), inside);
    const card = { box, show(now, row, wrong) {
      file = now;
      const { enabled = false, strength: weight = 1 } = row || {}, closed = !opened.has(name);
      box.className = `mlb-lora${enabled ? " on" : ""}${wrong ? " bad" : ""}${closed ? "" : " open"}`;
      open.textContent = short(name) + (wrong ? ` (${wrong})` : "");
      open.title = [name, enabled ? "active" : "off", file.words && `trigger words: ${file.words}`].filter(Boolean).join("\n");
      on.checked = enabled;
      if (document.activeElement !== strength) strength.value = weight;
      if (document.activeElement !== words) words.value = unsaved ?? (file.words || "");
      inside.hidden = closed;
    } };
    cards.set(name, card);
    return card;
  }

  function paint() {
    if (!installed) return;
    heal();
    const rows = read(), rowOf = new Map(rows.map((row) => [row.name, row])), known = new Map(installed.files.map((file) => [file.name, file])), types = installed.types;
    // a turbo LoRA has its own place in Turbo and Tools; one that does not go here is shown only while it is on, to switch it off
    const files = [...rows.filter((row) => row.enabled && !(known.has(row.name) && fits(known.get(row.name)))).map((row) => known.get(row.name) || { name: row.name }),
      ...installed.files.filter((file) => fits(file) && (!isTurbo(file.name) || rowOf.get(file.name)?.enabled))
        .sort((a, b) => (b.type === types[stage()]) - (a.type === types[stage()]) || a.type.localeCompare(b.type) || short(a.name).localeCompare(short(b.name), undefined, { numeric: true }))];
    const on = rows.filter((row) => row.enabled).length, shown = files.filter((file) => matches(file, search.value.trim()) && (!onlyActive || rowOf.get(file.name)?.enabled));
    for (const file of shown) cardOf(file.name).show(file, rowOf.get(file.name), known.has(file.name) ? wrongFor(file) : "not installed");
    const many = new Set(files.map((file) => file.type || "")).size > 1, next = JSON.stringify([model(), many, shown.map((file) => file.name)]);
    if (next !== order) {
      order = next;
      let type = null;
      list.replaceChildren(...shown.flatMap((file) => {
        const box = cardOf(file.name).box, head = many && type !== (file.type || "") ? [el("em", { textContent: file.type ? `${file.type} folder` : "not in a folder" })] : [];
        type = file.type || "";
        return [...head, box];
      }));
      if (!shown.length) list.replaceChildren(el("em", { textContent: files.length ? "No LoRA like this" : "No LoRA yet. Drop a .safetensors file here" }));
    }
    active.textContent = `${on} active`;
    active.classList.toggle("on", onlyActive);
    whose.textContent = nameOf(model()) ? `for ${nameOf(model())}` : "";
    const models = loraModels(stage()), here = model();
    tabs.hidden = models.length < 2;
    tabs.replaceChildren(...(models.length < 2 ? [] : models.map((one, at) => el("button", { type: "button", className: one === here ? "on" : "", textContent: `${nameOf(one)} · ${at ? "CHARACTER and its sheets" : "EDIT"}`,
      title: "Two models work with this list now, and a LoRA is for one model only: each one has its own", on: { click: () => { tab = one; paint(); } } }))));
  }

  let last = "";
  const refresh = async (again = false) => {
    follow();
    const text = JSON.stringify([stage(), loraModels(stage()), value(node, "rows"), node.properties.malaombraLoras]);
    if (!again && text === last && installed) return;
    last = text;
    const turn = ++painting;
    try { await readFiles(); } catch (error) { last = ""; return tell(error.message, "bad"); }
    if (turn === painting) paint(); // or it changed again while the list was read
  };

  const receive = async (files) => {
    if (busy) return tell("Wait: another file is being copied", "bad");
    busy = true;
    const refused = [], done = [];
    try {
      for (const file of files) {
        try {
          const title = file.name, where = query({ title, model: model(), stage: stage() });
          tell(`Checking ${title}…`, "work");
          await ask(`loras/look?${where}`, await beginning(file));
          tell(`Copying ${title} · ${Math.max(1, Math.round(file.size / 1e6))} MB…`, "work");
          const added = await ask(`loras/add?${where}`, file);
          reading = null;
          const { files: all } = await readFiles();
          opened.add(added.name);
          write(changed(read(), all.find((one) => one.name === added.name) || added, { enabled: true }));
          done.push(`${short(added.name)}: ${added.already ? "already installed, now active" : "installed and active"}${added.family ? "" : ". Its model could not be recognised"}`);
        } catch (error) { refused.push(`${file.name} was not added. ${error.message}`); }
      }
    } finally { busy = false; }
    tell([...refused, ...done].join(" · "), refused.length ? "bad" : "");
    readLorasAgain();
  };

  const box = el("div", { className: "mlb" }, el("div", { className: "mlb-bar mlb-find" }, search, active), tabs, list, state, el("div", { className: "mlb-bar" },
    el("button", { type: "button", textContent: "Open folder", title: "The folder of the LoRAs of this list: what you copy there appears here by itself", on: { click: attempt(() => ask("loras/open", { model: model(), stage: stage() })) } }), whose));
  const carries = (event) => [...event.dataTransfer?.types || []].includes("Files");
  const over = (on) => box.classList.toggle("mlb-drop", on);
  box.addEventListener("dragover", (event) => { if (carries(event)) { event.preventDefault(); event.stopPropagation(); over(true); } });
  box.addEventListener("dragleave", (event) => { if (!box.contains(event.relatedTarget)) over(false); });
  box.addEventListener("drop", (event) => {
    if (!carries(event)) return;
    event.preventDefault();
    event.stopPropagation(); // or ComfyUI would try to open it as a workflow
    over(false);
    receive([...event.dataTransfer.files]);
  });
  // the title and the fields of the node are drawn by the canvas, that asks the node
  node.onDragOver = carries;
  node.onDragDrop = (event) => { receive([...event.dataTransfer.files]); return true; };

  lists.add(node);
  node.studioRefresh = refresh;
  const picker = node.widgets.find((item) => item.name === "stage"), chosen = picker?.callback;
  if (picker) picker.callback = function () { const result = chosen?.apply(this, arguments); tell(""); refresh(); return result; };
  panel(node, 170, box); // always as tall as it was made: a longer list scrolls
  refresh();
}
