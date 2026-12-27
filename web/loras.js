/** The LoRA List: its rows, and the files that are dropped on it. */
import { ask, el, panel, setValue, value } from "./common.js";
import { loraModel } from "./models.js";

const LIMIT = 64 * 1024 * 1024; // of the list of layers, that is at the beginning of the file
const FIRST = { generate: "krea", edit: "qwen", character: "h3", video: "h3" }; // the model of the lists made before each model had its own
let installed = null; // { files: [{ name, family, type }], models and pictures: { family: name }, types: { stage: type } }
const readFiles = () => installed ||= ask("loras").catch((error) => { installed = null; throw error; });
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

export function setupLoras(node) {
  const list = el("div", { className: "mlb-rows" }), state = el("div", { className: "mlb-state" }), whose = el("span", { className: "mlb-about" });
  let painted = null, busy = false;
  const stage = () => value(node, "stage") || "", model = () => loraModel(stage());
  /** Every main model has a list of its own: when the model of the flow changes, its list comes back. */
  const follow = () => {
    const now = model(), kept = (node.properties ||= {}), before = kept.malaombraLorasFor || FIRST[stage()];
    if (!now || kept.malaombraLorasFor === now) return;
    kept.malaombraLorasFor = now;
    if (!before || before === now) return;
    const lists = kept.malaombraLoras ||= {};
    lists[before] = value(node, "rows") || "[]";
    tell("");
    setValue(node, "rows", lists[now] || "[]");
  };
  const read = () => { try { return JSON.parse(value(node, "rows") || "[]"); } catch { return []; } };
  const write = (rows) => { setValue(node, "rows", JSON.stringify(rows)); refresh(); };
  const tell = (text, kind = "") => { state.textContent = state.title = text; state.className = `mlb-state ${kind}`; };
  const attempt = (action) => async () => { try { await action(); } catch (error) { tell(error.message, "bad"); } };
  const nameOf = ({ models, pictures }) => stage() !== "video" && pictures[model()] || models[model()];
  /** Pictures and video of one model can have the same layers: then the folder says what a file is for. */
  const fits = (file, { models, types }) => (!models[model()] || !file.family || file.family === model()) && (!file.type || !types[stage()] || (file.type === "video") === (types[stage()] === "video"));
  const wrongFor = (file, all) => fits(file, all) ? "" : file.family === model() ? `it is for ${file.type === "video" ? "video" : "pictures"}` : `not for ${nameOf(all)}`;
  /** The files of a list: first those of its own type, and the turbo ones at the end. */
  const usableIn = (all) => all.files.filter((file) => fits(file, all)).sort((a, b) => isTurbo(a.name) - isTurbo(b.name) || (b.type === all.types[stage()]) - (a.type === all.types[stage()]));

  const refresh = async () => {
    follow();
    const text = `${stage()} ${model()} ${value(node, "rows") || "[]"}`;
    if (text === painted) return;
    painted = text;
    const rows = read();
    let all;
    try { all = await readFiles(); } catch (error) { painted = null; return tell(error.message, "bad"); }
    if (painted !== text) return; // changed again while the list was read
    const { files } = all, usable = usableIn(all), types = [...new Set(usable.map((file) => file.type))];
    /** A file that was moved to another folder is still the same one, when no other has its name. */
    const moved = (name) => { const same = files.some((file) => file.name === name) ? [] : files.filter((file) => last(file.name) === last(name)); return same.length === 1 ? same[0].name : name; };
    if (rows.some((row) => moved(row.name) !== row.name)) return write(rows.map((row) => ({ ...row, name: moved(row.name) })));
    whose.textContent = nameOf(all) ? `for ${nameOf(all)}` : "";
    list.replaceChildren(...(rows.length ? rows.map((row, index) => {
      const edit = (part) => write(rows.map((item, other) => other === index ? { ...item, ...part } : item));
      const known = files.find((file) => file.name === row.name), wrong = known ? wrongFor(known, all) : "not installed";
      const option = (file) => el("option", { value: file.name, title: file.name, textContent: short(file.name), selected: file.name === row.name });
      const name = el("select", { title: wrong ? `${row.name}: ${wrong}` : row.name, on: { change: () => edit({ name: name.value }) } });
      name.append(...(wrong ? [el("option", { value: row.name, textContent: `${short(row.name)} (${wrong})`, selected: true })] : []),
        ...(types.length < 2 ? usable.map(option) : types.map((type) => el("optgroup", { label: type ? `${type} folder` : "not in a folder" }, ...usable.filter((file) => file.type === type).map(option)))));
      const strength = el("input", { type: "number", step: 0.05, min: -5, max: 5, value: row.strength, title: "Strength", on: { change: () => edit({ strength: Number(strength.value) || 0 }) } });
      return el("div", { className: `mlb-row${row.enabled ? "" : " off"}${wrong ? " bad" : ""}` },
        el("input", { type: "checkbox", checked: row.enabled, on: { change: () => edit({ enabled: !row.enabled }) } }), name, strength,
        el("button", { type: "button", textContent: "×", title: "Remove from the list: the file stays", on: { click: () => write(rows.filter((_, other) => other !== index)) } }));
    }) : [el("em", { textContent: "No LoRA. Drop a .safetensors file here" })]));
    const wanted = node.computeSize()[1];
    if (node.size[1] < wanted) node.setSize([node.size[0], wanted]);
  };

  const add = async () => {
    installed = null; // files copied meanwhile are found
    const all = await readFiles(), rows = read(), usable = usableIn(all).filter((file) => !isTurbo(file.name));
    if (!usable.length) return tell(`No LoRA${nameOf(all) ? ` for ${nameOf(all)}` : ""} is installed yet: drop a file here`);
    const next = usable.find((file) => !rows.some((row) => row.name === file.name));
    if (!next) return tell("Every installed LoRA is already in the list");
    tell("");
    write([...rows, { name: next.name, strength: 1, enabled: true }]);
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
          installed = painted = null;
          const twice = read().some((row) => row.name === added.name);
          if (!twice) write([...read(), { name: added.name, strength: 1, enabled: true }]);
          done.push(`${short(added.name)}: ${twice ? "already in the list" : added.already ? "already installed, added to the list" : "installed and added"}${added.family ? "" : ". Its model could not be recognised"}`);
        } catch (error) { refused.push(`${file.name} was not added. ${error.message}`); }
      }
    } finally { busy = false; }
    tell([...refused, ...done].join(" · "), refused.length ? "bad" : "");
    refresh();
  };

  const box = el("div", { className: "mlb" }, list, state, el("div", { className: "mlb-bar" },
    el("button", { type: "button", className: "main", textContent: "+ Add a LoRA", on: { click: attempt(add) } }),
    el("button", { type: "button", textContent: "Open folder", title: "The folder of the LoRAs of this list", on: { click: attempt(() => ask("loras/open", { model: model(), stage: stage() })) } }), whose));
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

  node.studioRefresh = refresh;
  const picker = node.widgets.find((item) => item.name === "stage"), changed = picker?.callback;
  if (picker) picker.callback = function () { const result = changed?.apply(this, arguments); tell(""); refresh(); return result; };
  panel(node, () => 83 + Math.max(0, read().length - 1) * 31, box);
  refresh();
}
