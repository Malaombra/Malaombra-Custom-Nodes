import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { copyPreview, el, find, groupOf, panel, setValue, stepTitle, value, viewUrl, widget } from "./common.js";

const STUDIO = "MalaombraImageStudio", RESULT = "MalaombraStudioResult", SLOTS = "MalaombraSceneReferences";
const FLOWS = { generate: "Generate", edit: "Edit", join: "Join", upscale: "Enlarge", background: "Background" };
/** What a result says about where it comes from. */
const MADE = { generate: "Generated", edit: "Edited", join: "Joined", upscale: "Enlarged", background: "Background removed" };
const LAYOUTS = { column: "one above the other", row: "side by side", grid: "grid" };
const SIDES = ["inputs", "outputs"];
const ON = 0, OFF = 2; // LiteGraph: always, never

/** The places of a scene. The first nine are what MiniMax H3 receives, numbered as the prompt names them. */
const PLACES = [
  ...[1, 2, 3, 4].map((number) => ({ key: String(number), kind: "person", label: () => `Character ${number}` })),
  { key: "5", kind: "place", label: () => "Background picture" },
  { key: "6", kind: "style", label: () => "Style" },
  ...[7, 8, 9].map((number) => ({ key: String(number), kind: "free", label: () => "Free" })),
  { key: "first", kind: "frame", label: () => "First frame" },
  { key: "last", kind: "frame", label: () => "Last frame" },
];
const numbered = (place) => place.kind === "frame" ? place.label() : `${place.key} · ${place.label()}`;

const slotsOf = (node) => { try { return JSON.parse(value(node, "slots") || "{}"); } catch { return {}; } };
function writeSlots(node, slots) {
  setValue(node, "slots", JSON.stringify(slots));
  node.studioRefresh?.();
}
const fileName = (file) => [file.subfolder, file.filename].filter(Boolean).join("/");
function inputFile(name) {
  const at = name.lastIndexOf("/");
  return { filename: name.slice(at + 1), subfolder: at < 0 ? "" : name.slice(0, at), type: "input" };
}

// -- the flows ----------------------------------------------------------------------

const resultOf = (flow) => app.graph?._nodes?.find((node) => node.type === RESULT && value(node, "flow") === flow);
const isOn = (flow) => resultOf(flow)?.mode === ON;
function switchFlow(flow, on) {
  const end = resultOf(flow);
  if (!end) throw new Error("This flow is not in the workflow");
  for (const node of groupOf(end)) if (!/Note$/.test(node.type)) node.mode = on ? ON : OFF;
  app.graph.setDirtyCanvas(true, true);
}
/** The node of a flow that has this field: the subgraph shows the fields of its steps. */
const owner = (flow, field) => { const end = resultOf(flow); return end && groupOf(end).find((node) => node !== end && widget(node, field)); };
const freshSeed = (end) => end.properties?.malaombraFreshSeed !== false;

let starting = Promise.resolve();
/** Sends pictures to one flow. Only that flow runs. */
function start(flow, items = []) {
  const turn = starting.then(async () => {
    const studio = find(STUDIO), end = resultOf(flow);
    if (!end) throw new Error("This flow is not in the workflow");
    if (end.mode !== ON) throw new Error("This flow is off: switch it on above");
    const maker = ["generate", "edit"].includes(flow) && owner(flow, "seed");
    if (maker && freshSeed(end)) setValue(maker, "seed", Math.floor(Math.random() * 0xffffffff));
    const steps = [...(items.length === 1 && items[0].steps || []), MADE[flow]];
    const about = { note: steps.join(" → "), steps };
    if (maker) about.seed = value(maker, "seed");
    if (flow === "join") {
      about.parts = items.reduce((sum, item) => sum + (item.parts || 1), 0);
      about.layout = value(owner("join", "layout"), "layout");
    } else if (flow !== "generate" && items.length === 1 && items[0].parts) Object.assign(about, { parts: items[0].parts, layout: items[0].layout });
    const request = JSON.stringify({ flow, pictures: items.map((item) => item.file), about });
    if (studio) widget(studio, "request").value = request;
    widget(end, "request").value = request;
    if (studio) { studio.studioFlow = flow; studio.studioTell(`${FLOWS[flow]} · waiting…`, "work"); }
    await app.queuePrompt(0, 1, [String(end.id)]);
    const wrong = Object.values(app.lastNodeErrors || {})[0]?.errors?.[0];
    if (wrong) throw new Error([wrong.message, wrong.details].filter(Boolean).join(": "));
  });
  starting = turn.catch(() => {});
  return turn;
}

// -- the Image Studio ---------------------------------------------------------------

function readBench(node) {
  if (!node.studioBench) {
    let saved = {};
    try { saved = JSON.parse(value(node, "state") || "{}"); } catch { /* a damaged list starts empty */ }
    node.studioBench = { inputs: saved.inputs || [], outputs: saved.outputs || [], at: { inputs: 0, outputs: 0, ...saved.at }, picks: saved.picks || [] };
  }
  return node.studioBench;
}
function saveBench(node) {
  const bench = readBench(node);
  for (const side of SIDES) bench.at[side] = Math.max(0, Math.min(bench.at[side], bench[side].length - 1));
  const known = new Set([...bench.inputs, ...bench.outputs].map((item) => item.id));
  bench.picks = bench.picks.filter((id) => known.has(id));
  widget(node, "state").value = JSON.stringify(bench);
}
/** Puts a picture in a carousel and shows it. The same file is never listed twice. */
function addPicture(node, side, item) {
  const bench = readBench(node), id = `${item.file.type}/${fileName(item.file)}`;
  const known = bench[side].findIndex((other) => other.id === id);
  if (known < 0) bench[side].push({ ...item, id });
  bench.at[side] = known < 0 ? bench[side].length - 1 : known;
  saveBench(node);
  node.studioPaint();
  return known < 0;
}

function sizeOf(file) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve({ width: image.naturalWidth, height: image.naturalHeight });
    image.onerror = () => reject(new Error(file.filename));
    image.src = viewUrl(file);
  });
}
async function upload(node, files) {
  for (const file of files) {
    if (!file.type.startsWith("image/")) continue;
    const body = new FormData();
    body.append("image", file);
    body.append("subfolder", "malaombra");
    const response = await api.fetchApi("/upload/image", { method: "POST", body });
    if (!response.ok) throw new Error(`${file.name}: ${response.status}`);
    const stored = await response.json();
    const kept = { filename: stored.name, subfolder: stored.subfolder || "", type: "input" };
    addPicture(node, "inputs", { file: kept, note: file.name, ...await sizeOf(kept) });
  }
}

async function assign(node, item, key) {
  const slotsNode = find(SLOTS);
  if (!slotsNode) throw new Error("Add the Scene References node");
  // a result is copied next to the workflow's own pictures, so the slot keeps it after a restart
  const file = item.file.type === "temp" ? { ...await copyPreview("keep", item.file), type: "input" } : item.file;
  const slots = slotsOf(slotsNode), before = slots[key] || {};
  slots[key] = { name: before.name || "", note: before.note || "", ...(before.face_of ? { face_of: before.face_of } : {}),
    file: fileName(file), ...(item.parts > 1 ? { parts: item.parts, layout: item.layout } : {}) };
  writeSlots(slotsNode, slots);
}

function setupStudio(node) {
  const status = el("div", { className: "mlb-state" });
  const tell = (text, kind = "") => { status.textContent = text; status.className = `mlb-state ${kind}`; };
  node.studioTell = tell;
  const attempt = (action) => async () => {
    try { await action(); } catch (error) { node.studioFlow = null; tell(`Error: ${error.message || error}`, "bad"); }
    paint();
  };
  const button = (label, action, { main, title, off } = {}) => el("button", {
    type: "button", textContent: label, className: main ? "main" : "", title: title || "", disabled: Boolean(off), on: { click: attempt(action) } });

  const common = el("div", { className: "mlb-bar mlb-middle" }), switches = el("div", { className: "mlb-bar mlb-middle" });
  const picker = el("input", { type: "file", accept: "image/*", multiple: true, hidden: true });
  picker.addEventListener("change", attempt(async () => { await upload(node, [...picker.files]); picker.value = ""; }));
  const sides = Object.fromEntries(SIDES.map((side) => {
    const parts = { head: el("div", { className: "mlb-head" }), stage: el("div", { className: "mlb-stage" }), about: el("div", { className: "mlb-about" }),
      tools: el("div", { className: "mlb-bar mlb-middle" }), slot: el("select"), give: el("div", { className: "mlb-bar mlb-middle" }) };
    parts.box = el("section", { className: `mlb-side ${side}` }, parts.head, parts.stage, parts.about, parts.tools, parts.give);
    return [side, parts];
  }));
  sides.inputs.box.addEventListener("dragover", (event) => { event.preventDefault(); event.stopPropagation(); });
  sides.inputs.box.addEventListener("drop", (event) => {
    event.preventDefault();
    event.stopPropagation();
    attempt(() => upload(node, [...event.dataTransfer.files]))();
  });

  const pick = (id) => {
    const bench = readBench(node);
    bench.picks = bench.picks.includes(id) ? bench.picks.filter((other) => other !== id) : [...bench.picks, id];
    saveBench(node);
    paint();
  };
  function picture(side, index, place) {
    const bench = readBench(node), item = bench[side][index];
    if (!item) return el("div", { className: `mlb-shot ${place}` });
    const order = bench.picks.indexOf(item.id);
    const image = el("img", { src: viewUrl(item.file), draggable: false, title: item.note || "" });
    // a preview does not survive a restart of ComfyUI: it leaves the list by itself
    image.addEventListener("error", () => { bench[side] = bench[side].filter((other) => other !== item); saveBench(node); paint(); }, { once: true });
    const box = el("div", { className: `mlb-shot ${place}`, on: { click: () => { bench.at[side] = index; saveBench(node); paint(); } } });
    // the frame has the shape of the picture, so the circle lies on its corner
    const fit = el("div", { className: "mlb-fit" }, image);
    fit.style.setProperty("--shape", (item.width || 1) / (item.height || 1));
    box.append(fit);
    if (place === "centre" || order >= 0) fit.append(el("button", { type: "button", className: `mlb-pick${order >= 0 ? " on" : ""}`, title: "Click: select, in order",
      textContent: order >= 0 ? order + 1 : "", on: { click: (event) => { event.stopPropagation(); pick(item.id); } } }));
    return box;
  }
  function paintSide(side) {
    const parts = sides[side], bench = readBench(node), list = bench[side], at = bench.at[side], item = list[at], input = side === "inputs";
    const go = (step) => () => { bench.at[side] = (at + step + list.length) % list.length; saveBench(node); };
    parts.head.replaceChildren(el("b", { textContent: (input ? "Your pictures" : "Results") }), el("span", { textContent: list.length ? `${at + 1}/${list.length}` : "" }));
    parts.stage.replaceChildren(...(item
      ? [button("‹", go(-1), { off: list.length < 2 }), picture(side, at - 1, "aside"), picture(side, at, "centre"), picture(side, at + 1, "aside"), button("›", go(1), { off: list.length < 2 })]
      : [el("p", { textContent: (input ? "Load a picture, or drop it here" : "The results appear here") })]));
    parts.about.textContent = item ? [item.note, `${item.width}×${item.height}`, item.seed !== undefined && `seed ${item.seed}`, item.parts > 1 && `${item.parts} joined`].filter(Boolean).join(" · ") : "";
    const send = (flow) => () => start(flow, [item]);
    const off = (flow) => ({ off: !item || !isOn(flow) });
    parts.tools.replaceChildren(
      ...(input ? [button("Load", () => picker.click(), { main: true })]
        : [button("Save", async () => tell("Saved: " + (await copyPreview("save", item.file, item.steps?.at(-1) || "image")).filename), { off: !item })]),
      button("Edit", send("edit"), off("edit")), button("Enlarge", send("upscale"), off("upscale")), button("Remove background", send("background"), off("background")),
      button("×", () => { bench[side] = list.filter((other) => other !== item); saveBench(node); }, { off: !item, title: "Remove from the list" }));
    if (document.activeElement !== parts.slot) {
      const slotsNode = find(SLOTS), slots = slotsNode ? slotsOf(slotsNode) : {}, chosen = parts.slot.value || "1";
      parts.slot.replaceChildren(...PLACES.map((place) => el("option", { value: place.key, selected: place.key === chosen,
        textContent: numbered(place) + (slots[place.key]?.file ? ` (full)` : "") })));
      parts.slot.value = chosen;
      parts.give.replaceChildren(parts.slot, button("Assign to this slot", async () => {
        await assign(node, item, parts.slot.value);
        tell(`Assigned to ${numbered(PLACES.find((place) => place.key === parts.slot.value))}`);
      }, { main: true, off: !item || !slotsNode }));
    }
  }
  function paint() {
    const bench = readBench(node), all = new Map([...bench.inputs, ...bench.outputs].map((item) => [item.id, item]));
    const picked = bench.picks.map((id) => all.get(id)).filter(Boolean);
    const joiner = owner("join", "layout");
    const layout = el("select", { on: { change: () => { setValue(joiner, "layout", layout.value); paint(); } } },
      ...Object.entries(LAYOUTS).map(([key, label]) => el("option", { value: key, textContent: label, selected: joiner && value(joiner, "layout") === key })));
    layout.disabled = !joiner;
    common.replaceChildren(
      button("Generate from text", () => start("generate"), { main: true, off: !isOn("generate") }), el("i", { className: "mlb-line" }),
      el("b", { textContent: `${picked.length} selected` }), layout,
      button("Join selected", () => start("join", picked), { off: picked.length < 2 || !isOn("join"), title: "Select at least two pictures" }),
      button("Edit selected", () => start("edit", picked), { off: !picked.length || !isOn("edit") }),
      button("Clear selection", () => { bench.picks = []; saveBench(node); }, { off: !picked.length }));
    switches.replaceChildren(el("span", { textContent: `Flows:` }), ...Object.entries(FLOWS).map(([flow, label]) => {
      const on = isOn(flow);
      return el("button", { type: "button", className: `mlb-switch${on ? " on" : ""}`, disabled: !resultOf(flow), title: "Switch this flow on or off", textContent: label,
        on: { click: attempt(() => switchFlow(flow, !on)) } });
    }));
    for (const side of SIDES) paintSide(side);
    painted = signature();
  }
  const signature = () => JSON.stringify([value(node, "state"), Object.keys(FLOWS).map((flow) => resultOf(flow)?.mode), value(find(SLOTS) || node, "slots"),
    value(owner("join", "layout") || node, "layout")]);
  let painted = "";
  node.studioPaint = paint;
  node.studioRefresh = () => { if (signature() !== painted) paint(); };
  panel(node, 560, el("div", { className: "mlb mlb-studio" }, switches, common, el("div", { className: "mlb-sides" }, sides.inputs.box, sides.outputs.box), status, picker));
  paint();
}

// -- the slots of the scene ---------------------------------------------------------

function setupSlots(node) {
  const row = el("div", { className: "mlb-slots" });
  let painted = null;
  const edit = (key, part) => { const slots = slotsOf(node); slots[key] = { ...slots[key], ...part }; writeSlots(node, slots); };
  const field = (key, name, text, hint) => {
    const input = el("input", { type: "text", value: text || "", placeholder: hint, title: hint, on: { change: () => edit(key, { [name]: input.value }) } });
    return input;
  };
  function tile(place, slot) {
    const { key, kind } = place, full = Boolean(slot?.file), joined = slot?.parts > 1;
    const mentions = kind === "frame" ? "" : joined ? [...Array(slot.parts).keys()].map((index) => `@${key}${"abcd"[index] || ""}`).join(" ") : `@${key}`;
    const box = el("div", { className: `mlb-slot ${kind}${full ? " full" : ""}` },
      el("header", {}, el("b", { textContent: numbered(place) }), full ? el("button", { type: "button", textContent: "×", title: "Remove",
        on: { click: () => { const slots = slotsOf(node); delete slots[key]; writeSlots(node, slots); } } }) : ""),
      el("div", { className: "mlb-frame" }, full ? el("img", { src: viewUrl(inputFile(slot.file)), draggable: false }) : el("p", { textContent: "empty" })));
    if (mentions) box.append(el("code", { textContent: mentions, title: "Write this in the prompt" }));
    if (!full || kind === "frame") return box;
    if (kind === "person") box.append(field(key, "name", slot.name, (joined ? "names, in order: Anna, Marco" : "name")));
    if (kind === "place") box.append(field(key, "name", slot.name, "name"));
    if (kind === "free") {
      const role = el("select", { on: { change: () => edit(key, { face_of: role.value }) } }, el("option", { value: "", textContent: "free reference" }),
        ...[1, 2, 3, 4].map((number) => el("option", { value: String(number), textContent: `face of @${number}`, selected: String(slot.face_of) === String(number) })));
      box.append(role);
    }
    if (!slot.face_of) box.append(field(key, "note", slot.note, (kind === "style" || kind === "free" ? "what to take from it" : "what it shows")));
    return box;
  }
  node.studioRefresh = () => {
    const text = value(node, "slots") || "{}";
    if (text === painted) return;
    painted = text;
    const slots = slotsOf(node);
    row.replaceChildren(...PLACES.map((place) => tile(place, slots[place.key])));
  };
  panel(node, 250, el("div", { className: "mlb" }, row));
  node.studioRefresh();
}

// -- the end of a flow ----------------------------------------------------------------

/** The two flows that make a new picture also start from here, next to their fields. */
function setupResult(node) {
  const fresh = el("input", { type: "checkbox", on: { change: () => { (node.properties ||= {}).malaombraFreshSeed = fresh.checked; } } });
  const make = el("button", { type: "button", className: "main", on: { click: async () => {
    const flow = value(node, "flow"), studio = find(STUDIO), bench = studio && readBench(studio);
    try {
      if (flow === "generate") return await start(flow);
      const all = new Map([...bench.inputs, ...bench.outputs].map((item) => [item.id, item]));
      const picked = bench.picks.map((id) => all.get(id)).filter(Boolean), centre = bench.outputs[bench.at.outputs] || bench.inputs[bench.at.inputs];
      if (!picked.length && !centre) throw new Error("Load a picture first");
      await start(flow, picked.length ? picked : [centre]);
    } catch (error) { studio?.studioTell(`Error: ${error.message || error}`, "bad"); }
  } } });
  const bar = el("div", { className: "mlb-column" }, make, el("label", {}, fresh, " new seed every time"));
  panel(node, 52, el("div", { className: "mlb" }, bar));
  node.studioRefresh = () => {
    const flow = value(node, "flow");
    bar.hidden = !["generate", "edit"].includes(flow);
    make.textContent = FLOWS[flow];
    make.disabled = node.mode !== ON;
    fresh.checked = freshSeed(node);
    if (bar.hidden) return;
    const maker = owner(flow, "turbo");
    if (!maker) return;
    const turbo = value(maker, "turbo"), custom = value(maker, "shape") === "width × height";
    const off = { steps: turbo, cfg: turbo, sampler_name: turbo, scheduler: turbo, width: !custom, height: !custom, size: custom };
    for (const [name, state] of Object.entries(off)) if (widget(maker, name)) widget(maker, name).disabled = Boolean(state);
  };
  node.studioRefresh();
}

const SETUPS = { [STUDIO]: setupStudio, [SLOTS]: setupSlots, [RESULT]: setupResult };

app.registerExtension({
  name: "malaombra.images",
  beforeRegisterNodeDef(nodeType, nodeData) {
    const setup = SETUPS[nodeData.name];
    if (!setup) return;
    const created = nodeType.prototype.onNodeCreated, configured = nodeType.prototype.onConfigure, executed = nodeType.prototype.onExecuted;
    nodeType.prototype.onNodeCreated = function () { const result = created?.apply(this, arguments); setup(this); return result; };
    nodeType.prototype.onConfigure = function () {
      const result = configured?.apply(this, arguments);
      this.studioBench = null; // a loaded workflow brings its own pictures
      this.studioRefresh?.();
      return result;
    };
    if (nodeData.name === RESULT) nodeType.prototype.onExecuted = function (output) {
      const result = executed?.apply(this, arguments), found = output?.malaombra_picture?.[0], studio = find(STUDIO);
      if (found && studio) {
        const { flow, ...item } = found;
        const added = addPicture(studio, "outputs", item);
        studio.studioFlow = null;
        studio.studioTell(added ? `${FLOWS[flow]} · ${item.width}×${item.height}` : "Same settings, same picture: change the seed or the text");
      }
      return result;
    };
  },
  setup() {
    // The carousels are not part of the work: a longer list must not make a flow run again.
    const graphToPrompt = app.graphToPrompt;
    app.graphToPrompt = async function () {
      const prompt = await graphToPrompt.apply(this, arguments);
      for (const node of Object.values(prompt.output || {})) if (node.class_type === STUDIO) node.inputs.state = "";
      return prompt;
    };
    const say = (text, kind) => { const studio = find(STUDIO); if (studio?.studioFlow) studio.studioTell(`${FLOWS[studio.studioFlow]} · ${text}`, kind); return studio; };
    let step = "";
    api.addEventListener("executing", ({ detail }) => { step = detail ? stepTitle(detail) : ""; if (step) say(step, "work"); });
    api.addEventListener("progress", ({ detail }) => say(`${step} ${Math.round(100 * detail.value / detail.max)}%`, "work"));
    api.addEventListener("execution_error", ({ detail }) => { const studio = say(detail.exception_message, "bad"); if (studio) studio.studioFlow = null; });
    api.addEventListener("execution_interrupted", () => { const studio = say("Stop"); if (studio) studio.studioFlow = null; });
    setInterval(() => { for (const node of app.graph?._nodes || []) if (SETUPS[node.type]) node.studioRefresh?.(); }, 1500);
  },
});
