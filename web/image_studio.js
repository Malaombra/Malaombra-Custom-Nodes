import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { ask, el, find, govern, groupOf, overCanvas, panel, setValue, stepTitle, value, viewUrl, widget } from "./common.js";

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
/** A picture is known by its name: the server finds its folder. "malaombra" is where the pictures were before. */
const HOME = "Image Studio";
function slotFile(name) {
  const at = name.lastIndexOf("/"), folder = at < 0 ? "" : name.slice(0, at), filename = name.slice(at + 1);
  return [HOME, "malaombra"].includes(folder) ? { filename, type: "studio" } : { filename, subfolder: folder, type: "input" };
}
const entry = (item) => ({ ...item, id: item.file.filename, file: { filename: item.file.filename, type: "studio" } });

// -- sizes: the same sums as nodes/images/nodes.py ----------------------------------

const near16 = (number) => Math.floor(number / 16 + 0.5) * 16;
/** The pixels that a flow will make, or null when the first picture or the task decides them. */
function pixels(maker) {
  const shape = value(maker, "shape");
  if (shape === "width × height") return ["width", "height"].map((name) => Math.floor(value(maker, name) / 16) * 16);
  const ratio = /^(\d+):(\d+)/.exec(shape || ""), long = parseInt(value(maker, "size"));
  if (!ratio || !long) return null;
  const [a, b] = [Number(ratio[1]), Number(ratio[2])], short = Math.max(256, near16(long * Math.min(a, b) / Math.max(a, b)));
  return a >= b ? [long, short] : [short, long];
}
/** A picture within 5% of the limit counts as already there. */
const NEARLY = 1.05;
/** The size of an enlarged picture, or null when it is already as large as the limit. */
function enlarged(item, maker) {
  const factor = parseInt(value(maker, "upscale").replace(/\D+/, "")), limit = parseInt(/\((\d+)/.exec(value(maker, "up_to"))[1]);
  const long = Math.max(item.width, item.height), short = Math.min(item.width, item.height);
  if (long * NEARLY > limit) return null;
  const side = long * factor <= limit ? near16(short * factor) : Math.max(16, Math.floor(short * limit / long / 16) * 16);
  return [item.width, item.height].map((size) => near16(size * side / short));
}
/** The limits of ENLARGE as buttons of the carousels: "2K" → "2K (2048 px)". */
const LIMITS = { "2K": "2K (2048 px)", "4K": "4K (4096 px)" };
const reached = (item, limit) => Math.max(item.width, item.height) * NEARLY > parseInt(/\((\d+)/.exec(LIMITS[limit])[1]);
/** Enlarges to 2K or 4K in one click. The fields of the flow show what was chosen. */
function enlargeTo(item, limit) {
  const maker = owner("upscale", "up_to"), long = Math.max(item.width, item.height), pixels = parseInt(/\((\d+)/.exec(LIMITS[limit])[1]);
  setValue(maker, "up_to", LIMITS[limit]);
  setValue(maker, "upscale", `× ${[2, 4, 8].find((factor) => long * factor >= pixels) || 8}`);
  return start("upscale", [item]);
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
/** Which fields of a flow act now. The others are grey, or not shown at all. */
const RULES = {
  generate(node) {
    const negative = value(node, "negative"), turbo = value(node, "turbo") && !negative, custom = value(node, "shape") === "width × height";
    return { off: { turbo: negative, steps: turbo, cfg: turbo || negative, sampler_name: turbo, scheduler: turbo, width: !custom, height: !custom, size: custom },
      hidden: { negative_prompt: !negative, negative_strength: !negative } };
  },
  edit(node) {
    const { off, hidden } = RULES.generate(node);
    return { off: { ...off, cfg: off.steps }, hidden };
  },
  upscale(node) {
    const creative = String(value(node, "method")).startsWith("creative");
    return { off: { strength: !creative, prompt: !creative, seedvr_file: !String(value(node, "method")).startsWith("faithful") } };
  },
};
const freshSeed = (end) => end.properties?.malaombraFreshSeed !== false;

let starting = Promise.resolve();
/** Sends pictures to one flow. Only that flow runs. */
function start(flow, items = []) {
  const turn = starting.then(async () => {
    const studio = find(STUDIO), end = resultOf(flow);
    if (!end) throw new Error("This flow is not in the workflow");
    if (end.mode !== ON) throw new Error("This flow is off: switch it on above");
    const larger = flow === "upscale" && owner(flow, "up_to"), size = larger && enlarged(items[0], larger);
    if (larger && !size) return studio.studioTell(`This picture is already ${value(larger, "up_to").split(" ")[0]}: there is nothing to enlarge`);
    const maker = ["generate", "edit"].includes(flow) && owner(flow, "seed");
    if (maker && freshSeed(end)) setValue(maker, "seed", Math.floor(Math.random() * 0xffffffff));
    const steps = [...(items.length === 1 && items[0].steps || []), MADE[flow]];
    const about = { note: steps.join(" → "), steps };
    if (maker) about.seed = value(maker, "seed");
    if (["edit", "upscale", "background"].includes(flow)) about.before = items[0].file.filename;
    if (flow === "join") {
      about.parts = items.reduce((sum, item) => sum + (item.parts || 1), 0);
      about.layout = value(owner("join", "layout"), "layout");
    } else if (flow !== "generate" && items.length === 1 && items[0].parts) Object.assign(about, { parts: items[0].parts, layout: items[0].layout });
    const request = JSON.stringify({ flow, pictures: items.map((item) => item.file), about });
    if (studio) widget(studio, "request").value = request;
    widget(end, "request").value = request;
    if (studio) { studio.studioFlow = flow; studio.studioTell(`${FLOWS[flow]}${size ? ` · ${items[0].width}×${items[0].height} → ${size.join("×")}` : ""} · waiting…`, "work"); }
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
    const listed = (items) => (items || []).filter((item) => item.file?.filename).map(entry);
    node.studioBench = { inputs: listed(saved.inputs), outputs: listed(saved.outputs), at: { inputs: 0, outputs: 0, ...saved.at },
      compare: Boolean(saved.compare), picks: (saved.picks || []).map((id) => String(id).split("/").pop()) };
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
  const bench = readBench(node), known = bench[side].findIndex((other) => other.id === item.file.filename);
  if (known < 0) bench[side].push(entry(item));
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
const receive = async (node, file) => addPicture(node, "inputs", { file, note: file.filename, ...await sizeOf(file) });
async function upload(node, files) {
  for (const file of files) if (file.type.startsWith("image/")) await receive(node, await ask(`load?${new URLSearchParams({ title: file.name })}`, file));
}

// -- the clipboard: the server tells whether a picture is copied, because a page inside another may not ask the browser

let copied = { number: 0, picture: false }, answered = -1;
async function lookAtClipboard() {
  if (document.visibilityState !== "visible" || !find(STUDIO)) return;
  try { copied = await ask("clipboard"); } catch { copied = { number: 0, picture: false }; }
  find(STUDIO)?.studioOffer?.();
}
async function paste(node) {
  const { pictures } = await ask("paste", {});
  answered = copied.number;
  for (const file of pictures) await receive(node, file);
}

/** Takes a result out of the drafts. It is moved, not copied: there is always one file. */
async function keep(node, item) {
  await ask("keep", item.file);
  item.kept = true;
  saveBench(node);
}
async function assign(node, item, key) {
  const slotsNode = find(SLOTS);
  if (!slotsNode) throw new Error("Add the Scene References node");
  await keep(node, item); // a slot keeps its picture after a restart
  const slots = slotsOf(slotsNode), before = slots[key] || {};
  slots[key] = { name: before.name || "", note: before.note || "", ...(before.face_of ? { face_of: before.face_of } : {}),
    file: `${HOME}/${item.file.filename}`, ...(item.parts > 1 ? { parts: item.parts, layout: item.layout } : {}) };
  writeSlots(slotsNode, slots);
}

// -- blur: only what is drawn on this page. The files are never touched, and this browser remembers the choice.

const BLUR = "malaombra.studio.blur";
const blurred = () => document.documentElement.classList.contains("mlb-blur");
function blur(on) {
  document.documentElement.classList.toggle("mlb-blur", on);
  try { localStorage.setItem(BLUR, on ? "1" : ""); } catch { /* a browser without storage forgets it */ }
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
  // a click on the carousel gives it the keyboard, so Ctrl+V arrives here and not to the canvas
  const inputs = sides.inputs.box;
  inputs.tabIndex = -1;
  inputs.addEventListener("click", (event) => { if (event.target !== sides.inputs.slot) inputs.focus({ preventScroll: true }); });
  inputs.addEventListener("paste", (event) => {
    const files = [...event.clipboardData?.files || []].filter((file) => file.type.startsWith("image/"));
    event.preventDefault();
    event.stopPropagation();
    attempt(async () => {
      if (copied.number) await lookAtClipboard();
      if (copied.picture) await paste(node);
      else if (files.length) await upload(node, files);
      else tell("No picture is copied");
    })();
  });
  const offer = el("div", { className: "mlb-offer", hidden: true }, el("span", { textContent: "A picture is copied" }),
    button("Paste it here", () => paste(node), { main: true, title: "Or click the carousel and press Ctrl+V" }), button("×", () => { answered = copied.number; }, { title: "Not this one" }));
  inputs.prepend(offer);
  node.studioOffer = () => { offer.hidden = !copied.picture || copied.number === answered; };

  const pick = (id) => {
    const bench = readBench(node);
    bench.picks = bench.picks.includes(id) ? bench.picks.filter((other) => other !== id) : [...bench.picks, id];
    saveBench(node);
    paint();
  };
  /** The picture before the flow, over the left part of the result. The line follows the mouse while the button is held. */
  function slider(item) {
    const before = el("img", { src: viewUrl({ filename: item.before, type: "studio" }), draggable: false });
    const layer = el("div", { className: "mlb-compare" }, before, el("i"), el("small", { textContent: "before" }), el("small", { textContent: "after" }));
    const place = (part) => { node.studioSplit = Math.max(0, Math.min(1, part)); layer.style.setProperty("--split", `${node.studioSplit * 100}%`); };
    const follow = (event) => { const box = layer.getBoundingClientRect(); place((event.clientX - box.left) / box.width); };
    layer.addEventListener("pointerdown", (event) => { if (event.button === 0) { layer.setPointerCapture(event.pointerId); follow(event); } });
    layer.addEventListener("pointermove", (event) => { if (event.buttons & 1) follow(event); });
    layer.addEventListener("click", (event) => event.stopPropagation());
    before.addEventListener("error", () => { layer.remove(); tell("The picture before this one is no longer in the folder"); }, { once: true });
    place(node.studioSplit ?? 0.5);
    return layer;
  }
  function picture(side, index, place) {
    const bench = readBench(node), item = bench[side][index];
    if (!item) return el("div", { className: `mlb-shot ${place}` });
    const order = bench.picks.indexOf(item.id);
    const image = el("img", { src: viewUrl(item.file), draggable: false, title: item.note || "" });
    // a draft does not survive a restart of ComfyUI: it leaves the list by itself
    image.addEventListener("error", async () => {
      const answer = await api.fetchApi(`/malaombra/studio/picture?${new URLSearchParams({ filename: item.file.filename })}`).then((reply) => reply.json()).catch(() => null);
      if (!answer?.gone) return; // ComfyUI is closed, restarting or not updated yet: nothing is lost
      bench[side] = bench[side].filter((other) => other !== item);
      saveBench(node);
      paint();
    }, { once: true });
    const compare = side === "outputs" && place === "centre" && bench.compare && item.before;
    const box = el("div", { className: `mlb-shot ${place}`, on: { click: () => { bench.at[side] = index; saveBench(node); paint(); } } });
    // the frame has the shape of the picture, so the circle lies on its corner
    const fit = el("div", { className: "mlb-fit" }, image);
    fit.style.setProperty("--shape", (item.width || 1) / (item.height || 1));
    box.append(fit);
    if (compare) fit.append(slider(item));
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
      : [el("p", { textContent: (input ? "Load a picture, drop it here, or click here and press Ctrl+V" : "The results appear here") })]));
    parts.about.textContent = item ? [item.note, `${item.width}×${item.height}`, item.seed !== undefined && `seed ${item.seed}`, item.parts > 1 && `${item.parts} joined`].filter(Boolean).join(" · ") : "";
    const send = (flow) => () => start(flow, [item]);
    const off = (flow) => ({ off: !item || !isOn(flow) });
    parts.tools.replaceChildren(
      ...(input ? [button("Load", () => picker.click(), { main: true })]
        : [button(item?.kept ? "Saved" : "Save", async () => { await keep(node, item); tell(`Saved in ${HOME}/Output: ${item.file.filename}`); },
          { off: !item || item.kept, title: "Moves it out of the drafts, which are emptied when ComfyUI starts" })]),
      button("Edit", send("edit"), off("edit")), ...Object.keys(LIMITS).map((limit) => {
        const done = item && reached(item, limit);
        return button(`Enlarge ${limit}`, () => enlargeTo(item, limit), { off: off("upscale").off || done, title: done ? `Already ${limit}` : `Enlarges to ${LIMITS[limit]} with the method chosen in ENLARGE` });
      }), button("Remove background", send("background"), off("background")),
      ...(input ? [] : [el("button", { type: "button", className: bench.compare ? "on" : "", textContent: "Before / after", disabled: !item?.before,
        title: "Shows the picture before the flow: drag the line left and right", on: { click: attempt(() => { bench.compare = !bench.compare; saveBench(node); }) } })]),
      button("Open folder", () => ask("open", item ? item.file : {}), { title: "Shows this picture in its folder" }),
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
      button("Clear selection", () => { bench.picks = []; saveBench(node); }, { off: !picked.length }),
      el("i", { className: "mlb-line" }), el("button", { type: "button", className: blurred() ? "on" : "", textContent: "Blur pictures",
        title: "Hides the pictures behind a blur, only on this screen: the files do not change", on: { click: attempt(() => blur(!blurred())) } }));
    switches.replaceChildren(el("span", { textContent: `Flows:` }), ...Object.entries(FLOWS).map(([flow, label]) => {
      const on = isOn(flow);
      return el("button", { type: "button", className: `mlb-switch${on ? " on" : ""}`, disabled: !resultOf(flow), title: "Switch this flow on or off", textContent: label,
        on: { click: attempt(() => switchFlow(flow, !on)) } });
    }));
    for (const side of SIDES) paintSide(side);
    node.studioOffer();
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
      el("div", { className: "mlb-frame" }, full ? el("img", { src: viewUrl(slotFile(slot.file)), draggable: false }) : el("p", { textContent: "empty" })));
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

/** The flows with fields of their own also start from here, next to them. */
const STARTS = ["generate", "edit", "upscale"];
/** What a flow would work on now: the selected pictures, or the one in the centre. */
function chosen() {
  const studio = find(STUDIO);
  if (!studio) return [];
  const bench = readBench(studio), all = new Map([...bench.inputs, ...bench.outputs].map((item) => [item.id, item]));
  const picked = bench.picks.map((id) => all.get(id)).filter(Boolean), centre = bench.outputs[bench.at.outputs] || bench.inputs[bench.at.inputs];
  return picked.length ? picked : centre ? [centre] : [];
}
function setupResult(node) {
  const fresh = el("input", { type: "checkbox", on: { change: () => { (node.properties ||= {}).malaombraFreshSeed = fresh.checked; } } });
  const make = el("button", { type: "button", className: "main", on: { click: async () => {
    const flow = value(node, "flow"), studio = find(STUDIO), items = chosen();
    try {
      if (flow === "generate") return await start(flow);
      if (!items.length) throw new Error("Load a picture first");
      await start(flow, flow === "upscale" ? items.slice(0, 1) : items);
    } catch (error) { studio?.studioTell(`Error: ${error.message || error}`, "bad"); }
  } } });
  const result = el("span", { className: "mlb-about" }), seeds = el("label", {}, fresh, " new seed every time");
  const bar = el("div", { className: "mlb-column" }, make, result, seeds);
  panel(node, 76, el("div", { className: "mlb" }, bar));
  node.studioRefresh = () => {
    const flow = value(node, "flow");
    bar.hidden = !STARTS.includes(flow);
    seeds.hidden = flow === "upscale";
    make.textContent = FLOWS[flow];
    make.disabled = node.mode !== ON;
    fresh.checked = freshSeed(node);
    const maker = RULES[flow] && owner(flow, flow === "upscale" ? "up_to" : "turbo");
    if (maker) govern(maker, RULES[flow]);
    if (bar.hidden) return;
    if (flow === "upscale") {
      const [item] = chosen(), size = item && maker && enlarged(item, maker);
      result.textContent = !item ? "" : size ? `${item.width}×${item.height} → ${size.join("×")}` : `${item.width}×${item.height}: nothing to enlarge`;
      return;
    }
    const size = owner(flow, "size") && pixels(owner(flow, "size"));
    result.textContent = size ? `${size.join(" × ")} px` : "shape chosen by itself";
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
    try { blur(Boolean(localStorage.getItem(BLUR))); } catch { /* no storage: it starts off */ }
    // ComfyUI gives the wheel to its notes, and then the canvas does not zoom over them
    const note = window.LiteGraph.registered_node_types.MarkdownNote?.prototype;
    if (note) {
      const added = note.onAdded;
      note.onAdded = function () {
        for (const item of this.widgets || []) if (item.element) overCanvas(item.element, true);
        return added?.apply(this, arguments);
      };
    }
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
    setInterval(lookAtClipboard, 2000);
  },
});
