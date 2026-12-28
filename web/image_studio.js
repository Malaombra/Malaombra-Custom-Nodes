import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { ask, copy, el, find, govern, groupOf, overCanvas, panel, setValue, stepTitle, value, viewUrl, visit, widget } from "./common.js";
import { addToSheet, character, setupCharacter, SHEET } from "./character.js";
import { GROUPS, readPeople } from "./people.js";
import { countDown, keyOf, learnSheets, makingFor, sheetCard, sheetOf, sheetsLeft, underway } from "./sheets.js";
import { faceBadge, faceText, measure } from "./faces.js";
import { folder, pictureGrid, readFolder, smallUrl } from "./image_folder.js";
import { centres, setupSheet } from "./join_sheet.js";
import { maskSheet, openMask } from "./mask.js";
import { wordsOf } from "./loras.js";
import { LORAS, modelOf } from "./models.js";
import { offered, SAMPLING, settled } from "./sampling.js";
import { GRID, setupGrid, watchTests } from "./grid.js";
import { BATCH, setupBatch, watchBatch } from "./batch.js";
import { testing } from "./later.js";
import { again } from "./again.js";
import { post, sendToTelegram, setupTelegram, TELEGRAM, watchTelegram } from "./telegram.js";
import { allTexts, beginsLike, CUSTOM, FILLED, learnTexts, offerRewriting, presets, readPresets, savedFields } from "./presets.js";
import { followModel, offerTemplate, templateOf } from "./template.js";
import { drawing } from "./row.js";

const JOINER = "MalaombraReferenceBoard", STUDIO = "MalaombraImageStudio", INPUT = "MalaombraStudioInput", RESULT = "MalaombraStudioResult", SLOTS = "MalaombraSceneReferences";
const FLOWS = { generate: "Generate", edit: "Edit", character: "Character", detailer: "Detailer", join: "Join", upscale: "Enlarge", background: "Background" };
const SEEDED = ["generate", "edit", "character", "detailer"]; // the flows where another seed gives another picture
/** What a result says about where it comes from. */
const MADE = { generate: "Generated", edit: "Edited", character: "Character", join: "Joined", upscale: "Enlarged", background: "Background removed", detailer: "Detailed" };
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
/** Which slot of the scene has each picture. */
function usedPictures() {
  const node = find(SLOTS), used = new Map();
  for (const [key, slot] of Object.entries(node ? slotsOf(node) : {})) if (slot?.file) used.set(slot.file.split("/").pop(), key);
  return used;
}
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

// -- sizes: the same sums as nodes/images/nodes.py ----------------------------------

const near16 = (number) => Math.floor(number / 16 + 0.5) * 16;
/** The pixels that a flow will make with this shape. */
function pixels(maker, shape = value(maker, "shape")) {
  if (shape === "width × height") return ["width", "height"].map((name) => Math.floor(value(maker, name) / 16) * 16);
  const ratio = /^(\d+):(\d+)/.exec(shape || ""), long = parseInt(value(maker, "size"));
  if (!ratio || !long) return null;
  const [a, b] = [Number(ratio[1]), Number(ratio[2])], short = Math.max(256, near16(long * Math.min(a, b) / Math.max(a, b)));
  return a >= b ? [long, short] : [short, long];
}
const MODELS = { krea: "Krea 2", qwen: "Qwen Image", h3_image: "H3 Image" };
/** A character sheet is always made with the model of CHARACTER, whatever EDIT has: `PresetFiles` in nodes/images/nodes.py. */
const editor = () => modelOf(sheetOf(owner("edit", "task")) ? "character" : "edit");
const withH3 = () => editor() === "h3_image";
/** The preset that still counts: once its text is replaced it is an edit like the others, as in nodes/images/nodes.py. */
function presetOf(maker) {
  const task = value(maker, "task"), text = (value(maker, "prompt") || "").trim();
  return !text || sheetOf(maker) || beginsLike(text, task) ? task : "none";
}
/** The shape of EDIT, or nothing when the result has the size of the base picture. Some presets have a shape of their own. */
const editShape = (maker) => { const shape = value(maker, "shape"); return shape === "automatic" ? ownShapes[presetOf(maker)] : shape; };
/** The size that EDIT makes: H3 Image works in larger steps. */
function edited(maker, items) {
  const sheet = sheetOf(maker);
  if (sheet && value(maker, "shape") === "automatic") return [sheet.width, sheet.height];
  const shape = editShape(maker), size = shape && pixels(maker, shape), like = baseOf(items) || items[0];
  if (!shape) return like && [like.width, like.height];
  return size && withH3() ? size.map((side) => Math.round(side / 32) * 32) : size;
}
/** The place of the base picture among those that go in EDIT, -1 when there is none: `base_of` in nodes/images/nodes.py. */
function baseAt(items) {
  const base = value(owner("edit", "base") || {}, "base") ?? "1";
  return items.length < 2 ? items.length - 1 : /^\d/.test(base) ? (Number(base) <= items.length ? Number(base) - 1 : 0) : -1;
}
const baseOf = (items) => items[baseAt(items)];
/** A mask counts when the result has the size of the base picture and no preset writes the request: `EditSize` in nodes/images/nodes.py. */
const masking = (items) => { const maker = owner("edit", "base"); return Boolean(maker && baseOf(items) && presetOf(maker) === "none" && value(maker, "shape") === "automatic"); };
/** What saving a mask changes in EDIT, when it would not count now. */
function maskNote(items) {
  const maker = owner("edit", "base"), preset = maker && presetOf(maker);
  if (!maker || masking(items)) return "";
  return preset !== "none" ? `The preset '${preset}' makes a whole new picture. Saving the mask sets the preset to 'none': then write the change in the prompt.`
    : "Saving the mask sets the shape to 'automatic': the result has the size of this picture.";
}
/** The masks are kept by the INPUT node of their flow, one for each of the last pictures that were painted. */
const PAINTED = ["edit", "detailer"], MASKS = 8;
const masksOf = (node) => node?.properties?.malaombraMasks || {};
/** Another picture may have the name of one that was deleted: the mask is not for that one. */
const strokesOf = (item, flow = "edit") => { const kept = masksOf(inputOf(flow))[item.id]; return kept?.of === item.version ? kept.strokes : null; };
const maskOf = (items) => masking(items) ? strokesOf(baseOf(items)) : null;
function keepMask(node, { id, version }, strokes) {
  const { [id]: _, ...others } = masksOf(node), maker = value(node, "flow") === "edit" && owner("edit", "base");
  app.graph.beforeChange?.(node);
  if (strokes && maker) { // whoever paints a mask wants it to count
    if (presetOf(maker) !== "none") setValue(maker, "task", "none");
    setValue(maker, "shape", "automatic");
    if (maker.properties?.malaombraFields) maker.properties.malaombraFields.shape = "automatic";
  }
  (node.properties ||= {}).malaombraMasks = Object.fromEntries([...Object.entries(others), ...(strokes ? [[id, { of: version, strokes }]] : [])].slice(-MASKS));
  app.graph.afterChange?.(node); // Ctrl+Z, and the workflow has something to save
}
/** What the flow reads: the mask of the base among these pictures. The DETAILER has one picture at a time. */
function writeMask(items, flow = "edit") {
  const node = inputOf(flow), edits = flow === "edit", strokes = node && (edits ? maskOf(items) : strokesOf(items[0], flow));
  if (node) setValue(node, "mask", strokes ? JSON.stringify({ picture: edits ? baseAt(items) : 0, strokes }) : "");
}
/** The pictures of the last start, if it was of this flow: the button Run of ComfyUI sends them again, so the mask must be the one that they have now. */
function lastSent(wanted) {
  const studio = find(STUDIO), all = studio && allOf(studio);
  try {
    const { flow, pictures } = JSON.parse(value(studio, "request")), items = pictures.map((file) => all.get(file.filename));
    return flow === wanted && items.every(Boolean) ? items : [];
  } catch { return []; }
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
/** The buttons 2K and 4K. The fields of the flow show what was chosen. */
function enlargeTo(event, item, limit) {
  const maker = owner("upscale", "up_to"), long = Math.max(item.width, item.height), pixels = parseInt(/\((\d+)/.exec(LIMITS[limit])[1]);
  setValue(maker, "up_to", LIMITS[limit]);
  setValue(maker, "upscale", `× ${[2, 4, 8].find((factor) => long * factor >= pixels) || 8}`);
  return use(event, "upscale", [item]);
}

// -- the flows ----------------------------------------------------------------------

const endOf = (type) => (flow) => app.graph?._nodes?.find((node) => node.type === type && value(node, "flow") === flow);
const resultOf = endOf(RESULT), inputOf = endOf(INPUT);
/** A button runs only its own flow, so nothing has to be switched off. A flow that was muted wakes up when its button is pressed. */
function wake(end) {
  if (end.mode === ON) return;
  for (const node of groupOf(end)) if (node.mode === OFF) node.mode = ON;
  end.mode = ON;
}
/** The node of a flow that has this field: the subgraph shows the fields of its steps. */
const owner = (flow, field) => { const end = resultOf(flow); return end && groupOf(end).find((node) => node !== end && widget(node, field)); };
/**
 * Turbo cannot read a negative prompt, so only one of the two switches is on: the last one that was turned on. Without the
 * negative prompt turbo comes back, if that is what had switched it off.
 */
function oneSwitch(node) {
  if (node.studioTurning) return; // the rules are read more than once before the switch moves
  const turbo = value(node, "turbo"), negative = value(node, "negative"), before = node.studioNegative, kept = (node.properties ||= {});
  const turn = (name, on) => {
    node.studioTurning = true;
    queueMicrotask(() => { node.studioTurning = false; setValue(node, name, on); }); // not in the middle of a drawing
  };
  node.studioNegative = negative;
  if (turbo && negative && before) {
    node.studioNegative = false;
    delete kept.malaombraTurbo;
    turn("negative", false);
  } else if (turbo && negative) {
    kept.malaombraTurbo = true;
    turn("turbo", false);
  } else if (!negative && kept.malaombraTurbo) {
    delete kept.malaombraTurbo;
    turn("turbo", true);
  }
}
/** The switch of turbo and the main model write the settings of the sampler in the fields. After that they are free to change. */
function settle(node, flow) {
  if (node.studioTurning) return;
  const next = settled(node.properties ||= {}, { flow, found: flow === "edit" ? editor() : modelOf(flow), turbo: Boolean(value(node, "turbo")), now: SAMPLING.map((name) => value(node, name)) });
  if (next) queueMicrotask(() => SAMPLING.forEach((name, at) => setValue(node, name, next[at]))); // not in the middle of a drawing
}
/** The two switches and the settings of a flow. */
function sampling(node, flow) {
  if (!(flow === "edit" && withH3())) oneSwitch(node);
  settle(node, flow);
}
/** Only the samplers and the schedulers that are worth choosing. ComfyUI makes the fields again now and then, with the whole list. */
function shortLists(node) {
  for (const name of ["sampler_name", "scheduler"]) {
    const item = widget(node, name), all = item?.options?.values;
    if (!Array.isArray(all)) continue;
    const few = offered(name, all, item.value);
    if (few.length === all.length) continue;
    item.options.values = few;
    item.options = item.options; // tells ComfyUI
  }
}
const SIZED = ["shape", "size", "width", "height"], sizeOf = (node) => SIZED.map((name) => value(node, name));
const within = (side) => Math.max(256, Math.min(4096, near16(side)));
/**
 * Shape, long side, width and height say the same thing, so none of them is ever locked: whoever writes a width or a height
 * gets that size, and a new long side keeps the proportions. Width and height always show what the shape gives. `like` is the
 * picture whose size the result has, if any.
 */
function followSize(node, like) {
  const now = sizeOf(node), last = node.studioSize || now;
  node.studioSize = now;
  if (node.studioSizing) return;
  const [shape, size, width, height] = now, moved = (name) => now[SIZED.indexOf(name)] !== last[SIZED.indexOf(name)], next = {};
  const of = (wide, tall, scale = 1) => { [next.width, next.height] = [wide, tall].map((side) => within(side * scale)); };
  const long = (wide, tall) => of(wide, tall, parseInt(size) / Math.max(wide, tall));
  if (!moved("shape") && (moved("width") || moved("height"))) next.shape = CUSTOM;
  else if (!moved("shape") && moved("size") && shape === CUSTOM) long(width, height);
  else if (!moved("shape") && moved("size") && like) { next.shape = CUSTOM; long(like.width, like.height); }
  else if (shape !== CUSTOM) { if (like) of(like.width, like.height); else [next.width, next.height] = pixels(node, shape) || [width, height]; }
  const changed = Object.entries(next).filter(([name, one]) => value(node, name) !== one);
  if (!changed.length) return;
  node.studioSizing = true;
  queueMicrotask(() => { // not in the middle of a drawing
    for (const [name, one] of changed) setValue(node, name, one);
    node.studioSize = sizeOf(node);
    node.studioSizing = false;
  });
}
/** What GENERATE and EDIT do not use now. It is not shown; what is shown can always be changed. */
function unused(node) {
  const negative = Boolean(value(node, "negative")), h3 = widget(node, "task") && withH3();
  // a workflow from before 2026-12-27 has one cfg for both
  return { turbo: h3, negative: h3, negative_prompt: h3 || !negative, negative_strength: h3 || !negative, cfg: !h3 && negative && Boolean(widget(node, "negative_strength")) };
}
/** The button that writes a template in the prompt, for the model of that flow. With a preset the template is the text of the preset. */
const TEMPLATES = {
  generate(node) {
    const fresh = () => templateOf("generate");
    followModel(node, "generate", fresh);
    offerTemplate(node, fresh);
  },
  edit(node) {
    const fresh = () => {
      const { items } = going("edit"), base = Math.max(0, baseAt(items));
      return templateOf("edit", base + 1, items.length > 1 ? items.findIndex((_, at) => at !== base) + 1 : 0);
    };
    followModel(node, "edit", fresh, allTexts());
    offerRewriting(node, writeFields, (preset) => Boolean(sheetOf(node, preset)));
    offerTemplate(node, () => presets()[value(node, "task")] || fresh());
  },
  character: (node) => offerTemplate(node, () => templateOf("character", 1, sent("character").some((item) => roleOf(item) === "photo") ? 1 : 0)),
};
const MOST = 100;
/** How many pictures the button of a flow makes, one after the other. */
const batchOf = (maker) => Math.max(1, Math.min(MOST, Math.round(Number(maker && value(maker, "batch")) || 1)));
/** What a preset writes in the fields, for what it makes and as the user saved it. Nothing when it leaves them alone. */
function filledBy(node, task) {
  const made = madeFor(node, task), saved = savedFields(task);
  return (made || saved) && { ...made, ...saved };
}
function madeFor(node, task) {
  const sheet = sheetOf(node, task);
  if (!sheet) return ownShapes[task] && { shape: ownShapes[task], denoise: 1 };
  const { width, height, views } = sheet, far = (size) => Math.abs(parseInt(size) - Math.max(width, height));
  const size = [...widget(node, "size").options.values].sort((a, b) => far(a) - far(b))[0]; // the nearest of the list
  return { shape: CUSTOM, size, width, height, batch: views.length, denoise: 1 };
}
function fillFields(node) {
  if (!Object.keys(presets()).length) return;
  const task = value(node, "task"), kept = (node.properties ||= {}), before = kept.malaombraFieldsFor ?? "none";
  kept.malaombraFieldsFor = task;
  if (before === task) return;
  const now = () => Object.fromEntries(FILLED.map((name) => [name, value(node, name)]));
  if (!filledBy(node, before) || !kept.malaombraFields) kept.malaombraFields = now();
  if (kept.malaombraBatchFor && kept.malaombraBatch) kept.malaombraFields.batch = kept.malaombraBatch; // saved before 2026-12-27 with a sheet on
  delete kept.malaombraBatchFor;
  writeFields(node);
}
/** Writes these fields, or those of the preset: what it does not fill is as the user had it. */
function writeFields(node, next = { ...node.properties?.malaombraFields, ...filledBy(node, value(node, "task")) }) {
  node.studioSizing = true;
  queueMicrotask(() => { // not in the middle of a drawing
    for (const name of FILLED) if (next[name] !== undefined) setValue(node, name, next[name]);
    node.studioSize = sizeOf(node); // these were not written by hand
    node.studioSizing = false;
    resultOf("edit")?.studioRefresh?.();
  });
}
/** The size of a detailed picture: `grown` in malaombra/detail.py. */
function detailed(item, maker) {
  const factor = Math.max(1, Math.min(parseFloat(String(value(maker, "enlarge")).replace(/[^\d.]+/, "")) || 1, 4096 / Math.max(item.width, item.height)));
  return [item.width, item.height].map((side) => Math.floor(side * factor + 0.5));
}
let ways = {}; // preset of DETAILER -> the fields that it fills, as malaombra/detail.py has them
function fillWay(node) {
  const way = value(node, "way"), kept = (node.properties ||= {}), before = kept.malaombraWay;
  if (way === before || !ways[way]) return;
  kept.malaombraWay = way;
  if (before) queueMicrotask(() => { for (const [name, one] of Object.entries(ways[way])) setValue(node, name, one); }); // not in the middle of a drawing
}
/** Which fields of a flow act now. The others are grey, or not shown at all. */
const RULES = {
  generate(node) {
    TEMPLATES.generate(node);
    sampling(node, "generate");
    followSize(node);
    return { hidden: unused(node) };
  },
  edit(node) {
    TEMPLATES.edit(node);
    fillPrompt(node);
    fillFields(node);
    sampling(node, "edit");
    const { items } = going("edit"), base = baseOf(items);
    followSize(node, !editShape(node) && (sheetOf(node) || base || items[0]));
    // with one picture there is nothing to choose, and a sheet uses them all; without a base there is nothing to start from
    return { hidden: { ...unused(node), base: entering < 2 || Boolean(sheetOf(node)), denoise: !sheetOf(node) && entering > 1 && !base } };
  },
  upscale(node) {
    const creative = String(value(node, "method")).startsWith("creative");
    return { off: { strength: !creative, prompt: !creative, seedvr_file: !String(value(node, "method")).startsWith("faithful") } };
  },
  background: (node) => ({ off: { colour: Boolean(value(node, "transparent")), margin: !value(node, "crop") } }),
  character(node) {
    TEMPLATES.character(node);
    const given = sent("character"), photo = value(node, "shape") === "automatic" && given.find((one) => roleOf(one) === "photo");
    followSize(node, photo);
    return { hidden: { denoise: !photo, clothes: given.some((one) => roleOf(one) === "outfit") } };
  },
  detailer(node) {
    fillWay(node);
    const given = sent("detailer");
    return { hidden: { area: given.length > 0 && given.every((item) => strokesOf(item, "detailer")), texture: !value(node, "only_texture") } };
  },
};
const RULED = { generate: "turbo", edit: "turbo", upscale: "up_to", background: "transparent", character: "clothes", detailer: "way" }; // a field that only the node of that flow has

let ownShapes = {}; // preset -> shape, as nodes/images/nodes.py has them
/** The preset that puts one person in the place of another, when that is what EDIT will do. */
const swapping = () => { const maker = owner("edit", "base"), preset = maker && presetOf(maker); return / swap$/.test(preset) ? preset : ""; };
let entering = 0; // how many pictures go in EDIT now
/**
 * A preset writes its text in the prompt, where it can be changed. What was added after the text of a preset follows to
 * the next one; a prompt written by hand comes back with "none".
 */
function fillPrompt(node) {
  const task = value(node, "task"), last = node.studioTask;
  if (task === last || !Object.keys(presets()).length) return;
  const now = { "free edit": "none", "character sheet": "all views in one picture" }[task]; // their names until December 2026
  if (now) return setValue(node, "task", now);
  node.studioTask = task;
  const text = value(node, "prompt") || "", old = presets()[last] || "", ready = presets()[task] || "", mine = (node.properties ||= {});
  let next = text;
  if (last === undefined) next = text.trim() ? text : ready;
  else {
    const added = old && text.startsWith(old) ? text.slice(old.length) : null;
    if (added === null && text.trim()) mine.malaombraOwnPrompt = text;
    next = ready ? ready + (added || "") : mine.malaombraOwnPrompt || added?.trim() || "";
  }
  if (next !== text) queueMicrotask(() => setValue(node, "prompt", next)); // not in the middle of a drawing
}
const freshSeed = (end) => end.properties?.malaombraFreshSeed !== false;

/** Says how a flow is going, in the Image Studio and on the card of the flow. */
function report(flow, text, kind) {
  find(STUDIO)?.studioTell(text, kind);
  resultOf(flow)?.studioSay?.(text, kind);
}
/** A button of the Image Studio opens the card of a flow, with these pictures going in. With Ctrl it starts the flow. */
function use(event, flow, items = []) {
  const end = resultOf(flow);
  if (!end) throw new Error("This flow is not in the workflow");
  if (items.length) feeds[flow] = items.map((item) => item.id);
  // a character sheet starts only from its card, where the character is chosen
  if ((event?.ctrlKey || event?.metaKey) && !(flow === "edit" && sheetOf(owner(flow, "task")))) return begin(flow, items);
  wake(end);
  end.studioSay("");
  visit(end);
}

const left = {}; // flow -> how many of its pictures are still to come, when a button asked for more than one
let beginning = Promise.resolve();
/** What each picture gives to a photo of the character: ROLES in malaombra/character.py. */
const ROLES = { photo: "photo to do again", pose: "pose", outfit: "outfit", place: "place" };
const roles = {}; // picture -> its role, while the page is open
const roleOf = (item) => roles[item.id] || "photo";
/** The button of a flow: `batch` pictures, one after the other. CHARACTER makes them for each photo or pose, DETAILER one for each picture. */
function begin(flow, items = []) {
  const times = batchOf(owner(flow, "batch")), more = (pictures) => Array.from({ length: times }, (_, turn) => ({ pictures, turn }));
  if (flow === "detailer") return series(flow, items, items.map((item) => ({ pictures: [item], turn: 0 })));
  if (flow !== "character") return times > 1 ? series(flow, items, more(items)) : start(flow, items);
  const alone = (item) => ["photo", "pose"].includes(roleOf(item));
  const shared = items.filter((item) => !alone(item)), each = items.filter(alone);
  return series(flow, items, (each.length ? each.map((item) => [item, ...shared]) : [shared]).flatMap(more));
}
/** A character sheet: one picture for each view, and more tries of it. The server skips the tries that are not needed any more. */
function beginSheet(sheet, name, views, tries) {
  const { items, stop, text } = going("edit"), run = Date.now().toString(36);
  if (stop) throw new Error(text);
  underway.set(keyOf({ character: name, group: sheet.group }), { left: views.length * tries, tries });
  return series("edit", items, views.flatMap((view) => Array.from({ length: tries }, (_, turn) => ({ pictures: items, turn, sheet: { character: name, group: sheet.group, view, run } }))));
}
/** GENERATE with its switch on: the DETAILER goes on with the new picture, with its own fields. It makes what the prompt of the picture says. */
async function goOn(id, { flow, prompt }) {
  const item = allOf(find(STUDIO)).get(id);
  if (item && resultOf(flow)) await series(flow, [item], [{ pictures: [item], turn: 0, prompt }]);
}
/** What the end of GENERATE has to start, as its switch says now. */
function afterGenerate() {
  const maker = resultOf("detailer") && owner("generate", "detailer");
  return maker && value(maker, "detailer") ? { then: { flow: "detailer", prompt: value(maker, "prompt") } } : {};
}
/** The flow that is working after one of these is done. */
const nextFlow = (flow) => [flow, ...Object.keys(left)].find((one) => left[one]) || null;
/** Several starts of one flow. `shown` are the pictures that its INPUT shows meanwhile. */
function series(flow, shown, jobs) {
  const turn = beginning.then(() => startAll(flow, shown, jobs)); // a second press waits: the first one is moving the seed
  beginning = turn.catch(() => {});
  return turn;
}
async function startAll(flow, shown, all) {
  const maker = owner(flow, "seed"), seed = maker && value(maker, "seed"), fixed = maker && !freshSeed(resultOf(flow));
  feeds[flow] = shown.map((item) => item.id);
  left[flow] = (left[flow] || 0) + all.length;
  const album = all.length > 1 && flow !== "character" ? { id: `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`, of: all.length } : undefined; // they go to Telegram together
  let asked = 0;
  try {
    for (const { pictures, turn, sheet, prompt } of all) {
      if (fixed) setValue(maker, "seed", seed + turn);
      await start(flow, pictures, { shown: feeds[flow], sheet, prompt, album: sheet ? undefined : album });
      asked++;
    }
  } catch (error) {
    left[flow] = Math.max(0, left[flow] - (all.length - asked)); // those already in the queue still come
    for (const { sheet } of all.slice(asked)) if (sheet) countDown(keyOf(sheet));
    throw error;
  } finally { if (fixed) setValue(maker, "seed", seed); }
}
const toGo = (flow) => flow === "edit" && underway.size ? sheetsLeft() : left[flow] || 0;
const waitingFor = (flow) => toGo(flow) > 1 ? ` · ${toGo(flow)} to go` : "";
let starting = Promise.resolve();
/** Sends pictures to one flow. Only that flow runs. `shown` are those that its INPUT shows, when they are more; `sheet` is the view of a character sheet, `prompt` that of the picture when the DETAILER goes on by itself. */
function start(flow, items = [], { shown, sheet, prompt, album } = {}) {
  const turn = starting.then(async () => {
    const studio = find(STUDIO), end = resultOf(flow);
    if (!end) throw new Error("This flow is not in the workflow");
    wake(end);
    const larger = flow === "upscale" && owner(flow, "up_to"), size = larger && enlarged(items[0], larger);
    if (larger && !size) return report(flow, `This picture is already ${value(larger, "up_to").split(" ")[0]}: there is nothing to enlarge`);
    if (items.length) feeds[flow] = shown || items.map((item) => item.id);
    const maker = SEEDED.includes(flow) && owner(flow, "seed");
    if (maker && widget(maker, "turbo")) for (let turn = 0; turn < 2; turn++) { // the main model may have changed a moment ago; first the switches move, then the settings
      sampling(maker, flow);
      await null;
    }
    if (flow === "detailer") { // the preset may have changed a moment ago
      fillWay(maker);
      await null;
    }
    if (maker && freshSeed(end)) setValue(maker, "seed", Math.floor(Math.random() * 0xffffffff));
    const steps = [...(items.length === 1 && items[0].steps || []), MADE[flow] + (flow === "edit" && withH3() ? " with H3 Image" : "")];
    const about = { note: steps.join(" → "), steps };
    if (maker) about.seed = value(maker, "seed");
    if (PAINTED.includes(flow)) writeMask(items, flow);
    // the pictures of a character are not in the carousels: there is nothing to compare them with there
    const own = Boolean(sheet) || flow === "character", before = own ? null : flow === "edit" ? baseOf(items) : ["upscale", "background", "detailer"].includes(flow) && items[0];
    if (own) about.note = about.steps = undefined;
    if (before) about.before = before.file.filename;
    if (flow === "edit" && !own && items.length > 1) about.from = items.map((item) => item.id); // the face score compares the result with each of them
    const more = sheet ? { sheet } : flow === "character" ? { roles: items.map(roleOf) } : {};
    if (flow === "character") more.person = character().name;
    if (prompt) more.prompt = prompt;
    if (flow === "join") {
      about.parts = items.reduce((sum, item) => sum + (item.parts || 1), 0);
      const joiner = owner("join", "layout"), layout = value(joiner, "layout");
      about.layout = layout === "custom" && about.parts === items.length ? centres(joiner, items) : layout;
    } else if (!own && flow !== "generate" && items.length === 1 && items[0].parts) Object.assign(about, { parts: items[0].parts, layout: items[0].layout });
    const pictures = items.map((item) => item.file), request = JSON.stringify({ flow, pictures, about, draft: Boolean(studio && readBench(studio).draft), album, ...more, ...(flow === "generate" ? afterGenerate() : {}) });
    // without the seed and the notes: the same pictures are not read again for another seed
    if (studio) widget(studio, "request").value = JSON.stringify({ flow, pictures, ...more });
    widget(end, "request").value = request;
    if (studio) { studio.studioFlow = prompt && left.generate ? "generate" : flow; report(flow, `${FLOWS[flow]}${size ? ` · ${items[0].width}×${items[0].height} → ${size.join("×")}` : ""} · waiting…${waitingFor(flow)}`, "work"); }
    await app.queuePrompt(0, 1, [String(end.id)]);
    if (album) widget(end, "request").value = JSON.stringify({ ...JSON.parse(widget(end, "request").value), album: undefined }); // only this job is of the series, not what starts later
    const wrong = Object.values(app.lastNodeErrors || {})[0]?.errors?.[0];
    if (wrong) throw new Error([wrong.message, wrong.details].filter(Boolean).join(": "));
  });
  starting = turn.catch(() => { const studio = find(STUDIO); if (studio) studio.studioFlow = null; });
  return turn;
}

// -- the test grid ------------------------------------------------------------------

/** Turbo writes its settings first, then these values go over them. */
async function writeCell(maker, { turbo, ...values }) {
  if (turbo !== undefined && turbo !== value(maker, "turbo")) {
    setValue(maker, "turbo", turbo);
    for (let turn = 0; turn < 2; turn++) { // first the switches move, then the settings
      sampling(maker, "edit");
      await null;
    }
  }
  for (const [name, one] of Object.entries(values)) setValue(maker, name, one);
}
/** The pixels of a test whose long side is at most `most`. */
function tested(maker, items, most) {
  const size = edited(maker, items), scale = most && size ? Math.min(1, most / Math.max(...size)) : 1;
  return size?.map((side) => editShape(maker) && scale < 1 ? within(side * scale) : Math.round(side * scale));
}
const REMEMBERED = ["malaombraWithTurbo", "malaombraSampling", "malaombraSamplings", "malaombraSamplingFor", "malaombraTurbo"]; // what `settle` and `oneSwitch` keep
/** The pictures of a grid: EDIT as it is now, with other values for each cell. Then its fields are again as they were. */
function startTests({ most, cells, send }) {
  const turn = starting.then(async () => {
    const maker = owner("edit", "turbo"), studio = find(STUDIO), halt = TESTED.stop();
    if (halt || !studio) throw new Error(halt || "The Image Studio is not in the workflow");
    const { items } = going("edit"), own = most && editShape(maker) && tested(maker, items, most), asked = widget(studio, "request"), last = asked.value;
    const fields = [...SIZED, ...SAMPLING, "denoise", "seed", "negative", "turbo"].map((name) => [name, value(maker, name)]), kept = copy(maker.properties ||= {});
    const back = () => {
      for (const [name, one] of fields) setValue(maker, name, one);
      for (const name of REMEMBERED) if (name in kept) maker.properties[name] = copy(kept[name]); else delete maker.properties[name];
    };
    wake(resultOf("edit"));
    maker.studioSizing = true; // a smaller size is not one written by hand
    try {
      writeMask(items, "edit");
      asked.value = JSON.stringify({ flow: "edit", pictures: items.map((item) => item.file), ...(most && !own ? { most } : {}) });
      for (const cell of cells) {
        back();
        if (own) for (const [name, one] of [["shape", CUSTOM], ["width", own[0]], ["height", own[1]]]) setValue(maker, name, one);
        await writeCell(maker, cell.values);
        await send(cell);
      }
    } finally {
      back();
      asked.value = last;
      maker.studioSize = sizeOf(maker);
      maker.studioSizing = false;
    }
  });
  starting = turn.catch(() => {});
  return turn;
}
/** What the test grid needs to know of EDIT. */
const TESTED = {
  maker: () => owner("edit", "turbo"),
  unable() {
    const maker = owner("edit", "turbo"), hidden = maker ? RULES.edit(maker).hidden : {};
    return Object.keys(hidden).filter((name) => hidden[name]).concat(maker && value(maker, "negative") ? ["turbo"] : []); // one excludes the other
  },
  stop() {
    const maker = owner("edit", "turbo"), { stop, text } = going("edit");
    return !maker ? "EDIT is not in the workflow" : sheetOf(maker) ? "A character sheet has its own pictures: choose another preset in EDIT" : stop ? text : "";
  },
  about(fields, most) {
    const maker = owner("edit", "turbo"), both = fields.includes("turbo") && !withH3(), one = (name, say) => !fields.includes(name) && !(both && SAMPLING.includes(name)) && say(value(maker, name));
    return [MODELS[editor()], tested(maker, going("edit").items, most)?.join(" × ") + " px", both && "the settings of turbo and of no turbo", !withH3() && one("turbo", (on) => on ? "turbo" : "no turbo"), one("steps", (steps) => `${steps} steps`), one("cfg", (cfg) => `cfg ${cfg}`),
      one("sampler_name", String), one("scheduler", String), one("denoise", (denoise) => denoise < 1 && `denoise ${denoise}`), one("seed", (seed) => `seed ${seed}`)].filter(Boolean).join(" · ");
  },
  start: startTests,
  use: (values) => { const maker = owner("edit", "turbo"); if (maker) writeCell(maker, values).then(() => visit(maker, false)); },
};

// -- a folder through ENLARGE -------------------------------------------------------

/** What the node of the folder needs to know of ENLARGE. */
const FOLDERS = {
  limits: ["1K (1024 px)", ...Object.values(LIMITS)],
  usual: LIMITS["2K"],
  stop: () => !owner("upscale", "up_to") ? "ENLARGE is not in the workflow" : !find(STUDIO) ? "The Image Studio is not in the workflow" : "",
  method: () => `method: ${value(owner("upscale", "up_to"), "method")}`,
  start(send) {
    const turn = starting.then(async () => {
      wake(resultOf("upscale"));
      const { output } = await app.graphToPrompt();
      return { output, places: { bench: find(STUDIO).id, maker: owner("upscale", "up_to").id } };
    });
    starting = turn.catch(() => {}); // the other buttons do not wait for the whole folder
    return turn.then(({ output, places }) => send(output, places));
  },
};

// -- the Image Studio ---------------------------------------------------------------

/**
 * The pictures are those of the folder. The workflow remembers only what was chosen, and where the results of an older
 * version came from: now that is written inside each file.
 */
function readBench(node) {
  if (!node.studioBench) {
    let saved = {};
    try { saved = JSON.parse(value(node, "state") || "{}"); } catch { /* a damaged memory starts empty */ }
    const notes = { ...saved.notes };
    for (const { file, note, steps, seed, before, parts, layout } of [...saved.inputs || [], ...saved.outputs || []]) {
      if (file?.filename && steps) notes[file.filename] = JSON.parse(JSON.stringify({ note, steps, seed, before, parts, layout }));
    }
    // it always opens on the last picture, one at a time
    node.studioBench = { notes, compare: Boolean(saved.compare), draft: Boolean(saved.draft), faces: Boolean(saved.faces), picks: (saved.picks || []).map((id) => String(id).split("/").pop()),
      at: { inputs: null, outputs: null }, grid: { inputs: false, outputs: false }, asking: null };
  }
  return node.studioBench;
}
const listOf = (node, side) => {
  const { notes } = readBench(node);
  return folder[side].map((item) => notes[item.id] && !item.steps ? { ...notes[item.id], ...item } : item);
};
const allOf = (node) => new Map(SIDES.flatMap((side) => listOf(node, side)).map((item) => [item.id, item]));
/** The picture in the centre: the one chosen, or the newest. */
function currentOf(node, side) {
  const list = listOf(node, side), { at } = readBench(node);
  return list.find((item) => item.id === at[side]) || list[0];
}
/**
 * The pictures of each flow. Only its own buttons put them here: choosing or selecting a picture sends it nowhere, and a
 * result does not take their place, so the same flow can be tried again. An opened workflow begins with empty flows.
 */
const feeds = {};
function sent(flow) {
  const studio = find(STUDIO), all = studio && feeds[flow]?.length ? allOf(studio) : null;
  return all ? feeds[flow].map((id) => all.get(id)).filter(Boolean) : [];
}
/** The flows that have this picture, in words. */
const goesTo = (id) => Object.keys(feeds).filter((flow) => feeds[flow].includes(id)).map((flow) => FLOWS[flow]).join(", ");
function clearPicks(node) {
  readBench(node).picks = [];
  saveBench(node);
}
function saveBench(node) {
  const bench = readBench(node);
  if (folder.ready) {
    const known = new Set(SIDES.flatMap((side) => folder[side]).map((item) => item.id));
    bench.picks = bench.picks.filter((id) => known.has(id));
    bench.notes = Object.fromEntries(Object.entries(bench.notes).filter(([id]) => known.has(id)));
  }
  widget(node, "state").value = JSON.stringify({ picks: bench.picks, compare: bench.compare, draft: bench.draft, faces: bench.faces, notes: bench.notes });
}
/** Puts a picture of the folder in the centre of its carousel. */
function show(node, id) {
  const bench = readBench(node), side = SIDES.find((name) => folder[name].some((item) => item.id === id));
  if (side) bench.at[side] = id;
  node.studioPaint();
  if (side && bench.grid[side]) node.studioReveal(side, id);
  return side;
}

async function receive(node, files) {
  await readFolder();
  for (const file of files) if (show(node, file.filename) === "outputs") node.studioTell("This picture was already in the results");
}
async function upload(node, files) {
  const stored = [];
  for (const file of files) if (file.type.startsWith("image/")) stored.push(await ask(`load?${new URLSearchParams({ title: file.name })}`, file));
  await receive(node, stored);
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
  await receive(node, pictures);
}

/** Takes a result out of the drafts. It is moved, not copied: there is always one file. */
async function keep(items) {
  for (const item of items) if (!item.kept) await ask("keep", item.file);
  await readFolder();
}
async function assign(node, item, key) {
  const slotsNode = find(SLOTS);
  if (!slotsNode) throw new Error("Add the Scene References node");
  await keep([item]); // a slot keeps its picture after a restart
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
  const attempt = (action) => async (event) => {
    try { await action(event); } catch (error) { node.studioFlow = null; tell(`Error: ${error.message || error}`, "bad"); }
    paint();
  };
  const button = (label, action, { main, title, off } = {}) => el("button", {
    type: "button", textContent: label, className: main ? "main" : "", title: title || "", disabled: Boolean(off), on: { click: attempt(action) } });

  /** A square button. With several pictures it says how many. `face` is a drawing, or two letters such as 2K. */
  const icon = (face, name, count, action, { title, off } = {}) => {
    const made = button("", action, { title: title ? `${name}. ${title}` : name, off });
    made.className = "mlb-icon";
    made.ariaLabel = name;
    made.append(LIMITS[face] ? el("b", { textContent: face }) : drawing(face), ...(count > 1 ? [el("span", { textContent: count })] : []));
    return made;
  };

  const common = el("div", { className: "mlb-bar mlb-middle" });
  const picker = el("input", { type: "file", accept: "image/*", multiple: true, hidden: true });
  picker.addEventListener("change", attempt(async () => { await upload(node, [...picker.files]); picker.value = ""; }));
  const sides = Object.fromEntries(SIDES.map((side) => {
    const parts = { head: el("div", { className: "mlb-head" }), stage: el("div", { className: "mlb-stage" }), asking: el("div", { className: "mlb-offer mlb-ask" }), about: el("div", { className: "mlb-about" }),
      tools: el("div", { className: "mlb-bar mlb-middle mlb-tools" }), slot: el("select"), give: el("div", { className: "mlb-bar mlb-middle" }) };
    parts.box = el("section", { className: `mlb-side ${side}` }, parts.head, parts.stage, el("div", { className: "mlb-over up" }, parts.asking), parts.about, parts.tools, parts.give);
    parts.grid = pictureGrid({
      current: (id) => show(node, id),
      open: (id) => { readBench(node).grid[side] = false; show(node, id); },
      pick: (ids, add) => pick(ids, add),
      menu: (event, id) => { show(node, id); menu(event, side, id); },
    });
    // a click gives the keyboard to this side, so Ctrl+V and Delete arrive here and not to the canvas
    parts.box.tabIndex = -1;
    parts.box.addEventListener("click", (event) => { if (event.target !== parts.slot) parts.box.focus({ preventScroll: true }); });
    parts.box.addEventListener("keydown", (event) => press(event, side));
    parts.box.studioKey = (event) => press(event, side);
    return [side, parts];
  }));
  sides.inputs.box.addEventListener("dragover", (event) => { event.preventDefault(); event.stopPropagation(); });
  sides.inputs.box.addEventListener("drop", (event) => {
    event.preventDefault();
    event.stopPropagation();
    attempt(() => upload(node, [...event.dataTransfer.files]))();
  });
  const inputs = sides.inputs.box;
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
  sides.inputs.head.after(el("div", { className: "mlb-over" }, offer)); // over the picture: nothing moves
  node.studioOffer = () => { offer.hidden = !copied.picture || copied.number === answered; };

  /** Selects pictures in order, or takes them out. With `add` nothing is taken out. */
  const pick = (ids, add = false) => {
    const bench = readBench(node), out = !add && ids.every((id) => bench.picks.includes(id));
    bench.picks = out ? bench.picks.filter((id) => !ids.includes(id)) : [...bench.picks, ...ids.filter((id) => !bench.picks.includes(id))];
    saveBench(node);
    paint();
  };
  /** As in a folder: an action on a selected picture is for the whole selection. */
  function targets(item) {
    const { picks } = readBench(node), all = allOf(node);
    return !item ? [] : picks.includes(item.id) ? picks.map((id) => all.get(id)).filter(Boolean) : [item];
  }
  const askDelete = (side, items) => { readBench(node).asking = items.length ? { side, ids: items.map((item) => item.id) } : null; };
  /** The key. One picture goes at once, and the Recycle Bin gives it back. Several, or one that the scene uses, are asked first: the key again says yes. */
  function wipe(side, items) {
    const { asking } = readBench(node), used = usedPictures();
    if (asking?.side === side) return remove(asking);
    return items.length === 1 && !used.has(items[0].id) ? remove({ side, ids: [items[0].id] }) : askDelete(side, items);
  }
  let removing = false;
  async function remove(what) {
    if (removing) return;
    removing = true;
    try { await removeNow(what); } finally { removing = false; }
  }
  async function removeNow({ side, ids }) {
    const bench = readBench(node), list = listOf(node, side), at = list.indexOf(list.find((item) => item.id === currentOf(node, side)?.id));
    const next = list.slice(at).find((item) => !ids.includes(item.id)) || list.slice(0, at).reverse().find((item) => !ids.includes(item.id));
    bench.asking = null;
    try { await ask("remove", { filenames: ids }); } finally { await readFolder(); }
    bench.at[side] = next?.id || null;
    for (const flow in feeds) feeds[flow] = feeds[flow].filter((id) => !ids.includes(id));
    for (const id of ids) delete roles[id];
    saveBench(node);
    tell(ids.length > 1 ? `${ids.length} pictures are in the Recycle Bin` : "The picture is in the Recycle Bin");
  }
  async function saveAll(items) {
    const drafts = items.filter((item) => !item.kept);
    await keep(drafts);
    tell(drafts.length > 1 ? `${drafts.length} pictures saved in ${HOME}/Output` : `Saved in ${HOME}/Output: ${drafts[0].id}`);
  }
  const toSlot = async (item, place) => { await assign(node, item, place.key); tell(`Assigned to ${numbered(place)}`); };
  const toSheet = async (items, group) => tell(await addToSheet(items, group));
  node.studioPicked = () => { const all = allOf(node); return readBench(node).picks.map((id) => all.get(id)).filter(Boolean); };
  const showGrid = (side, on) => { readBench(node).grid[side] = on; paint(); if (on) sides[side].grid.reveal(currentOf(node, side)?.id); };

  function menu(event, side, id) {
    const bench = readBench(node), item = allOf(node).get(id), items = targets(item), many = items.length > 1, picked = bench.picks.includes(id);
    const count = many ? ` ${items.length} pictures` : "", drafts = items.filter((other) => !other.kept).length, slots = find(SLOTS);
    const line = (content, action, off = false) => ({ content, disabled: Boolean(off), callback: (_, __, click) => { attempt(action)(click); } });
    new LiteGraph.ContextMenu([
      line(bench.grid[side] ? "Open large" : "Show the whole folder", () => showGrid(side, !bench.grid[side])),
      line(picked ? "Take out of the selection" : "Add to the selection", () => pick([id])),
      null,
      line(`Edit${count}`, (click) => use(click, "edit", items), !resultOf("edit")),
      line(`Detailer${count}`, (click) => use(click, "detailer", items), !resultOf("detailer")),
      line(many ? `Give${count} to the character` : "Put the character in this photo", (click) => use(click, "character", items), !resultOf("character")),
      { content: `Add${count} to the character`, disabled: !find(SHEET), has_submenu: true, submenu: { options: [...GROUPS, "dataset"].map((group) => line(group, () => toSheet(items, group))) } },
      line(`Join${count}`, (click) => use(click, "join", items), !many || !resultOf("join")),
      ...Object.keys(LIMITS).map((limit) => line(`Enlarge to ${limit}`, (click) => enlargeTo(click, item, limit), many || !resultOf("upscale") || reached(item, limit))),
      line("Remove background", (click) => use(click, "background", [item]), many || !resultOf("background")),
      { content: "Assign to slot", disabled: many || !slots, has_submenu: true, submenu: { options: PLACES.map((place) => line(numbered(place), () => toSlot(item, place))) } },
      null,
      ...(drafts ? [line(`Save${count}`, () => saveAll(items))] : []),
      line("Show in the folder", () => ask("open", item.file)),
      line(`Delete${count}`, () => askDelete(side, items)),
    ], { event, className: "dark", title: many ? `${items.length} selected` : id });
  }
  /** The keys of a folder. The others go on to ComfyUI. */
  function press(event, side) {
    if (/^(INPUT|SELECT|TEXTAREA)$/.test(event.target.tagName)) return;
    const bench = readBench(node), list = listOf(node, side), item = currentOf(node, side), at = list.findIndex((other) => other.id === item?.id), grid = bench.grid[side];
    const go = (step) => () => { const next = list[Math.max(0, Math.min(list.length - 1, at + step))]; if (next) show(node, next.id); };
    const right = grid ? 1 : -1; // the grid begins with the newest; one at a time, the newest is the last on the right
    const act = {
      ArrowLeft: go(-right), ArrowRight: go(right), Home: go(-right * list.length), End: go(right * list.length),
      ...(grid ? { ArrowUp: go(-sides[side].grid.columns()), ArrowDown: go(sides[side].grid.columns()) } : {}),
      Enter: () => bench.asking ? remove(bench.asking) : showGrid(side, !grid), " ": () => item && pick([item.id]), Delete: () => event.repeat || wipe(side, targets(item)),
      Escape: () => { if (bench.asking) bench.asking = null; else if (bench.picks.length) clearPicks(node); else bench.grid[side] = false; },
      ...((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "a" ? { [event.key]: () => pick(list.map((other) => other.id), true) } : {}),
    }[event.key];
    if (!act || (event.ctrlKey || event.metaKey) && event.key.toLowerCase() !== "a") return;
    event.preventDefault();
    event.stopPropagation(); // or Delete would delete this node
    attempt(act)();
  }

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
  function picture(side, item, place) {
    if (!item) return el("div", { className: `mlb-shot ${place}` });
    const bench = readBench(node), order = bench.picks.indexOf(item.id), centre = place === "centre";
    const image = el("img", { src: centre ? viewUrl(item.file) : smallUrl(item), draggable: false, title: item.note || item.id });
    image.addEventListener("error", () => { readFolder().then(paint, () => {}); }, { once: true }); // it has just gone, or ComfyUI is restarting
    const box = el("div", { className: `mlb-shot ${place}`, on: {
      click: () => show(node, item.id),
      dblclick: () => { if (centre) showGrid(side, true); },
      contextmenu: (event) => { event.preventDefault(); event.stopPropagation(); show(node, item.id); menu(event, side, item.id); } } });
    // the frame has the shape of the picture, so the circle lies on its corner
    const fit = el("div", { className: item.clear ? "mlb-fit clear" : "mlb-fit" }, image);
    fit.style.setProperty("--shape", (item.width || 1) / (item.height || 1));
    box.append(fit);
    if (centre && side === "outputs" && bench.compare && item.before) fit.append(slider(item));
    if (centre || order >= 0) fit.append(el("button", { type: "button", className: `mlb-pick${order >= 0 ? " on" : ""}`, title: "Click: select, in order",
      textContent: order >= 0 ? order + 1 : "", on: { click: (event) => { event.stopPropagation(); pick([item.id]); } } }));
    if (goesTo(item.id)) fit.append(el("em", { className: "mlb-in", textContent: `input · ${goesTo(item.id)}` }));
    if (centre && side === "outputs" && item.before) fit.append(el("button", { type: "button", className: `mlb-halves${bench.compare ? " on" : ""}`,
      title: "Before / after: shows the picture before the flow. Drag the line left and right",
      on: { click: (event) => { event.stopPropagation(); bench.compare = !bench.compare; saveBench(node); paint(); }, dblclick: (event) => event.stopPropagation() } }, el("i")));
    if (centre) fit.append(four(side, true));
    const face = side === "outputs" && bench.faces && faceBadge(item, centre);
    if (face) fit.append(face);
    return box;
  }
  /** The button with four squares: from one picture to the whole folder. In the grid it goes back. */
  const four = (side, open) => el("button", { type: "button", className: `mlb-four${open ? "" : " back"}`, title: open ? "Show the whole folder" : "Back to one picture",
    on: { click: (event) => { event.stopPropagation(); showGrid(side, open); }, dblclick: (event) => event.stopPropagation() } }, ...Array.from({ length: open ? 4 : 1 }, () => el("i")));

  async function toTelegram(items) {
    const settings = find(TELEGRAM);
    if (post.place) {
      tell(`Sending ${items.length > 1 ? `${items.length} pictures` : "1 picture"} to ${post.place.title}…`, "work");
      return sendToTelegram(items.map((item) => item.file.filename));
    }
    if (!settings) throw new Error("Add the node Telegram: it has the settings");
    visit(settings, false);
    tell("First set up TELEGRAM: the token of your bot, then the group or the channel");
  }
  function paintSide(side) {
    const parts = sides[side], bench = readBench(node), list = listOf(node, side), item = currentOf(node, side), at = list.indexOf(item), input = side === "inputs";
    const grid = bench.grid[side] && list.length > 0, items = targets(item), drafts = items.filter((other) => !other.kept).length;
    const older = list[at + 1], newer = list[at - 1]; // the list begins with the newest, that here is the last on the right
    parts.head.replaceChildren(el("b", { textContent: input ? "Your pictures" : "Results" }),
      el("span", { textContent: !list.length ? "" : grid ? `${list.length} pictures` : `${list.length - at}/${list.length}` }), ...(grid ? [parts.grid.zoom, four(side, false)] : []));
    parts.box.classList.toggle("folder", grid);
    if (grid) {
      if (parts.stage.firstChild !== parts.grid.box) parts.stage.replaceChildren(parts.grid.box);
      parts.grid.paint(list, { current: item.id, picks: bench.picks, used: usedPictures(), goesTo, face: !input && bench.faces ? faceBadge : null });
    } else parts.stage.replaceChildren(...(item
      ? [button("‹", () => show(node, older.id), { off: !older, title: "Older" }), picture(side, older, "aside"), picture(side, item, "centre"), picture(side, newer, "aside"),
        button("›", () => show(node, newer.id), { off: !newer, title: "Newer" })]
      : [el("p", { textContent: folder.problem || (!folder.ready ? "Reading the folder…" : input ? "Load a picture, drop it here, or click here and press Ctrl+V" : "The results appear here") })]));
    parts.about.textContent = item ? [!item.kept && "DRAFT", item.note || item.id, `${item.width}×${item.height}`, item.seed !== undefined && `seed ${item.seed}`, item.parts > 1 && `${item.parts} joined`, !input && bench.faces && faceText(item)]
      .filter(Boolean).join(" · ") : "";

    const asking = bench.asking?.side === side && bench.asking, used = usedPictures(), busy = asking && asking.ids.filter((id) => used.has(id)).map((id) => used.get(id));
    parts.asking.hidden = !asking;
    parts.asking.replaceChildren(...(asking ? [
      el("span", { textContent: `Move ${asking.ids.length > 1 ? `${asking.ids.length} pictures` : asking.ids[0]} to the Recycle Bin?${busy.length ? ` In use in slot ${busy.join(", ")}.` : ""}` }),
      button("Move", () => remove(asking), { main: true }), button("Cancel", () => { bench.asking = null; })] : []));

    const how = (what) => `${what}. Ctrl + click: starts it now, with the fields it has`;
    const off = (flow) => ({ off: !item || !resultOf(flow) });
    parts.tools.replaceChildren(
      ...(input ? [button("Load", () => picker.click(), { main: true })]
        : drafts ? [button(drafts > 1 ? `Save ${drafts}` : "Save", () => saveAll(items), { main: true, title: "A draft: it is deleted when ComfyUI starts, unless you save it" })] : []),
      icon("edit", "Edit", items.length, (event) => use(event, "edit", items), { ...off("edit"), title: how("Opens EDIT with this picture") }),
      button(items.length > 1 ? `Character ${items.length}` : "Character", (event) => use(event, "character", items), { ...off("character"), title: how("Opens CHARACTER: this picture is the photo to do again with your character, or gives the pose, the outfit or the place") }),
      button(items.length > 1 ? `Detailer ${items.length}` : "Detailer", (event) => use(event, "detailer", items), { ...off("detailer"), title: how("Opens DETAILER: a second pass that gives this picture more detail, all of it, only the faces or inside a mask") }), ...Object.keys(LIMITS).map((limit) => {
        const done = item && reached(item, limit);
        return icon(limit, `Enlarge to ${limit}`, 1, (event) => enlargeTo(event, item, limit), { off: off("upscale").off || done, title: done ? `Already ${limit}` : how(`Opens ENLARGE, ready for ${LIMITS[limit]}`) });
      }), button("Remove background", (event) => use(event, "background", [item]), { ...off("background"), title: how("Opens REMOVE THE BACKGROUND with this picture") }),
      icon("telegram", "Telegram", items.length, () => toTelegram(items), { off: !item, title: post.place ? `Sends it to ${post.place.title}` : "Sends it to Telegram: first set up the TELEGRAM node" }),
      icon("folder", "Open folder", 1, () => ask("open", item ? item.file : {}), { title: "Shows this picture in its folder" }),
      icon("bin", "Delete", items.length, () => askDelete(side, items), { off: !item, title: "Moves it to the Recycle Bin. The key Delete does it at once" }));
    if (document.activeElement !== parts.slot) {
      const slotsNode = find(SLOTS), slots = slotsNode ? slotsOf(slotsNode) : {}, chosen = parts.slot.value || "1";
      parts.slot.replaceChildren(...PLACES.map((place) => el("option", { value: place.key, selected: place.key === chosen,
        textContent: numbered(place) + (slots[place.key]?.file ? ` (full)` : "") })));
      parts.slot.value = chosen;
      parts.give.replaceChildren(parts.slot, button("Assign to this slot", () => toSlot(item, PLACES.find((place) => place.key === parts.slot.value)), { main: true, off: !item || !slotsNode }));
    }
  }
  function paint() {
    const bench = readBench(node), all = allOf(node), picked = bench.picks.map((id) => all.get(id)).filter(Boolean);
    common.replaceChildren(
      button("Generate from text", (event) => use(event, "generate"), { main: true, off: !resultOf("generate"), title: "Opens GENERATE. Ctrl + click: starts it now" }),
      button("New character photo", (event) => { delete feeds.character; return use(event, "character"); }, { off: !resultOf("character"), title: "Opens CHARACTER without a photo: the person of the sheet, as the prompt says. Ctrl + click: starts it now" }), el("i", { className: "mlb-line" }),
      el("b", { textContent: `${picked.length} selected` }),
      button("Join selected", (event) => use(event, "join", picked), { off: picked.length < 2 || !resultOf("join"), title: "Select at least two pictures" }),
      button("Edit selected", (event) => use(event, "edit", picked), { off: !picked.length || !resultOf("edit") }),
      button("Character selected", (event) => use(event, "character", picked), { off: !picked.length || !resultOf("character"), title: "In CHARACTER you say what each picture gives: a photo to do again, the pose, the outfit or the place" }),
      button("Clear selection", () => clearPicks(node), { off: !picked.length }),
      el("i", { className: "mlb-line" }), el("button", { type: "button", className: bench.draft ? "on" : "", textContent: bench.draft ? "Drafts: on" : "Drafts: off",
        title: "Off: every result is saved. On: the new results are drafts, deleted when ComfyUI starts unless you save them", on: { click: attempt(() => { bench.draft = !bench.draft; saveBench(node); }) } }),
      el("button", { type: "button", className: bench.faces ? "on" : "", textContent: bench.faces ? "Face score: on" : "Face score: off",
        title: "On: every result with an original shows how much its people still look like themselves, from 0 to 100. Green: the same person. Yellow: a little different. Red: another person",
        on: { click: attempt(() => { bench.faces = !bench.faces; saveBench(node); }) } }),
      el("small", { textContent: "Click: opens the flow · Ctrl + click: starts it" }));
    for (const side of SIDES) paintSide(side);
    for (const other of app.graph?._nodes || []) if ([INPUT, RESULT, JOINER, SHEET].includes(other.type)) other.studioRefresh?.();
    node.studioOffer();
    painted = signature();
    if (bench.faces) score();
  }
  /** The result in the centre is measured first, then the others that can be seen. */
  function score() {
    const list = listOf(node, "outputs"), at = Math.max(0, list.indexOf(list.find((item) => item.id === currentOf(node, "outputs")?.id)));
    const seen = readBench(node).grid.outputs ? [list[at], ...list] : [list[at], list[at - 1], list[at + 1]];
    measure([...new Set(seen.filter(Boolean))], (problem) => {
      if (problem) {
        readBench(node).faces = false;
        saveBench(node);
        tell(`Error: ${problem}`, "bad");
      }
      paint();
    });
  }
  const signature = () => JSON.stringify([folder.stamp, folder.problem, value(node, "state"), Object.keys(FLOWS).map((flow) => Boolean(resultOf(flow))), value(find(SLOTS) || node, "slots")]);
  let painted = "";
  node.studioPaint = paint;
  node.studioReveal = (side, id) => sides[side].grid.reveal(id);
  node.studioRefresh = () => { if (signature() !== painted) paint(); };
  panel(node, 560, el("div", { className: "mlb mlb-studio" }, common, el("div", { className: "mlb-sides" }, sides.inputs.box, sides.outputs.box), status, picker));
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

/** An empty flow says which button of the Image Studio fills it. */
const FILL = { edit: "Press Edit under a picture, or Edit selected", join: "Select two or more pictures and press Join selected",
  upscale: "Press Enlarge 2K or Enlarge 4K under a picture", detailer: "Press Detailer under a picture, or switch on 'detailer' in GENERATE", background: "Press Remove background under a picture" };
/** The pictures for a flow, what to say about them, and what stops it. */
function going(flow) {
  const all = sent(flow), many = all.length;
  if (flow === "generate") return { items: [], text: "" };
  if (flow === "character") {
    const { name, pictures } = character(), count = (role) => all.filter((item) => roleOf(item) === role).length, [photos, poses, outfits, places] = Object.keys(ROLES).map(count);
    const halt = (text) => ({ items: all, text, stop: true });
    if (!name) return halt("Choose a character in CHARACTER SHEET");
    if (!pictures) return halt(`${name} has no pictures yet: make its sheet with EDIT, preset 'character sheet: face'`);
    if (outfits > 1 || places > 1) return halt(`Only one picture can give the ${outfits > 1 ? "outfit" : "place"}`);
    if (photos && places) return halt("The place is already that of the photo: to use another one, change 'photo to do again' to 'pose'");
    const each = [photos && `${photos} photo${photos > 1 ? "s" : ""} to do again`, poses && `${poses} pose${poses > 1 ? "s" : ""}`].filter(Boolean).join(" and "), shared = [outfits && "an outfit", places && "a place"].filter(Boolean).join(" and ");
    return { items: all, text: many ? `${[each, shared].filter(Boolean).join(", with ")}. Say what each picture gives` : "No picture: a new photo, as the prompt says. Pictures can give a photo to do again, a pose, an outfit or a place: select them and press Character selected" };
  }
  if (!many) return { items: [], text: FILL[flow], stop: true };
  if (flow === "detailer" && many > 1) return { items: all, text: `${many} pictures, one after the other` };
  if (flow === "join") return { items: all, text: many < 2 ? "Select at least two pictures" : `${many} pictures, in this order`, stop: many < 2 };
  if (flow === "edit" && sheetOf(owner("edit", "task"))) return { items: all.slice(0, 6), text: many > 1 ? `${Math.min(many, 6)} pictures of the same person` : `${all[0].id} · the person to make the sheet of` };
  if (flow === "edit" && many > 6) return { items: all, text: `6 pictures at most: here they are ${many}`, stop: true };
  if (flow === "edit" && swapping()) {
    const base = Math.max(0, baseAt(all));
    if (many < 2) return { items: all, text: `'${swapping()}' needs two pictures: this one, and one of the person to put in. Select both and press Edit selected`, stop: true };
    return { items: all, text: `Picture ${base + 1} gives the place and the pose, picture ${base ? 1 : 2} the person` };
  }
  if (many === 1 || flow !== "edit") return { items: all.slice(0, 1), text: `${all[0].id} · ${all[0].width}×${all[0].height}${many > 1 ? ` · only the first of ${many}` : ""}` };
  return { items: all, text: `${many} pictures: <image1> to <image${many}>` };
}
/** The trigger words that the active LoRAs add to the prompt of a flow. */
function addedWords(flow) {
  const stage = { character: "edit" }[flow] || flow, words = SEEDED.includes(flow) ? wordsOf(app.graph, stage, LORAS[flow === "edit" ? editor() : modelOf(flow)]) : [];
  return words.length ? `trigger words: ${words.join(", ")}` : "";
}
/** The size that a flow will make, in words. */
function outcome(flow, items) {
  const [item] = items;
  if (flow === "upscale") {
    const maker = owner(flow, "up_to"), size = item && maker && enlarged(item, maker);
    return !item ? "" : size ? `it becomes ${size.join("×")}` : "nothing to enlarge";
  }
  if (flow === "detailer") {
    const maker = owner(flow, "way");
    if (!item || !maker) return "";
    const painted = items.filter((one) => strokesOf(one, flow)).length, size = items.length === 1 && detailed(item, maker);
    return [size ? `${size.join(" × ")} px` : `${items.length} pictures`, painted === items.length ? "only inside the mask" : value(maker, "area") + (painted ? ", or the mask" : ""), value(maker, "only_texture") && "only the texture", MODELS[modelOf(flow)]].filter(Boolean).join(" · ");
  }
  const maker = SEEDED.includes(flow) && owner(flow, "size");
  if (!maker) return "";
  const times = batchOf(maker), many = times > 1 && `${times} pictures`;
  if (flow === "character") {
    const each = items.filter((one) => ["photo", "pose"].includes(roleOf(one))), automatic = value(maker, "shape") === "automatic", count = Math.max(1, each.length) * times;
    const size = !automatic || !each.length ? pixels(maker, automatic ? "3:4 portrait" : value(maker, "shape")) : each.length === 1 && roleOf(each[0]) === "photo" ? [each[0].width, each[0].height] : null;
    return [`${character().name}: ${count} ${count > 1 ? "pictures" : "picture"}`, size ? `${size.join(" × ")} px` : each.length > 1 ? "each with the shape of its picture" : "the shape of the pose", MODELS[modelOf(flow)]].filter(Boolean).join(" · ");
  }
  if (flow === "generate") return [many, `${pixels(maker).join(" × ")} px`, MODELS[modelOf("generate")]].filter(Boolean).join(" · ");
  if (sheetOf(maker)) return [`${edited(maker, items).join(" × ")} px each`, MODELS[editor()]].filter(Boolean).join(" · ");
  const size = edited(maker, items), like = !editShape(maker), sheet = !like && value(maker, "shape") === "automatic";
  return [many, size && `${size.join(" × ")} px`, like && (items.length > 1 ? `as picture ${Math.max(0, baseAt(items)) + 1}` : "as the picture"), maskOf(items) && "only inside the mask", sheet && "shape of the preset",
    like && size && !maskOf(items) && Math.max(...size) > 2048 && "made at 2048, then enlarged", MODELS[editor()]].filter(Boolean).join(" · ");
}

/** The left end of a flow: the pictures that go in. */
function setupInput(node) {
  const flowOf = () => value(node, "flow");
  const feed = el("div", { className: "mlb-feed" }), caption = el("span", { className: "mlb-about mlb-wrap" });
  const out = el("button", { type: "button", textContent: "Take out", title: "Empties this flow. The files stay", on: { click: () => { delete feeds[flowOf()]; node.studioRefresh(); find(STUDIO)?.studioPaint(); } } });
  panel(node, 120, el("div", { className: "mlb mlb-card" }, feed, caption, out));

  let drawn = null, before = [], at = 0;
  const turn = (step) => (event) => { event.stopPropagation(); at += step; node.studioRefresh(); };
  /** One picture at a time, with its number: the order of the selection, that is also its name in the prompt. */
  const card = (items, flow) => {
    const item = items[at], many = items.length > 1, maker = many && flow === "edit" && owner("edit", "base");
    const base = maker && !RULES.edit(maker).hidden.base ? baseAt(items) : null;
    const mine = flow === "detailer" || flow === "edit" && at === baseAt(items), strokes = mine && (flow === "edit" ? maskOf(items) : strokesOf(item, flow));
    const box = el("div", { className: "mlb-goes", title: `${item.id}\nClick: shows it in the Image Studio`, on: { click: () => { const studio = find(STUDIO); show(studio, item.id); visit(studio, false); } } },
      el("img", { src: smallUrl(item), draggable: false }), ...(strokes ? [maskSheet(item, strokes)] : []), ...(!many ? [] : [
        el("b", { textContent: at + 1 }),
        el("button", { type: "button", textContent: "‹", disabled: !at, on: { click: turn(-1) } }), el("button", { type: "button", textContent: "›", disabled: at === items.length - 1, on: { click: turn(1) } })]),
      ...(!mine ? [] : [el("button", { type: "button", className: `mlb-pencil${strokes ? " on" : ""}`, title: `Mask: paint the part of the picture to ${flow === "edit" ? "change" : "make again"}. The rest stays as it is`,
        on: { click: (event) => { event.stopPropagation(); openMask(item, strokesOf(item, flow) || [], (next) => { keepMask(node, item, next); node.studioRefresh(); find(STUDIO)?.studioPaint(); }, ...(flow === "edit" ? [maskNote(items)] : ["", "DETAILER · the part to make again"])); } } }, el("i"))]),
      ...(base === null ? [] : [el("button", { type: "button", className: `mlb-base${base === at ? " on" : ""}`, textContent: base === at ? "base" : "use as base", title: "The picture to edit: the result has its size. The others are references",
        on: { click: (event) => { event.stopPropagation(); setValue(maker, "base", String(at + 1)); node.studioRefresh(); } } })]));
    if (flow === "character") {
      const gives = el("select", { className: "mlb-role", title: "What this picture gives to the photo of the character", on: { click: (event) => event.stopPropagation(), change: () => { roles[item.id] = gives.value; gives.blur(); node.studioRefresh(); resultOf(flow)?.studioRefresh(); } } },
        ...Object.entries(ROLES).map(([role, textContent]) => el("option", { value: role, textContent, selected: role === roleOf(item) })));
      box.append(gives);
    }
    box.style.setProperty("--shape", item.width / item.height || 1);
    return box;
  };
  node.studioRefresh = () => {
    const flow = flowOf(), { items, text, stop } = going(flow), ids = items.map((item) => item.id), last = before[at];
    if (flow === "edit") entering = items.length;
    const again = PAINTED.includes(flow) ? lastSent(flow) : [];
    if (again.length) writeMask(again, flow);
    if (ids.join("/") !== before.join("/")) {
      // a picture added to the selection is shown at once; otherwise the same one stays
      at = ids.length > before.length && before.length && before.every((id, index) => id === ids[index]) ? ids.length - 1 : Math.max(0, ids.indexOf(last));
      before = ids;
    }
    const key = JSON.stringify([flow, items.map((item) => [item.id, item.version]), at, flow === "character" && items.map(roleOf), flow === "edit" && [baseAt(items), presetOf(owner("edit", "base") || node), value(owner("edit", "base") || node, "shape"), maskOf(items)], flow === "detailer" && items.map((item) => strokesOf(item, flow))]);
    // the pins have the type of the flow, so a wrong wire is refused
    const type = ["edit", "join", "character", "detailer"].includes(flow) ? "MALAOMBRA_PICTURES" : "IMAGE";
    for (const pin of [node.inputs?.find((input) => input.name === "pictures"), node.outputs?.[0]]) if (pin && pin.type !== type) pin.type = type;
    if (key !== drawn) {
      drawn = key;
      feed.replaceChildren(...(items.length ? [card(items, flow)] : []));
      out.hidden = !items.length;
      node.setDirtyCanvas?.(true, true); // the fields of the flow are greyed at a drawing
    }
    caption.textContent = caption.title = text;
    caption.classList.toggle("bad", Boolean(stop && items.length)); // an empty flow is no mistake
  };
  node.studioRefresh();
}

/** The right end of a flow: the button that starts it, what it will make and how it is going. The picture itself appears in the Image Studio. */
function setupResult(node) {
  const flowOf = () => value(node, "flow"), status = el("div", { className: "mlb-state" }), result = el("span", { className: "mlb-about mlb-wrap" });
  const fresh = el("input", { type: "checkbox", on: { change: () => { (node.properties ||= {}).malaombraFreshSeed = fresh.checked; } } });
  const seeds = el("label", {}, fresh, " new seed every time");
  const make = el("button", { type: "button", className: "main", on: { click: async () => {
    const flow = flowOf();
    try { await begin(flow, going(flow).items); }
    catch (error) { report(flow, `Error: ${error.message || error}`, "bad"); }
    find(STUDIO)?.studioPaint();
  } } });
  /** Where the results of this flow appear. */
  const home = () => flowOf() === "character" || flowOf() === "edit" && sheetOf(owner("edit", "task")) ? SHEET : STUDIO;
  const back = el("button", { type: "button", on: { click: () => { const target = find(home()); if (target) visit(target, false); } } });
  const card = sheetCard(node, { say: (text, kind) => report(flowOf(), text, kind), start: async (name, views, tries) => { await beginSheet(sheetOf(owner("edit", "task")), name, views, tries); find(STUDIO)?.studioPaint(); } });
  node.studioSay = (text, kind = "") => { status.textContent = status.title = text; status.className = `mlb-state ${kind}`; };
  panel(node, 170, el("div", { className: "mlb mlb-card" }, make, card.box, result, seeds, status, back));
  node.studioRefresh = () => {
    const flow = flowOf(), maker = RULES[flow] && owner(flow, RULED[flow]), { items, text, stop } = going(flow);
    if (maker) govern(maker, RULES[flow]);
    if (maker) TEMPLATES[flow]?.(maker);
    if (maker) shortLists(maker);
    // also when the maker is out of the view, and so its rules are not read
    if (flow === "edit" && maker) fillPrompt(maker);
    if (flow === "detailer" && maker) fillWay(maker);
    if (maker && widget(maker, "turbo")) sampling(maker, flow);
    const sheet = flow === "edit" && maker && sheetOf(maker);
    make.textContent = FLOWS[flow];
    make.disabled = Boolean(stop);
    make.hidden = Boolean(sheet);
    card.refresh({ sheet, stop, batch: maker && widget(maker, "batch") ? batchOf(maker) : MOST });
    back.textContent = home() === SHEET ? "Character sheet" : "↩ Image Studio";
    back.title = home() === SHEET ? "Goes to the pictures of the character" : "Goes back to the carousels";
    result.textContent = stop ? text : [outcome(flow, items), addedWords(flow)].filter(Boolean).join(" · ");
    result.classList.toggle("bad", Boolean(stop && items.length));
    result.hidden = !result.textContent;
    seeds.hidden = !SEEDED.includes(flow);
    fresh.checked = freshSeed(node);
  };
  node.studioRefresh();
}

/** The key Delete also works with the mouse over a carousel, without a click first. Not in the grid: there the picture under the mouse is another one. */
addEventListener("keydown", (event) => {
  const { activeElement: at } = document;
  if (event.key !== "Delete" || /^(INPUT|SELECT|TEXTAREA)$/.test(at?.tagName) || at?.isContentEditable) return;
  document.querySelector(".mlb-side:not(.folder):hover")?.studioKey(event);
}, true);

const SETUPS = { [STUDIO]: setupStudio, [SLOTS]: setupSlots, [INPUT]: setupInput, [RESULT]: setupResult, [GRID]: (node) => setupGrid(node, TESTED), [BATCH]: (node) => setupBatch(node, FOLDERS),
  [TELEGRAM]: (node) => setupTelegram(node, Object.fromEntries(Object.entries(FLOWS).filter(([flow]) => flow !== "character"))),
  [SHEET]: (node) => setupCharacter(node, { busy: (name) => makingFor(name) || left.character > 0, selected: () => find(STUDIO)?.studioPicked?.() || [], sent: async (id) => { await readFolder(); const studio = find(STUDIO); if (studio) { show(studio, id); visit(studio, false); } } }),
  [JOINER]: (node) => setupSheet(node, () => sent("join")) };

app.registerExtension({
  name: "malaombra.images",
  // ComicChat has a button for it above the board; everywhere it is in the menu, and it can have a key
  commands: [{ id: "Malaombra.BlurPictures", label: "Blur pictures", icon: "pi pi-eye-slash", active: blurred, function: () => blur(!blurred()),
    tooltip: "Hides the pictures of the studio behind a blur, only on this screen: the files do not change" }],
  menuCommands: [{ path: ["Malaombra"], commands: ["Malaombra.BlurPictures"] }],
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name === "MalaombraEditInstructions") {
      const { malaombra_texts: texts, malaombra_shapes: shapes, malaombra_sheets: sheets } = nodeData.input?.required?.task?.[1] || {};
      learnTexts(texts);
      ownShapes = shapes || {};
      learnSheets(sheets);
    }
    if (nodeData.name === "MalaombraDetailerParts") ways = nodeData.input?.required?.way?.[1]?.malaombra_ways || {};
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
        const { flow, file, width, height, sheet, person, then } = found, seen = studio.studioSeen ||= new Set();
        if (left[flow]) left[flow]--;
        studio.studioFlow = nextFlow(flow);
        if (sheet || person) { // the pictures of a character go to its sheet, not to the carousels
          if (sheet) countDown(keyOf(sheet));
          const score = found.score == null ? "" : ` · face ${found.score}${found.why ? `? ${found.why}` : ""}`, more = toGo(flow) ? ` · ${toGo(flow)} to go` : " · done";
          if (!found.skipped || !left[flow]) report(flow, sheet ? `${sheet.group} · ${sheet.view}${found.skipped ? "" : `${score}${found.kept ? "" : " · the one before was better"}`}${more}` : `${person} · ${width}×${height}${score}${more}`);
          readPeople().then(() => { const node = find(SHEET); if (person && character().name === person) node?.studioNew(found.filename); else node?.studioRefresh(); }, (error) => report(flow, `Error: ${error.message}`, "bad"));
          return result;
        }
        const isNew = !seen.has(file.filename); // Run gives the last answer again for the flows where nothing changed
        report(flow, `${FLOWS[flow]} · ${width}×${height}${left[flow] ? ` · ${left[flow]} to go` : ""}`);
        seen.add(file.filename);
        readFolder().then(() => { show(studio, file.filename); return isNew && then ? goOn(file.filename, then) : null; }).catch((error) => report(flow, `Error: ${error.message}`, "bad"));
      }
      return result;
    };
  },
  setup() {
    readPresets().catch((error) => console.warn("Image Studio: the presets that were changed could not be read:", error.message));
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
      // the Run button of ComfyUI does the last GENERATE again: with the switch and the prompt of now
      const end = resultOf("generate"), studio = find(STUDIO);
      if (end) try {
        const { then, ...rest } = JSON.parse(value(end, "request") || "{}");
        widget(end, "request").value = JSON.stringify({ ...rest, draft: Boolean(studio && readBench(studio).draft), ...afterGenerate() });
      } catch { /* not a request: it stays as it is */ }
      const prompt = await graphToPrompt.apply(this, arguments);
      for (const node of Object.values(prompt.output || {})) if (node.class_type === STUDIO) node.inputs.state = "";
      return prompt;
    };
    // A button, and Run for GENERATE, always make the picture. The test grid goes to its own node and is not touched.
    const queuePrompt = api.queuePrompt;
    api.queuePrompt = function (number, job, options) {
      const ends = (options?.partialExecutionTargets || [resultOf("generate")?.id]).filter((id) => job?.output?.[id]?.class_type === RESULT);
      if (ends.length) again(job.output, ends, `${Date.now()} ${Math.random()}`);
      return queuePrompt.apply(this, arguments);
    };
    const say = (text, kind) => { const studio = find(STUDIO); if (studio?.studioFlow) report(studio.studioFlow, `${FLOWS[studio.studioFlow]} · ${text}${kind === "work" ? waitingFor(studio.studioFlow) : ""}`, kind); return studio; };
    /** A flow that stopped: one of its pictures will not come. */
    const over = (studio) => { if (!studio) return; const flow = studio.studioFlow; if (left[flow]) left[flow]--; if (flow === "edit") countDown(); studio.studioFlow = nextFlow(flow); };
    let step = "";
    // an empty queue has nothing more to come, also when somebody emptied it
    api.addEventListener("status", ({ detail }) => { if (detail?.exec_info?.queue_remaining !== 0) return; for (const flow in left) left[flow] = 0; underway.clear(); });
    api.addEventListener("executing", ({ detail }) => { step = detail ? stepTitle(detail) : ""; if (step && !testing()) say(step, "work"); });
    api.addEventListener("progress", ({ detail }) => testing() || say(`${step} ${Math.round(100 * detail.value / detail.max)}%`, "work"));
    api.addEventListener("execution_error", ({ detail }) => { if (!testing(detail?.prompt_id)) over(say(detail.exception_message, "bad")); });
    api.addEventListener("execution_interrupted", ({ detail }) => { if (!testing(detail?.prompt_id)) over(say("Stop")); });
    setInterval(() => { for (const node of app.graph?._nodes || []) if (SETUPS[node.type]) node.studioRefresh?.(); }, 1500);
    setInterval(lookAtClipboard, 2000);
    watchTests(() => { for (const node of app.graph._nodes) if (node.type === GRID) node.studioRefresh?.(); });
    watchBatch();
    watchTelegram((mine) => {
      find(TELEGRAM)?.studioRefresh();
      const studio = find(STUDIO);
      if (mine) studio?.studioTell(post.text, post.kind);
      studio?.studioPaint();
    });
    let twins = "";
    async function lookAtFolder() {
      const studio = find(STUDIO);
      if (document.visibilityState !== "visible" || !studio) return;
      await Promise.allSettled([readFolder(), readPeople()]);
      studio.studioRefresh();
      find(SHEET)?.studioRefresh();
      if (folder.twins.join() !== twins && folder.twins.length) studio.studioTell(`Not shown, because another picture has the same name: ${folder.twins.join(", ")}. Rename it in the folder`, "bad");
      twins = folder.twins.join();
    }
    setInterval(lookAtFolder, 2500);
    readPeople().catch(() => {});
  },
});
