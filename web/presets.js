/** The presets of EDIT: what each one writes, with what the user changed in it, and the buttons beside the row to change it. */
import { app } from "../../scripts/app.js";
import { ask, setValue, value, widget } from "./common.js";
import { modelOf } from "./models.js";
import { ICONS, rowButtons } from "./row.js";

/** The fields that a preset fills. They stay free to change, and those of the user come back after it. */
export const FILLED = ["shape", "size", "width", "height", "batch", "denoise"];
export const CUSTOM = "width × height";

let first = {}, mine = {}, now = {}; // model -> preset -> text, as nodes/images/nodes.py has them; what malaombra/presets.py keeps; the two together
function join() {
  now = Object.fromEntries(Object.entries(first).map(([model, texts]) => [model, Object.fromEntries(Object.entries(texts).map(([name, text]) => [name, mine[name]?.texts?.[model] || text]))]));
}
export function learnTexts(texts) { first = texts || {}; join(); }
export async function readPresets() {
  mine = (await ask("presets")).presets || {};
  join();
}
/** model -> preset -> its text. */
export const allTexts = () => now;
/** The texts for the model of EDIT. */
export const presets = () => now[modelOf("edit")] || now.qwen || {};
/** A prompt that begins like a preset, or like it was before a change, still is that preset. `EditInstructions` does the same. */
export const beginsLike = (text, preset) => [first, now].some((texts) => Object.values(texts).some((one) => text.startsWith((one[preset] || "").slice(0, 40))));
/** The fields that the user saved in a preset. */
export const savedFields = (preset) => mine[preset]?.fields;
/** The presets that the user did not remove. */
export const remaining = (names) => names.filter((name) => !mine[name]?.removed);

/** What saving keeps of a preset. `before`: the fields when the change began, `fields`: now. An empty text brings back the original. */
export function changedPreset(preset, model, text, before, fields) {
  const old = mine[preset] || {}, texts = { ...old.texts };
  // the models that have the same text keep having one text
  for (const [other, all] of Object.entries(first)) if (other === model || all[preset] === first[model]?.[preset]) {
    if (text && text !== all[preset]) texts[other] = text; else delete texts[other];
  }
  if (!text) return { texts, fields: {} };
  const moved = Object.fromEntries(FILLED.filter((name) => fields[name] !== before[name] && fields[name] !== undefined).map((name) => [name, fields[name]]));
  const kept = { ...old.fields, ...moved };
  if (fields.shape !== CUSTOM) { delete kept.width; delete kept.height; } // they follow from the shape
  return { texts, fields: kept };
}

const toast = (severity, summary, detail) => app.extensionManager.toast.add({ severity, summary, detail, life: severity === "error" ? 6000 : 3000 });
const keyOf = (node) => `${value(node, "task")}\n${modelOf("edit")}`;
const fieldsNow = (node) => Object.fromEntries(FILLED.map((name) => [name, value(node, name)]));
/** What was there when the pencil was pressed. Another preset or another model ends the change. */
function editing(node) {
  if (node.studioRewriting && node.studioRewriting.key !== keyOf(node)) node.studioRewriting = null;
  return node.studioRewriting;
}
function begin(node) {
  node.studioRewriting = { key: keyOf(node), text: value(node, "prompt") || "", fields: fieldsNow(node) };
  setTimeout(() => widget(node, "prompt")?.element?.focus(), 200); // the canvas takes the keyboard at the end of the click
}
async function save(node, writeFields) {
  const preset = value(node, "task"), model = modelOf("edit") in first ? modelOf("edit") : "qwen", text = (value(node, "prompt") || "").trim(), { key, fields } = node.studioRewriting;
  try {
    mine = (await ask("presets", { name: preset, ...changedPreset(preset, model, text, fields, fieldsNow(node)) })).presets || {};
  } catch (error) {
    return toast("error", "The preset was not saved", error.message);
  }
  join();
  if (keyOf(node) !== key) return;
  node.studioRewriting = null;
  if (!text) {
    setValue(node, "prompt", now[model][preset]);
    writeFields(node);
  }
  toast("success", text ? "Preset saved" : "The original preset is back", preset);
}
function cancel(node, writeFields) {
  const { text, fields } = node.studioRewriting;
  node.studioRewriting = null;
  setValue(node, "prompt", text);
  writeFields(node, fields);
}

async function remove(node, isSheet) {
  const preset = value(node, "task");
  const sure = await app.extensionManager.dialog.confirm({ title: "Remove this preset?", type: "delete",
    message: `'${preset}' is removed from every workflow, together with what you changed in it. This cannot be undone.${isSheet(preset) ? " Without it EDIT can no longer make this part of a character sheet." : ""}` });
  if (!sure) return;
  try {
    mine = (await ask("presets", { name: preset, remove: true })).presets || {};
  } catch (error) {
    return toast("error", "The preset was not removed", error.message);
  }
  join();
  node.setDirtyCanvas(true, true);
  toast("success", "Preset removed", preset);
}
/** The list without the presets that were removed. A workflow that still has one of them goes to "none". */
function shorten(node) {
  const field = widget(node, "task"), all = field?.options?.values;
  if (!Array.isArray(all)) return;
  const left = remaining(all);
  if (left.length < all.length) field.options.values = left;
  if (mine[field.value]?.removed) queueMicrotask(() => setValue(node, "task", "none")); // not in the middle of a drawing
}

/** The buttons of the row, and the frame of the prompt during a change. `writeFields(node, fields)` writes them, or those of the preset. `isSheet(preset)`: it makes a character sheet. */
export function offerRewriting(node, writeFields, isSheet) {
  shorten(node);
  if (!node.malaombraRewriting) {
    node.malaombraRewriting = true;
    const buttons = {
      pencil: { icon: ICONS.pencil, title: "Change this preset: its text, and the shape, size, batch and denoise that it fills", press: begin },
      save: { icon: ICONS.save, title: "Save the preset as it is now. With an empty text the original one comes back", press: (one) => save(one, writeFields) },
      cancel: { icon: ICONS.cancel, title: "Leave the preset as it was", press: (one) => cancel(one, writeFields) },
      bin: { icon: ICONS.bin, title: "Remove this preset for good, from every workflow", press: (one) => remove(one, isSheet) },
    };
    rowButtons(node, (one) => ({ task: value(one, "task") === "none" ? [] : editing(one) ? [buttons.save, buttons.cancel] : [buttons.pencil, buttons.bin] }));
  }
  const area = widget(node, "prompt")?.element, open = Boolean(editing(node)); // ComfyUI makes that box again when it likes
  if (!area || area.classList.contains("mlb-rewriting") === open) return;
  area.classList.toggle("mlb-rewriting", open);
  area.placeholder = open ? "Save it empty to bring back the original preset" : "prompt";
}
