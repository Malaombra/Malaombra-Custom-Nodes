/**
 * The nodes that choose the model files. Every row has a button that opens the folder of its file, and the lists are read
 * again when a file was added. The models of the picture flows are chosen once, in Main Models: text encoder and VAE follow.
 */
import { app } from "../../scripts/app.js";
import { ask, find, setValue, value, widget } from "./common.js";
import { ICONS, rowButtons } from "./row.js";
import { readLorasAgain } from "./loras.js";

const MAIN = "MalaombraStudioModels", FIELD = { generate: "krea_model", edit: "edit_model", character: "character_model", detailer: "detailer_model" };
const FOLLOWERS = { krea_text: ["generate", "MalaombraStudioTextEncoders"], krea_vae: ["generate", "MalaombraStudioVaes"],
  edit_text: ["edit", "MalaombraStudioTextEncoders"], edit_vae: ["edit", "MalaombraStudioVaes"],
  character_text: ["character", "MalaombraStudioTextEncoders"], character_vae: ["character", "MalaombraStudioVaes"],
  detailer_text: ["detailer", "MalaombraStudioTextEncoders"], detailer_vae: ["detailer", "MalaombraStudioVaes"] };
const KEPT = { generate: "malaombraGenerate", edit: "malaombraEdit", character: "malaombraCharacter", detailer: "malaombraDetailer" };
export const LORAS = { krea: "krea", qwen: "qwen", h3_image: "h3" }; // model -> the model of its LoRAs, as in malaombra/models.py
const kinds = {}; // field -> { file: its model }, as malaombra/models.py read them

const kindOf = (field, file) => kinds[field]?.[file];
/** The model that a flow uses now: "krea", "qwen", "h3_image", or nothing when no file is chosen. */
export const modelOf = (flow) => { const main = find(MAIN); return main && kindOf(FIELD[flow], value(main, FIELD[flow])); };
/**
 * The models that the LoRAs of a list have to be for, that of its own flow first: nothing when nobody can tell. The list of
 * EDIT is also that of CHARACTER, that can work with another model.
 */
export const loraModels = (stage) => stage === "video" ? ["h3"] : [...new Set([LORAS[modelOf(stage)] || "", ...(stage === "edit" ? [LORAS[modelOf("character")]] : [])])].filter((model, at) => model || !at);

function follow() {
  for (const [field, [flow, type]] of Object.entries(FOLLOWERS)) {
    const kind = modelOf(flow), node = find(type), item = node && widget(node, field), now = item && kindOf(field, item.value);
    if (!kind || !item || now === kind) continue;
    const last = (node.properties ||= {})[KEPT[flow]] ||= {}; // the file that each model had, for when it comes back
    if (now) last[now] = item.value;
    const listed = item.options?.values, files = (typeof listed === "function" ? listed() : listed || []).filter((file) => kindOf(field, file) === kind);
    // the first time it takes the file that another flow already has for this model
    const next = [last[kind], ...(node.widgets || []).map((other) => other.value), files[0]].find((file) => files.includes(file));
    if (next) setValue(node, field, next);
  }
}

/** The button at the end of every row opens the folder of its file. */
const folderButtons = (nodeType, folders) => rowButtons(nodeType.prototype, (node) => Object.fromEntries(Object.entries(folders).map(([field, folder]) => [field, [{
  icon: ICONS.folder, title: "Open the folder of this file, to add your own",
  press: () => ask("models/open", { folder, name: value(node, field) }).catch((error) => app.extensionManager.toast.add({ severity: "error", summary: "The folder did not open", detail: error.message, life: 5000 })),
}]])));

const LOOK = 5000; // milliseconds between two looks at the folders
let stamp = null, moving = null;
/** A model file that was added while the page was open appears in the lists by itself, once it is complete. */
async function readAgain() {
  if (document.visibilityState !== "visible") return;
  const now = await ask("models").then((answer) => answer.stamp, () => null);
  if (!now || now === stamp) { moving = null; return; }
  if (stamp && moving !== now) { moving = now; return; } // it is still being copied, perhaps: the next look tells
  const first = !stamp;
  [stamp, moving] = [now, null];
  if (first) return;
  await app.refreshComboInNodes();
  readLorasAgain();
}

app.registerExtension({
  name: "malaombra.models",
  beforeRegisterNodeDef(nodeType, nodeData) {
    const about = Object.entries(nodeData.input?.required || {}).map(([field, [, more]]) => [field, more || {}]);
    const folders = Object.fromEntries(about.filter(([, more]) => more.malaombra_folder).map(([field, more]) => [field, more.malaombra_folder]));
    if (!Object.keys(folders).length) return;
    folderButtons(nodeType, folders);
    for (const [field, more] of about) if (more.malaombra_kinds) kinds[field] = more.malaombra_kinds;
    if (nodeData.name !== MAIN) return;
    const created = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const result = created?.apply(this, arguments);
      for (const field of Object.values(FIELD)) {
        const item = widget(this, field), chosen = item?.callback;
        if (item) item.callback = function () {
          const answer = chosen?.apply(this, arguments);
          follow();
          for (const node of app.graph?._nodes || []) if (node.type === "MalaombraStudioLoras") node.studioRefresh?.();
          return answer;
        };
      }
      return result;
    };
  },
  setup() {
    setInterval(follow, 1500); // also for a workflow that was just opened
    readAgain();
    window.addEventListener("focus", readAgain);
    setInterval(readAgain, LOOK);
  },
});
