/** The model of EDIT is chosen once, in Main Models. Its text encoder and its VAE follow by themselves. */
import { app } from "../../scripts/app.js";
import { find, setValue, value, widget } from "./common.js";

const MAIN = "MalaombraStudioModels", FOLLOWERS = { edit_text: "MalaombraStudioTextEncoders", edit_vae: "MalaombraStudioVaes" };
const kinds = {}; // field -> { model: what the names of its files contain }, as malaombra/models.py has them

const kindOf = (field, file) => Object.keys(kinds[field] || {}).find((kind) => new RegExp(kinds[field][kind], "i").test(file || ""));
/** The model that EDIT uses now: "qwen", "h3_image", or nothing when no file is chosen. */
export const editor = () => { const main = find(MAIN); return main && kindOf("edit_model", value(main, "edit_model")); };

function follow() {
  const kind = editor();
  for (const [field, type] of Object.entries(FOLLOWERS)) {
    const node = find(type), item = node && widget(node, field), now = item && kindOf(field, item.value);
    if (!kind || !item || now === kind) continue;
    const last = (node.properties ||= {}).malaombraEdit ||= {}; // the file that each model had, for when it comes back
    if (now) last[now] = item.value;
    const listed = item.options?.values, files = (typeof listed === "function" ? listed() : listed || []).filter((file) => kindOf(field, file) === kind);
    // the first time, H3 Image takes the text encoder already chosen for the video
    const next = [last[kind], value(node, "h3_text"), files[0]].find((file) => files.includes(file));
    if (next) setValue(node, field, next);
  }
}

app.registerExtension({
  name: "malaombra.models",
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== MAIN && !Object.values(FOLLOWERS).includes(nodeData.name)) return;
    for (const [field, [, about]] of Object.entries(nodeData.input?.required || {})) if (about?.malaombra_kinds) kinds[field] = about.malaombra_kinds;
    if (nodeData.name !== MAIN) return;
    const created = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const result = created?.apply(this, arguments), item = widget(this, "edit_model"), chosen = item?.callback;
      if (item) item.callback = function () { const answer = chosen?.apply(this, arguments); follow(); return answer; };
      return result;
    };
  },
  setup() { setInterval(follow, 1500); }, // also for a workflow that was just opened
});
