/**
 * The nodes that choose the model files. Every row has a button that opens the folder of its file, and the lists are read
 * again when a file was added. The model of EDIT is chosen once, in Main Models: its text encoder and its VAE follow.
 */
import { app } from "../../scripts/app.js";
import { ask, find, setValue, value, widget } from "./common.js";

const MAIN = "MalaombraStudioModels", FOLLOWERS = { edit_text: "MalaombraStudioTextEncoders", edit_vae: "MalaombraStudioVaes" };
const kinds = {}; // field -> { file: its model }, as malaombra/models.py read them

const kindOf = (field, file) => kinds[field]?.[file];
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

// -- the folder button at the end of a row -------------------------------------------

const BOX = 20, ROOM = BOX + 14; // the button, and the space that a row leaves for it
const FOLDER = new Path2D("M2 4.5h4l1.5 1.5H14v7.5H2z");

function folderButtons(nodeType, folders) {
  const proto = nodeType.prototype, { onDrawForeground, onMouseDown, onMouseMove, onMouseLeave } = proto;
  const rows = (node) => (node.widgets || []).filter((item) => folders[item.name]);
  const under = (node, [x, y]) => x >= node.size[0] - ROOM && x <= node.size[0] - ROOM + BOX && !node.flags.collapsed
    ? rows(node).find((item) => y >= item.last_y && y <= item.last_y + BOX) : null;
  const point = (node, item) => {
    if (node.studioFolder === item) return;
    node.studioFolder = item;
    app.canvas.canvas.title = item ? "Open the folder of this file, to add your own" : "";
    node.setDirtyCanvas(true, false);
  };
  proto.onDrawForeground = function (pen) {
    onDrawForeground?.apply(this, arguments);
    if (this.flags.collapsed) return;
    for (const item of rows(this)) {
      if (item.width !== this.size[0] - ROOM + 9) { item.width = this.size[0] - ROOM + 9; this.setDirtyCanvas(true, true); }
      if (item.last_y === undefined) continue;
      pen.save();
      pen.translate(this.size[0] - ROOM, item.last_y);
      pen.beginPath();
      pen.roundRect(0, 0, BOX, BOX, 5);
      pen.fillStyle = item === this.studioFolder ? "#444" : "#000a";
      pen.strokeStyle = item === this.studioFolder ? "#fff" : "#fff9";
      pen.fill();
      pen.stroke();
      pen.translate(3, 3);
      pen.scale(0.875, 0.875);
      pen.strokeStyle = "#fff";
      pen.lineWidth = 1.4;
      pen.lineJoin = "round";
      pen.stroke(FOLDER);
      pen.restore();
    }
  };
  proto.onMouseDown = function (event, at) {
    const item = under(this, at);
    if (!item) return onMouseDown?.apply(this, arguments);
    ask("models/open", { folder: folders[item.name], name: item.value }).catch((error) => app.extensionManager.toast.add({ severity: "error", summary: "The folder did not open", detail: error.message, life: 5000 }));
    return true;
  };
  proto.onMouseMove = function (event, at) { point(this, under(this, at)); return onMouseMove?.apply(this, arguments); };
  proto.onMouseLeave = function () { point(this, null); return onMouseLeave?.apply(this, arguments); };
}

let stamp = null;
/** A model file that was added while the page was open appears in the lists, without the R key. */
async function readAgain() {
  const now = await ask("models").then((answer) => answer.stamp, () => null), before = stamp;
  if (now) stamp = now;
  if (now && before && now !== before) await app.refreshComboInNodes();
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
      const result = created?.apply(this, arguments), item = widget(this, "edit_model"), chosen = item?.callback;
      if (item) item.callback = function () { const answer = chosen?.apply(this, arguments); follow(); return answer; };
      return result;
    };
  },
  setup() {
    setInterval(follow, 1500); // also for a workflow that was just opened
    readAgain();
    window.addEventListener("focus", readAgain);
  },
});
