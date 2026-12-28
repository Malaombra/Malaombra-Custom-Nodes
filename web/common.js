import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const link = document.createElement("link");
link.rel = "stylesheet";
link.href = new URL("./studio.css", import.meta.url).href;
document.head.append(link);

export function el(tag, options = {}, ...children) {
  const { on = {}, ...props } = options;
  const node = Object.assign(document.createElement(tag), props);
  for (const [name, action] of Object.entries(on)) node.addEventListener(name, action);
  node.append(...children);
  return node;
}
export const widget = (node, name) => node.widgets?.find((item) => item.name === name);
export const value = (node, name) => widget(node, name)?.value;
export function setValue(node, name, next) {
  const item = widget(node, name);
  if (!item || item.value === next) return;
  item.value = next;
  item.callback?.(next, app.canvas, node);
  node.setDirtyCanvas?.(true, true);
}
export const viewUrl = (file) => api.apiURL(file.type === "studio" ? `/malaombra/studio/picture?${new URLSearchParams({ filename: file.filename })}`
  : `/view?${new URLSearchParams({ filename: file.filename, subfolder: file.subfolder || "", type: file.type })}`);
export const clock = (seconds) => `${Math.floor(seconds / 60)}:${String(Math.round(seconds % 60)).padStart(2, "0")}`;
export const mention = (name) => String(name).trim().replace(/[^\p{L}\p{N}_-]+/gu, "_").replace(/^_+|_+$/g, "").toLowerCase();
export const copy = (data) => JSON.parse(JSON.stringify(data));

/** Asks the server of the studio. `body` is a file, or data to send as JSON. */
export async function ask(route, body) {
  const response = await api.fetchApi(`/malaombra/studio/${route}`, body === undefined ? {} : {
    method: "POST", ...(body instanceof Blob ? { body } : { headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }) });
  const answer = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(answer.error || `The studio did not answer (${response.status}): restart ComfyUI`);
  return answer;
}
export const copyPreview = (route, file, title) => ask(route, { filename: file.filename, title });

export const work = new Map(); // node id -> what it is doing now
/** The title of the step that runs now. A step inside a subgraph has an id like "12:5". */
export function stepTitle(id) {
  let graph = app.graph, node = null;
  for (const part of String(id).split(":")) {
    node = graph?.getNodeById(Number(part)) || graph?.getNodeById(part);
    graph = node?.subgraph;
  }
  return node?.title || "";
}
export const run = (nodes) => app.queuePrompt(0, 1, nodes.map((node) => String(node.id)));

export const find = (type) => app.graph?._nodes?.find((node) => node.type === type);

/** The nodes that work together: those in the smallest group around one of them. */
export function groupOf(anchor) {
  const frame = frameOf(anchor);
  return frame ? anchor.graph._nodes.filter((node) => within(frame, node)) : [anchor];
}
const within = (group, node) => node.pos[0] >= group.pos[0] && node.pos[0] < group.pos[0] + group.size[0]
  && node.pos[1] >= group.pos[1] && node.pos[1] < group.pos[1] + group.size[1];
/** The smallest group around a node. */
const frameOf = (anchor) => (anchor.graph?._groups || []).filter((item) => within(item, anchor)).sort((a, b) => a.size[0] * a.size[1] - b.size[0] * b.size[1])[0];
/** Moves the view to a node, or to the group around it. */
export function visit(anchor, group = true) {
  const { pos, size } = group && frameOf(anchor) || anchor, title = LiteGraph.NODE_TITLE_HEIGHT;
  app.canvas.animateToBounds([pos[0], pos[1] - title, size[0], size[1] + title], { zoom: 0.86 });
}

/**
 * Greys and hides fields of a node, as `rules(node)` says: { off: { name: true }, hidden: { name: true } }.
 * ComfyUI holds the fields shown by a subgraph only weakly: when the browser frees memory it makes them again, without
 * what was written on them. So the rules are applied at every drawing, never once.
 */
export function govern(node, rules) {
  if (node.malaombraRules) return;
  node.malaombraRules = rules;
  const prepare = node.updateComputedDisabled;
  node.updateComputedDisabled = function () {
    const { off = {}, hidden = {} } = rules(this);
    let moved = false;
    for (const item of this.widgets || []) {
      if (item.name in off && Boolean(item.disabled) !== Boolean(off[item.name])) item.disabled = Boolean(off[item.name]);
      if (item.name in hidden && Boolean(item.options?.hidden) !== Boolean(hidden[item.name])) {
        item.options.hidden = Boolean(hidden[item.name]);
        item.options = item.options; // tells ComfyUI, that reads it only here
        moved = true;
      }
    }
    const result = prepare?.apply(this, arguments);
    if (moved) this.arrange?.(); // the other fields take the room left free, or give it back
    return result;
  };
}

/** Whether something under the mouse, inside `root`, still has text or rows to scroll. */
function scrolls(from, root) {
  for (let item = from; item; item = item.parentElement) {
    if (item.scrollHeight > item.clientHeight + 2 && (item.tagName === "TEXTAREA" || /auto|scroll/.test(getComputedStyle(item).overflowY))) return true;
    if (item === root) return false;
  }
  return false;
}
/**
 * Over a page element the canvas does not feel the mouse: this gives it back the wheel (zoom) and its button (move).
 * A note of ComfyUI already moves the canvas, and scrolls only after a click inside it.
 */
export function overCanvas(element, note = false) {
  if (element.malaombraWheel) return;
  element.malaombraWheel = true;
  element.addEventListener("wheel", (event) => {
    event.stopPropagation();
    if (!event.ctrlKey && (!note || element.contains(document.activeElement)) && scrolls(event.target, element)) return;
    event.preventDefault();
    app.canvas.processMouseWheel(event);
  }, { passive: false });
  if (note) return;
  element.addEventListener("mousedown", (event) => { if (event.button === 1) event.preventDefault(); }); // no scrolling mode of the browser
  element.addEventListener("pointerdown", (event) => { if (event.button === 1) { event.preventDefault(); app.canvas.processMouseDown(event); } });
  element.addEventListener("pointermove", (event) => { if (event.buttons & 4) app.canvas.processMouseMove(event); });
  element.addEventListener("pointerup", (event) => { if (event.button === 1) app.canvas.processMouseUp(event); });
}

/** Text widgets that a panel writes: they are saved but not shown. */
const WRITTEN = ["studio", "state", "request", "rows", "slots", "sheet", "mask", "others", "grid", "folder"];
export function panel(node, height, element) {
  overCanvas(element);
  node.addDOMWidget("panel", "malaombra", element, {
    serialize: false, hideOnZoom: false, getMinHeight: () => typeof height === "function" ? height() : height, getHeight: () => "100%",
  });
  for (const name of WRITTEN) {
    const item = widget(node, name);
    if (item) { item.hidden = true; item.computeSize = () => [0, -4]; }
  }
}
