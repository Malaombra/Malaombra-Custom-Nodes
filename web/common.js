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
export const viewUrl = (file) => api.apiURL(`/view?${new URLSearchParams({ filename: file.filename, subfolder: file.subfolder || "", type: file.type })}`);
export const clock = (seconds) => `${Math.floor(seconds / 60)}:${String(Math.round(seconds % 60)).padStart(2, "0")}`;
export const mention = (name) => String(name).trim().replace(/[^\p{L}\p{N}_-]+/gu, "_").replace(/^_+|_+$/g, "").toLowerCase();
export const copy = (data) => JSON.parse(JSON.stringify(data));

export async function copyPreview(route, file, title) {
  const response = await api.fetchApi(`/malaombra/studio/${route}`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ filename: file.filename, title }),
  });
  const answer = await response.json();
  if (!response.ok) throw new Error(answer.error);
  return answer;
}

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
  const within = (group, node) => node.pos[0] >= group.pos[0] && node.pos[0] < group.pos[0] + group.size[0]
    && node.pos[1] >= group.pos[1] && node.pos[1] < group.pos[1] + group.size[1];
  const group = (anchor.graph._groups || []).filter((item) => within(item, anchor)).sort((a, b) => a.size[0] * a.size[1] - b.size[0] * b.size[1])[0];
  return group ? anchor.graph._nodes.filter((node) => within(group, node)) : [anchor];
}

/** Text widgets that a panel writes: they are saved but not shown. */
const WRITTEN = ["studio", "state", "request", "rows", "slots"];
export function panel(node, height, element) {
  node.addDOMWidget("panel", "malaombra", element, {
    serialize: false, hideOnZoom: false, getMinHeight: () => typeof height === "function" ? height() : height, getHeight: () => "100%",
  });
  for (const name of WRITTEN) {
    const item = widget(node, name);
    if (item) { item.hidden = true; item.computeSize = () => [0, -4]; }
  }
}
