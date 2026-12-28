/** A padlock in the top right corner of every group. Closed, nothing in the group can be moved or resized by accident. */
import { app } from "../../scripts/app.js";

const BAR = 30, BOX = 22, EDGE = (BAR - BOX) / 2; // the title of a group is 30 high, and the whole corner of it answers
const SHUT = ["M4 7.5h8v6H4z", "M5.5 7.5V5a2.5 2.5 0 0 1 5 0v2.5"], OPEN = ["M1.5 7.5h8v6h-8z", "M8 7.5V5a2.5 2.5 0 0 1 5 0v1.8"]; // the body and the arch

export const onPadlock = (group, [x, y]) => {
  const right = group.pos[0] + group.size[0], top = group.pos[1];
  return x >= right - BAR && x <= right && y >= top && y <= top + BAR;
};
/** ComfyUI's own "pin", for the group and all that is in it: it is saved in the workflow, and works without this file too. */
export function lockGroup(group, on = !group.pinned) {
  const all = new Set();
  const add = (item) => {
    if (all.has(item)) return;
    all.add(item);
    item.recomputeInsideNodes?.();
    for (const inner of item.children || []) add(inner);
  };
  add(group);
  for (const item of all) item.pin?.(on);
}
function draw(pen, group) {
  const shut = group.pinned;
  pen.save();
  pen.translate(group.pos[0] + group.size[0] - BAR + EDGE, group.pos[1] + EDGE);
  pen.beginPath();
  pen.roundRect(0, 0, BOX, BOX, 5);
  pen.fillStyle = shut ? "#6b4712" : "#000a";
  pen.strokeStyle = shut ? "#ffc266" : "#fff9";
  pen.lineWidth = 1;
  pen.fill();
  pen.stroke();
  pen.translate(3, 3);
  pen.fillStyle = pen.strokeStyle = "#fff";
  pen.lineWidth = 1.5;
  const [body, arch] = shut ? SHUT : OPEN;
  pen.fill(new Path2D(body));
  pen.stroke(new Path2D(arch));
  pen.restore();
}
/** Before the canvas, that would start to move the group. */
function press(event) {
  const canvas = app.canvas, graph = canvas?.graph;
  if (!graph || event.target !== canvas.canvas || event.button !== 0 || canvas.read_only) return;
  const at = canvas.convertEventToCanvasOffset(event);
  const group = !graph.getNodeOnPos(...at) && [...graph.groups].reverse().find((one) => onPadlock(one, at));
  if (!group) return;
  event.stopPropagation();
  const over = new AbortController(); // the release belongs to this press, however it ends
  for (const end of ["pointerup", "pointercancel"]) addEventListener(end, (last) => { last.stopPropagation(); over.abort(); }, { capture: true, signal: over.signal });
  graph.beforeChange?.();
  lockGroup(group);
  graph.afterChange?.();
  canvas.setDirty(true, true);
}

app.registerExtension({
  name: "Malaombra.GroupLock",
  setup() {
    const { canvas } = app, { onDrawBackground } = canvas;
    canvas.onDrawBackground = function (pen) {
      onDrawBackground?.apply(this, arguments);
      for (const group of this.graph?.groups || []) draw(pen, group);
    };
    addEventListener("pointerdown", press, true);
  },
});
