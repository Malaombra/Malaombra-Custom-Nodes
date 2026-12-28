/** Square buttons at the end of a row of a node, drawn on the canvas like the row. */
import { app } from "../../scripts/app.js";
import { widget } from "./common.js";

const BOX = 20, STEP = BOX + 4, room = (count) => count * STEP + 10; // the space that the row leaves for its buttons
/** The drawings, on a sheet of 16 × 16. */
const DRAWINGS = {
  folder: "M2 4.5h4l1.5 1.5H14v7.5H2z",
  pencil: "M2.5 13.5l.8-3.3 7.6-7.6 2.5 2.5-7.6 7.6zM9.4 4.1l2.5 2.5",
  save: "M2.5 2.5h8.6l2.4 2.4v8.6h-11zM5 2.5v3.6h5V2.5M4.8 13.5V9.2h6.4v4.3",
  cancel: "M3.5 3.5l9 9M12.5 3.5l-9 9",
  bin: "M2.5 4.5h11M6 4.5V2.5h4v2M4 4.5l.6 9h6.8l.6-9M6.7 7v4M9.3 7v4",
  edit: "M8 3H3v10h10V8M6.3 9.7l.5-2.1 5.4-5.4 1.6 1.6-5.4 5.4z",
  telegram: "M14 2.5L1.8 7.3l3.7 1.6L7 13.5l2.2-2.6 3.2 2.3zM14 2.5L5.5 8.9",
};
export const ICONS = Object.fromEntries(Object.entries(DRAWINGS).map(([name, path]) => [name, new Path2D(path)]));
/** The same drawings for a panel, as an element of the page. */
export function drawing(name) {
  const sheet = document.createElement("template");
  sheet.innerHTML = `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="${DRAWINGS[name]}"/></svg>`;
  return sheet.content.firstChild;
}

/**
 * `buttonsOf(node)` says which buttons there are now: { field: [{ icon, title, press }] }. An empty list gives the row its
 * whole width back. `target` is one node, or the prototype of a type for all its nodes. The fields of a subgraph are made again
 * now and then (see `govern`) and do not know their place until the next drawing, so the last one is remembered.
 */
export function rowButtons(target, buttonsOf) {
  const { onDrawForeground, onMouseDown, onMouseMove, onMouseLeave } = target;
  const shown = (node) => node.flags.collapsed ? [] : Object.entries(buttonsOf(node)).flatMap(([field, buttons]) => {
    const item = widget(node, field), from = node.size[0] - room(buttons.length), y = (node.studioRows ||= {})[field] = item?.last_y ?? node.studioRows[field];
    return item && !item.options?.hidden && y !== undefined ? buttons.map((button, at) => ({ ...button, key: `${field} ${at}`, x: from + at * STEP, y })) : [];
  });
  const under = (node, [x, y]) => shown(node).find((button) => x >= button.x && x <= button.x + BOX && y >= button.y && y <= button.y + BOX);
  const point = (node, button) => {
    if (node.studioPointed === button?.key) return;
    node.studioPointed = button?.key;
    app.canvas.canvas.title = button?.title || "";
    node.setDirtyCanvas(true, false);
  };
  target.onDrawForeground = function (pen) {
    onDrawForeground?.apply(this, arguments);
    if (this.flags.collapsed) return;
    for (const [field, buttons] of Object.entries(buttonsOf(this))) {
      const item = widget(this, field), width = buttons.length ? this.size[0] - room(buttons.length) + 9 : undefined;
      if (item && item.width !== width) { item.width = width; this.setDirtyCanvas(true, true); }
    }
    for (const button of shown(this)) {
      const pointed = button.key === this.studioPointed;
      pen.save();
      pen.translate(button.x, button.y);
      pen.beginPath();
      pen.roundRect(0, 0, BOX, BOX, 5);
      pen.fillStyle = pointed ? "#444" : "#000a";
      pen.strokeStyle = pointed ? "#fff" : "#fff9";
      pen.fill();
      pen.stroke();
      pen.translate(3, 3);
      pen.scale(0.875, 0.875);
      pen.strokeStyle = "#fff";
      pen.lineWidth = 1.4;
      pen.lineJoin = "round";
      pen.stroke(button.icon);
      pen.restore();
    }
  };
  target.onMouseDown = function (event, at) {
    const button = under(this, at);
    if (!button) return onMouseDown?.apply(this, arguments);
    point(this, null); // another button may take its place
    button.press(this);
    return true;
  };
  target.onMouseMove = function (event, at) { point(this, under(this, at)); return onMouseMove?.apply(this, arguments); };
  target.onMouseLeave = function () { point(this, null); return onMouseLeave?.apply(this, arguments); };
}
