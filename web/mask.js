import { app } from "../../scripts/app.js";
import { el, viewUrl } from "./common.js";

/**
 * The mask of a picture: the strokes of a brush, that malaombra/area.py draws again on the picture itself. Every measure is a
 * part of the width of the picture: { size, points: [x, y, x, y...], erase }.
 */
const COLOUR = "#ff3d8b", SIZES = [0.005, 0.4], DOTS = 2048, CLOSEST = 8; // the brush, from the smallest to the largest; pixels of the drawing; how much it zooms
const round = (number) => Math.round(number * 1e4) / 1e4;
const between = (number, low, high) => Math.min(Math.max(number, low), high);

function draw(pen, { erase, size, points }, from = 0) {
  const { width } = pen.canvas;
  pen.globalCompositeOperation = erase ? "destination-out" : "source-over";
  pen.strokeStyle = COLOUR;
  pen.lineCap = pen.lineJoin = "round";
  pen.lineWidth = Math.max(1, size * width);
  pen.beginPath();
  pen.moveTo(points[from] * width, points[from + 1] * width);
  for (let at = from; at < points.length; at += 2) pen.lineTo(points[at] * width + 0.01, points[at + 1] * width);
  pen.stroke();
}
/** A transparent sheet with the mask, as large as it is needed: it goes over the picture. */
export function maskSheet(item, strokes, most = 512) {
  const scale = most / Math.max(item.width, item.height), sheet = el("canvas", { className: "mlb-mask", width: Math.round(item.width * scale), height: Math.round(item.height * scale) });
  const pen = sheet.getContext("2d");
  for (const stroke of strokes) draw(pen, stroke);
  return sheet;
}
/** A mask that was erased again, or that has only the eraser, is no mask. */
function painted(item, strokes) {
  if (!strokes.some((stroke) => !stroke.erase)) return false;
  const sheet = maskSheet(item, strokes), { data } = sheet.getContext("2d").getImageData(0, 0, sheet.width, sheet.height);
  for (let at = 3; at < data.length; at += 4) if (data[at] > 127) return true;
  return false;
}

let brush = 0.06; // stays the same from one mask to the next
/** The picture in a large window, with a brush. `save` gets the strokes, or nothing when the mask is empty. `note` says what else saving changes. */
export function openMask(item, before, save, note = "", title = "EDIT · the part to change") {
  let strokes = [...before], gone = [], erasing = false, moving = null, zoom = 1;
  const sheet = maskSheet(item, [], DOTS), pen = sheet.getContext("2d");
  const ring = el("i", { className: "mlb-ring", hidden: true });
  const page = el("div", { className: "mlb-page mlb-paint" }, el("div", { className: "mlb-photo" }, el("img", { src: viewUrl(item.file), draggable: false })), sheet, ring);
  const desk = el("div", { className: "mlb-desk" }, page);
  page.style.setProperty("--shape", item.width / item.height);

  const tool = (name, title, on) => el("button", { type: "button", textContent: name, title, on: { click: () => { on(); refresh(); } } });
  const paint = tool("✎ Brush", "Paints what may change (B)", () => { erasing = false; }), rub = tool("Eraser", "Takes the mask away (E, or the right button of the mouse)", () => { erasing = true; });
  const size = el("input", { type: "range", min: 0, max: 100, title: "Size of the brush (the wheel of the mouse)", on: { input: () => { brush = SIZES[0] * (SIZES[1] / SIZES[0]) ** (size.value / 100); refresh(); } } });
  const undo = tool("↶ Undo", "Ctrl+Z", () => { if (strokes.length) { gone.push(strokes.pop()); repaint(); } }), redo = tool("↷ Redo", "Ctrl+Y", () => { if (gone.length) { strokes.push(gone.pop()); repaint(); } });
  const clear = tool("Clear", "Takes all the mask away", () => { [strokes, gone] = [[], []]; repaint(); });
  const close = () => shown.closeDialog();
  const cancel = el("button", { type: "button", className: "mlb-wide", textContent: "Cancel", title: "Closes and keeps the mask as it was", on: { click: close } });
  const keep = el("button", { type: "button", className: "main", textContent: "Save the mask", on: { click: () => { save(painted(item, strokes) ? strokes : null); close(); } } });
  const bar = el("div", { className: "mlb-bar" }, paint, rub, el("label", { className: "mlb-set" }, "size", size), undo, redo, clear, cancel, keep);

  function repaint() {
    pen.clearRect(0, 0, sheet.width, sheet.height);
    for (const stroke of strokes) draw(pen, stroke);
  }
  function refresh() {
    paint.classList.toggle("on", !erasing);
    rub.classList.toggle("on", erasing);
    size.value = 100 * Math.log(brush / SIZES[0]) / Math.log(SIZES[1] / SIZES[0]);
    ring.style.width = `${100 * brush}%`;
    undo.disabled = clear.disabled = !strokes.length;
    redo.disabled = !gone.length;
  }
  const place = (event) => { const paper = page.getBoundingClientRect(); return [event.clientX - paper.left, event.clientY - paper.top].map((side) => side / paper.width); };
  const follow = (event) => { const [x, y] = place(event); ring.hidden = false; ring.style.left = `${100 * x}%`; ring.style.top = `${100 * y * item.width / item.height}%`; };
  const add = (event) => {
    const { points, size: thick } = moving, [x, y] = place(event).map(round), at = points.length;
    if (at && Math.hypot(x - points[at - 2], y - points[at - 1]) < Math.max(0.001, thick * 0.08)) return;
    points.push(x, y);
    draw(pen, moving, Math.max(0, at - 2));
  };
  /** The point under the mouse stays there. */
  const closer = (event) => {
    const [x, y] = place(event);
    zoom = between(zoom * (event.deltaY < 0 ? 1.25 : 0.8), 1, CLOSEST);
    page.style.setProperty("--zoom", zoom);
    const paper = page.getBoundingClientRect();
    desk.scrollBy(paper.left + x * paper.width - event.clientX, paper.top + y * paper.width - event.clientY);
  };
  const events = {
    contextmenu: (event) => event.preventDefault(),
    mousedown: (event) => { if (event.button === 1) event.preventDefault(); }, // the browser would scroll by itself
    pointerleave: () => { if (!moving) ring.hidden = true; },
    pointerdown: (event) => {
      if (moving || event.button > 2) return;
      event.preventDefault();
      page.setPointerCapture(event.pointerId);
      if (event.button === 1) return;
      moving = { size: round(brush), points: [], ...(erasing || event.button === 2 ? { erase: true } : {}) };
      add(event);
      follow(event);
    },
    pointermove: (event) => {
      follow(event);
      if (event.buttons & 4 && !moving) desk.scrollBy(-event.movementX, -event.movementY);
      if (moving) for (const step of event.getCoalescedEvents?.() || [event]) add(step);
    },
    lostpointercapture: () => {
      if (!moving) return;
      strokes.push(moving);
      [moving, gone] = [null, []];
      refresh();
    },
    wheel: (event) => {
      event.preventDefault();
      if (event.ctrlKey || event.metaKey) return closer(event);
      brush = between(brush * (event.deltaY < 0 ? 1.12 : 1 / 1.12), ...SIZES);
      refresh();
    },
  };
  for (const [name, action] of Object.entries(events)) page.addEventListener(name, action, { passive: false });
  // the keys act on the mask: ComfyUI would undo the workflow, or delete the chosen node
  const press = (event) => {
    if (event.key === "Escape" || event.key === "Tab") return;
    const command = event.ctrlKey || event.metaKey, letter = event.key.toLowerCase();
    const button = command ? { z: event.shiftKey ? redo : undo, y: redo, s: keep, enter: keep }[letter] : { b: paint, e: rub }[letter];
    if (button) { event.preventDefault(); if (!moving) button.click(); }
    if (button || command || ["delete", "backspace"].includes(letter)) event.stopImmediatePropagation();
  };

  const box = el("div", { className: "mlb mlb-large" }, bar, ...(note ? [el("span", { className: "mlb-about mlb-note", textContent: note })] : []), desk,
    el("span", { className: "mlb-about", textContent: "Paint the part that may change, with a little room around it. Everything outside stays as it is. Wheel: size of the brush. Right button: eraser. Ctrl + wheel: closer; then drag with the middle button to move" }));
  const shown = app.extensionManager.dialog.showExtensionDialog({
    key: "extension-malaombra-mask", title, dialogComponentProps: { size: "full" },
    component: { render: () => "", mounted() { this.$el.after(box); window.addEventListener("keydown", press, true); repaint(); refresh(); },
      beforeUnmount() { window.removeEventListener("keydown", press, true); box.remove(); } },
  });
}
