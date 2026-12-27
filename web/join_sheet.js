import { app } from "../../scripts/app.js";
import { el, panel, setValue, value, viewUrl } from "./common.js";
import { smallUrl } from "./image_folder.js";

/**
 * The custom layout of JOIN: a sheet with one numbered box for every selected picture. The field "sheet" keeps, as parts of
 * max_side, the size of the sheet and one arrangement for every number of pictures. Python reads it in malaombra/pictures.py.
 */
const SHAPES = [["1:1", 1, 1], ["4:3", 4, 3], ["3:2", 3, 2], ["16:9", 16, 9], ["21:9", 21, 9], ["3:4", 3, 4], ["2:3", 2, 3], ["9:16", 9, 16], ["9:21", 9, 21]];
const SHEET = [1, 0.5625], NEAR = 8, LEAST = 24, SMALLEST = 64; // screen pixels to snap; pixels of a picture, and of the sheet
const between = (number, low, high) => Math.min(Math.max(number, low), high);

/** Boxes for pictures of these shapes, as large as they fit in equal cells. The same sums as `arrange` in malaombra/pictures.py. */
function arrange(ratios, width, height, gap) {
  const count = ratios.length;
  let best = null;
  for (let columns = 1; columns <= count; columns++) {
    const rows = Math.ceil(count / columns), cellW = Math.max(1, (width - gap * (columns + 1)) / columns), cellH = Math.max(1, (height - gap * (rows + 1)) / rows);
    const boxes = ratios.map((ratio, index) => {
      const row = Math.floor(index / columns), missing = columns - Math.min(columns, count - row * columns), w = Math.min(cellW, cellH * ratio);
      return { x: gap + (index % columns + missing / 2) * (cellW + gap) + (cellW - w) / 2, y: gap + row * (cellH + gap) + (cellH - w / ratio) / 2, w, h: w / ratio, z: 0 };
    });
    const area = boxes.reduce((sum, box) => sum + box.w * box.h, 0);
    if (!best || area > best.area * 1.001) best = { area, boxes };
  }
  return best?.boxes || [];
}
/** The picture whole in its box, and the box inside the sheet: `fit` in malaombra/pictures.py. */
function fit(box, ratio, width, height) {
  const w = Math.min(box.w, box.h * ratio, width, height * ratio), h = w / ratio;
  return { x: between(box.x + box.w / 2 - w / 2, 0, width - w), y: between(box.y + box.h / 2 - h / 2, 0, height - h), w, h, z: box.z || 0 };
}

function read(node) {
  try { return JSON.parse(value(node, "sheet") || "{}") || {}; } catch { return {}; }
}
/** The sheet now, in pixels. */
function sheetOf(node, items) {
  const saved = read(node), most = value(node, "max_side"), [width, height] = (saved.size || SHEET).map((side) => Math.max(16, Math.round(most * side)));
  const ratios = items.map((item) => (item.width || 1) / (item.height || 1)), kept = saved.boxes?.[items.length];
  const good = kept?.length === items.length;
  const boxes = good ? kept.map((box) => ({ x: box.x * most, y: box.y * most, w: box.w * most, h: box.h * most, z: box.z })) : arrange(ratios, width, height, value(node, "gap"));
  return { width, height, ratios, moved: good, boxes: boxes.map((box, index) => fit(box, ratios[index], width, height)) };
}
const part = (number, most) => Math.round(number / most * 1e5) / 1e5;
function keepSize(node, width, height) {
  const most = value(node, "max_side");
  setValue(node, "sheet", JSON.stringify({ ...read(node), size: [width, height].map((side) => part(between(side || 0, Math.min(SMALLEST, most), most), most)) }));
}
/** Without boxes the pictures go back to arrange themselves. */
function keepBoxes(node, count, boxes) {
  const most = value(node, "max_side"), saved = read(node), all = { ...saved.boxes };
  if (boxes) all[count] = boxes.map(({ x, y, w, h, z }) => ({ x: part(x, most), y: part(y, most), w: part(w, most), h: part(h, most), z }));
  else delete all[count];
  setValue(node, "sheet", JSON.stringify({ ...saved, boxes: all }));
}

/** What the scene must know about the places: the centre of every picture, from 0 to 1. */
export function centres(node, items) {
  const { width, height, boxes } = sheetOf(node, items);
  return boxes.map(({ x, y, w, h }) => [(x + w / 2) / width, (y + h / 2) / height].map((number) => Math.round(number * 1000) / 1000));
}

/** The nearest line for one of these edges, or nothing when all are far. */
function snap(pairs, near) {
  let best = null;
  for (const [line, edge] of pairs) if (Math.abs(line - edge) < near && (!best || Math.abs(line - edge) < Math.abs(best.by))) best = { line, by: line - edge };
  return best;
}

/** One view of the sheet: in the node, or large in a window. `nodeOf` finds the node again after an undo. */
function sheetView(nodeOf, pictures, repaint, large) {
  const page = el("div", { className: "mlb-page" }), desk = el("div", { className: "mlb-desk" }, page), empty = el("p", { textContent: "Select two or more pictures in the Image Studio, then press Join selected" });
  const guides = ["down", "across"].map((way) => el("i", { className: `mlb-guide ${way}`, hidden: true }));
  let drawn = null, places = [], moving = false;

  const change = (action) => () => { const node = nodeOf(); if (node) { action(node); repaint(); } };
  const shape = el("select", { title: "The shape of the sheet. Its longest side is max_side", on: { change: change((node) => {
    const [, a, b] = SHAPES.find(([name]) => name === shape.value) || [], most = value(node, "max_side");
    if (a) keepSize(node, most * a / Math.max(a, b), most * b / Math.max(a, b));
    shape.blur(); // its list is written again only when it is not in use
  }) } });
  const side = (title) => el("input", { type: "number", min: SMALLEST, step: 8, title, on: { change: change((node) => keepSize(node, Number(wide.value), Number(tall.value))) } });
  const wide = side("Width of the sheet in pixels, up to max_side"), tall = side("Height of the sheet in pixels, up to max_side");
  const again = el("button", { type: "button", textContent: "Arrange", title: "The pictures arrange themselves again", on: { click: change((node) => keepBoxes(node, pictures().length)) } });
  const front = el("button", { type: "button", textContent: "To front", title: "Puts the chosen picture over the others", on: { click: change((node) => {
    const items = pictures(), { boxes } = sheetOf(node, items), at = picked(node);
    boxes[at].z = Math.max(...boxes.map((box) => box.z)) + 1;
    keepBoxes(node, items.length, boxes);
  }) } });
  const colour = el("input", { type: "color", title: "The background", on: { input: change((node) => setValue(node, "colour", colour.value)) } });
  const numbers = Object.fromEntries(["x", "y", "w"].map((key) => [key, el("input", { type: "number", min: 0, on: { change: change((node) => {
    const items = pictures(), { width, height, ratios, boxes } = sheetOf(node, items), at = picked(node), box = boxes[at];
    box[key] = Math.max(key === "w" ? LEAST : 0, Number(numbers[key].value) || 0);
    if (key === "w") box.h = box.w / ratios[at];
    boxes[at] = fit(box, ratios[at], width, height);
    keepBoxes(node, items.length, boxes);
  }) } })]));
  const about = el("span", { className: "mlb-about" });
  const set = (...parts) => el("span", { className: "mlb-set" }, ...parts); // stays on one line
  const bar = el("div", { className: `mlb-bar${large ? "" : " mlb-oneline"}` }, shape, ...(large ? [set(wide, "×", tall, "px"), colour] : []), again, front,
    ...(large ? [set(about, "x", numbers.x), set("y", numbers.y), set("width", numbers.w, "px")]
      : [about, el("button", { type: "button", className: "mlb-wide", textContent: "⤢ Large", title: "Opens the sheet in a large window", on: { click: () => openLarge(nodeOf(), pictures, repaint) } })]));

  const picked = (node) => Math.min(node.sheetPicked || 0, places.length - 1);
  const put = (index, { x, y, w, h, z }, { width, height }) => Object.assign(places[index].style, {
    left: `${100 * x / width}%`, top: `${100 * y / height}%`, width: `${100 * w / width}%`, height: `${100 * h / height}%` }) && (places[index].firstChild.style.zIndex = z);
  const say = (node, { boxes }) => {
    const at = picked(node), box = boxes[at];
    about.textContent = !box ? "" : large ? `Picture ${at + 1}` : `${Math.round(box.w)}×${Math.round(box.h)}`;
    for (const key of ["x", "y", "w"]) {
      numbers[key].disabled = !box;
      if (box && document.activeElement !== numbers[key]) numbers[key].value = Math.round(box[key]);
    }
  };

  /** Moves a picture, or changes its size from the corner. Near a line it stops there; with Alt it does not. */
  function drag(event, index, corner) {
    const node = nodeOf(), items = pictures();
    if (event.button || moving || !node || items.length !== places.length) return;
    event.preventDefault();
    event.stopPropagation();
    const place = places[index], sheet = sheetOf(node, items), { width, height, boxes } = sheet, begin = boxes[index], ratio = sheet.ratios[index], gap = value(node, "gap");
    const paper = page.getBoundingClientRect(), scale = width / paper.width, near = NEAR * scale;
    const others = boxes.filter((_, other) => other !== index);
    const lines = (from, size, length) => [0, gap, length - gap, length, ...others.flatMap((box) => [box[from], box[from] + box[size], box[from] - gap, box[from] + box[size] + gap])];
    const middles = (from, size, length) => [length / 2, ...others.map((box) => box[from] + box[size] / 2)];
    const across = [lines("x", "w", width), middles("x", "w", width)], down = [lines("y", "h", height), middles("y", "h", height)];
    node.sheetPicked = index;
    place.focus({ preventScroll: true });
    repaint();
    place.setPointerCapture(event.pointerId);
    moving = true;
    let changed = false;
    const show = (guide, found, length, name) => { guide.hidden = !found; if (found) guide.style[name] = `${100 * found.line / length}%`; };
    const move = (next) => {
      const dx = (next.clientX - event.clientX) * scale, dy = (next.clientY - event.clientY) * scale, free = next.altKey, box = { ...begin };
      if (!changed && Math.hypot(dx, dy) < 2 * scale) return; // a click only chooses
      changed = true;
      let sticksX = null, sticksY = null;
      if (corner) {
        box.w = Math.max(LEAST, begin.w + Math.max(dx, dy * ratio));
        sticksX = !free && snap(across[0].map((line) => [line, box.x + box.w]), near);
        sticksY = !free && !sticksX && snap(down[0].map((line) => [line, box.y + box.w / ratio]), near);
        box.w = Math.min(box.w + (sticksX ? sticksX.by : sticksY ? sticksY.by * ratio : 0), width - box.x, (height - box.y) * ratio);
        box.h = box.w / ratio;
      } else {
        box.x += dx;
        box.y += dy;
        const stick = ([edges, centre], start, size) => !free && snap([...edges.flatMap((line) => [[line, start], [line, start + size]]), ...centre.map((line) => [line, start + size / 2])], near);
        sticksX = stick(across, box.x, box.w);
        sticksY = stick(down, box.y, box.h);
        box.x = between(box.x + (sticksX ? sticksX.by : 0), 0, width - box.w);
        box.y = between(box.y + (sticksY ? sticksY.by : 0), 0, height - box.h);
      }
      show(guides[0], sticksX, width, "left");
      show(guides[1], sticksY, height, "top");
      boxes[index] = box;
      put(index, box, sheet);
      say(node, sheet);
    };
    const end = () => {
      place.removeEventListener("pointermove", move);
      for (const guide of guides) guide.hidden = true;
      moving = false;
      if (changed) keepBoxes(node, items.length, boxes);
      repaint();
    };
    place.addEventListener("pointermove", move);
    place.addEventListener("lostpointercapture", end, { once: true });
  }
  /** The arrow keys move the chosen picture by one pixel, with Shift by ten. */
  function press(event, index) {
    if (["Delete", "Backspace"].includes(event.key)) return event.stopPropagation(); // or ComfyUI would delete this node
    const step = event.shiftKey ? 10 : 1, [dx, dy] = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] }[event.key] || [];
    if (dx === undefined) return;
    event.preventDefault();
    event.stopPropagation();
    change((node) => {
      const items = pictures(), { width, height, ratios, boxes } = sheetOf(node, items), box = boxes[index];
      node.sheetPicked = index;
      boxes[index] = fit({ ...box, x: box.x + dx, y: box.y + dy }, ratios[index], width, height);
      keepBoxes(node, items.length, boxes);
    })();
  }

  function paint() {
    const node = nodeOf();
    if (!node || moving) return;
    const items = pictures(), ready = items.length > 1, key = JSON.stringify(items.map((item) => [item.id, item.version]));
    if (key !== drawn) {
      drawn = key;
      places = !ready ? [] : items.map((item, index) => el("div", { className: "mlb-place", tabIndex: 0, title: item.id, on: {
        pointerdown: (event) => drag(event, index), focus: () => { if (nodeOf().sheetPicked !== index) { nodeOf().sheetPicked = index; repaint(); } }, keydown: (event) => press(event, index) } },
        el("div", { className: "mlb-photo" }, el("img", { src: large ? viewUrl(item.file) : smallUrl(item), draggable: false })), el("b", { textContent: index + 1 }),
        el("u", { title: "Changes the size", on: { pointerdown: (event) => drag(event, index, true) } })));
      page.replaceChildren(...(ready ? places : [empty]), ...guides);
    }
    const sheet = sheetOf(node, ready ? items : []), most = value(node, "max_side"), at = picked(node);
    page.style.setProperty("--shape", sheet.width / sheet.height);
    page.style.background = colour.value = value(node, "colour");
    sheet.boxes.forEach((box, index) => { put(index, box, sheet); places[index].classList.toggle("on", index === at); });
    const names = SHAPES.map(([name, a, b]) => [name, ...[a, b].map((number) => Math.round(most * number / Math.max(a, b)))]), known = names.find(([, w, h]) => w === sheet.width && h === sheet.height);
    if (document.activeElement !== shape) shape.replaceChildren(...(known ? [] : [el("option", { value: "", textContent: `${sheet.width} × ${sheet.height}`, selected: true })]),
      ...names.map(([name, w, h]) => el("option", { value: name, textContent: `${name} · ${w} × ${h}`, selected: name === known?.[0] })));
    for (const [input, number] of [[wide, sheet.width], [tall, sheet.height]]) { input.max = most; if (document.activeElement !== input) input.value = number; }
    again.disabled = !sheet.moved;
    front.disabled = !ready;
    say(node, sheet);
  }
  return { bar, desk, paint };
}

/** The window is one of ComfyUI, with its title, its button to close and Esc. */
let open = null;
function openLarge(node, pictures, repaint) {
  const { graph, id } = node, view = sheetView(() => graph.getNodeById(id), pictures, repaint, true);
  const box = el("div", { className: "mlb mlb-large" }, view.bar, view.desk,
    el("span", { className: "mlb-about", textContent: "Drag a picture to move it, its corner to change the size. Near a line it stops there: hold Alt to place it freely. Arrow keys: 1 pixel, with Shift 10" }));
  app.extensionManager.dialog.showExtensionDialog({
    key: "extension-malaombra-sheet", title: "JOIN · place the pictures", dialogComponentProps: { size: "full" },
    // no copy of Vue is at hand here: the component is an empty text, and the sheet goes next to it
    component: { render: () => "", mounted() { open = view; this.$el.after(box); view.paint(); }, beforeUnmount() { open = null; box.remove(); } },
  });
}

/** The sheet inside the JOIN node. `pictures` gives the selected ones in order. */
export function setupSheet(node, pictures) {
  const repaint = () => { node.studioRefresh(); };
  const view = sheetView(() => node, pictures, repaint, false);
  const byHand = el("div", { className: "mlb-byhand" }, el("span", { className: "mlb-about", textContent: "The pictures arrange themselves" }),
    el("button", { type: "button", textContent: "Place them by hand", title: "Chooses the custom layout", on: { click: () => { setValue(node, "layout", "custom"); repaint(); } } }));
  panel(node, 150, el("div", { className: "mlb" }, view.bar, view.desk, byHand));
  node.studioRefresh = () => {
    const custom = value(node, "layout") === "custom";
    view.bar.hidden = view.desk.hidden = !custom;
    byHand.hidden = custom;
    if (custom) view.paint();
    open?.paint();
  };
  node.studioRefresh();
}
