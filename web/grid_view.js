import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { el } from "./common.js";
import { closer, moved, named } from "./grid_plan.js";

const TILE = "malaombra.studio.test", LEAST = 120, MOST = 1400, SMALL = 512; // pixels of the small copies: malaombra/gallery.py
const remembered = () => { try { return Number(localStorage.getItem(TILE)) || 360; } catch { return 360; } };
const address = (id, column, row, version, small) => api.apiURL(`/malaombra/studio/tests/picture?${new URLSearchParams({ id, column, row, v: version, ...(small ? { small: 1 } : {}) })}`);

/** The pictures of a test side by side. `test()` is how it is now, with its new pictures. The lens is one for all of them, so they always show the same place. `use(values)` writes the values of a cell in EDIT. */
export function openGrid(test, { use }) {
  let tile = remembered(), lens = { zoom: 1, x: 0, y: 0 }, painted = "", dragged = null;
  const desk = el("div", { className: "mlb-test" }), about = el("span", { className: "mlb-about" });
  const size = el("input", { type: "range", min: LEAST, max: MOST, value: tile, title: "Size of the pictures", on: { input: () => { tile = Number(size.value); try { localStorage.setItem(TILE, tile); } catch { /* a browser without storage forgets it */ } look(); } } });
  const whole = el("button", { type: "button", textContent: "Whole pictures", title: "Takes the lens away", on: { click: () => { lens = { zoom: 1, x: 0, y: 0 }; look(); } } });
  const pictures = new Map(); // cell -> its img

  /** The light copies are enough until they are shown larger than they are. */
  function look() {
    if (!test()) return;
    desk.style.setProperty("--tile", `${tile}px`);
    desk.style.setProperty("--zoom", lens.zoom);
    desk.style.setProperty("--x", `${100 * lens.x}%`);
    desk.style.setProperty("--y", `${100 * lens.y}%`);
    whole.disabled = lens.zoom === 1;
    const small = tile * lens.zoom * devicePixelRatio <= SMALL;
    for (const [img, [column, row, version]] of pictures) {
      const next = address(test().id, column, row, version, small);
      if (img.getAttribute("src") !== next && (small ? !img.src : true)) img.src = next; // a full picture that is there already stays
    }
  }
  function cell(now, column, row) {
    const made = now.cells[`${column}-${row}`], values = {};
    for (const [side, at] of [[now.columns, column], [now.rows, row]]) if (side.field) values[side.field] = side.values[at];
    const box = el("div", { className: "mlb-cell", title: Object.values(values).map(named).join(" · ") });
    if (!made?.version) {
      box.append(el("p", { className: made?.problem ? "bad" : "", textContent: made?.problem ? `It did not work: ${made.problem}` : now.waiting ? "waiting…" : "not made" }));
      return box;
    }
    const img = el("img", { loading: "lazy", draggable: false });
    pictures.set(img, [column, row, made.version]);
    const glass = el("div", { className: "mlb-lens" }, img);
    glass.style.setProperty("--shape", made.width / made.height || 1);
    box.append(glass, el("div", { className: "mlb-bar" }, el("small", { textContent: made.seconds ? `${made.seconds} s` : "" }),
      el("button", { type: "button", className: "mlb-wide", textContent: "Use in EDIT", title: "Writes these values in the fields of EDIT", on: { click: () => { use(values); shown.closeDialog(); } } })));
    return box;
  }
  function refresh() {
    const now = test();
    if (!now) return shown?.closeDialog();
    const key = JSON.stringify([now.cells, now.waiting > 0]);
    const chosen = getSelection();
    if (key === painted || !chosen.isCollapsed && desk.contains(chosen.anchorNode)) return; // a name that is being copied stays selected
    painted = key;
    about.textContent = [now.note, now.waiting ? `${now.waiting} to go` : ""].filter(Boolean).join(" · ");
    const { scrollTop, scrollLeft } = desk, { columns, rows } = now;
    pictures.clear();
    desk.style.setProperty("--columns", columns.values.length);
    desk.replaceChildren(el("b", { className: "mlb-corner", textContent: [rows.label, columns.label].filter(Boolean).join(" ↓  ·  ") + (columns.label ? " →" : "") }),
      ...columns.values.map((one) => el("b", { className: "mlb-across", textContent: named(one) })),
      ...rows.values.flatMap((one, row) => [el("b", { className: "mlb-down" }, el("span", { textContent: named(one) })), ...columns.values.map((_, column) => cell(now, column, row))]));
    look();
    Object.assign(desk, { scrollTop, scrollLeft });
  }
  const glassAt = (event) => event.target.closest?.(".mlb-lens")?.getBoundingClientRect();
  desk.addEventListener("wheel", (event) => {
    const glass = (event.ctrlKey || event.metaKey) && glassAt(event);
    if (!glass) return;
    event.preventDefault();
    lens = closer(lens, event.deltaY < 0 ? 1.25 : 0.8, (event.clientX - glass.left) / glass.width, (event.clientY - glass.top) / glass.height);
    look();
  }, { passive: false });
  desk.addEventListener("pointerdown", (event) => { const glass = !event.button && glassAt(event); if (glass && lens.zoom > 1) { dragged = glass; desk.setPointerCapture(event.pointerId); } });
  desk.addEventListener("pointermove", (event) => { if (dragged) { lens = moved(lens, event.movementX / dragged.width, event.movementY / dragged.height); look(); } });
  desk.addEventListener("lostpointercapture", () => { dragged = null; });

  let shown = null, timer = 0;
  const box = el("div", { className: "mlb mlb-large" }, el("div", { className: "mlb-bar" }, el("label", { className: "mlb-set" }, "size", size), whole, about), desk,
    el("span", { className: "mlb-about", textContent: "Ctrl + wheel over a picture: closer, in all of them together. Then drag to move" }));
  shown = app.extensionManager.dialog.showExtensionDialog({
    key: "extension-malaombra-test", title: "TEST GRID", dialogComponentProps: { size: "full" },
    component: { render: () => "", mounted() { this.$el.after(box); refresh(); timer = setInterval(refresh, 1000); }, beforeUnmount() { clearInterval(timer); box.remove(); } },
  });
}
