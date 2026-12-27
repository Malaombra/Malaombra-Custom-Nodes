import { api } from "../../scripts/api.js";
import { ask, el } from "./common.js";

/** What is in the folder now, the newest first. All the carousels of the page read this. */
export const folder = { stamp: "", inputs: [], outputs: [], twins: [], ready: false, problem: "" };

const entry = (item) => ({ ...item, id: item.filename, file: { filename: item.filename, type: "studio" }, kept: item.folder !== "Drafts" });
let reading = Promise.resolve();
/** Reads the folder again. The answer is never older than the call. */
export function readFolder() {
  const turn = reading.then(async () => {
    try {
      const answer = await ask(`list?${new URLSearchParams({ stamp: folder.stamp })}`);
      if (answer.inputs) Object.assign(folder, { inputs: answer.inputs.map(entry), outputs: answer.outputs.map(entry), twins: answer.twins });
      Object.assign(folder, { stamp: answer.stamp, ready: true, problem: "" });
    } catch (error) {
      folder.problem = error.message || String(error);
      throw error;
    }
  });
  reading = turn.catch(() => {});
  return turn;
}
export const smallUrl = (item) => api.apiURL(`/malaombra/studio/small?${new URLSearchParams({ filename: item.id, v: item.version })}`);

const TILE = "malaombra.studio.tile", LEAST = 80, MOST = 420;
const remembered = () => { try { return Number(localStorage.getItem(TILE)) || 150; } catch { return 150; } };

/**
 * The folder as a grid. `on` says what the mouse asks: current(id), pick(ids), open(id), menu(event, id).
 * The tiles are kept from one drawing to the next, so the grid does not jump while pictures arrive.
 */
export function pictureGrid(on) {
  const box = el("div", { className: "mlb-grid" }), tiles = new Map();
  const zoom = el("input", { type: "range", min: LEAST, max: MOST, title: "Size of the small pictures (Ctrl + mouse wheel)" });
  let ids = [], drawn = "", from = null;
  const resize = (size) => {
    zoom.value = Math.max(LEAST, Math.min(MOST, size));
    box.style.setProperty("--tile", `${zoom.value}px`);
    try { localStorage.setItem(TILE, zoom.value); } catch { /* a browser without storage forgets it */ }
  };
  resize(remembered());
  zoom.addEventListener("input", () => resize(Number(zoom.value)));
  box.addEventListener("wheel", (event) => {
    if (!event.ctrlKey) return;
    event.preventDefault();
    event.stopPropagation();
    resize(Number(zoom.value) * (event.deltaY < 0 ? 1.15 : 1 / 1.15));
  }, { passive: false });

  function tile(item) {
    const pick = el("button", { type: "button", className: "mlb-pick", title: "Click: select, in order" });
    const name = el("small", { textContent: item.id }), badge = el("em"), goes = el("em", { className: "mlb-in", hidden: true });
    const node = el("div", { className: "mlb-tile" }, el("img", { src: smallUrl(item), loading: "lazy", draggable: false }), pick, badge, goes, name);
    node.pick = pick;
    node.badge = badge;
    node.goes = goes;
    pick.addEventListener("click", (event) => { event.stopPropagation(); from = item.id; on.pick([item.id]); });
    node.addEventListener("click", (event) => {
      if (event.shiftKey) {
        const [a, b] = [Math.max(0, ids.indexOf(from)), ids.indexOf(item.id)];
        return on.pick(ids.slice(Math.min(a, b), Math.max(a, b) + 1), true);
      }
      from = item.id;
      if (event.ctrlKey || event.metaKey) on.pick([item.id]);
      else on.current(item.id);
    });
    node.addEventListener("dblclick", (event) => { if (!event.ctrlKey && !event.shiftKey) on.open(item.id); });
    node.addEventListener("contextmenu", (event) => { event.preventDefault(); event.stopPropagation(); on.menu(event, item.id); });
    return node;
  }
  return {
    box, zoom,
    columns: () => getComputedStyle(box).gridTemplateColumns.split(" ").length,
    /** `state` is { current, picks, used, goesTo, face }: used tells the slot that has a picture, goesTo(id) the flows it goes into, face(item) its face score. */
    paint(items, { current, picks, used, goesTo, face }) {
      ids = items.map((item) => item.id);
      const key = items.map((item) => `${item.id}/${item.version}`).join("\n");
      if (key !== drawn) {
        const top = box.scrollTop, kept = new Map(tiles);
        tiles.clear();
        for (const item of items) {
          const name = `${item.id}/${item.version}`;
          tiles.set(name, kept.get(name) || tile(item));
        }
        box.replaceChildren(...tiles.values());
        box.scrollTop = top;
        drawn = key;
      }
      for (const item of items) {
        const node = tiles.get(`${item.id}/${item.version}`), order = picks.indexOf(item.id), slot = used.get(item.id);
        node.classList.toggle("current", item.id === current);
        node.classList.toggle("picked", order >= 0);
        node.pick.classList.toggle("on", order >= 0);
        node.pick.textContent = order >= 0 ? order + 1 : "";
        node.goes.hidden = !goesTo(item.id);
        node.goes.textContent = `input · ${goesTo(item.id)}`;
        const score = face?.(item);
        if (node.face?.textContent !== score?.textContent || node.face?.className !== score?.className) {
          node.face?.remove();
          node.face = score || null;
          if (score) node.append(score);
        }
        node.badge.textContent = slot ? `slot ${slot}` : item.kept ? "" : "draft";
        node.title = [item.id, `${item.width}×${item.height}`, item.note].filter(Boolean).join("\n");
      }
    },
    /** Scrolls only the grid: scrollIntoView would move ComfyUI too. */
    reveal(id) {
      const node = box.children[ids.indexOf(id)];
      if (!node) return;
      const top = node.offsetTop - 4, bottom = node.offsetTop + node.offsetHeight + 4;
      if (top < box.scrollTop) box.scrollTop = top;
      else if (bottom > box.scrollTop + box.clientHeight) box.scrollTop = bottom - box.clientHeight;
    },
  };
}
