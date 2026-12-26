import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { clock, copy, copyPreview, el, find, groupOf, panel, run, setValue, value, viewUrl, widget, work } from "./common.js";

const SHOT = "MalaombraStudioShot", DIRECTOR = "MalaombraStudioDirector", SLOTS = "MalaombraSceneReferences";

// -- the video kept by the Director ---------------------------------------------

const LOOK = ["title", "shape", "style", "sound", "test_size", "output", "final_steps", "final_strength"];
const SETTINGS = ["mode", "start", "quality", "seconds", "prompt", "seed", "source_start"];
const FILLED = new Set(["studio", "state", "request"]); // written by the panels, never part of a recipe
const NOT_SETTINGS = new Set(["MarkdownNote", "Note", "SetNode", "GetNode", DIRECTOR]);
const signature = (settings) => JSON.stringify([...SETTINGS, "slots"].filter((name) => name !== "quality").map((name) => settings[name]));
/** What the nodes of the scene say now. */
const settingsNow = (shot) => ({ ...Object.fromEntries(SETTINGS.map((name) => [name, value(shot, name)])), slots: value(find(SLOTS) || shot, "slots") || "{}" });

function stateOf(director) {
  if (!director.studioState) {
    let state = {};
    try { state = JSON.parse(value(director, "state") || "{}"); } catch { /* a damaged state starts empty */ }
    director.studioState = { scenes: state.scenes || [], selected: state.selected || null };
  }
  return director.studioState;
}
function commit(director) {
  const item = widget(director, "state");
  if (item) item.value = JSON.stringify(director.studioState);
}

function groupNodes(anchor) {
  return groupOf(anchor).filter((node) => !NOT_SETTINGS.has(node.type) && node.widgets?.length);
}
const kept = (node) => node.widgets.filter((item) => item.serialize !== false && !FILLED.has(item.name));

/** Everything written in the nodes of a group, to put it back later. */
function snapshot(anchor) {
  const recipe = {};
  for (const node of groupNodes(anchor)) {
    recipe[node.id] = { values: Object.fromEntries(kept(node).map((item) => [item.name, item.value])) };
    if (node.properties?.malaombra) recipe[node.id].shown = node.properties.malaombra;
  }
  return recipe;
}
function restore(anchor, recipe) {
  for (const node of groupNodes(anchor)) {
    const saved = recipe?.[node.id];
    if (!saved) continue;
    for (const item of kept(node)) if (item.name in saved.values) setValue(node, item.name, saved.values[item.name]);
    if (node.studioRefresh) {
      node.properties ||= {};
      if (saved.shown) node.properties.malaombra = saved.shown; else delete node.properties.malaombra;
      node.studioRefresh();
    }
  }
}

/** Writes the selected scene back from the nodes, so the timeline always shows what the nodes say. */
function sync(director) {
  const state = stateOf(director), shot = find(SHOT);
  if (!shot) return;
  if (!state.scenes.length) {
    state.scenes.push({ id: crypto.randomUUID().slice(0, 8), enabled: true });
    state.selected = state.scenes[0].id;
  }
  const scene = state.scenes.find((item) => item.id === state.selected) || state.scenes[0];
  state.selected = scene.id;
  const recipe = snapshot(shot), text = JSON.stringify(recipe);
  if (text === director.studioSynced) return;
  director.studioSynced = text;
  scene.recipe = recipe;
  scene.settings = settingsNow(shot);
  commit(director);
}
function select(director, id) {
  sync(director);
  load(director, id);
}
/** Puts a scene in the nodes without keeping what they said before. */
function load(director, id) {
  const state = stateOf(director), shot = find(SHOT), scene = state.scenes.find((item) => item.id === id);
  if (!scene || !shot) return;
  state.selected = id;
  restore(shot, scene.recipe);
  director.studioSynced = null;
  sync(director);
  commit(director);
}
/** Changes one setting of a scene, selected or not. */
function change(director, scene, name, next) {
  const state = stateOf(director), shot = find(SHOT);
  if (scene.id === state.selected && shot) setValue(shot, name, next);
  else if (name === "enabled") scene.enabled = next;
  else {
    scene.settings[name] = next;
    if (shot && scene.recipe?.[shot.id]) scene.recipe[shot.id].values[name] = next;
  }
  if (name === "enabled") scene.enabled = next;
  sync(director);
  commit(director);
}

function picturesOf(scene) {
  try { return Object.entries(JSON.parse(scene?.settings?.slots || "{}")).filter(([key, slot]) => Number(key) && slot.file).length; } catch { return 0; }
}

/** What a node needs from the Director when it runs. */
function request(director) {
  sync(director);
  const state = stateOf(director);
  const index = state.scenes.findIndex((item) => item.id === state.selected);
  const before = state.scenes.slice(0, Math.max(0, index)).reverse().find((item) => item.enabled !== false);
  return JSON.stringify({
    ...Object.fromEntries(LOOK.map((name) => [name, value(director, name)])),
    scene: state.selected, signature: state.scenes[index]?.settings ? signature(state.scenes[index].settings) : null,
    previous: before?.take ? { key: before.take.key, test_key: before.take.test_key } : null,
  });
}
function fillRequests() {
  const director = find(DIRECTOR);
  const text = director ? request(director) : "";
  for (const node of app.graph?._nodes || []) {
    const item = node.type !== DIRECTOR && widget(node, "studio");
    if (item) item.value = text;
  }
}

// -- panels -----------------------------------------------------------------------

function mediaPanel(node, { empty, height, buttons, describe }) {
  const screen = empty ? el("div", { className: "mlb-screen" }) : null;
  const state = el("div", { className: "mlb-state" });
  const bar = el("div", { className: "mlb-bar" });
  let shown = null;
  const refresh = () => {
    const result = node.properties?.malaombra;
    const file = result?.file;
    const key = file ? file.type + file.filename : "";
    if (screen && key !== shown) {
      shown = key;
      const gone = () => screen.replaceChildren(el("p", { textContent: "The preview is gone: run it again" }));
      if (!file) screen.replaceChildren(el("p", { textContent: empty }));
      else if (file.filename.endsWith(".mp4")) screen.replaceChildren(el("video", { src: viewUrl(file), controls: true, loop: true, preload: "metadata", on: { error: gone } }));
      else screen.replaceChildren(el("img", { src: viewUrl(file), draggable: false, on: { error: gone } }));
    }
    const busy = work.get(String(node.id));
    state.className = `mlb-state${busy ? busy.error ? " bad" : " work" : ""}`;
    state.textContent = busy ? busy.text : describe(result);
    for (const button of bar.children) button.refresh?.();
  };
  const tell = (text) => { work.set(String(node.id), { text }); refresh(); setTimeout(() => { work.delete(String(node.id)); refresh(); }, 4000); };
  for (const { label, action, main, usable, on } of buttons) {
    const button = el("button", { type: "button", on: { click: async () => {
      try { await action({ tell, refresh }); } catch (error) { tell(`Error: ${error.message}`); }
    } } });
    button.refresh = () => {
      button.textContent = (typeof label === "function" ? label() : label);
      button.disabled = usable ? !usable() : false;
      button.className = on?.() ? "on" : main ? "main" : "";
    };
    bar.append(button);
  }
  node.studioRefresh = refresh;
  panel(node, height, el("div", { className: "mlb" }, ...(screen ? [screen] : []), state, bar));
  refresh();
}

const hasFile = (node) => () => Boolean(node.properties?.malaombra?.file);
const save = (node, title) => async ({ tell }) => tell("Saved: " + (await copyPreview("save", node.properties.malaombra.file, title())).filename);

function setupShot(node) {
  const mine = () => {
    const director = find(DIRECTOR), state = director && stateOf(director);
    const index = state ? state.scenes.findIndex((item) => item.id === state.selected) : -1;
    return { director, index, scene: state?.scenes[index] };
  };
  mediaPanel(node, {
    empty: "No take yet", height: 230,
    describe: (result) => {
      const { director, index } = mine();
      if (!director) return "Add a Director node";
      const name = `Scene ${index + 1}`;
      if (!result) return name;
      const line = `${name} · ${result.quality} · ${result.width}×${result.height} · ${result.seconds} s · seed ${result.seed}${result.pictures ? ` · ${result.pictures}/9 pictures` : ""}`;
      const now = signature(settingsNow(node));
      return result.signature === now ? line : `Settings changed since this take · ${line}`;
    },
    buttons: [
      { label: "Make this scene", main: true, action: () => run([node]) },
      { label: "New seed", action: ({ refresh }) => { setValue(node, "seed", Math.floor(Math.random() * 1e9)); refresh(); } },
      { label: "Save", usable: hasFile(node), action: save(node, () => `${value(mine().director || node, "title") || "video"} Scene ${mine().index + 1}`) },
    ],
  });
}

let loraFiles = null;
const loraList = () => loraFiles ||= api.fetchApi("/models/loras").then((response) => response.json()).catch(() => { loraFiles = null; return []; });

function setupLoras(node) {
  const list = el("div", { className: "mlb-rows" });
  let painted = null;
  const read = () => { try { return JSON.parse(value(node, "rows") || "[]"); } catch { return []; } };
  const write = (rows) => { setValue(node, "rows", JSON.stringify(rows)); refresh(); };
  const refresh = async () => {
    const text = value(node, "rows") || "[]";
    if (text === painted) return;
    painted = text;
    const rows = read(), files = rows.length ? await loraList() : [];
    if (painted !== text) return; // changed again while the list was read
    list.replaceChildren(...(rows.length ? rows.map((row, index) => {
      const edit = (part) => write(rows.map((item, other) => other === index ? { ...item, ...part } : item));
      const name = el("select", { title: row.name, on: { change: () => edit({ name: name.value }) } });
      const known = files.includes(row.name);
      name.append(...(known ? [] : [el("option", { value: row.name, textContent: `${row.name} (not installed)`, selected: true })]),
        ...files.map((file) => el("option", { value: file, textContent: file.replace(/\.safetensors$/, ""), selected: file === row.name })));
      const strength = el("input", { type: "number", step: 0.05, min: -5, max: 5, value: row.strength, title: "Strength", on: { change: () => edit({ strength: Number(strength.value) || 0 }) } });
      return el("div", { className: `mlb-row${row.enabled ? "" : " off"}${known ? "" : " bad"}` },
        el("input", { type: "checkbox", checked: row.enabled, on: { change: () => edit({ enabled: !row.enabled }) } }), name, strength,
        el("button", { type: "button", textContent: "×", title: "Remove", on: { click: () => write(rows.filter((_, other) => other !== index)) } }));
    }) : [el("em", { textContent: "No LoRA" })]));
    const wanted = node.computeSize()[1];
    if (node.size[1] < wanted) node.setSize([node.size[0], wanted]);
  };
  const add = el("button", { type: "button", className: "main", textContent: `+ Add a LoRA`, on: { click: async () => {
    loraFiles = null; // files copied meanwhile are found
    const files = await loraList();
    if (files.length) write([...read(), { name: files[0], strength: 1, enabled: true }]);
  } } });
  node.studioRefresh = refresh;
  panel(node, () => 62 + Math.max(0, read().length - 1) * 31, el("div", { className: "mlb" }, list, el("div", { className: "mlb-bar" }, add)));
  refresh();
}

function setupDirector(node) {
  const screen = el("div", { className: "mlb-screen" });
  const video = el("video", { controls: true, preload: "auto" });
  const track = el("div", { className: "mlb-track" });
  const editor = el("div", { className: "mlb-bar" });
  const status = el("div", { className: "mlb-state" });
  const commands = el("div", { className: "mlb-bar" });
  let playing = null, painted = "", latest, showing = null;
  screen.append(video);

  const show = (file, play, id) => {
    if (!file) return false;
    showing = id;
    video.src = viewUrl(file);
    if (play) video.play().catch(() => {});
    return true;
  };
  const next = () => {
    while (playing?.length) {
      const scene = playing.shift();
      if (show(scene.take?.file, true, scene.id)) { paint(true); return; }
    }
    playing = null;
    paint(true);
  };
  video.addEventListener("ended", () => { if (playing) next(); });
  video.addEventListener("error", () => { if (playing) next(); });
  node.studioFilm = (film) => { playing = null; show(film.file, true, "film"); paint(true); };

  const button = (label, action, className = "", title = "") => el("button", { type: "button", textContent: label, className, title, on: { click: async () => {
    try { await action(); } catch (error) { work.set(String(node.id), { error: true, text: `Error: ${error.message || error}` }); }
    paint(true);
  } } });

  async function makeAll() {
    const state = stateOf(node), shot = find(SHOT), back = state.selected;
    for (const scene of state.scenes.filter((item) => item.enabled !== false)) {
      select(node, scene.id);
      const done = new Promise((resolve, reject) => { node.studioWaiting = { scene: scene.id, resolve, reject }; });
      await run([shot]);
      await done; // the next scene may continue from the take of this one
    }
    select(node, back);
    await run([node]);
  }

  function block(scene, index, total, state) {
    const settings = scene.settings || {}, take = scene.take, shot = find(SHOT);
    const busy = shot && work.get(String(shot.id));
    const working = busy && !busy.error && busy.scene === scene.id;
    const item = el("div", { title: settings.prompt || "", className: ["mlb-block",
      take ? take.quality === "final shot" ? "final" : "test" : "", take && take.signature !== signature(settings) ? "old" : "", working ? "work" : "",
      scene.enabled === false ? "off" : "", state.selected === scene.id ? "chosen" : ""].filter(Boolean).join(" ") });
    item.style.flexGrow = (settings.seconds || 5) / total;
    if (take?.picture) item.style.backgroundImage = `url("${viewUrl(take.picture)}")`;
    const edge = el("i");
    edge.addEventListener("pointerdown", (event) => {
      event.stopPropagation();
      edge.setPointerCapture(event.pointerId);
      const start = event.clientX, width = item.getBoundingClientRect().width || 1, seconds = settings.seconds || 5;
      const move = (moved) => change(node, scene, "seconds", Math.min(120, Math.max(3, Math.round(seconds * (1 + (moved.clientX - start) / width)))));
      edge.addEventListener("pointermove", move);
      edge.addEventListener("pointerup", () => { edge.removeEventListener("pointermove", move); paint(true); }, { once: true });
    });
    item.append(el("b", { textContent: `${index + 1} · ${settings.seconds || 5} s` }), el("small", { textContent: working ? busy.text : settings.mode }), edge);
    item.addEventListener("click", () => { playing = null; select(node, scene.id); show(scene.take?.file, false, scene.id); paint(true); });
    item.addEventListener("dblclick", () => show(scene.take?.file, true, scene.id));
    return item;
  }

  function choice(scene, name) {
    const select = el("select", { on: { change: () => { change(node, scene, name, select.value); paint(true); } } });
    const options = widget(find(SHOT), name)?.options?.values || [];
    select.append(...options.map((option) => el("option", { value: option, textContent: option, selected: option === scene.settings[name] })));
    return select;
  }

  function paint(force) {
    const state = stateOf(node), shot = find(SHOT);
    sync(node);
    const busy = work.get(String(node.id));
    const now = JSON.stringify([value(node, "state"), Boolean(playing), Boolean(shot), busy, shot && work.get(String(shot.id)), node.properties?.malaombra]);
    if (!force && now === painted) return;
    painted = now;
    const scenes = state.scenes, used = scenes.filter((scene) => scene.enabled !== false);
    const chosen = scenes.find((scene) => scene.id === state.selected);
    // the newest take shows by itself, unless a video is being watched
    const newest = scenes.filter((scene) => scene.take?.file).sort((a, b) => (b.take.made || 0) - (a.take.made || 0))[0];
    if (newest && newest.take.file.filename !== latest && !playing && (video.paused || !video.currentSrc)) show(newest.take.file, false, newest.id);
    latest = newest?.take.file.filename;
    const total = scenes.reduce((sum, scene) => sum + (scene.settings?.seconds || 5), 0) || 1;
    track.replaceChildren(...scenes.map((scene, index) => block(scene, index, total, state)));
    if (!shot) track.append(el("p", { textContent: "Add a Shot node to make scenes" }));
    const film = node.properties?.malaombra;
    const ready = used.filter((scene) => scene.take?.file).length;
    const length = used.reduce((sum, scene) => sum + (scene.settings?.seconds || 5), 0);
    status.className = `mlb-state${busy ? busy.error ? " bad" : " work" : ""}`;
    status.textContent = busy?.text || `this scene: ${picturesOf(chosen)}/9 reference pictures · ${ready}/${used.length} scenes · ${clock(length)}${film ? ` · film ${clock(film.seconds)}, ${film.width}×${film.height}${film.tests ? `, ${film.tests} × test take` : ""}` : ""}`;
    const each = (quality) => () => { for (const scene of scenes) change(node, scene, "quality", quality); };
    commands.replaceChildren(
      button(playing ? "Stop" : "Play all", () => { if (playing) { playing = null; video.pause(); } else { playing = used.filter((scene) => scene.take?.file); next(); } }, "main"),
      button("Make all", makeAll), button("All tests", each("test take")), button("All final", each("final shot")),
      button("New scene", () => {
        sync(node);
        const fresh = { id: crypto.randomUUID().slice(0, 8), enabled: true, settings: copy(chosen.settings), recipe: copy(chosen.recipe) };
        // a new scene is tried first: it starts as a test take, without the take of the scene it was copied from
        fresh.settings.quality = "test take";
        if (shot && fresh.recipe[shot.id]) {
          delete fresh.recipe[shot.id].shown;
          fresh.recipe[shot.id].values.quality = "test take";
        }
        scenes.splice(scenes.indexOf(chosen) + 1, 0, fresh);
        select(node, fresh.id);
      }),
      button("Join the film", () => run([node]), "main"),
      Object.assign(button("Save the film", async () => {
        const answer = await copyPreview("save", film.file, value(node, "title") || "video");
        work.set(String(node.id), { text: "Saved: " + answer.filename });
        setTimeout(() => { work.delete(String(node.id)); paint(true); }, 4000);
      }), { disabled: !film?.file }));
    if (!chosen?.settings || !shot) editor.replaceChildren();
    else if (!editor.contains(document.activeElement) || force) {
      const index = scenes.indexOf(chosen);
      const seconds = el("input", { type: "number", min: 3, max: 120, value: chosen.settings.seconds, on: { change: () => { change(node, chosen, "seconds", Math.min(120, Math.max(3, Math.round(Number(seconds.value) || 5)))); paint(true); } } });
      const move = (step) => () => { scenes.splice(index, 1); scenes.splice(index + step, 0, chosen); commit(node); };
      editor.replaceChildren(el("b", { textContent: `Scene ${index + 1}` }), choice(chosen, "mode"), choice(chosen, "start"), choice(chosen, "quality"), seconds, " s",
        button(chosen.enabled === false ? "off" : "on", () => change(node, chosen, "enabled", chosen.enabled === false), chosen.enabled === false ? "" : "on"),
        Object.assign(button("◀", move(-1), "", "Earlier"), { disabled: index === 0 }),
        Object.assign(button("▶", move(1), "", "Later"), { disabled: index === scenes.length - 1 }),
        Object.assign(button("Delete", () => {
          scenes.splice(index, 1);
          load(node, scenes[Math.max(0, index - 1)].id);
        }), { disabled: scenes.length < 2 }),
        button("Make this scene", () => run([shot]), "main"),
        button("Go to node", () => { app.canvas.centerOnNode?.(shot); app.canvas.selectNode?.(shot); }));
    }
  }
  panel(node, 440, el("div", { className: "mlb" }, screen, track, status, editor, commands));
  node.studioRefresh = () => paint(true);
  const timer = setInterval(() => paint(false), 600);
  const removed = node.onRemoved;
  node.onRemoved = function () { clearInterval(timer); video.removeAttribute("src"); return removed?.apply(this, arguments); };
}

const SETUPS = {
  [SHOT]: setupShot, [DIRECTOR]: setupDirector, MalaombraStudioLoras: setupLoras,
};

function received(node, output) {
  node.properties ||= {};
  const take = output?.malaombra_take?.[0], film = output?.malaombra_film?.[0];
  work.delete(String(node.id));
  if (take) {
    const { video, ...shown } = take;
    const result = { ...shown, file: video, made: Date.now() };
    const director = find(DIRECTOR), state = director && stateOf(director);
    const scene = state?.scenes.find((item) => item.id === take.scene);
    if (scene) {
      scene.take = result;
      if (scene.id === state.selected) node.properties.malaombra = result;
      else if (scene.recipe?.[node.id]) scene.recipe[node.id].shown = result;
      commit(director);
      if (director.studioWaiting?.scene === scene.id) { director.studioWaiting.resolve(); director.studioWaiting = null; }
      director.studioRefresh?.();
    } else node.properties.malaombra = result;
  } else if (film) {
    const { video, ...shown } = film;
    node.properties.malaombra = { ...shown, file: video };
    node.studioFilm?.(node.properties.malaombra);
  }
  node.studioRefresh?.();
}

app.registerExtension({
  name: "malaombra.studio",
  beforeRegisterNodeDef(nodeType, nodeData) {
    const setup = SETUPS[nodeData.name];
    if (!setup) return;
    const created = nodeType.prototype.onNodeCreated, executed = nodeType.prototype.onExecuted, configured = nodeType.prototype.onConfigure;
    nodeType.prototype.onNodeCreated = function () { const result = created?.apply(this, arguments); setup(this); return result; };
    nodeType.prototype.onExecuted = function (output) { const result = executed?.apply(this, arguments); received(this, output); return result; };
    nodeType.prototype.onConfigure = function () {
      const result = configured?.apply(this, arguments);
      this.studioState = null; // a loaded workflow brings its own video
      this.studioSynced = null;
      this.studioRefresh?.();
      return result;
    };
  },
  setup() {
    // Nodes that read the Director receive its cast and the selected scene when anything is queued.
    const graphToPrompt = app.graphToPrompt;
    app.graphToPrompt = function () { fillRequests(); return graphToPrompt.apply(this, arguments); };
    const byId = (id) => app.graph?.getNodeById?.(Number(id)) || app.graph?.getNodeById?.(id);
    const mark = (id, entry) => {
      if (entry) work.set(String(id), entry); else work.delete(String(id));
      byId(id)?.studioRefresh?.();
      if (byId(id)?.type === SHOT) find(DIRECTOR)?.studioRefresh?.();
    };
    const stop = (error) => {
      for (const id of [...work.keys()]) mark(id, null);
      const director = find(DIRECTOR);
      if (director?.studioWaiting) { director.studioWaiting.reject(new Error(error)); director.studioWaiting = null; }
    };
    api.addEventListener("malaombra.studio", ({ detail }) => mark(detail.node, { scene: detail.scene,
      text: `${detail.phase} · ${detail.step}${detail.total > 1 ? ` · clip ${detail.index + 1}/${detail.total}` : ""}…` }));
    api.addEventListener("execution_error", ({ detail }) => {
      stop(detail.exception_message);
      if (byId(detail.node_id)?.studioRefresh) mark(detail.node_id, { error: true, text: `Error: ${detail.exception_message}` });
    });
    api.addEventListener("execution_interrupted", () => stop("interrupted"));
    api.addEventListener("execution_success", () => { for (const id of [...work.keys()]) if (!work.get(id).error) mark(id, null); });
    setInterval(() => { for (const node of app.graph?._nodes || []) if (node.type !== DIRECTOR && SETUPS[node.type]) node.studioRefresh?.(); }, 1500);
  },
});
