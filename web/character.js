/**
 * The CHARACTER SHEET: on the left the three groups of the chosen character, on the right its new photos and its dataset.
 * The pictures are files of the Image Studio folder; the field "sheet" keeps only the name of the character: { current }.
 */
import { app } from "../../scripts/app.js";
import { el, find, panel, setValue, value } from "./common.js";
import { change, GROUPS, people, personOf, personUrl } from "./people.js";

export const SHEET = "MalaombraCharacterSheet";
const WAIT = "Wait: some pictures of this character are being made";
const TITLES = { face: "Face", body: "Body", emotions: "Emotions", dataset: "Dataset", new: "New photo" };
const HINTS = { face: "Close-ups: select a good picture in the Image Studio, press Edit and choose the preset 'character sheet: face'", body: "The whole body from eight sides: preset 'character sheet: body'",
  emotions: "Close-ups with an expression: preset 'character sheet: emotions'", dataset: "The photos that you save appear here" };

const read = (node) => { try { return JSON.parse(value(node, "sheet") || "{}"); } catch { return {}; } };
/** Chooses a character in the sheet: it is the one that goes into CHARACTER. */
export function choose(name) {
  const node = find(SHEET);
  if (!node || read(node).current === name) return;
  app.graph?.beforeChange?.(node);
  setValue(node, "sheet", JSON.stringify({ ...read(node), current: name }));
  app.graph?.afterChange?.(node); // Ctrl+Z, and the workflow has something to save
  node.studioRefresh?.();
}
/** The chosen character, and how many pictures its sheet has. */
export function character() {
  const node = find(SHEET), name = node ? read(node).current || "" : "", person = personOf(name);
  return { node, name: person ? name : "", pictures: person ? GROUPS.reduce((sum, group) => sum + person[group].length, 0) : 0 };
}
/** Copies pictures of the Image Studio into a group of the chosen character. */
export async function addToSheet(items, group) {
  const { name } = character();
  if (!name) throw new Error("Choose a character in CHARACTER SHEET first, or make a new one there");
  const { added } = await change("add", { name, group, filenames: items.map((item) => item.id) });
  return `${added ? `${added > 1 ? `${added} pictures` : "The picture"} added to` : "Already in"} ${name}, ${TITLES[group].toLowerCase()}`;
}
export const scoreBadge = (item) => item.score == null ? null
  : el("em", { className: `mlb-face ${item.says}`, textContent: `${item.score}${item.why ? "?" : ""}`, title: `Face score: ${item.score} of 100, compared with the pictures of this person${item.why ? ` (${item.why})` : ""}` });

/**
 * `selected()` gives the selected pictures of the Image Studio, `sent(id)` is told of a picture that was copied there.
 * `busy(name)` says that pictures of a character are on their way: they carry its name, so it cannot change now.
 */
export function setupCharacter(node, { selected, sent, busy }) {
  const bar = el("div", { className: "mlb-bar" }), about = el("div", { className: "mlb-state" });
  const strips = Object.fromEntries(GROUPS.map((group) => [group, { head: el("div", { className: "mlb-head" }), row: el("div", { className: "mlb-strip" }) }]));
  const large = { head: el("div", { className: "mlb-head" }), stage: el("div", { className: "mlb-stage" }), text: el("div", { className: "mlb-about" }), tools: el("div", { className: "mlb-bar mlb-middle" }) };
  const dataset = { head: el("div", { className: "mlb-head" }), grid: el("div", { className: "mlb-grid mlb-dataset" }) };
  let painted = "", asking = false, wrong = "", bringing = false, brought = false;
  let looking = null; // { group, filename } of the large picture; without it the newest new photo, or the newest of the dataset

  const attempt = (action) => async (event) => {
    wrong = "";
    try { await action(event); } catch (error) { wrong = error.message || String(error); }
    painted = "";
    node.studioRefresh();
  };
  const button = (label, action, { main, off, title = "" } = {}) => el("button", { type: "button", textContent: label, className: main ? "main" : "", disabled: Boolean(off), title, on: { click: attempt(action) } });
  const name = () => read(node).current || "";
  const shown = (person) => {
    const kept = looking && person[looking.group]?.find((item) => item.filename === looking.filename);
    if (kept) return { group: looking.group, item: kept };
    const group = ["new", "dataset"].find((one) => person[one].length);
    return group ? { group, item: person[group][0] } : null;
  };
  const look = (group, item) => { looking = { group, filename: item.filename }; };
  /** Before a picture leaves its group: the one that takes its place in the large frame. */
  const next = (person, group, item) => {
    const list = person[group], at = list.indexOf(item), other = list[at - 1] || list[at + 1]; // the lists begin with the newest: first the newer one
    looking = other ? { group, filename: other.filename } : null;
  };
  /** A new photo arrived: it is shown, unless another new one is being looked at. */
  node.studioNew = (filename) => { if (looking?.group !== "new" || !personOf(name())?.new.some((item) => item.filename === looking.filename)) looking = { group: "new", filename }; painted = ""; node.studioRefresh(); };

  function tile(group, item, current) {
    const box = el("div", { className: `mlb-tile${current?.item === item ? " current" : ""}`, title: [item.note, `${item.width}×${item.height}`].filter(Boolean).join("\n"), on: { click: attempt(() => look(group, item)) } },
      el("img", { src: personUrl(name(), group, item, true), loading: "lazy", draggable: false }), ...(group in strips ? [el("small", { textContent: item.view || item.filename })] : []));
    box.style.setProperty("--shape", (item.width || 1) / (item.height || 1));
    const badge = scoreBadge(item);
    if (badge) box.append(badge);
    return box;
  }
  function paintBar(person) {
    const waiting = Boolean(person) && busy(person.name);
    const choice = el("select", { title: "The character that goes into CHARACTER", on: { change: () => { choice.blur(); asking = false; looking = null; choose(choice.value); } } },
      ...(person ? [] : [el("option", { value: "", textContent: people.list.length ? "choose a character" : "no character yet" })]), ...people.list.map((one) => el("option", { value: one.name, textContent: one.name, selected: one === person })));
    const field = el("input", { type: "text", value: person?.name || "", placeholder: "name", title: waiting ? WAIT : "The name of this character, and of its folder", disabled: !person || waiting, on: {
      keydown: (event) => { if (event.key === "Enter") field.blur(); },
      change: attempt(async () => { const to = field.value.trim(); field.blur(); if (to && to !== person.name) choose((await change("rename", { name: person.name, to })).name); }) } });
    const fresh = async () => {
      const taken = new Set(people.list.map((one) => one.name.toLowerCase()));
      let number = 1;
      while (taken.has(`character ${number}`)) number++;
      choose((await change("create", { name: `Character ${number}` })).name);
    };
    bar.replaceChildren(choice, field, button("New", fresh, { title: "Another character, still without pictures. Then write its name" }),
      ...(asking && !waiting ? [button(`Move ${person?.name} to the Recycle Bin, with its sheet and dataset?`, async () => { asking = false; await change("delete", { name: person.name }); choose(people.list[0]?.name || ""); }, { main: true }), button("Cancel", () => { asking = false; })]
        : [button("Delete", () => { asking = true; }, { off: !person || waiting, title: waiting ? WAIT : "" })]),
      button("Open folder", () => change("open", { name: person.name }), { off: !person, title: "The folder of this character, with its sheet and its dataset" }));
  }
  const adder = (person, group, picks) => button(picks.length ? `+ Add the ${picks.length} selected` : "+ Add", async () => { wrong = await addToSheet(picks, group); }, { off: !person || !picks.length, title: "Copies here the pictures selected in the Image Studio" });
  const count = (list) => el("span", { textContent: list.length ? `${list.length} picture${list.length > 1 ? "s" : ""}` : "" });

  function paintLarge(person, current) {
    if (!current) {
      large.head.replaceChildren(el("b", { textContent: "New photos" }));
      large.stage.replaceChildren(el("p", { textContent: "The photos of CHARACTER appear here. Those that you do not save disappear when ComfyUI restarts" }));
      large.text.textContent = "";
      return large.tools.replaceChildren();
    }
    const { group, item } = current, list = person[group], at = list.indexOf(item), sheet = group in strips, waiting = group === "new";
    // a sheet reads from the left; in the others the newest is on the right
    const [left, right] = sheet ? [list[at - 1], list[at + 1]] : [list[at + 1], list[at - 1]];
    const fit = el("div", { className: "mlb-fit" }, el("img", { src: personUrl(person.name, group, item), draggable: false })), badge = scoreBadge(item);
    fit.style.setProperty("--shape", (item.width || 1) / (item.height || 1));
    if (badge) fit.append(badge);
    large.head.replaceChildren(el("b", { textContent: waiting ? "New photo: not saved" : TITLES[group] }), el("span", { textContent: `${(sheet ? at : list.length - 1 - at) + 1}/${list.length}` }));
    large.stage.replaceChildren(button("‹", () => look(group, left), { off: !left }), el("div", { className: "mlb-shot centre" }, fit), button("›", () => look(group, right), { off: !right }));
    large.text.textContent = [item.view || item.note || item.filename, `${item.width}×${item.height}`, item.seed !== undefined && `seed ${item.seed}`].filter(Boolean).join(" · ");
    const drop = () => { next(person, group, item); return change("remove", { name: person.name, group, filenames: [item.filename] }); };
    const out = button("Copy to the Image Studio", async () => sent((await change("out", { name: person.name, group, filename: item.filename })).filename), { title: "To edit it, enlarge it or use it in a scene" });
    large.tools.replaceChildren(...(waiting ? [button("Save in the dataset", () => { next(person, group, item); return change("keep", { name: person.name, filenames: [item.filename] }); }, { main: true }), button("Discard", drop, { title: "It is deleted" }), out]
      : [out, button("Take out", drop, { title: `To the Recycle Bin${sheet && item.view ? ". EDIT can then make the missing pictures again" : ""}` })]));
  }

  /** Characters of a workflow of December 2026 were kept inside it: they become folders. Those that cannot stay in the workflow, and are tried again when it is opened. */
  async function bring({ current = "", characters }) {
    bringing = true;
    const kept = [];
    for (const one of characters) if (one.name) try { await change("bring", { name: one.name, filenames: one.pictures }); } catch (error) { wrong = `${one.name}: ${error.message || error}`; kept.push(one); }
    brought = true;
    setValue(node, "sheet", JSON.stringify({ current, ...(kept.length ? { characters: kept } : {}) }));
    bringing = false;
    node.studioRefresh();
  }
  node.studioRefresh = () => {
    const data = read(node);
    if (!people.ready || bringing) return;
    if (data.characters?.length && !brought) return void bring(data);
    const person = personOf(data.current), picks = selected();
    const key = JSON.stringify([data.current, people.stamp, picks.map((item) => item.id), asking, wrong, Boolean(person) && busy(person.name)]);
    if (key === painted || bar.contains(document.activeElement) && ["INPUT", "SELECT"].includes(document.activeElement.tagName)) return;
    painted = key;
    paintBar(person);
    const current = person && shown(person);
    for (const group of GROUPS) {
      const list = person?.[group] || [], { head, row } = strips[group], at = row.scrollLeft;
      head.replaceChildren(el("b", { textContent: TITLES[group] }), count(list), adder(person, group, picks));
      row.replaceChildren(...(list.length ? list.map((item) => tile(group, item, current)) : [el("p", { textContent: HINTS[group] })]));
      row.scrollLeft = at;
    }
    paintLarge(person, current);
    const saved = person?.dataset || [], at = dataset.grid.scrollTop;
    dataset.head.replaceChildren(el("b", { textContent: "Dataset" }), count(saved), adder(person, "dataset", picks));
    dataset.grid.replaceChildren(...(saved.length ? saved.map((item) => tile("dataset", item, current)) : [el("p", { textContent: HINTS.dataset })]));
    dataset.grid.scrollTop = at;
    about.textContent = wrong;
  };
  panel(node, 420, el("div", { className: "mlb mlb-cast" }, bar, el("div", { className: "mlb-halves2" },
    el("div", { className: "mlb-sheet" }, ...GROUPS.map((group) => el("section", { className: "mlb-side" }, strips[group].head, strips[group].row))),
    el("section", { className: "mlb-side outputs" }, large.head, large.stage, large.text, large.tools),
    el("section", { className: "mlb-side outputs" }, dataset.head, dataset.grid)), about));
  node.studioRefresh();
}
