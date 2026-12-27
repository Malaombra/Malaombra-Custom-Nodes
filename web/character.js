/**
 * The CHARACTER SHEET: the pictures of one or more people, by name. The chosen one goes into CHARACTER, and the face score
 * compares every new photo with all of its pictures. The field "sheet" keeps { current, characters: [{ name, pictures }] }.
 */
import { app } from "../../scripts/app.js";
import { el, find, panel, setValue, value } from "./common.js";
import { folder, smallUrl } from "./image_folder.js";

export const SHEET = "MalaombraCharacterSheet";
const MOST = 8; // as in malaombra/character.py

const read = (node) => { try { const data = JSON.parse(value(node, "sheet") || "{}"); return { current: data.current || "", characters: data.characters || [] }; } catch { return { current: "", characters: [] }; } };
const chosen = (data) => data.characters.find((one) => one.name === data.current);
function write(node, data) {
  app.graph?.beforeChange?.(node);
  setValue(node, "sheet", JSON.stringify(data));
  app.graph?.afterChange?.(node); // Ctrl+Z, and the workflow has something to save
  node.studioRefresh();
}
const freeName = (data, wanted, not) => {
  const taken = new Set(data.characters.filter((one) => one !== not).map((one) => one.name));
  for (let number = 1; ; number++) { const name = number > 1 ? `${wanted} ${number}` : wanted; if (!taken.has(name)) return name; }
};
const known = () => new Map([...folder.inputs, ...folder.outputs].map((item) => [item.id, item]));

/** The chosen character: its name, its pictures, and those that are no longer in the folder. */
export function character() {
  const node = find(SHEET), one = node && chosen(read(node)), pictures = one?.pictures || [];
  return { node, name: one?.name || "", pictures, gone: folder.ready ? pictures.filter((id) => !known().has(id)) : [] };
}
/** Adds pictures to the chosen character. The first ones make a new character. */
export function addToSheet(items) {
  const node = find(SHEET);
  if (!node) throw new Error("Add the Character Sheet node");
  const data = read(node);
  let one = chosen(data);
  if (!one) data.characters.push(one = { name: data.current = freeName(data, "Character"), pictures: [] });
  const fresh = items.map((item) => item.id).filter((id) => !one.pictures.includes(id));
  if (one.pictures.length + fresh.length > MOST) throw new Error(`A character has up to ${MOST} pictures: ${one.name} has ${one.pictures.length} and these are ${fresh.length} more`);
  one.pictures.push(...fresh);
  write(node, data);
  return { name: one.name, added: fresh.length };
}

/** `selected()` gives the selected pictures, `add(items)` puts them in the sheet, `open(id)` shows one in the Image Studio. */
export function setupCharacter(node, { selected, add, open }) {
  const bar = el("div", { className: "mlb-bar" }), row = el("div", { className: "mlb-slots mlb-people" }), about = el("div", { className: "mlb-state" });
  const change = (action) => () => { const data = read(node); action(data, chosen(data)); write(node, data); };
  let painted = "", asking = false, wrong = "";
  const button = (label, action, { main, off, title = "" } = {}) => el("button", { type: "button", textContent: label, className: main ? "main" : "", disabled: Boolean(off), title, on: { click: action } });
  const tile = (id, at, item) => el("div", { className: `mlb-slot${item ? " full" : " lost"}` },
    el("header", {}, el("b", { textContent: item ? `${at + 1}` : "no longer in the folder" }),
      button("‹", change((_, one) => { one.pictures.splice(at - 1, 0, ...one.pictures.splice(at, 1)); }), { off: !at, title: "Moves it before" }),
      button("×", change((_, one) => { one.pictures.splice(at, 1); }), { title: "Takes it out of the sheet. The file stays" })),
    el("div", { className: "mlb-frame", title: id, on: { click: () => item && open(id) } }, item ? el("img", { src: smallUrl(item), draggable: false }) : el("p", { textContent: id })));

  node.studioRefresh = () => {
    const data = read(node), one = chosen(data), all = known(), picks = selected();
    const key = JSON.stringify([data, folder.stamp, folder.ready, picks.map((item) => item.id), asking, wrong]);
    if (key === painted || bar.contains(document.activeElement) && document.activeElement.tagName === "INPUT") return;
    painted = key;
    const choice = el("select", { title: "The character that goes into CHARACTER", on: { change: () => { asking = false; const next = read(node); next.current = choice.value; write(node, next); } } },
      ...(one ? [] : [el("option", { value: "", textContent: "no character yet" })]), ...data.characters.map((other) => el("option", { value: other.name, textContent: other.name, selected: other === one })));
    const name = el("input", { type: "text", value: one?.name || "", placeholder: "name", title: "The name of this character", disabled: !one, on: {
      keydown: (event) => { if (event.key === "Enter") name.blur(); },
      change: () => { const next = read(node), now = chosen(next), text = name.value.trim(); name.blur(); if (!now || !text) return node.studioRefresh(); now.name = next.current = freeName(next, text, now); write(node, next); } } });
    bar.replaceChildren(choice, name, button("New", change((next) => { asking = false; next.characters.push({ name: next.current = freeName(next, "Character"), pictures: [] }); }), { title: "Another character, still without pictures" }),
      ...(asking ? [button(`Delete ${one?.name}? The files stay`, () => { asking = false; change((next) => { next.characters = next.characters.filter((other) => other.name !== one.name); next.current = next.characters[0]?.name || ""; })(); }, { main: true }), button("Cancel", () => { asking = false; node.studioRefresh(); })]
        : [button("Delete", () => { asking = true; node.studioRefresh(); }, { off: !one })]),
      button(picks.length ? `+ Add the ${picks.length} selected` : "+ Add the selected pictures", async () => { wrong = ""; try { await add(picks); } catch (error) { wrong = error.message || String(error); } node.studioRefresh(); },
        { main: true, off: !picks.length, title: "Select them in the Image Studio first, or right click a picture there" }));
    row.replaceChildren(...(one?.pictures.length ? one.pictures.map((id, at) => tile(id, at, all.get(id) || (folder.ready ? null : { id, version: 0, file: { filename: id, type: "studio" } })))
      : [el("p", { textContent: "Select pictures of one person in the Image Studio, then press + Add. Best: a clear face, the front, the side and the whole body" })]));
    about.textContent = wrong || (one?.pictures.length ? `${one.pictures.length} of ${MOST} pictures${one.pictures.length < 3 ? ": with three or more the person comes out more alike" : ""}` : "");
    about.className = `mlb-state${wrong ? " bad" : ""}`;
  };
  panel(node, 260, el("div", { className: "mlb" }, bar, row, about));
  node.studioRefresh();
}
