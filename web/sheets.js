/** The presets of EDIT that make a character sheet: which character, how many tries, and the series of pictures. */
import { choose } from "./character.js";
import { el, value } from "./common.js";
import { change, people, personOf, viewsOf } from "./people.js";

let sheets = {}; // preset -> { group, width, height, faces, views }, as nodes/images/nodes.py has them
export const learnSheets = (found) => { sheets = found || {}; };
/** The sheet that the preset of EDIT makes, or nothing with the other presets. */
export const sheetOf = (maker, task = value(maker || {}, "task")) => maker && sheets[task];

/** The series that are being made: character and group -> { left, tries }. More of them can wait in the queue. */
export const underway = new Map();
export const keyOf = ({ character, group }) => `${character}\n${group}`;
export const makingFor = (name) => [...underway.keys()].some((key) => key.startsWith(`${name}\n`));
/** One job of a series is over. Without a key it is the oldest series: the queue goes in order. */
export function countDown(key = underway.keys().next().value) {
  const series = underway.get(key);
  if (series && --series.left <= 0) underway.delete(key);
}
const pictures = ({ left, tries }) => Math.ceil(left / tries);
/** How many pictures are still to come. The tries of one picture count once. */
export const sheetsLeft = () => [...underway.values()].reduce((sum, one) => sum + pictures(one), 0);

const NEW = "\n"; // no character can have this name
const TRIES = 3;

/**
 * What the card of EDIT shows instead of its button. `start(name, views, tries)` starts the series, `say(text, kind)` tells how it goes.
 * The choice of the character stays in the workflow; nothing starts without one.
 */
export function sheetCard(node, { start, say }) {
  const box = el("div", { className: "mlb-column", hidden: true });
  const kept = () => (node.properties ||= {});
  let painted = "", asking = null, naming = false, busy = false; // asking: { group, wanted }, the warning that waits for an answer
  const attempt = (action) => async (event) => {
    if (busy) return;
    busy = true;
    try { await action(event); } catch (error) { say(`Error: ${error.message || error}`, "bad"); } finally { busy = false; }
    painted = "";
    refresh(last);
  };
  const button = (label, action, { main, off, title = "" } = {}) => el("button", { type: "button", textContent: label, className: main ? "main" : "", disabled: Boolean(off), title, on: { click: attempt(action) } });
  let last = {};
  const pick = (name) => { kept().malaombraPerson = name; naming = false; asking = null; if (name) choose(name); };

  /** `stop` says that no picture goes in EDIT, `batch` is how many pictures may be made now. */
  function refresh({ sheet, stop, batch } = {}) {
    last = { sheet, stop, batch };
    box.hidden = !sheet;
    if (!sheet) return;
    if (!personOf(kept().malaombraPerson) && people.renamed[kept().malaombraPerson]) kept().malaombraPerson = people.renamed[kept().malaombraPerson];
    const person = personOf(kept().malaombraPerson), name = person?.name || "", tries = kept().malaombraTries || TRIES;
    if (asking && asking.group !== sheet.group) asking = null; // another preset was chosen meanwhile
    const now = person && underway.get(keyOf({ character: name, group: sheet.group }));
    const key = JSON.stringify([sheet.group, stop, batch, people.stamp, people.ready, name, tries, asking, naming, now && pictures(now)]);
    if (key === painted || box.contains(document.activeElement) && ["INPUT", "SELECT"].includes(document.activeElement.tagName)) return;
    painted = key;
    const { group, views } = sheet, there = viewsOf(name, group), missing = views.filter((view) => !there.includes(view));
    const choice = el("select", { title: "The character that gets these pictures", on: { change: attempt(() => { choice.blur(); if (choice.value === NEW) { naming = true; asking = null; } else pick(choice.value); }) } },
      el("option", { value: "", textContent: "choose the character…" }), ...people.list.map((one) => el("option", { value: one.name, textContent: one.name, selected: one === person && !naming })),
      el("option", { value: NEW, textContent: "+ new character…", selected: naming }));
    const rows = [choice];
    if (naming) {
      const field = el("input", { type: "text", placeholder: "its name", on: { keydown: (event) => { if (event.key === "Enter") create.click(); } } });
      const create = button("Create", async () => { const text = field.value.trim(); field.blur(); pick((await change("create", { name: text })).name); }, { main: true });
      rows.push(el("div", { className: "mlb-bar mlb-oneline" }, field, create));
    }
    if (sheet.faces) {
      const field = el("input", { type: "number", min: 1, max: 8, value: tries, on: { change: attempt(() => { const next = Math.max(1, Math.min(8, Math.round(Number(field.value)) || TRIES)); field.blur(); kept().malaombraTries = next; }) } });
      rows.push(el("label", { title: "The try that looks most like the person stays. When one comes out well, the others are not made" }, "up to ", field, " tries for each picture"));
    }
    const off = stop || !person || naming, run = (wanted) => start(name, wanted, sheet.faces ? tries : 1);
    /** The pictures of another series would show another version of the person: they leave together. */
    const replace = (wanted) => async () => { asking = null; await change("empty", { name, group }); await run(wanted); };
    const again = (wanted) => () => { if (there.length) asking = { group, wanted }; else return run(wanted); };
    if (now) rows.push(button(`Making them: ${pictures(now)} to go`, () => {}, { off: true }));
    else if (asking) rows.push(
      el("p", { className: "mlb-warning", textContent: `${name} already has ${there.length} ${group} picture${there.length > 1 ? "s" : ""}. ${there.length > 1 ? "They go" : "It goes"} to the Recycle Bin, and ${asking.wanted.length > 1 ? `${asking.wanted.length} new ones take their place` : "a new one takes its place"}.` }),
      button("Replace", replace(asking.wanted), { main: true, off }), button("Cancel", () => { asking = null; }));
    else {
      const some = there.length > 0 && missing.length > 0, few = batch < views.length, wanted = views.slice(0, batch), absent = missing.slice(0, batch);
      if (some) rows.push(button(absent.length < missing.length ? `Make ${absent.length} of the ${missing.length} missing` : `Make the ${missing.length} missing`, () => run(absent), { main: true, off, title: absent.join(", ") }));
      if (batch > 1) rows.push(button(few ? `Make the first ${batch}${some ? " again" : ""}` : some ? "Make all again" : `Make the ${views.length} pictures`, again(wanted), { main: !some, off, title: wanted.join(", ") }));
      rows.push(button(there.length ? `Only the first again: ${views[0]}` : `Only the first: ${views[0]}`, again([views[0]]), { main: batch === 1 && !some, off, title: "To see if you like it, before the others" }));
    }
    box.replaceChildren(...rows);
  }
  return { box, refresh };
}
