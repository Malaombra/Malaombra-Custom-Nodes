/**
 * The face score: how much the people of a result still look like those of the pictures it was made from. The server measures
 * it on the processor, one picture at a time, and only for results that have an original. Nothing is generated again.
 */
import { ask, el } from "./common.js";

const WORDS = { same: "same person", close: "a little different", changed: "another person" };
const TOGETHER = 4; // results in one question, so that the numbers appear a few at a time
const answers = new Map();
let waiting = [], busy = false;

const originals = (item) => [item.before, item.from, item.character];
export const measurable = (item) => originals(item).some((part) => part?.length);
const keyOf = (item) => JSON.stringify([item.id, item.version, ...originals(item)]);
/** What is known now about a result: nothing when it has no original, or while it is measured. */
export const faceOf = (item) => answers.get(keyOf(item));

/** Asks for the results that were not measured yet. `done(problem)` is called after each answer. */
export async function measure(items, done) {
  waiting = items.filter((item) => measurable(item) && !answers.has(keyOf(item)));
  if (busy) return;
  busy = true;
  try {
    while (waiting.length) {
      const now = waiting.splice(0, TOGETHER);
      const { faces } = await ask("faces", { results: now.map((item) => ({ filename: item.id, before: item.before, from: item.from, character: item.character })) });
      now.forEach((item, at) => answers.set(keyOf(item), faces[at]));
      done("");
    }
  } catch (error) {
    waiting = [];
    done(error.message || String(error));
  } finally { busy = false; }
}

const nameOf = (item, of) => of === "character" ? "the character" : of === "photo" ? "the original" : `picture ${item.from.indexOf(of) + 1}`;
/** The score in words, for the line under a picture. */
export function faceText(item) {
  const face = faceOf(item);
  if (!face) return measurable(item) ? "face score…" : "";
  if (face.none) return face.none;
  const about = (line) => `${line.score} as ${nameOf(item, line.of)}`;
  return `Face ${face.all.length > 1 ? face.all.map(about).join(", ") : face.score}: ${WORDS[face.says]}${face.why ? ` (${face.why})` : ""}`;
}
/** The number over a picture: green, yellow or red. */
export function faceBadge(item, long) {
  const face = faceOf(item);
  if (!face || face.none) return null;
  const from = face.of === "photo" || face.of === "character" ? "" : ` as ${nameOf(item, face.of)}`;
  return el("em", { className: `mlb-face ${face.says}`, textContent: `${face.score}${face.why ? "?" : ""}${long ? `${from} · ${WORDS[face.says]}` : ""}`, title: faceText(item) });
}
