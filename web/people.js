/** The characters of the Image Studio folder. All the panels of the page read this list, and the server is the one that changes it. */
import { api } from "../../scripts/api.js";
import { ask } from "./common.js";

/** The groups of a sheet, as SHEETS in malaombra/character.py. */
export const GROUPS = ["face", "body", "emotions"];
export const people = { stamp: "", list: [], ready: false, renamed: {} }; // renamed: old name -> new one, while the page is open
export const personOf = (name) => people.list.find((one) => one.name === name);

let reading = Promise.resolve();
/** Reads the characters again. The answer is never older than the call. */
export function readPeople() {
  const turn = reading.then(async () => {
    const { stamp, characters } = await ask(`people?${new URLSearchParams({ stamp: people.stamp })}`);
    Object.assign(people, { stamp, ready: true, ...(characters ? { list: characters } : {}) });
  });
  reading = turn.catch(() => {});
  return turn;
}
/** Asks for a change, and reads the characters again also when it failed. */
export async function change(action, data) {
  try {
    const said = await ask(`people/${action}`, data);
    if (action === "rename") people.renamed[data.name] = said.name;
    return said;
  } finally { await readPeople(); }
}
export const personUrl = (name, group, item, small = false) => api.apiURL(`/malaombra/studio/people/picture?${new URLSearchParams({ name, group, filename: item.filename, v: item.version, ...(small ? { small: 1 } : {}) })}`);
/** The views of a group that EDIT already made. Pictures added by hand are not views. */
export const viewsOf = (name, group) => (personOf(name)?.[group] || []).map((item) => item.view).filter(Boolean);
