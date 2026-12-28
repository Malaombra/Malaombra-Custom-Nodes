import { api } from "../../scripts/api.js";
import { ask, el, panel } from "./common.js";

export const TELEGRAM = "MalaombraTelegram";
const WAYS = { file: "as files, in full quality", photo: "as photos, smaller" };

/** The settings and how the last sending went. The server keeps them: they are not in the workflow, and the token never comes back here. */
export const post = { bot: "", place: null, auto: false, flows: [], way: "file", text: "", kind: "" };
const changed = [];
const learn = (state, mine = false) => { Object.assign(post, state); for (const look of changed) look(mine); };
let reading = Promise.resolve(); // one after the other, so the last answer is the newest
const read = (told) => { reading = reading.then(() => ask("telegram")).then((state) => learn(state, told && state.pressed), () => {}); };

/** Reads the settings and follows the sending. `look(mine)` is called at every change: `mine` when it is about something that the button sent. */
export function watchTelegram(look) {
  changed.push(look);
  api.addEventListener("malaombra.telegram", () => read(true));
  api.addEventListener("reconnected", () => read(false));
  read(false);
}
export const sendToTelegram = (filenames) => ask("telegram/send", { filenames });

/** The panel of the node: the bot, the place, and what goes there by itself. `flows` are the names of the flows. */
export function setupTelegram(node, flows) {
  let changing = false, busy = false, problem = "", found = [], painted = "", drawn = "";
  const secret = el("input", { type: "password", autocomplete: "off", spellcheck: false, placeholder: "Paste here the token that @BotFather gave you", title: "It is kept by the Credential Manager of Windows: not in the workflow, not in the pictures",
    on: { keydown: (event) => { if (event.key === "Enter") connect(); } } });
  const link = el("input", { type: "text", spellcheck: false, placeholder: "or paste the link of a message there", title: "In Telegram: right click on a message of the group or channel, Copy link. A public @name is good too",
    on: { keydown: (event) => { if (event.key === "Enter") choose(); } } });
  const who = el("div", { className: "mlb-bar mlb-oneline" }), what = el("div", { className: "mlb-bar" }), state = el("div", { className: "mlb-state" });
  panel(node, 110, el("div", { className: "mlb" }, who, what, state));

  async function act(action) {
    if (busy) return;
    busy = true;
    problem = "";
    paint();
    try { await action(); } catch (error) { problem = `Error: ${error.message || error}`; } finally { busy = false; paint(); }
  }
  const look = async () => {
    found = (await ask("telegram/places", {})).places;
    if (!post.place && found.length === 1) await save({ place: found[0] });
    if (!found.length) throw new Error("Telegram names no group and no channel yet. Copy the link of a message there and paste it here above, then press Use it");
  };
  const choose = () => act(async () => {
    if (!link.value.trim()) throw new Error("Paste the link first");
    learn(await ask("telegram/place", { link: link.value }));
    link.value = "";
  });
  const connect = () => act(async () => {
    const token = secret.value.trim();
    if (!token) throw new Error("Paste the token first");
    secret.value = "";
    learn(await ask("telegram/token", { token }));
    changing = false;
    found = [];
    await look();
  });
  const forget = () => act(async () => { secret.value = ""; learn(await ask("telegram/token", { token: "" })); changing = false; found = []; });
  const save = async (change) => learn(await ask("telegram/save", change));
  const button = (text, action, { on = false, main = false, chip = false, title = "" } = {}) => el("button", { type: "button", textContent: text, title, disabled: busy,
    className: [main && "main", chip && "mlb-chip", on && "on"].filter(Boolean).join(" "), on: { click: action } });

  function paint() {
    painted = signature();
    const known = post.bot && !changing, now = JSON.stringify([post.bot, post.place, post.way, busy, changing, found]), same = now === drawn;
    drawn = now;
    if (same) { /* it stays: a list may be open, or somebody is writing */ }
    else if (!known) who.replaceChildren(secret, button("Save the token", connect, { main: true }), ...(post.bot ? [button("Forget it", forget, { title: "Windows deletes the token, and nothing is sent any more" }), button("Cancel", () => { changing = false; secret.value = ""; paint(); })] : []));
    else {
      const places = [...(post.place && !found.some((one) => one.id === post.place.id) ? [post.place] : []), ...found];
      const where = el("select", { disabled: busy, title: "Where the pictures go", on: { change: () => { const place = places.find((one) => String(one.id) === where.value); if (place) act(() => save({ place })); } } },
        ...(post.place ? [] : [el("option", { value: "", textContent: "choose a group or a channel" })]), ...places.map((one) => el("option", { value: String(one.id), textContent: one.title, selected: one.id === post.place?.id })));
      const way = el("select", { disabled: busy, title: "Telegram makes photos smaller; files keep the full quality, up to 50 MB. In both, the prompt and the settings are taken out", on: { change: () => act(() => save({ way: way.value })) } },
        ...Object.entries(WAYS).map(([key, text]) => el("option", { value: key, textContent: text, selected: key === post.way })));
      who.replaceChildren(el("b", { textContent: post.bot }), el("span", { textContent: "sends to" }), where, button("Find places", () => act(look), { title: "Reads where the bot was added in the last day" }), link, button("Use it", choose), way, button("Change the token", () => { changing = true; paint(); secret.focus(); }));
    }
    what.hidden = !known;
    what.replaceChildren(button(post.auto ? "Automatic: on" : "Automatic: off", () => act(() => save({ auto: !post.auto })), { on: post.auto, title: "On: every new result of these flows is sent by itself, drafts excluded. The pictures of a series arrive together" }),
      ...Object.entries(flows).map(([flow, name]) => button(name, () => act(() => save({ flows: post.flows.includes(flow) ? post.flows.filter((one) => one !== flow) : [...post.flows, flow] })), { chip: true, on: post.flows.includes(flow) })));
    const hint = !post.bot ? "In Telegram write /newbot to @BotFather: it gives you the token. Then add the bot to your group, or to your channel as an administrator that can post"
      : !post.place ? "Add the bot to your group, or to your channel as an administrator that can post. Then press Find places, or paste the link of a message there" : "";
    state.textContent = state.title = busy ? "One moment…" : problem || post.text || hint;
    state.className = `mlb-state ${busy ? "work" : problem ? "bad" : post.kind}`;
  }
  const signature = () => JSON.stringify([post, busy, problem, changing, found]);
  node.studioRefresh = () => { if (signature() !== painted) paint(); };
  paint();
}
