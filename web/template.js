import { el, overCanvas, setValue, value, widget } from "./common.js";
import { modelOf } from "./models.js";

/**
 * What the button on a prompt writes: a request that already works, with the parts to change in square brackets.
 * The models do not mind the brackets, so they can stay. Each model was taught to read another way of writing, so it has its own.
 * No { } and no ( ): ComfyUI reads the first as a choice and the second as a weight.
 */

// Krea 2 wants one flowing description: medium, subject, clothes, action, place, light, camera.
const KREA = `[A candid photograph] of [a woman about 35 years old with short curly dark brown hair, green eyes and light freckles].
She wears [a mustard yellow raincoat over a grey jumper].
She is [standing with her hands in her pockets, looking into the camera with a slight smile].
Around her there is [an underground parking garage at night, with concrete pillars, yellow lines on the floor and a parked car far behind her].
The light is [a direct flash from the front, with hard shadows, and the garage falls into darkness], the colours are [cool and contrasted].
The picture is taken [at eye level with a smartphone, close on the face and shoulders], with [visible pores and fine lines on the skin, light grain and a slightly crooked frame].`;
// Qwen Image 2.1 follows a list of labelled parts.
const QWEN = `Photo: [candid photo taken with a smartphone], [relaxed and spontaneous] mood.
Subject: [a woman about 35 years old, short curly dark brown hair, green eyes, light freckles], wearing [a mustard yellow raincoat].
Pose: [standing with her hands in her pockets, looking into the camera with a slight smile].
Place: [an underground parking garage at night, concrete pillars, yellow lines on the floor, a parked car far behind her].
Light: [direct flash from the front, hard shadows, the garage much darker than her], [cool] colours, [high] contrast.
Framing: [close, on the face and shoulders], [at eye level], the background [slightly out of focus].
Details: [visible pores and fine lines on the skin, light grain, a slightly crooked shot].`;
const QWEN_CHANGE = `Change: [the cardigan].
It becomes: [bright red, in the same knitted wool, with the same folds and buttons].
Light: [the same as in the rest of the picture].`;
const QWEN_TAKE = `Change: [the clothes of the person].
They become: [the clothes of the person in <image2>, with their shape, colours and fabric].
Light: [the same as in the rest of the picture].`;
// MiniMax H3 Image: who is who, what the result shows, what of each stays or changes, and last only what is new. No orders.
const H_CHANGE = `[The person] in <image1> is <Subject 1>. [The cardigan of the person] in <image1> is <Subject 2>. [The place, the light and the framing] of <image1> are <Subject 3>.
The target image shows <Subject 1> in <Subject 3>, [with the cardigan in bright red].
<Subject 1> is partially preserved; the identity, face, hair, skin, pose and expression remain, while [the colour of the cardigan changes]. <Subject 2> is partially preserved; [the knitted wool, the folds and the buttons] remain, while [the colour changes to bright red]. <Subject 3> is fully preserved.
[The wool is a deep bright red, with softer shadows in the folds].`;
const H_TAKE = `[The person] in <image1> is <Subject 1>. [The clothes] in <image2> are <Subject 2>. [The place, the light and the framing] of <image1> are <Subject 3>.
The target image shows <Subject 1> in <Subject 3>, [wearing <Subject 2>].
<Subject 1> is partially preserved; the identity, face, hair, skin, pose and expression remain, while [the clothes change]. <Subject 2> is transferred to <Subject 1>, [with the same shape, colours and fabric]. <Subject 3> is fully preserved.
[The clothes fit the body of <Subject 1>, with folds that follow the pose and the light of <Subject 3>].`;

// For CHARACTER the rest of the request is written by the flow: only what the new photo shows, or what is different from the photo.
const H_NEW = `[She sits at a small table outside a café, holding a cup, and laughs at someone beside the camera].
She wears [a white linen shirt and blue jeans].
The light is [soft morning sun from the left], the background [a quiet street, slightly out of focus].
The picture is taken [at eye level with an 85 mm lens, from the waist up].`;
const H_OTHER = `[She laughs with her eyes almost closed], [without glasses].`;

/** flow -> model -> its templates. For an edit the first is for one picture, the second for more than one. For a character the second is with a photo. */
const TEXTS = { generate: { krea: [KREA], qwen: [QWEN] }, edit: { qwen: [QWEN_CHANGE, QWEN_TAKE], h3_image: [H_CHANGE, H_TAKE] }, character: { h3_image: [H_NEW, H_OTHER] } };
const own = (flow) => TEXTS[flow][modelOf(flow)] || Object.values(TEXTS[flow])[0];
/** The numbers of the base picture, and of another one when there is one. For a character `other` says that there is a photo. */
export const templateOf = (flow, base = 1, other = 0) => own(flow)[other ? 1 : 0].replace(/<image([12])>/g, (_, number) => `<image${number === "1" ? base : other}>`);

/**
 * A template that nobody changed is of no use to another model: when the model of the flow changes it becomes the one of the
 * new model, that is `fresh()`. `presets` are the texts of the presets for each model, that follow in the same way. What the
 * user wrote is never touched.
 */
export function followModel(node, flow, fresh, presets = {}) {
  const text = value(node, "prompt") || "", model = modelOf(flow);
  if (!text || !model) return;
  const plain = (words) => words.trim().replace(/<image\d+>/g, "<image>");
  for (const [other, texts] of Object.entries(TEXTS[flow])) {
    if (other !== model && TEXTS[flow][model] && texts.some((item) => plain(item) === plain(text))) return later(node, text, fresh());
  }
  for (const [other, texts] of Object.entries(presets)) for (const [name, old] of Object.entries(other === model ? {} : texts)) {
    const next = presets[model]?.[name];
    if (old && next && next !== old && text.startsWith(old)) return later(node, text, next + text.slice(old.length));
  }
}
/** Not in the middle of a drawing, and only if nobody wrote in the meantime. */
const later = (node, old, next) => queueMicrotask(() => { if (value(node, "prompt") === old) setValue(node, "prompt", next); });

/** Writes as the keyboard does: ComfyUI saves it, and Ctrl+Z in the prompt brings back what was there. */
function write(area, text) {
  area.focus();
  area.select();
  if (!document.execCommand("insertText", false, text)) {
    area.value = text;
    area.dispatchEvent(new Event("input", { bubbles: true }));
  }
  area.setSelectionRange(0, 0);
  area.scrollTop = 0;
}

/** The button in the corner of the prompt of a flow. ComfyUI makes that box again when it likes, so this is asked at every drawing. */
export function offerTemplate(node, text) {
  const area = widget(node, "prompt")?.element, box = area?.parentElement;
  if (!box?.classList.contains("dom-widget") || box.querySelector(".mlb-template")) return;
  const button = el("button", { type: "button", className: "mlb-template", title: "Writes a template here: change the parts in [brackets], that can stay. Ctrl+Z brings back your text",
    on: { click: () => write(area, text()) } }, el("i"));
  button.setAttribute("aria-label", "Prompt template");
  overCanvas(button);
  area.classList.add("mlb-templated");
  box.append(button);
}
