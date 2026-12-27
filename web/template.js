import { el, overCanvas, widget } from "./common.js";

/**
 * What the button on a prompt writes: a request that already works, with the parts to change in square brackets.
 * The models do not mind the brackets, so they can stay.
 * No { } and no ( ): ComfyUI reads the first as a choice and the second as a weight.
 */
const PICTURE = `Photo: [candid photo taken with a smartphone], [relaxed and spontaneous] mood.
Subject: [a woman about 35 years old, short curly dark brown hair, green eyes, light freckles], wearing [a mustard yellow raincoat].
Pose: [standing with her hands in her pockets, looking into the camera with a slight smile].
Place: [an underground parking garage at night, concrete pillars, yellow lines on the floor, a parked car far behind her].
Light: [direct flash from the front, hard shadows, the garage much darker than her], [cool] colours, [high] contrast.
Framing: [close, on the face and shoulders], [at eye level], the background [slightly out of focus].
Details: [visible pores and fine lines on the skin, light grain, a slightly crooked shot].`;
const CHANGE = `Change: [the cardigan].
It becomes: [bright red, in the same knitted wool, with the same folds and buttons].
Light: [the same as in the rest of the picture].`;
const TAKE = `Change: [the clothes of the person].
They become: [the clothes of the person in <image2>, with their shape, colours and fabric].
Light: [the same as in the rest of the picture].`;

export const template = {
  generate: () => PICTURE,
  /** `other` is the number of a picture that is not the base, when there is one. */
  edit: (other) => other ? TAKE.replace("<image2>", `<image${other}>`) : CHANGE,
};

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
