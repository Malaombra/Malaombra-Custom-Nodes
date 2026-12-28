/**
 * A button always makes its picture, also when nothing changed since the last time. ComfyUI does not repeat a step that has the
 * same inputs, so the steps that make the pixels get one more input, that no node reads. Models and texts are not read again.
 */
const MAKERS = ["MalaombraRtxEnlarge", "RemoveBackground", "MalaombraReferenceBoard", // these have no seed
  "MalaombraFreeMemory"]; // makes room before SeedVR, that does not do it by itself
const makes = ({ class_type, inputs }) => "seed" in inputs || "noise_seed" in inputs || MAKERS.includes(class_type);

/** Marks what the nodes `ends` are made from, in a job as ComfyUI receives it. Returns how many steps will run again. */
export function again(steps, ends, mark) {
  const seen = new Set(), next = ends.map(String);
  let count = 0;
  while (next.length) {
    const id = next.pop(), step = steps[id];
    if (!step?.inputs || seen.has(id)) continue;
    seen.add(id);
    for (const one of Object.values(step.inputs)) if (Array.isArray(one) && one.length === 2 && String(one[0]) in steps) next.push(String(one[0]));
    if (makes(step)) { step.inputs.again = mark; count++; }
  }
  return count;
}
