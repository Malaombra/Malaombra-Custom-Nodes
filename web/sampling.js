/** The settings of the sampler that a flow writes by itself. They are only written in the fields: whoever uses the flow can change all of them. */
export const SAMPLING = ["steps", "cfg", "sampler_name", "scheduler"];
const TURBO = { krea: [4, 1, "euler", "beta"], qwen: [6, 1, "euler", "simple"] }, SLOW = { krea: [12, 1, "euler", "beta"], qwen: [30, 1, "euler", "simple"] };
const ALONE = { h3_image: [6, 1, "euler", "simple"] }; // a model that has no turbo
/** flow -> model -> with turbo, without it. Here the switch always writes one of the two, also when others were there before. */
const FIXED = { edit: { qwen: [[8, 1, "euler", "simple"], [20, 1, "euler", "simple"]] } };
const FIRST = { generate: "krea", edit: "qwen" }; // the model of the settings saved before a flow had more than one

/**
 * What the fields get when the switch or the main model changed, or nothing. `kept` are the properties of the node, that remember
 * the settings of each model. Turning turbo on writes its settings, turning it off brings back yours, where they are not fixed.
 * Another main model brings its own settings, and those of the one before come back with it.
 */
export function settled(kept, { flow, found, turbo, now }) {
  const before = kept.malaombraSamplingFor || FIRST[flow], model = TURBO[found] || ALONE[found] ? found : before, changed = model !== before;
  if (turbo === Boolean(kept.malaombraWithTurbo) && !changed) return null;
  const fixed = FIXED[flow]?.[model], started = (yours) => fixed ? fixed[turbo ? 0 : 1] : turbo ? TURBO[model] : yours || SLOW[model];
  let next;
  if (changed) {
    const all = kept.malaombraSamplings ||= {}, back = all[model];
    all[before] = { turbo: Boolean(kept.malaombraWithTurbo), now, own: kept.malaombraSampling };
    kept.malaombraSampling = back?.own;
    next = ALONE[model] ? back?.now || ALONE[model] : back?.turbo === turbo ? back.now : started(back?.own);
  } else if (ALONE[model]) return null;
  else {
    if (turbo) kept.malaombraSampling = now;
    next = started(kept.malaombraSampling);
  }
  kept.malaombraWithTurbo = turbo;
  kept.malaombraSamplingFor = model;
  return next;
}

/** The lists that ComfyUI gives are long: only these are offered. */
const SHOWN = { scheduler: ["simple", "beta"], sampler_name: ["euler", "euler_ancestral", "cfgpp_ud10_ab"] };
/** The list of a field. One that the workflow already has stays in it. */
export const offered = (name, all, now) => SHOWN[name] ? all.filter((one) => SHOWN[name].includes(one) || one === now) : all;
