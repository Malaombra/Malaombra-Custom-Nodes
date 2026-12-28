/** Jobs of a test grid or of a folder: many, and never in the way of what is started from the other nodes. */
import { api } from "../../scripts/api.js";

const LAST = 1e12; // the place in the queue: after everything else
const jobs = new Map(); // job of ComfyUI -> what it is for, while the page is open
let turn = 0, current = "";
/** Whether ComfyUI is working for one of these jobs: how that goes is said by their own node, not on the flows. */
export const testing = (id = current) => jobs.has(id);
export const jobOf = (id) => jobs.get(id);
api.addEventListener("execution_start", ({ detail }) => { current = detail?.prompt_id || ""; });

/** Sends one job that ends in `node`. Without the workflow: with a hundred jobs ComfyUI would keep a hundred copies of it. */
export async function sendLater(node, output, about) {
  const { prompt_id: job } = await api.queuePrompt(LAST + ++turn, { output, workflow: {} }, { partialExecutionTargets: [String(node.id)] });
  jobs.set(job, { type: node.type, ...about });
}
