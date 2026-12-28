/** What a test grid is made of, without the page: its sides, its cells, and the lens that looks at the same place of all the pictures. */

/** The numbers written by hand: "8, 12, 20". Those out of the limits of the field, and the repeated ones, are left out. */
export function numbers(text, { min = -Infinity, max = Infinity, whole = false } = {}) {
  const found = String(text ?? "").split(/[\s,;]+/).filter(Boolean).map(Number).filter((one) => Number.isFinite(one) && one >= min && one <= max && (!whole || Number.isInteger(one)));
  return [...new Set(found)];
}
/** The values chosen from a list, in its order. Nothing chosen yet means all of them. */
export const chosen = (all, picked) => Array.isArray(picked) ? all.filter((one) => picked.includes(one)) : [...all];
/** The fields of the two sides. One that does not count now has nothing, and comes back when it counts again. */
export function sidesOf({ columns, rows }, off) {
  const usable = (field) => field && !off.includes(field) ? field : "";
  return { columns: usable(columns), rows: rows === columns ? "" : usable(rows) };
}
/** One cell for each picture, a row after the other: { column, row, values }. */
export function cells(columns, rows) {
  const say = ({ field, values }, at) => field ? { [field]: values[at] } : {};
  return rows.values.flatMap((_, row) => columns.values.map((_, column) => ({ column, row, values: { ...say(rows, row), ...say(columns, column) } })));
}
export const named = (one) => typeof one === "boolean" ? one ? "on" : "off" : String(one);
/** The marked names of each side, a line for each one: "sampler: euler, lcm". Without marks all of them. `marks` has "columns 0", "rows 3"… */
export function namesOf(test, marks) {
  return ["columns", "rows"].map((side) => {
    const { field, label, values } = test[side], picked = values.filter((_, at) => !marks.size || marks.has(`${side} ${at}`));
    return field && picked.length ? `${label || field}: ${picked.map(named).join(", ")}` : "";
  }).filter(Boolean).join("\n");
}
/** How long, in words. */
export const lasting = (seconds) => seconds < 90 ? `${Math.max(1, Math.round(seconds))} s` : seconds < 5400 ? `${Math.round(seconds / 60)} min` : `${(seconds / 3600).toFixed(1)} h`;
/** The seconds of a usual picture: the middle one, so a slow sampler does not count too much. */
export function usual(times) {
  const sorted = times.filter(Number.isFinite).sort((a, b) => a - b);
  return sorted.length ? sorted[Math.floor(sorted.length / 2)] : null;
}

const CLOSEST = 12, inside = (at, zoom) => Math.min(0, Math.max(1 - zoom, at));
/** The lens is { zoom, x, y }: x and y are where the left and top of the picture are, as parts of the tile. The point (px, py) stays where it is. */
export function closer({ zoom, x, y }, factor, px, py) {
  const next = Math.min(CLOSEST, Math.max(1, zoom * factor)), hold = (at, point) => inside(point - (point - at) * next / zoom, next);
  return { zoom: next, x: hold(x, px), y: hold(y, py) };
}
export const moved = ({ zoom, x, y }, dx, dy) => ({ zoom, x: inside(x + dx, zoom), y: inside(y + dy, zoom) });
