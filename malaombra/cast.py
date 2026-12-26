"""Who and what a shot shows: the nine reference slots of a scene, and the prompt that names them.

No model and no tensor work here, so the rules can be tested on their own.
"""
from __future__ import annotations

import re

MAX_CHARACTERS = 4
MAX_PICTURES = 9
PEOPLE_SLOTS, PLACE_SLOT, STYLE_SLOT = range(1, 5), 5, 6  # 7, 8 and 9 are free

MENTION = re.compile(r"@([^\W\d_][\w-]*|\d+[a-d]?\b)")
PARTS = re.compile(r"(?m)^\s*---+\s*$")


def mention_name(name: str) -> str:
    return re.sub(r"[^\w-]+", "_", name.strip()).strip("_").lower()


def split_parts(text: str, count: int) -> list[str]:
    """The text of each clip of a long shot. Lines of dashes separate the clips."""
    parts = [part.strip() for part in PARTS.split(text) if part.strip()] or [""]
    if len(parts) > count:
        parts = parts[:count - 1] + ["\n".join(parts[count - 1:])]
    return parts + [parts[-1]] * (count - len(parts))


def read_slots(slots: dict, load) -> list[dict]:
    """The filled slots in order. Their order is also the number the model gives to each picture.

    A joined picture shows several people: they become 1a, 1b... and take the names written with commas.
    """
    found, people = [], 0
    for number in range(1, MAX_PICTURES + 1):
        slot = slots.get(str(number)) or {}
        if not slot.get("file"):
            continue
        item = {"slot": number, "image": load(slot["file"], f"slot {number}"), "note": str(slot.get("note") or "").strip()}
        names = [name.strip() for name in str(slot.get("name") or "").split(",") if name.strip()]
        if number in PEOPLE_SLOTS:
            count = max(int(slot.get("parts") or 1), len(names))
            spots = spots_of(count, slot.get("layout"))
            item["kind"] = "person"
            item["people"] = [{"tag": f"{number}{chr(97 + i) if count > 1 else ''}", "spot": spots[i],
                               "name": names[i] if i < len(names) else f"Character {number}{chr(97 + i) if count > 1 else ''}"}
                              for i in range(count)]
            people += count
        elif number == PLACE_SLOT:
            item.update(kind="place", name=names[0] if names else "Background")
        elif number == STYLE_SLOT:
            item["kind"] = "style"
        elif slot.get("face_of"):
            item.update(kind="face", of=str(slot["face_of"]))
        else:
            item.update(kind="free", name=names[0] if names else "")
        found.append(item)
    if people > MAX_CHARACTERS:
        raise ValueError(f"MiniMax H3 keeps up to {MAX_CHARACTERS} people in one scene and these slots show {people}")
    return found


def spots_of(count: int, layout) -> list[str]:
    """Where each person is in a joined picture."""
    if count == 1:
        return [""]
    if isinstance(layout, list) and len(layout) == count:
        return spots_at(layout)
    if isinstance(layout, list) or layout == "custom":
        return [""] * count
    if count == 2 and layout != "grid":
        return ["at the top", "at the bottom"] if layout == "column" else ["on the left", "on the right"]
    side = {"column": "from the top", "grid": "from left to right and from top to bottom"}.get(layout, "from the left")
    return [f"{ORDINALS[min(i, 8)]} {side}" for i in range(count)]


ORDINALS = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth"]


def spots_at(centres: list) -> list[str]:
    """The same for pictures placed by hand: `centres` are [x, y] from 0 to 1."""
    count, across, down = len(centres), [x for x, _ in centres], [y for _, y in centres]
    wide, tall = max(across) - min(across), max(down) - min(down)
    if count == 2:
        along, words = (across, ("on the left", "on the right")) if wide >= tall else (down, ("at the top", "at the bottom"))
        return [words[along[i] > along[1 - i] or (along[i] == along[1 - i] and i == 1)] for i in range(2)]

    def ranked(key, side):
        order = sorted(range(count), key=key)
        return [f"{ORDINALS[min(order.index(i), 8)]} {side}" for i in range(count)]
    if tall < 0.15:
        return ranked(lambda i: across[i], "from the left")
    if wide < 0.15:
        return ranked(lambda i: down[i], "from the top")
    words = []
    for x, y in centres:
        row, column = "top" if y < 0.4 else "bottom" if y > 0.6 else "", "left" if x < 0.4 else "right" if x > 0.6 else ""
        words.append(f"at the {row} {column}".rstrip() if row else f"on the {column}" if column else "in the middle")
    if len(set(words)) == count:
        return words
    return ranked(lambda i: (round(down[i] * 3), across[i]), "from left to right and from top to bottom")


def labels(references: list) -> dict:
    """What the model reads in place of every @name and @number."""
    table, subject = {}, 0
    for picture, item in enumerate(references, 1):
        if item["kind"] == "person":
            mine = []
            for person in item["people"]:
                subject += 1
                mine.append(f"<Subject {subject}>")
                table[person["tag"]] = table[mention_name(person["name"])] = mine[-1]
            table[str(item["slot"])] = " and ".join(mine)
        elif item["kind"] == "place":
            subject += 1
            table[str(item["slot"])] = table[mention_name(item["name"])] = f"<Subject {subject}>"
        else:
            table[str(item["slot"])] = f"<Picture {picture}>"
            if item.get("name"):
                table[mention_name(item["name"])] = f"<Picture {picture}>"
    return table


def check_names(references: list, text: str):
    table = labels(references)
    unknown = next((name for name in MENTION.findall(text) if name.lower() not in table), None)
    if unknown:
        known = " ".join("@" + name for name in table) or "none"
        raise ValueError(f"The prompt names @{unknown}, which is not in the reference slots of this scene. Available: {known}")


def replace_names(text: str, table: dict) -> str:
    return MENTION.sub(lambda found: table.get(found[1].lower(), found[0]), text)


def clean(text: str) -> str:
    text = text.strip()
    return text if not text or text[-1] in ".!?" or text.endswith("</d>") else text + "."


def reference_prompt(project: dict, text: str, references: list, sound: bool = False, swap: bool = False,
                     starts_from_frame: bool = False) -> str:
    table = labels(references)
    named = lambda words: replace_names(words, table)
    text = named(text)
    if "subject_definitions:" in text:
        return text  # a complete prompt is not touched, apart from the names
    faces = {}
    for picture, item in enumerate(references, 1):
        if item["kind"] == "face":
            faces.setdefault(item["of"], []).append(picture)
    definitions, kept = [], []
    for picture, item in enumerate(references, 1):
        note = named(item["note"]).rstrip(".")
        if item["kind"] == "person":
            alone = len(item["people"]) == 1
            for person in item["people"]:
                spot = f" {person['spot']}" if person["spot"] else ""
                shown = [f"the person{spot} in <Picture {picture}>"]
                close = {*faces.get(person["tag"], []), *(faces.get(str(item["slot"]), []) if alone else [])}
                shown += [f"the face close-up in <Picture {face}>" for face in sorted(close)]
                definitions.append(f"{table[person['tag']]} is {person['name']}, {' and '.join(shown)}, one single person"
                                   + (f": {note}." if note and alone else "."))
                kept.append(f"{table[person['tag']]}: fully_preserved - the same face, hair, body and clothes in every frame, never mixed with another person.")
            if note and not alone:
                definitions.append(f"<Picture {picture}> shows: {note}.")
        elif item["kind"] == "place":
            subject = table[str(item["slot"])]
            definitions.append(f"{subject} is the place {item['name']}, shown in <Picture {picture}>" + (f": {note}." if note else "."))
            kept.append(f"{subject}: fully_preserved - the same place and light, shown as one single view, never a grid.")
        elif item["kind"] == "style":
            kept.append(f"<Picture {picture}>: gives only the artistic style, which is its colors, light, lines and rendering"
                        + (f" ({note})" if note else "") + ". Its people, objects and place never appear in the video.")
        elif item["kind"] == "face" and item["of"] not in table:
            kept.append(f"<Picture {picture}>: the face of a person of the scene.")
        elif item["kind"] == "free":
            kept.append(f"<Picture {picture}>: {note or item.get('name') or 'used as described in the shot'}.")
    if sound:
        kept.append("<Audio 1>: used as the sound of the shot.")
    if any(item["kind"] in ("person", "place") for item in references):
        kept.append("The reference pictures give only the look of people and places: their plain backgrounds and their layout never appear in the video.")
    task = "[keyframe completion + reference generation] The video starts from the given first frame." if starts_from_frame else "[reference generation]"
    if swap:
        task = "[video editing] The people of <Video 1> are replaced and everything else of <Video 1> stays the same."
        text = (f"{clean(text)} Every frame follows the corresponding frame of <Video 1>: the same movements, expressions, "
                "lip movements, camera, framing, cuts, background and light. Every person who is not named keeps their own look.")
    style = clean(project.get("style", ""))
    sections = [
        ("subject_definitions", "\n".join(definitions) or "N/A"),
        ("summary", " ".join(part for part in (task, style) if part)),
        ("retention_analysis", "\n".join(kept) or "N/A"),
        ("detailed_description", clean(text)),
        ("overall_soundscape", "<Audio 1> is the entire soundtrack, with its voices and their timing." if swap
         else clean(project.get("sound", "")) or "The natural sound of the scene."),
    ]
    if not swap:
        sections.append(("non_diegetic_music", "N/A"))
    return "\n\n".join(f"{name}:\n{body}" for name, body in sections)


WANTS_CUTS = re.compile(r"\b(cuts?|new angle|reverse angle|shot \d|taglio|stacco)\b", re.IGNORECASE)


def one_take(text: str, goes_on: bool) -> str:
    """Text of one clip of a long or continued scene: left alone, the model likes to cut to a new view."""
    if "subject_definitions:" in text or WANTS_CUTS.search(text):
        return text
    if not goes_on:
        return f"One single continuous take without any cut, with slow and natural movements. {text.strip()}"
    return ("One single continuous take without any cut: the same place, camera position, framing and light as in its "
            f"first second, and the movement already in progress goes on. {text.strip()}")


def frame_prompt(project: dict, text: str, references: list, first: bool, last: bool) -> str:
    """Prompt of a shot made from its own frames, without reference pictures."""
    names = {}
    for item in references:
        for person in item.get("people") or ([item] if item.get("name") else []):
            for key in (person.get("tag"), str(item["slot"]), mention_name(person["name"])):
                names[key] = person["name"]
    text = replace_names(text, names)
    start = " and ".join(part for part, used in (("starts from the given first frame", first), ("ends on the given last frame", last)) if used)
    parts = [f"The video {start}." if start else "", clean(project.get("style", "")), clean(text), clean(project.get("sound", ""))]
    return " ".join(part for part in parts if part)
