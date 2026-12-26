"""Who and what a shot shows: the reference pictures and voices, in order, and the prompt that names them.

No model and no tensor work here except the boards, so the rules can be tested on their own.
"""
from __future__ import annotations

import re

MAX_CHARACTERS = 4
MAX_PICTURES = 9
MAX_AUDIOS = 3

MERGE_NONE, MERGE_PAIRS, MERGE_SHEETS, MERGE_ALL = (
    "one picture each", "sheets in pairs", "all sheets in one", "everything in one")
MERGES = [MERGE_NONE, MERGE_PAIRS, MERGE_SHEETS, MERGE_ALL]

MENTION = re.compile(r"@([^\W\d_][\w-]*|\d+)")
PARTS = re.compile(r"(?m)^\s*---+\s*$")


def mention_name(name: str) -> str:
    return re.sub(r"[^\w-]+", "_", name.strip()).strip("_").lower()


def split_parts(text: str, count: int) -> list[str]:
    """The text of each clip of a long shot. Lines of dashes separate the clips."""
    parts = [part.strip() for part in PARTS.split(text) if part.strip()] or [""]
    if len(parts) > count:
        parts = parts[:count - 1] + ["\n".join(parts[count - 1:])]
    return parts + [parts[-1]] * (count - len(parts))


def names_of(item: dict) -> set:
    return {mention_name(item["name"])} | ({str(item["number"])} if "number" in item else set())


def chosen(project: dict, text: str):
    """Characters and places of one shot: those named with @. Without names, everyone in the first place."""
    characters, places = project["characters"], project.get("places") or []
    wanted = {found.lower() for found in MENTION.findall(text)}
    unknown = wanted - set().union(*(names_of(item) for item in [*characters, *places]))
    if unknown:
        known = ", ".join("@" + mention_name(item["name"]) for item in [*characters, *places]) or "none"
        raise ValueError(f"The prompt names @{sorted(unknown)[0]}, which is not in the cast of the Director. Available: {known}")
    cast = [c for c in characters if names_of(c) & wanted]
    scenes = [p for p in places if names_of(p) & wanted]
    cast = cast or ([] if scenes and wanted else list(characters))
    if len(cast) > MAX_CHARACTERS:
        raise ValueError(f"MiniMax H3 keeps up to {MAX_CHARACTERS} people in one shot and this one has {len(cast)}: "
                         "name those of this shot with @ in the prompt")
    return cast, scenes or places[:1]


def spots_of(count: int, column: bool) -> list[str]:
    if count == 1:
        return [""]
    if count == 2:
        return ["at the top", "at the bottom"] if column else ["on the left", "on the right"]
    ordinals = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth"]
    side = "from the top" if column else "from the left"
    return [f"{ordinals[i]} {side}" for i in range(count)]


def arrange(project: dict, cast: list, scenes: list, extra=None, join=None):
    """Pictures in the order the model numbers them, and where each character is in them."""
    merge = project.get("merge", MERGE_NONE)
    pictures, where = [], {id(c): [] for c in cast}

    def put(entries):
        """entries: (character, kind, image) that share one picture"""
        images = [image for _, _, image in entries]
        column = sum(image.shape[2] / image.shape[1] for image in images) / len(images) > 1
        pictures.append(images[0] if len(images) == 1 else join(images, "column" if column else "row"))
        for (character, kind, _), spot in zip(entries, spots_of(len(entries), column)):
            where[id(character)].append((len(pictures), kind, spot))

    sheets = [(c, "sheet", c["sheet"]) for c in cast if c.get("sheet") is not None]
    faces = [(c, "face", c["face"]) for c in cast if c.get("face") is not None]
    if merge == MERGE_ALL and sheets + faces:
        put(sheets + faces)
    elif merge == MERGE_SHEETS:
        if sheets:
            put(sheets)
        for face in faces:
            put([face])
    elif merge == MERGE_PAIRS:
        for i in range(0, len(sheets), 2):
            put(sheets[i:i + 2])
        for face in faces:
            put([face])
    else:
        for c in cast:
            for entry in sheets + faces:
                if entry[0] is c:
                    put([entry])
    for scene in scenes:
        if scene.get("image") is not None:
            pictures.append(scene["image"])
            where[id(scene)] = len(pictures)
    extra_picture = None
    if extra is not None:
        pictures.append(extra)
        extra_picture = len(pictures)
    if len(pictures) > MAX_PICTURES:
        raise ValueError(
            f"This shot needs {len(pictures)} reference pictures and MiniMax H3 takes {MAX_PICTURES}. "
            "Merge the sheets in the Director, or name fewer characters with @ in the prompt")
    return pictures, where, extra_picture


def voices(cast: list, extra=None):
    audios = [(c, c["voice"]) for c in cast if c.get("voice") is not None]
    if extra is not None:
        audios.append((None, extra))
    if len(audios) > MAX_AUDIOS:
        raise ValueError(f"This shot needs {len(audios)} reference sounds and MiniMax H3 takes {MAX_AUDIOS}")
    return audios


def clean(text: str) -> str:
    text = text.strip()
    return text if not text or text[-1] in ".!?" or text.endswith("</d>") else text + "."


def replace_names(text: str, items: list, label) -> str:
    """@names become what the model reads."""
    table = {name: label(item) for item in items for name in names_of(item)}
    return MENTION.sub(lambda found: table.get(found[1].lower(), found[0]), text)


def reference_prompt(project: dict, text: str, cast: list, scenes: list, where, extra_picture,
                     audios=(), extra_note: str = "", swap: bool = False, starts_from_frame: bool = False) -> str:
    subjects = {id(item): f"<Subject {n}>" for n, item in enumerate([*cast, *scenes], 1)}
    text = replace_names(text, [*cast, *scenes], lambda item: subjects[id(item)])
    if "subject_definitions:" in text:
        return text  # a complete prompt is not touched, apart from the names
    # In a swap the sound of the source video is <Audio 1>.
    first_audio = 2 if swap else 1
    definitions, kept = [], []
    for c in cast:
        spots = []
        for picture, kind, spot in where[id(c)]:
            position = f" {spot}" if spot else ""
            spots.append(f"the person{position} in <Picture {picture}>" if kind == "sheet"
                         else f"the face close-up{position} in <Picture {picture}>")
        shown = " and ".join(spots)
        line = f"{subjects[id(c)]} is {c['name']}" + (f", {shown}, one single person" if spots else "")
        if c.get("description"):
            line += f": {c['description'].strip().rstrip('.')}"
        definitions.append(line + ".")
        kept.append(f"{subjects[id(c)]}: fully_preserved - the same face, hair, body and clothes in every frame, never mixed with another person.")
    for scene in scenes:
        shown = f", shown in <Picture {where[id(scene)]}>" if id(scene) in where else ""
        detail = f": {scene['description'].strip().rstrip('.')}" if scene.get("description") else ""
        definitions.append(f"{subjects[id(scene)]} is the place {scene['name']}{shown}{detail}.")
        kept.append(f"{subjects[id(scene)]}: fully_preserved - the same place and light, shown as one single view, never a grid.")
    if extra_picture:
        kept.append(f"<Picture {extra_picture}>: {clean(extra_note) or 'used as described in the shot.'}")
    for n, (c, _) in enumerate(audios, first_audio):
        kept.append(f"<Audio {n}>: the voice of {subjects[id(c)]}." if c is not None else f"<Audio {n}>: used as the sound of the shot.")
    if any(where.values()):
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


def frame_prompt(project: dict, text: str, first: bool, last: bool) -> str:
    """Prompt of a shot made from its own frames, without reference pictures."""
    text = replace_names(text, [*project["characters"], *(project.get("places") or [])], lambda item: item["name"])
    start = " and ".join(part for part, used in (("starts from the given first frame", first), ("ends on the given last frame", last)) if used)
    parts = [f"The video {start}." if start else "", clean(project.get("style", "")), clean(text), clean(project.get("sound", ""))]
    return " ".join(part for part in parts if part)
