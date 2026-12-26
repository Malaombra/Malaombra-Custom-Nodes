"""The cast of a video: pictures and voices kept in ComfyUI's input folder, and the project a shot reads from them.

The Director keeps the cast, the places and the scenes as text. A shot receives that text and finds
here the pictures it names, so one group of nodes can make every person, place and scene of a video.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import cast as casting
from . import takes
from .pictures import parse_colour

KEPT = "malaombra"


def _input() -> Path:
    import folder_paths

    return Path(folder_paths.get_input_directory()).resolve()


def keep_picture(image) -> str:
    """Stores one picture under a name made from its content, and returns that name."""
    image = image[:1, ..., :3]
    name = f"{KEPT}/picture-{takes.fingerprint(image)}.png"
    path = _input() / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        takes.save_frame(path, image[0])
    return name


def keep_sound(audio: dict) -> str:
    waveform, rate = audio["waveform"][0], int(audio["sample_rate"])
    name = f"{KEPT}/sound-{takes.fingerprint(waveform, rate)}.wav"
    path = _input() / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        takes.write_wav(path, waveform, rate)
    return name


def kept_file(name, owner: str) -> Path:
    """A file of the cast. Only names inside the input folder are read."""
    root = _input()
    path = (root / str(name)).resolve()
    if not isinstance(name, str) or root not in path.parents:
        raise ValueError(f"'{name}' is not a file of ComfyUI's input folder")
    if not path.is_file():
        raise ValueError(f"The file of {owner} is no longer in the input folder: make {owner} again")
    return path


def picture(name, owner: str):
    return takes.load_frame(kept_file(name, owner)) if name else None


def sound(name, owner: str):
    if not name:
        return None
    waveform, rate = takes.read_wav(kept_file(name, owner))
    return {"waveform": waveform[None], "sample_rate": rate}


def read(text: str) -> dict:
    try:
        data = json.loads(text or "{}")
    except json.JSONDecodeError:
        data = None
    if not isinstance(data, dict) or "cast" not in data:
        raise ValueError("This node reads the cast from the Director: add a Director node to the workflow")
    return data


def find(data: dict, name: str, kind: str):
    """One picture of the cast by the name of its owner."""
    wanted = casting.mention_name(name.lstrip("@"))
    groups = {"place picture": ("places", "image"), "character sheet": ("cast", "sheet"), "face close-up": ("cast", "face")}
    group, field = groups[kind]
    for item in data.get(group) or []:
        if casting.mention_name(item["name"]) == wanted:
            if not item.get(field):
                raise ValueError(f"@{wanted} has no {kind}")
            return picture(item[field], f"@{wanted}")
    known = ", ".join("@" + casting.mention_name(item["name"]) for item in data.get(group) or []) or "none"
    raise ValueError(f"No @{wanted} in the Director. Available: {known}")


def project(data: dict, models) -> dict:
    """What a shot needs to know about the video, with the pictures loaded."""
    people = []
    for number, person in enumerate(data.get("cast") or [], 1):
        owner = "@" + casting.mention_name(person["name"])
        people.append({"name": person["name"], "number": number, "description": person.get("description", ""),
                       "sheet": picture(person.get("sheet"), owner), "face": picture(person.get("face"), owner),
                       "voice": sound(person.get("voice"), owner)})
    places = [{"name": place["name"], "description": place.get("description", ""),
               "image": picture(place.get("image"), "@" + casting.mention_name(place["name"]))}
              for place in data.get("places") or []]
    merge, test_size, output = data.get("merge"), data.get("test_size"), data.get("output")
    return {
        "models": models, "loras": [], "characters": people, "places": places, "title": str(data.get("title") or "video"),
        "shape": data.get("shape", "16:9 landscape"), "style": data.get("style", ""), "sound": data.get("sound", ""),
        "merge": merge if merge in casting.MERGES else casting.MERGE_NONE, "test_size": test_size, "output": output,
        "final_steps": int(data.get("final_steps", 8)), "final_strength": float(data.get("final_strength", 0.25)),
        "board_colour": parse_colour(data.get("board_colour", "#D8D8D8"))}
