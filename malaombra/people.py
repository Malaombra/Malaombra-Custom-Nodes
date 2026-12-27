"""The characters on the disk. Each one has a folder: its sheet in three groups (face, body, emotions) and its dataset.

They belong to the Image Studio and not to a workflow, so every workflow shows the same ones. New photos of a character are
previews: they stay in ComfyUI's temporary folder, that is emptied at every start, until one is saved in the dataset.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil

from . import faces, gallery, shelf
from .character import SHEETS

HOME = "Characters"
SHEET, DATASET, NEW = tuple(SHEETS), "dataset", "new"
GROUPS = (*SHEET, DATASET, NEW)
_RESERVED = re.compile(r"(con|prn|aux|nul|com\d|lpt\d)(\..*)?", re.IGNORECASE)  # names that Windows keeps for itself


def home(name) -> Path:
    if not isinstance(name, str) or not re.fullmatch(r"[^\\/:*?\"<>|\x00-\x1f]{1,60}", name) or name != name.strip(" .") or _RESERVED.fullmatch(name):
        raise ValueError("Give the character a name of up to 60 letters, without \\ / : * ? \" < > |")
    return shelf.root() / HOME / name


def there(name) -> Path:
    path = home(name)
    if not path.is_dir():
        raise FileNotFoundError(f"The character '{name}' is no longer there")
    return path


def place(name, group) -> Path:
    if group not in GROUPS:
        raise ValueError("Not a group of a character")
    path = there(name)
    if group != NEW:
        return path / group.capitalize()
    import folder_paths

    return Path(folder_paths.get_temp_directory()) / "malaombra-new" / path.name


def find(name, group, filename) -> Path:
    path = place(name, group) / shelf.checked(filename)
    if not path.is_file():
        raise FileNotFoundError(f"The picture '{filename}' of {name} is no longer there")
    return path


def names() -> list[str]:
    folder = shelf.root() / HOME
    return sorted((path.name for path in folder.iterdir() if path.is_dir()), key=str.lower) if folder.is_dir() else []


def is_view(group, path: Path) -> bool:
    """Whether a picture of a sheet is one of those that EDIT makes. The others were added by hand."""
    return group in SHEETS and path.stem in SHEETS[group].views


def files(name, group) -> list[Path]:
    """The pictures of a group. A sheet has the added ones first, then its views in order; the others begin with the newest."""
    folder = place(name, group)
    found = [path for path in folder.iterdir() if path.suffix.lower() in shelf.SUFFIXES and path.is_file()] if folder.is_dir() else []
    if group in SHEET:
        views = list(SHEETS[group].views)
        return sorted(found, key=lambda path: (views.index(path.stem) + 1 if is_view(group, path) else 0, path.name.lower()))
    return sorted(found, key=lambda path: (-gallery.born(path.stat()), path.name))


def listing(stamp: str = "") -> dict:
    """All the characters with their pictures. When nothing changed since `stamp`, only the stamp."""
    found = [(name, {group: [(path, path.stat()) for path in files(name, group)] for group in GROUPS}) for name in names()]
    text = json.dumps([(name, [(group, path.name, stat.st_mtime_ns, stat.st_size) for group, items in groups.items() for path, stat in items]) for name, groups in found])
    now = hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()[:16]
    if now == stamp:
        return {"stamp": now}


    def shown(group, items):
        # a copy of a view says inside that it was one: only its place in the sheet counts. The number is judged as today, not as when it was made
        return [{**about, **({"says": faces.says(about["score"])} if about.get("score") is not None else {}), "filename": path.name, "version": f"{stat.st_mtime_ns:x}", "view": path.stem if is_view(group, path) else None}
                for path, stat in items if (about := gallery.about(path, stat))]

    return {"stamp": now, "characters": [{"name": name, **{group: shown(group, items) for group, items in groups.items()}} for name, groups in found]}


# -- what the buttons do ---------------------------------------------------------------


def create(name) -> dict:
    path = home(name)
    if path.exists():
        raise ValueError(f"There is already a character called '{name}'")
    path.mkdir(parents=True)
    return {"name": path.name}


def rename(name, to) -> dict:
    old, new, waiting = there(name), home(to), place(name, NEW)
    if new.exists() and not new.samefile(old):  # Windows sees no difference between "anna" and "Anna"
        raise ValueError(f"There is already a character called '{to}'")
    os.replace(old, new)
    if waiting.is_dir():
        os.replace(waiting, waiting.with_name(new.name))
    return {"name": new.name}


def delete(name) -> dict:
    waiting = place(name, NEW)
    gallery.recycle(there(name))
    shutil.rmtree(waiting, ignore_errors=True)  # previews: they were going to disappear anyway
    return {"name": name}


def free(folder: Path, filename: str, views=()) -> Path:
    """A name that no other picture has. The names of the views are only for the pictures that EDIT makes."""
    stem, suffix = os.path.splitext(filename)
    taken, number, name = {path.name.lower() for path in folder.iterdir()}, 2, filename
    while name.lower() in taken or os.path.splitext(name)[0].lower() in views:
        name, number = f"{stem} ({number}){suffix}", number + 1
    return folder / name


def add(name, group, filenames) -> dict:
    """Copies pictures of the Image Studio into a group. One that is already there is not copied again."""
    if group == NEW or not isinstance(filenames, list) or not filenames:
        raise ValueError("Select the pictures in the Image Studio first")
    folder, sources = place(name, group), [shelf.find(filename) for filename in dict.fromkeys(filenames)]
    folder.mkdir(exist_ok=True)
    known = {hashlib.sha256(path.read_bytes()).digest() for path in files(name, group)}
    fresh = [path for path in sources if hashlib.sha256(path.read_bytes()).digest() not in known]
    for path in fresh:
        shutil.copyfile(path, free(folder, path.name, SHEETS[group].views if group in SHEETS else ()))
    return {"added": len(fresh)}


def remove(name, group, filenames) -> dict:
    """To the Recycle Bin. A preview is deleted: it was going to disappear anyway."""
    paths = [find(name, group, filename) for filename in filenames or []]
    for path in paths:
        path.unlink() if group == NEW else gallery.recycle(path)
    return {"removed": len(paths)}


def empty(name, group) -> dict:
    """Makes room for a new series: the views leave, the pictures added by hand stay."""
    if group not in SHEET:
        raise ValueError("Only a group of the sheet is made again")
    return remove(name, group, [path.name for path in files(name, group) if is_view(group, path)])


def keep(name, filenames) -> dict:
    """Saves previews in the dataset."""
    paths, folder = [find(name, NEW, filename) for filename in filenames or []], place(name, DATASET)
    folder.mkdir(exist_ok=True)
    return {"filenames": [Path(shutil.move(path, free(folder, path.name))).name for path in paths]}


def out(name, group, filename) -> dict:
    """A copy in the Image Studio, to edit or enlarge it."""
    path = find(name, group, filename)
    title = path.stem if group in (DATASET, NEW) else f"{name} {group} {path.stem}"
    return {"filename": shelf.add(path.read_bytes(), title).name}


def reveal(name) -> dict:
    shelf.reveal(there(name))
    return {}


def bring(name, filenames) -> dict:
    """A character that a workflow of December 2026 kept inside itself: its pictures come here, tall ones as body. Once only."""
    if home(name).exists():
        return {"name": name}
    create(name)
    for filename in filenames or []:
        try:
            about = gallery.read(shelf.find(filename)) or {}
            add(name, "body" if about.get("height", 0) >= 1.7 * about.get("width", 1) else "face", [filename])
        except (FileNotFoundError, ValueError):
            pass  # it was deleted in the meantime
    return {"name": name}


# -- what the flows store --------------------------------------------------------------


def note(path: Path) -> dict:
    return gallery.read(path) or {} if path.is_file() else {}


def settled(sheet: dict) -> bool:
    """Whether a view of this series already came out well: then another try is not needed."""
    made = note(place(sheet["character"], sheet["group"]) / f"{sheet['view']}.png")
    return made.get("run") == sheet["run"] and ("score" not in made or made["score"] >= faces.SAME)


def store_view(image, sheet: dict, about: dict, references: list[Path]) -> tuple[dict, bool]:
    """Keeps a view of the sheet, if it is the best of its series. Returns what the file says, and whether this one was kept."""
    from . import takes

    folder = place(sheet["character"], sheet["group"])
    folder.mkdir(exist_ok=True)
    path = folder / f"{sheet['view']}.png"
    alike = faces.alike(image, references) if SHEETS[sheet["group"]].faces else {}
    before = note(path)
    if before.get("run") == sheet["run"]:
        if before.get("score", -1) >= alike.get("score", 0):
            return before, False
    elif before:
        gallery.recycle(path)  # of another series: it can still be taken back
    about = {**about, **alike, "view": sheet["view"], "run": sheet["run"]}
    part = path.with_suffix(".part")
    takes.save_frame(part, image[0], format="PNG", pnginfo=gallery.noted(about))
    os.replace(part, path)
    return about, True


def store_new(image, name: str, about: dict) -> tuple[Path, dict]:
    """A preview of a new photo, with how much it looks like the faces of the sheet."""
    from . import takes

    folder = place(name, NEW)
    folder.mkdir(parents=True, exist_ok=True)
    known = next((found for group in ("face", "emotions", "body") if (found := files(name, group))), [])
    about = {**about, **faces.alike(image, known)}
    path = folder / f"{name}-{takes.fingerprint(image.mul(255).round())[:16]}.png"
    if not path.exists():
        takes.save_frame(path, image[0], pnginfo=gallery.noted(about))
    return path, about
