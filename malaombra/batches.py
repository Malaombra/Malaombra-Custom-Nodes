"""A folder of pictures through ENLARGE: which ones need it, and where the results go.

The pictures of the folder are only read. Every batch has its own folder in the Output of the studio. The jobs are in ComfyUI's
queue, that a restart empties, so what is known of a batch is only in memory too.
"""
from __future__ import annotations

import os
from pathlib import Path
import time

from . import gallery, jobs, library, shelf, takes
from .pictures import FACTORS, LIMITS, already

NODE, KEY = "MalaombraBatchEnlarge", "batch"
_batches: dict[str, dict] = {}


def source(text) -> Path:
    """The folder that was written or chosen. The Explorer copies a path with quotes around it."""
    path = Path(str(text or "").strip().strip('"'))
    if not path.is_absolute() or not path.is_dir():
        raise ValueError("Choose a folder that is on this PC")
    return path


def _size(path: Path) -> tuple[int, int] | None:
    from PIL import Image

    try:
        with Image.open(path) as picture:
            return picture.size
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return None


def create(data) -> dict:
    """Reads the folder and says what to make: the pictures that are smaller than the chosen size. Subfolders are not read."""
    data = data if isinstance(data, dict) else {}
    place, limit = source(data.get("folder")), LIMITS.get(data.get("to"))
    if not limit:
        raise ValueError("Choose the size of the results")
    items, skipped, unread, taken = [], 0, 0, set()
    for path in sorted(place.iterdir(), key=lambda path: path.name.lower()):
        if path.suffix.lower() not in shelf.SUFFIXES or not path.is_file():
            continue
        size = _size(path)
        if not size:
            unread += 1
        elif already(max(size), limit):
            skipped += 1
        else:
            name, number = f"{path.stem}.png", 2
            while name.lower() in taken:  # photo.jpg and photo.webp
                name, number = f"{path.stem} ({number}).png", number + 1
            taken.add(name.lower())
            factor = next((name for name, times in FACTORS.items() if max(size) * times >= limit), list(FACTORS)[-1])
            items.append({"from": path, "name": name, "factor": factor})
    if not items:
        raise ValueError(f"Nothing to enlarge: {skipped} already there, {unread} cannot be opened" if skipped or unread else "There are no pictures in this folder")
    stem, number = f"batch-upscale-{time.strftime('%Y-%m-%d_%H-%M-%S')}", 2
    name = stem
    while (shelf.folder(shelf.OUTPUT) / name).exists():
        name, number = f"{stem}-{number}", number + 1
    (shelf.folder(shelf.OUTPUT) / name).mkdir()
    _batches[name] = {"items": items, "done": set(), "times": [], "skipped": skipped, "unread": unread, "to": data["to"], "stopped": False, "began": None}
    return {"id": name, "factors": [item["factor"] for item in items]}


def _item(asked: dict) -> tuple[dict, dict]:
    batch, at = _batches.get(asked.get(KEY)), asked.get("at")
    if not batch:
        raise ValueError("This batch is no longer there: start it again")
    if type(at) is not int or not 0 <= at < len(batch["items"]):
        raise ValueError("This picture is not in the batch")
    return batch, batch["items"][at]


def picture(asked: dict):
    batch, item = _item(asked)
    batch["began"] = time.monotonic()
    try:
        return library.open_picture(item["from"])
    except OSError:
        raise ValueError(f"'{item['from'].name}' can no longer be opened") from None


def store(image, asked: dict):
    """Under another name first, so the folder never shows half a picture."""
    batch, item = _item(asked)
    path = shelf.root() / shelf.OUTPUT / asked[KEY] / item["name"]
    path.parent.mkdir(parents=True, exist_ok=True)
    half = path.with_name(f"~{path.name}")
    try:
        takes.save_frame(half, image[0], pnginfo=gallery.noted({"note": "Enlarged"}))
        os.replace(half, path)
    finally:
        half.unlink(missing_ok=True)
    batch["done"].add(asked["at"])
    if batch["began"]:
        batch["times"].append(round(time.monotonic() - batch["began"], 1))
        batch["began"] = None


def state(queue) -> dict:
    """How the last batch goes."""
    if not _batches:
        return {}
    name, batch = list(_batches.items())[-1]
    left = jobs.waiting(queue, NODE, KEY).get(name, 0)
    return {"id": name, "to": batch["to"], "total": len(batch["items"]), "done": len(batch["done"]), "waiting": left, "stopped": batch["stopped"],
            "skipped": batch["skipped"], "unread": batch["unread"], "times": batch["times"]}


def stop(queue, name) -> dict:
    if name in _batches:
        _batches[name]["stopped"] = True
        jobs.stop(queue, NODE, KEY, name)
    return {}


def show(name) -> dict:
    """Opens the folder of a batch of this session, or the Output of the studio."""
    path = shelf.root() / shelf.OUTPUT
    shelf.reveal(path / name if name in _batches else path)
    return {}
