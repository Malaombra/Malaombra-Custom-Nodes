"""The tests of the settings: the same edit made again with other values, one picture for each cell of a grid.

They are in the folder "Tests" of the studio, one folder for each grid, and never in the carousels.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import time

from . import gallery, shelf, takes

FOLDER, PLAN, NODE = "Tests", "grid.json", "MalaombraTestGrid"
MOST = 1000  # the cells of one grid
TEXT = 300


def root() -> Path:
    return shelf.root() / FOLDER


def place(name) -> Path:
    """The folder of a grid, that never leads out of the tests."""
    if not isinstance(name, str) or not re.fullmatch(r"\d{8}-\d{6}(-\d+)?", name):
        raise ValueError("Not a test of the studio")
    path = root() / name
    if not (path / PLAN).is_file():
        raise FileNotFoundError("This test is no longer there")
    return path


def _axis(data) -> dict:
    """What changes along one side: the field, and its values in order. A side without a field has one row."""
    if not isinstance(data, dict):
        raise ValueError("The grid has no rows or no columns")
    field, values = data.get("field") or "", data.get("values")
    if not isinstance(field, str) or not re.fullmatch(r"\w{0,40}", field) or not isinstance(values, list) or not values:
        raise ValueError("Choose at least one value for each side of the grid")
    if any(not isinstance(value, (str, int, float, bool)) for value in values):
        raise ValueError("A value of the grid is not text or a number")
    return {"field": field, "label": str(data.get("label") or "")[:TEXT], "values": [value[:TEXT] if isinstance(value, str) else value for value in values]}


def create(data) -> dict:
    """An empty grid, that the pictures fill one by one."""
    data = data if isinstance(data, dict) else {}
    plan = {"columns": _axis(data.get("columns")), "rows": _axis(data.get("rows")), "note": str(data.get("note") or "")[:TEXT], "time": round(time.time() * 1000)}
    count = len(plan["columns"]["values"]) * len(plan["rows"]["values"])
    if count > MOST:
        raise ValueError(f"The grid has {count} pictures: {MOST} at most")
    stem, number = time.strftime("%Y%m%d-%H%M%S"), 2
    name = stem
    while (root() / name).exists():
        name, number = f"{stem}-{number}", number + 1
    (root() / name).mkdir(parents=True)
    (root() / name / PLAN).write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    return {"id": name}


def _cell(name, column, row) -> Path:
    """The file of a cell, without its suffix."""
    folder = place(name)
    plan = json.loads((folder / PLAN).read_text(encoding="utf-8"))
    for side, at in (("columns", column), ("rows", row)):
        if type(at) is not int or not 0 <= at < len(plan[side]["values"]):
            raise ValueError("This cell is not in the grid")
    return folder / f"{column}-{row}"


def wanted(asked: dict) -> bool:
    """Whether a cell still has to be made: its grid may have been deleted meanwhile."""
    try:
        return not _cell(asked.get("grid"), asked.get("column"), asked.get("row")).with_suffix(".png").is_file()
    except (ValueError, FileNotFoundError):
        return False


def _put(path: Path, write):
    """Writes under another name first: the list never shows half a file, and one that failed does not look done."""
    half = path.with_name(f"~{path.name}")
    try:
        write(half)
        os.replace(half, path)
    finally:
        half.unlink(missing_ok=True)


def store(image, asked: dict, seconds: float | None = None):
    path, note = _cell(asked.get("grid"), asked.get("column"), asked.get("row")), gallery.noted({} if seconds is None else {"seconds": round(seconds, 1)})
    _put(path.with_suffix(".png"), lambda half: takes.save_frame(half, image[0], pnginfo=note))
    path.with_suffix(".txt").unlink(missing_ok=True)


def fail(name, column, row, message) -> dict:
    """Why a cell has no picture: some samplers do not work with every model."""
    _put(_cell(name, column, row).with_suffix(".txt"), lambda half: half.write_text(str(message or "It did not work")[:TEXT], encoding="utf-8"))
    return {}


def picture(name, column, row) -> Path:
    path = _cell(name, column, row).with_suffix(".png")
    if not path.is_file():
        raise FileNotFoundError("This picture is not there")
    return path


def asked_by(prompt) -> str:
    """The grid that a job of ComfyUI works for, if any."""
    for node in (prompt if isinstance(prompt, dict) else {}).values():
        if isinstance(node, dict) and node.get("class_type") == NODE:
            try:
                return json.loads(node["inputs"].get("request") or "{}").get("grid") or ""
            except (AttributeError, KeyError, TypeError, ValueError):
                return ""
    return ""


def waiting(queue) -> dict:
    """grid -> how many of its pictures are still in the queue, also the one that is being made."""
    count: dict[str, int] = {}
    for item in [item for part in queue.get_current_queue_volatile() for item in part]:
        if name := asked_by(item[2]):
            count[name] = count.get(name, 0) + 1
    return count


def stop(queue, name) -> dict:
    """Takes the pictures of one grid out of the queue. The other jobs stay."""
    place(name)
    while queue.delete_queue_item(lambda item: asked_by(item[2]) == name):
        pass
    for item in queue.get_current_queue_volatile()[0]:
        if asked_by(item[2]) == name:
            if hasattr(queue, "interrupt_if_running"):
                queue.interrupt_if_running(item[1])
            else:
                import nodes

                nodes.interrupt_processing()
    return {}


def remove(queue, name) -> dict:
    """To the Recycle Bin, with all its pictures."""
    path = place(name)
    stop(queue, name)
    gallery.recycle(path)
    return {}


_known: dict[Path, tuple[int, dict]] = {}  # folder -> when it last changed, and what was in it


def _read(folder: Path) -> dict | None:
    """A grid with its cells. The page asks every few seconds: only a folder that changed is read again."""
    try:
        changed = folder.stat().st_mtime_ns
        if folder in _known and _known[folder][0] == changed:
            return _known[folder][1]
        plan = json.loads((folder / PLAN).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    cells = {}
    for path in folder.iterdir():
        if not re.fullmatch(r"\d+-\d+", path.stem):
            continue
        try:
            stat = path.stat()
            if path.suffix == ".txt":
                cells.setdefault(path.stem, {"problem": path.read_text(encoding="utf-8")})
            elif path.suffix == ".png" and (said := gallery.about(path, stat)):
                cells[path.stem] = {"version": f"{stat.st_mtime_ns:x}", **{key: said[key] for key in ("width", "height", "seconds") if key in said}}
        except OSError:
            continue
    _known[folder] = changed, {**plan, "id": folder.name, "cells": cells}
    return _known[folder][1]


def listing(queue, stamp="") -> dict:
    """All the grids, the newest first. When nothing changed since `stamp`, only the stamp."""
    folders = sorted((path for path in root().iterdir() if path.is_dir()), key=lambda path: path.name, reverse=True) if root().is_dir() else []
    left = waiting(queue)
    tests = [{**test, "waiting": left.get(test["id"], 0)} for test in map(_read, folders) if test]
    now = hashlib.sha256(json.dumps(tests, sort_keys=True).encode("utf-8", "surrogatepass")).hexdigest()[:16]
    return {"stamp": now} if now == stamp else {"stamp": now, "tests": tests}
