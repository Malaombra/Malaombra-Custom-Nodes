"""What the carousels show: the pictures of the Image Studio folder, their small copies, and the way out to the Recycle Bin."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

from . import shelf

SIDES = {shelf.INPUT: "inputs", shelf.OUTPUT: "outputs", shelf.DRAFTS: "outputs"}
NOTE = "malaombra"  # the text inside a PNG that says how the studio made it
SMALL = 512

_known: dict[str, tuple] = {}  # path -> (size and date, what the file says)
REMEMBERED = 20000


def noted(about: dict | None):
    """What goes inside a PNG that the studio makes."""
    from PIL.PngImagePlugin import PngInfo

    note = PngInfo()
    note.add_itxt(NOTE, json.dumps(about or {}, ensure_ascii=False))
    return note


def read(path: Path) -> dict | None:
    """Size and origin of a picture, from the beginning of the file. None when it cannot be opened, or is still being copied."""
    from PIL import Image

    try:
        with Image.open(path) as picture:
            width, height = picture.size
            # photos of a phone lie on their side; a PNG is not asked, because it would be read to the end
            if picture.format in ("JPEG", "MPO", "TIFF", "WEBP") and picture.getexif().get(274, 1) >= 5:
                width, height = height, width
            note = picture.info.get(NOTE)
            clear = "A" in picture.getbands() or "transparency" in picture.info
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        return None
    try:
        made = json.loads(note) if isinstance(note, str) else {}
    except json.JSONDecodeError:
        made = {}
    return {**(made if isinstance(made, dict) else {}), "width": width, "height": height, "clear": clear}


def about(path: Path, stat: os.stat_result) -> dict | None:
    """What a file says, read once for each version of it."""
    version, key = (stat.st_mtime_ns, stat.st_size), str(path)
    if _known.get(key, (None,))[0] != version:
        while len(_known) >= REMEMBERED:
            _known.pop(next(iter(_known)))
        _known[key] = (version, read(path))
    return _known[key][1]


def born(stat: os.stat_result) -> float:
    """When the file arrived in the folder: saving a result, that moves it, does not change this."""
    if hasattr(stat, "st_birthtime"):
        return stat.st_birthtime
    return stat.st_ctime if sys.platform == "win32" else stat.st_mtime


def listing(stamp: str = "") -> dict:
    """All the pictures, the newest first. When nothing changed since `stamp`, only the stamp."""
    found, twins, taken = [], [], set()
    for name in shelf.FOLDERS:
        place = shelf.root() / name
        if not place.is_dir():
            continue
        for item in os.scandir(place):
            if Path(item.name).suffix.lower() not in shelf.SUFFIXES or not item.is_file():
                continue
            # a picture is known by its name alone, so a second one with the same name cannot be shown
            if item.name.lower() in taken:
                twins.append(item.name)
                continue
            taken.add(item.name.lower())
            stat = Path(item.path).stat()
            found.append((name, item.name, item.path, stat))
    text = "\n".join(sorted(f"{name}/{file}/{stat.st_mtime_ns}/{stat.st_size}" for name, file, _, stat in found) + sorted(twins))
    now = hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()[:16]
    if now == stamp:
        return {"stamp": now}

    answer = {"stamp": now, "inputs": [], "outputs": [], "twins": twins}
    for name, file, path, stat in sorted(found, key=lambda item: (-born(item[3]), item[1])):
        said = about(Path(path), stat)
        if said:
            answer[SIDES[name]].append({**said, "filename": file, "folder": name, "version": f"{stat.st_mtime_ns:x}", "time": round(born(stat) * 1000)})
    return answer


def small(path: Path) -> Path:
    """A light copy for the grid. It is in ComfyUI's temporary folder, never next to the pictures."""
    import folder_paths
    from PIL import Image, ImageOps

    stat = path.stat()
    key = hashlib.sha256(f"{path}/{stat.st_mtime_ns}/{stat.st_size}".encode("utf-8", "surrogatepass")).hexdigest()[:24]
    target = Path(folder_paths.get_temp_directory()) / "malaombra-small" / f"{key}.webp"
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(path) as picture:
            picture.draft("RGB", (SMALL * 2, SMALL * 2))  # a large JPEG opens much faster this way
            picture = ImageOps.exif_transpose(picture)
            picture = picture.convert("RGBA" if "A" in picture.getbands() or "transparency" in picture.info else "RGB")
            picture.thumbnail((SMALL, SMALL))
            part = target.with_suffix(f".{os.getpid()}-{os.urandom(4).hex()}")
            picture.save(part, "WEBP", quality=82)
        os.replace(part, target)
    return target


def recycle(path: Path):
    """To the Recycle Bin of Windows. Elsewhere to a folder "Deleted" of the studio: nothing is destroyed."""
    if sys.platform != "win32":
        target = shelf.folder("Deleted") / path.name
        number = 2
        while target.exists():
            target, number = target.with_name(f"{path.stem} ({number}){path.suffix}"), number + 1
        os.replace(path, target)
        return
    import ctypes
    from ctypes import wintypes

    class Operation(ctypes.Structure):
        _fields_ = [("window", wintypes.HWND), ("action", wintypes.UINT), ("source", ctypes.c_void_p), ("target", ctypes.c_void_p),
                    ("flags", ctypes.c_ushort), ("aborted", wintypes.BOOL), ("names", ctypes.c_void_p), ("title", wintypes.LPCWSTR)]

    source = ctypes.create_unicode_buffer(f"{path.resolve()}\0")  # a list of names, closed by an empty one
    # delete, with undo, without questions; but Windows does ask if the file would not go to the Recycle Bin
    operation = Operation(action=3, source=ctypes.cast(source, ctypes.c_void_p), flags=0x40 | 0x10 | 0x4 | 0x400 | 0x4000)
    failed = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(operation))
    if failed or operation.aborted or path.exists():
        raise OSError(f"Windows did not move the file (0x{failed:x})")


def remove(names) -> dict:
    if not isinstance(names, list) or not names:
        raise ValueError("Choose a picture first")
    paths = [shelf.find(name) for name in dict.fromkeys(names)]  # all of them exist, or nothing is touched
    for path in paths:
        recycle(path)
    return {"removed": len(paths)}
