"""The Image Studio folder. Every picture is there once, under a name of its own.

A picture is known by its name alone: saving one moves it to another folder and nothing that names it has to change.
"""
from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
import re
import subprocess
import sys

NAME = "Image Studio"
INPUT, OUTPUT, DRAFTS = FOLDERS = ("Input", "Output", "Drafts")
OLD = "malaombra"  # until December 2026 the pictures were in this folder of ComfyUI's input folder
FORMATS = {"PNG": ".png", "JPEG": ".jpg", "MPO": ".jpg", "WEBP": ".webp", "BMP": ".bmp", "GIF": ".gif", "TIFF": ".tif"}
SUFFIXES = {*FORMATS.values(), ".jpeg", ".jfif", ".tiff"}


def root() -> Path:
    """Next to ComfyUI in a portable installation, otherwise inside its folder."""
    import folder_paths

    core = Path(folder_paths.base_path)
    portable = any((core.parent / name).is_dir() for name in ("python_embeded", "python_embedded"))
    return (core.parent if portable else core) / NAME


def folder(name: str) -> Path:
    path = root() / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def old_folder() -> Path:
    import folder_paths

    return Path(folder_paths.get_input_directory()) / OLD


def checked(name) -> str:
    """The name of a picture, that never leads out of its folder."""
    if not isinstance(name, str) or not re.fullmatch(r"[^\\/:*?\"<>|\x00-\x1f]+", name) or Path(name).suffix.lower() not in SUFFIXES:
        raise ValueError("Not a picture of the Image Studio")
    return name


def find(name) -> Path:
    """The file of a picture, wherever it is now. Nothing outside the studio is ever read."""
    checked(name)
    for place in (*(root() / part for part in FOLDERS), old_folder()):
        if (place / name).is_file():
            return place / name
    raise FileNotFoundError(f"The picture '{name}' is no longer in the Image Studio folder")


def files():
    return [path for part in FOLDERS if (root() / part).is_dir() for path in (root() / part).iterdir() if path.suffix.lower() in SUFFIXES and path.is_file()]


def add(data: bytes, title: str) -> Path:
    """Keeps a picture that comes from outside. One that is already here, under any name, is not stored again."""
    from PIL import Image

    try:
        with Image.open(io.BytesIO(data)) as picture:
            suffix = FORMATS[picture.format]
            picture.verify()
    except Exception as error:
        raise ValueError(f"'{title}' is not a picture that can be opened") from error
    digest = hashlib.sha256(data).digest()
    known = files()
    for path in known:
        if path.stat().st_size == len(data) and hashlib.sha256(path.read_bytes()).digest() == digest:
            return path
    stem = re.sub(r"[^\w .()-]+", "", title).strip(" .")[:80] or "Picture"
    taken, name, number = {path.name.lower() for path in known}, f"{stem}{suffix}", 2
    while name.lower() in taken:
        name, number = f"{stem} ({number}){suffix}", number + 1
    path = folder(INPUT) / name
    path.write_bytes(data)
    return path


def store(image, made: str, about: dict | None = None, *, draft=False) -> Path:
    """Stores the result of a flow, with a line inside the file that says how it was made. A picture made again is another file."""
    from . import gallery, takes

    path = folder(DRAFTS if draft else OUTPUT) / f"{made}{ending(image, files())}"
    takes.save_frame(path, image[0], pnginfo=gallery.noted(about))
    return path


def ending(image, there) -> str:
    """The end of the name of a new picture: it comes from the pixels, and no picture that is `there` has the same."""
    from . import takes

    pixels, taken, turn = takes.fingerprint(image.mul(255).round()), {path.name[-21:] for path in there}, 1
    end = f"-{pixels[:16]}.png"
    while end in taken:
        turn += 1
        end = f"-{hashlib.sha256(f'{pixels} {turn}'.encode()).hexdigest()[:16]}.png"
    return end


def keep(name) -> Path:
    """Moves a result out of the drafts."""
    path = find(name)
    if path.parent != root() / DRAFTS:
        return path
    target = folder(OUTPUT) / path.name
    os.replace(path, target)
    return target


def tidy():
    """At every start: the drafts of the last time go, and the pictures of the old folder come in."""
    if (root() / DRAFTS).is_dir():
        for path in (root() / DRAFTS).iterdir():
            if re.search(r"-[0-9a-f]{16}\.png$", path.name):
                path.unlink(missing_ok=True)
    if old_folder().is_dir():
        taken = {path.name.lower() for path in files()}
        for path in list(old_folder().iterdir()):
            if path.is_file() and path.suffix.lower() in SUFFIXES and path.name.lower() not in taken:
                os.replace(path, folder(INPUT) / path.name)
        if not any(old_folder().iterdir()):
            old_folder().rmdir()


def show(name=None):
    """Opens the folder of a picture, with the picture selected."""
    path = find(name) if name else None
    reveal(path.parent if path else root(), path)


def reveal(place: Path, path: Path | None = None):
    place.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        subprocess.Popen(f'explorer /select,"{path}"' if path else f'explorer "{place}"')
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-R", str(path)] if path else ["open", str(place)])
    else:
        subprocess.Popen(["xdg-open", str(place)])


def copied():
    """What the clipboard of this PC holds now: a picture, picture files, or None."""
    from PIL import Image, ImageGrab

    try:
        found = ImageGrab.grabclipboard()
    except (OSError, NotImplementedError, subprocess.SubprocessError):
        return None
    if isinstance(found, Image.Image):
        return found
    return [Path(name) for name in found or [] if Path(name).suffix.lower() in SUFFIXES and Path(name).is_file()] or None


def clipboard() -> dict:
    """Says whether a picture is copied, without reading it. The number changes at every copy."""
    if sys.platform != "win32":
        return {"number": 0, "picture": False}
    import ctypes

    user = ctypes.windll.user32
    picture = any(user.IsClipboardFormatAvailable(kind) for kind in (2, 8, 17))  # bitmap, DIB, DIBV5
    if not picture and user.IsClipboardFormatAvailable(15):  # files copied in the Explorer
        picture = bool(copied())
    return {"number": user.GetClipboardSequenceNumber(), "picture": picture}


def paste() -> list[Path]:
    found = copied()
    if not found:
        raise ValueError("No picture is copied")
    if isinstance(found, list):
        return [add(path.read_bytes(), path.stem) for path in found]
    data = io.BytesIO()
    found.save(data, "PNG")
    return [add(data.getvalue(), "Pasted")]
