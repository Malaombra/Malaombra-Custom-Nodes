"""Pictures by file: those of the Image Studio and those of ComfyUI's input folder."""
from __future__ import annotations

import json
from pathlib import Path

from . import shelf


def kept_file(name, owner: str) -> Path:
    """A file named by the workflow: "Image Studio/name", or a path inside ComfyUI's input folder."""
    import folder_paths

    place, _, picture = name.partition("/") if isinstance(name, str) else ("", "", "")
    if place in (shelf.NAME, shelf.OLD):
        try:
            return shelf.find(picture)
        except FileNotFoundError:
            raise ValueError(f"The picture of {owner} is no longer in the Image Studio folder: choose it again") from None

    root = Path(folder_paths.get_input_directory()).resolve()
    path = (root / str(name)).resolve()
    if not isinstance(name, str) or root not in path.parents:
        raise ValueError(f"'{name}' is not a file of ComfyUI's input folder")
    if not path.is_file():
        raise ValueError(f"The picture of {owner} is no longer in the input folder: choose it again")
    return path


def open_picture(path: Path, transparent=False):
    """A picture as the eye sees it: photos of a phone are turned upright, transparency becomes light grey or stays in a fourth channel."""
    import numpy as np
    from PIL import Image, ImageOps
    import torch

    with Image.open(path) as file:
        picture = ImageOps.exif_transpose(file)
        if picture.mode in ("RGBA", "LA", "PA") or "transparency" in picture.info:
            picture = picture.convert("RGBA")
            if not transparent:
                picture = Image.alpha_composite(Image.new("RGBA", picture.size, (216, 216, 216, 255)), picture).convert("RGB")
        else:
            picture = picture.convert("RGB")
        pixels = np.array(picture, dtype=np.float32) / 255
    return torch.from_numpy(pixels)[None]


def kept_picture(name, owner: str, transparent=False):
    return open_picture(kept_file(name, owner), transparent)


def shown_picture(file: dict, transparent=False, owner="this carousel"):
    """A picture of a carousel."""
    return kept_picture(f"{shelf.NAME}/{file.get('filename')}", owner, transparent)


def read(text: str) -> dict:
    try:
        data = json.loads(text or "{}")
    except json.JSONDecodeError:
        data = None
    if not isinstance(data, dict) or "shape" not in data:
        raise ValueError("This node reads the look of the video from the Director: add a Director node to the workflow")
    return data


def project(data: dict, models, references: list | None) -> dict:
    """What a shot needs to know about the video."""
    return {
        "models": models, "loras": [], "references": references or [], "title": str(data.get("title") or "video"),
        "shape": data["shape"], "style": data.get("style", ""), "sound": data.get("sound", ""),
        "test_size": data.get("test_size"), "output": data.get("output"),
        "final_steps": int(data.get("final_steps", 8)), "final_strength": float(data.get("final_strength", 0.25))}
