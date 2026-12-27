"""The presets of EDIT as the user changed them: a small file in the folder of the Image Studio, the same for every workflow."""
from __future__ import annotations

import json
import logging
import os
import re
import threading

from . import shelf

FILE = "presets.json"
FIELDS = {"shape": str, "size": str, "width": int, "height": int, "batch": int, "denoise": (int, float)}
LONGEST = 20000  # letters
_lock = threading.Lock()


def _read() -> dict:
    try:
        data = json.loads((shelf.root() / FILE).read_text("utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict) or not all(isinstance(one, dict) and isinstance(one.get("texts") or {}, dict) for one in data.values()):
        raise ValueError("not a list of presets")
    return data


def changed() -> dict:
    """preset -> { texts: { model: text }, fields: { name: value } }, or { removed: true }. Only for the presets that were changed."""
    try:
        return _read()
    except (OSError, ValueError) as error:
        logging.warning("Image Studio: %s cannot be read, the presets are the original ones: %s", FILE, error)
        return {}


def texts_of(preset: str) -> list[str]:
    return [text for text in (changed().get(preset, {}).get("texts") or {}).values() if isinstance(text, str) and text]


def save(preset, texts, fields) -> dict:
    """Keeps a preset. Without texts and fields it is the original one again."""
    texts, fields = texts or {}, fields or {}
    if not isinstance(texts, dict) or not all(re.fullmatch(r"\w{1,40}", str(model)) and isinstance(text, str) and text.strip() and len(text) <= LONGEST for model, text in texts.items()):
        raise ValueError(f"The text of a preset has from 1 to {LONGEST} letters")
    if not isinstance(fields, dict) or not all(name in FIELDS and isinstance(one, FIELDS[name]) and not isinstance(one, bool) for name, one in fields.items()):
        raise ValueError("A preset cannot keep these fields")
    return _write(preset, {name: part for name, part in (("texts", texts), ("fields", fields)) if part})


def remove(preset) -> dict:
    """The preset is gone from the list of every workflow, with what the user had changed in it. A newer node pack does not bring it back."""
    return _write(preset, {"removed": True})


def _write(preset, entry: dict) -> dict:
    if not isinstance(preset, str) or not re.fullmatch(r"[^\x00-\x1f]{1,80}", preset) or preset == "none":
        raise ValueError("Not a preset of EDIT")
    with _lock:
        try:
            kept = _read()
        except ValueError:
            raise ValueError(f"The file {FILE} of the Image Studio folder is damaged: correct it or delete it, then save again") from None
        kept.pop(preset, None)
        if entry:
            kept[preset] = entry
        path = shelf.root() / FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        half = path.with_suffix(".part")  # whole or not at all
        half.write_text(json.dumps(kept, ensure_ascii=False, indent=1), "utf-8")
        os.replace(half, path)
    return kept
