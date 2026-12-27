"""Small files in the folder of the Image Studio with what the user changed: the same for every workflow."""
from __future__ import annotations

import json
import logging
import os
import threading

from . import shelf


class Kept:
    """One JSON file: key -> entry. `fits` says whether what is in it can be used."""

    def __init__(self, file: str, what: str, fits):
        self.file, self.what, self.fits, self._lock = file, what, fits, threading.Lock()

    def _read(self) -> dict:
        try:
            data = json.loads((shelf.root() / self.file).read_text("utf-8"))
        except FileNotFoundError:
            return {}
        if not isinstance(data, dict) or not all(isinstance(one, dict) and self.fits(one) for one in data.values()):
            raise ValueError(f"not a list of {self.what}")
        return data

    def read(self) -> dict:
        """What is in the file. A damaged one counts as empty: it is never a reason to stop the work."""
        try:
            return self._read()
        except (OSError, ValueError) as error:
            logging.warning("Image Studio: %s cannot be read, so the %s that were changed do not count: %s", self.file, self.what, error)
            return {}

    def write(self, key: str, entry: dict) -> dict:
        """Keeps an entry, or drops it when it is empty."""
        with self._lock:
            try:
                kept = self._read()
            except ValueError:
                raise ValueError(f"The file {self.file} of the Image Studio folder is damaged: correct it or delete it, then save again") from None
            kept.pop(key, None)
            if entry:
                kept[key] = entry
            path = shelf.root() / self.file
            path.parent.mkdir(parents=True, exist_ok=True)
            half = path.with_suffix(".part")  # whole or not at all
            half.write_text(json.dumps(kept, ensure_ascii=False, indent=1), "utf-8")
            os.replace(half, path)
        return kept
