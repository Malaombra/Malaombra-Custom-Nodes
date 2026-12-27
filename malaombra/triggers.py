"""The trigger words of the LoRAs. They are kept for the file and not for its name, so they stay when it is renamed or moved."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re

from .kept import Kept
from .loras import KIND, MAX_HEADER

LONGEST = 1000  # letters
TAIL = 1 << 16  # bytes from the end of a file: two LoRAs of one training can have the same beginning
_kept = Kept("loras.json", "trigger words", lambda one: isinstance(one.get("words"), str))
_marks: dict[str, tuple] = {}  # path -> (date and size, mark)


def mark(path: Path) -> str:
    """What stays the same when a file changes name or folder. It is read once for each version of the file."""
    stat = path.stat()
    version = stat.st_mtime_ns, stat.st_size
    if _marks.get(str(path), (None,))[0] != version:
        with open(path, "rb") as file:
            start = file.read(8)
            head = file.read(min(int.from_bytes(start, "little"), MAX_HEADER))
            file.seek(max(file.tell(), stat.st_size - TAIL))
            _marks[str(path)] = version, hashlib.sha256(str(stat.st_size).encode() + start + head + file.read()).hexdigest()[:32]
    return _marks[str(path)][1]


def _mark(name: str) -> str:
    import folder_paths

    path = folder_paths.get_full_path(KIND, name)
    try:
        return mark(Path(path)) if path else ""
    except OSError:
        return ""


def split(words: str) -> list[str]:
    """Words, or whole phrases, between commas or lines."""
    return [word for word in (part.strip(" \t.;") for part in re.split(r"[,\n]", words)) if word]


def listing(names) -> dict[str, dict]:
    """name -> { mark, words } of these files."""
    kept = _kept.read()
    marks = {name: _mark(name) for name in names}
    return {name: {"mark": found, "words": kept.get(found, {}).get("words", "")} for name, found in marks.items()}


def save(name, words) -> str:
    """Keeps the trigger words of an installed LoRA, or forgets them when they are empty. Returns them as they were understood."""
    found = _mark(name) if isinstance(name, str) else ""
    if not found:
        raise ValueError("This LoRA is no longer installed")
    if not isinstance(words, str) or len(words) > LONGEST:
        raise ValueError(f"The trigger words have at most {LONGEST} letters")
    text = ", ".join(dict.fromkeys(split(words)))
    _kept.write(found, {"words": text, "name": Path(name).stem} if text else {})  # the name is only for who opens the file
    return text


def of(loras) -> list[str]:
    """The trigger words of the active LoRAs, in order and once: `loras` is what a LoRA List gives."""
    found = listing([name for name, _ in loras or []])
    return list({word.lower(): word for one in found.values() for word in split(one["words"])}.values())


def written(text: str, loras) -> str:
    """The prompt with the trigger words of these LoRAs before it. One that is already in it is not written twice."""
    missing = [word for word in of(loras) if not re.search(rf"(?<!\w){re.escape(word)}(?!\w)", text, re.IGNORECASE)]
    return ", ".join([*missing, text] if text.strip() else missing) if missing else text
