"""The LoRA files: which model each one was made for, and how a new one enters the LoRA folder.

The folder has a level for what a LoRA is for (image, edit, video) and then one for its model: `edit/Qwen 2.1`. The model is
read from the list of layers at the beginning of the file, the name and the folder of the model prove nothing. Only pictures
and video of MiniMax H3 have the same layers: there the first level tells them apart.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path
import re

KIND = "loras"
ANY = "any model"
MAX_HEADER = 64 * 1024 * 1024
OTHER = "other"  # it is a LoRA, but of a model that no flow uses

# family: (name of the model, size of its attention layers, layers that only it has, names of its folder without spaces and signs, best first)
FAMILIES = {
    "krea": ("Krea 2", {6144}, r"txt_?fusion|text_fusion|attn_w[qkvo]_|attn_to_gate_|(^|_)(?<!transformer_)blocks_\d+_mlp_(gate|up|down)_",
                 ("krea2", "krea")),
    "qwen": ("Qwen Image 2.1", {4096}, r"img_mlp_(gate_layer|gate_up|proj|out)_", ("qwen21", "qwenimage21")),
    "h3": ("MiniMax H3", {5376, 7168}, r"attn_(qkv|out)_proj_|adaln_proj_|blocks_\d+_mlp_fc[12]_", ("minimax", "minimaxh3", "h3"))}
SHARED = r"transformer_blocks_\d+_attn_to_[qkv]_"  # Krea 2 and Qwen Image 2.1 can both be written so: the size tells them apart
# the flow of a list -> the models that it can have. Which one it has now is in the model nodes.
STAGES = {"generate": ("krea", "qwen"), "edit": ("qwen", "h3"), "detailer": ("krea",), "video": ("h3",)}
CHOICES = [ANY, *STAGES]
TYPES = {"generate": "image", "edit": "edit", "detailer": "image", "video": "video"}  # the flow of a list -> the first level of its folder
PICTURES = {"h3": ("MiniMax H3 Image", ("minimaxh3image", "h3image"))}  # the models that have another name when they make pictures

_known: dict[tuple, tuple] = {}  # path and question -> (date and size, answer)


class LoraList(list):
    """The active LoRAs of a list node, as (name, strength). EDIT may work with one model and CHARACTER with another: `others` has the lists of the other models."""

    def __init__(self, chosen=(), others=None):
        super().__init__(chosen)
        self.others = dict(others or {})  # family -> its rows, as the panel writes them


def read_loras(rows: str, installed: list) -> list[tuple[str, float]]:
    """The active LoRAs of a list, in order. A file that is gone is an error: the result would silently change."""
    chosen = [(str(row["name"]), float(row.get("strength", 1.0))) for row in json.loads(rows or "[]")
              if row.get("name") and row.get("enabled", True) and float(row.get("strength", 1.0))]
    gone = next((name for name, _ in chosen if name not in installed), None)
    if gone:
        raise ValueError(f"The LoRA '{gone}' is no longer installed: switch it off in its list")
    return chosen


def for_model(chosen, wanted: str) -> list[tuple[str, float]]:
    """The LoRAs of a list that are for this model. One made for another model is an error."""
    import folder_paths

    others = getattr(chosen, "others", {})
    found = read_loras(json.dumps(others[wanted]), folder_paths.get_filename_list(KIND)) if wanted in others else list(chosen or [])
    check([name for name, _ in found], [wanted])
    return found


def joined(more, chosen, others: dict) -> LoraList:
    """A list after another one, for every model. The other one may be of a flow with other models: then what it has for them is in its active rows."""
    first = getattr(more, "others", {})

    def rows(model):
        if model in first:
            return first[model]
        return [{"name": name, "strength": strength, "enabled": True} for name, strength in more or [] if fits(name, model)]

    return LoraList([*(more or []), *chosen], {model: [*rows(model), *others.get(model, [])] for model in {**first, **others}})


def model_name(family: str, stage: str = "") -> str:
    return PICTURES[family][0] if family in PICTURES and stage in TYPES and stage != "video" else FAMILIES[family][0]


def kind(name: str) -> str:
    """What the folder of an installed file says it is for: image, edit, video, or nothing."""
    first = re.split(r"[\\/]", name)[0].lower()
    return first if first in TYPES.values() and first != name.lower() else ""


def parse(data: bytes) -> dict:
    """The list of layers, from the first bytes of a safetensors file."""
    try:
        length = int.from_bytes(data[:8], "little")
        if not 2 <= length <= min(MAX_HEADER, len(data) - 8):
            raise ValueError
        layers = json.loads(data[8:8 + length])
        return {name: about["shape"] for name, about in layers.items() if name != "__metadata__"}
    except (ValueError, TypeError, KeyError, AttributeError) as error:
        raise ValueError("This is not a complete safetensors file") from error


def family(layers: dict) -> str:
    """The model a LoRA was made for, OTHER, or nothing when its layers do not say it."""
    if not any(re.search(r"lora|lokr_|hada_|\.diff|oft_|\.glora", name) for name in layers):
        raise ValueError("This file is not a LoRA")
    names = {re.sub(r"[./]", "_", name): shape for name, shape in layers.items()}
    text = "\n".join(names)
    widths = {shape[1] for name, shape in names.items() if len(shape) == 2 and re.search(r"(lora_A|lora_down)(_|$)", name)
              and re.search(r"blocks_\d+_attn_", name) and not re.search(r"txt_?fusion|text_fusion|refiner", name)}
    marks = [family for family, (_, _, own, _) in FAMILIES.items() if re.search(own, text, re.MULTILINE)]
    if widths:
        fitting = [family for family, (_, sizes, _, _) in FAMILIES.items() if widths <= sizes]
        return next((family for family in fitting if family in marks or family != "h3" and re.search(SHARED, text)), OTHER)
    if len(marks) == 1:
        return marks[0]
    return "" if marks or re.search(SHARED, text) else OTHER


def read(path: Path, question=family) -> str:
    """What the layers of an installed file say, by default its family. It is read once for each version of the file."""
    stat = path.stat()
    key, version = (str(path), question), (stat.st_mtime_ns, stat.st_size)
    if _known.get(key, (None,))[0] != version:
        try:
            with open(path, "rb") as file:
                start = file.read(8)
                found = question(parse(start + file.read(min(int.from_bytes(start, "little"), MAX_HEADER))))
        except ValueError:
            found = ""  # an older kind of file: nothing can be said
        _known[key] = (version, found)
    return _known[key][1]


def refusal(found: str, wanted) -> str:
    """Why a LoRA cannot be used with these models. Empty when it can, or when nobody can tell."""
    if not wanted or found in ("", *wanted):
        return ""
    made = f"It was made for {model_name(found)}" if found in FAMILIES else "It was made for another model"
    return f"{made}, and this list is for {' or '.join(map(model_name, wanted))}"


def listing() -> list[dict]:
    """Every installed LoRA: its model, what its folder says it is for, and its trigger words."""
    import folder_paths
    from . import triggers

    names, found = folder_paths.get_filename_list(KIND), []
    about = triggers.listing(names)
    for name in names:
        path = folder_paths.get_full_path(KIND, name)
        try:
            made_for = read(Path(path)) if path else ""
        except OSError:
            made_for = ""
        found.append({"name": name, "family": made_for, "type": kind(name), **about[name]})
    return found


def check(names, wanted):
    import folder_paths

    for name in names:
        path = folder_paths.get_full_path(KIND, name)
        why = refusal(read(Path(path)), wanted) if path else ""
        if why:
            raise ValueError(f"The LoRA '{name}' does not work here. {why}: switch it off")


def fits(name: str, model: str) -> bool:
    try:
        check([name], [model])
        return True
    except ValueError:
        return False


def place(model: str, stage: str) -> Path:
    """The folder for the LoRAs of a model in a flow, such as `edit/Qwen 2.1`: the one that is already there, or a new one."""
    import folder_paths

    roots = [Path(root) for root in folder_paths.get_folder_paths(KIND)]
    count = lambda folder: sum(1 for _ in folder.rglob("*.safetensors")) if folder.is_dir() else 0
    plain = lambda folder: re.sub(r"[^a-z0-9]", "", folder.name.lower())
    root = max(roots, key=count)
    if stage not in TYPES:
        return root
    levels = [folder for one in roots if one.is_dir() for folder in one.iterdir() if folder.is_dir()]
    first = next((folder for folder in levels if folder.name.lower() == TYPES[stage]), root / TYPES[stage])
    if model not in FAMILIES:
        return first
    named = model_name(model, stage), PICTURES[model][1] if model in PICTURES and stage != "video" else FAMILIES[model][3]
    of_model = lambda folder: [inside for inside in folder.rglob("*") if inside.is_dir() and plain(inside) in named[1]] if folder.is_dir() else []
    there = of_model(first)
    if there:
        return min(there, key=lambda folder: (named[1].index(plain(folder)), -count(folder), str(folder)))
    # a new folder takes the name that this model has under the other types
    others = [inside for folder in levels if folder.name.lower() in TYPES.values() for inside in of_model(folder)]
    return first / (min(others, key=lambda folder: (named[1].index(plain(folder)), str(folder))).name if others else named[0])


def installed_name(path: Path) -> str:
    """The name ComfyUI uses in its lists."""
    import folder_paths

    root = next(Path(root) for root in folder_paths.get_folder_paths(KIND) if path.is_relative_to(root))
    return str(path.relative_to(root))


def twin(size: int, digest: bytes) -> Path | None:
    """The same file, already installed under any name."""
    import folder_paths

    for name in folder_paths.get_filename_list(KIND):
        path = Path(folder_paths.get_full_path(KIND, name) or "")
        if path.is_file() and path.stat().st_size == size:
            with open(path, "rb") as file:
                if hashlib.file_digest(file, "sha256").digest() == digest:
                    return path
    return None


def look(data: bytes, model: str) -> str:
    """Refuses a file from its first bytes, before gigabytes are copied. Returns its family."""
    found = family(parse(data))
    why = refusal(found, [model] if model in FAMILIES else ())
    if why:
        raise ValueError(why)
    return found


async def add(chunks, title: str, size: int, model: str, stage: str) -> dict:
    """Writes a dropped file in the LoRA folder. It gets its name only when it is complete and right for the model."""
    stem = re.sub(r"[^\w .()\[\]+-]+", "", Path(title).name.removesuffix(".safetensors")).strip(" .")[:120] or "LoRA"
    folder = await asyncio.to_thread(place, model, stage)
    folder.mkdir(parents=True, exist_ok=True)
    part = folder / f"{stem}.{os.urandom(4).hex()}.part"
    digest = hashlib.sha256()

    def write(file, chunk):
        file.write(chunk)
        digest.update(chunk)

    def finish() -> dict:
        with open(part, "rb") as file:
            start = file.read(8)
            found = look(start + file.read(min(int.from_bytes(start, "little"), MAX_HEADER)), model)
        same = twin(size, digest.digest())
        if same:
            return {"name": installed_name(same), "family": found, "already": True}
        path, number = folder / f"{stem}.safetensors", 2
        while path.exists():
            path, number = folder / f"{stem} ({number}).safetensors", number + 1
        os.rename(part, path)
        return {"name": installed_name(path), "family": found, "already": False}

    try:
        with open(part, "xb") as file:
            async for chunk in chunks:
                await asyncio.to_thread(write, file, chunk)
        if part.stat().st_size != size:
            raise ValueError("The copy stopped before the end: drop the file again")
        return await asyncio.to_thread(finish)
    finally:
        part.unlink(missing_ok=True)
