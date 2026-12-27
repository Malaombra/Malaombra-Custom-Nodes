"""The LoRA files: which model each one was made for, and how a new one enters the LoRA folder.

The model is read from the list of layers at the beginning of the file. Its name and its folder prove nothing.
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

# family: (name of the model, size of its attention layers, layers that only it has, names of its folder, best first)
FAMILIES = {
    "krea": ("Krea 2", {6144}, r"txt_?fusion|text_fusion|attn_w[qkvo]_|attn_to_gate_|(^|_)(?<!transformer_)blocks_\d+_mlp_(gate|up|down)_",
                 ("krea2", "krea")),
    "qwen": ("Qwen Image 2.1", {4096}, r"img_mlp_(gate_layer|gate_up|proj|out)_", ("qwen21", "qwenimage21")),
    "h3": ("MiniMax H3", {5376, 7168}, r"attn_(qkv|out)_proj_|adaln_proj_|blocks_\d+_mlp_fc[12]_", ("minimax", "minimaxh3", "h3"))}
SHARED = r"transformer_blocks_\d+_attn_to_[qkv]_"  # Krea 2 and Qwen Image 2.1 can both be written so: the size tells them apart
# the flow of a list -> the models that it can have. Which one it has now is in the model nodes.
STAGES = {"generate": ("krea", "qwen"), "edit": ("qwen", "h3"), "character": ("h3",), "video": ("h3",)}
CHOICES = [ANY, *STAGES]

_known: dict[tuple, tuple] = {}  # path and question -> (date and size, answer)


def model_name(family: str) -> str:
    return FAMILIES[family][0]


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
    import folder_paths

    found = []
    for name in folder_paths.get_filename_list(KIND):
        path = folder_paths.get_full_path(KIND, name)
        try:
            found.append({"name": name, "family": read(Path(path)) if path else ""})
        except OSError:
            found.append({"name": name, "family": ""})
    return found


def check(names, wanted):
    import folder_paths

    for name in names:
        path = folder_paths.get_full_path(KIND, name)
        why = refusal(read(Path(path)), wanted) if path else ""
        if why:
            raise ValueError(f"The LoRA '{name}' does not work here. {why}: remove it from the list or switch it off")


def place(model: str) -> Path:
    """The folder for the LoRAs of a model: the one that is already there, under any LoRA folder of ComfyUI, or a new one."""
    import folder_paths

    roots = [Path(root) for root in folder_paths.get_folder_paths(KIND)]
    count = lambda folder: sum(1 for _ in folder.rglob("*.safetensors"))
    if model in FAMILIES:
        wanted = FAMILIES[model][3]
        plain = lambda folder: re.sub(r"[^a-z0-9]", "", folder.name.lower())
        there = [folder for root in roots if root.is_dir() for folder in root.rglob("*") if folder.is_dir() and plain(folder) in wanted]
        if there:
            return min(there, key=lambda folder: (wanted.index(plain(folder)), -count(folder), str(folder)))
    root = max(roots, key=lambda folder: count(folder) if folder.is_dir() else 0)
    return root / model_name(model) if model in FAMILIES else root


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


async def add(chunks, title: str, size: int, model: str) -> dict:
    """Writes a dropped file in the LoRA folder. It gets its name only when it is complete and right for the model."""
    stem = re.sub(r"[^\w .()\[\]+-]+", "", Path(title).name.removesuffix(".safetensors")).strip(" .")[:120] or "LoRA"
    folder = await asyncio.to_thread(place, model)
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
