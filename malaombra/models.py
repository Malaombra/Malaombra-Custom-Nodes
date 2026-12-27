"""The model files of a workflow, loaded when a node needs them.

Krea 2, Qwen Image, MiniMax H3 Image and MiniMax H3 together do not fit in the memory of a normal PC. Only one family is
kept at a time, and only one of the two H3 models. The loaded models belong to the output of the
last model node: when ComfyUI empties its cache they are freed with it.
"""
from __future__ import annotations

import gc
import hashlib
from pathlib import Path
import re
import weakref

from . import loras
from .bridge import run_node

_STORES: "weakref.WeakSet[ModelStore]" = weakref.WeakSet()
_OPEN = weakref.WeakValueDictionary()  # a file that is still open somewhere is not read twice

# flow -> the fields of its files. For the pictures the main model says the family, and the other files have to follow it.
FLOWS = {
    "generate": {"unet": "krea_model", "clip": "krea_text", "vae": "krea_vae"},
    "edit": {"unet": "edit_model", "clip": "edit_text", "vae": "edit_vae"},
    "character": {"unet": "character_model", "clip": "character_text", "vae": "character_vae"},
    "detailer": {"unet": "detailer_model", "clip": "detailer_text", "vae": "detailer_vae"},
    "h3": {"clip": "h3_text", "vae": "h3_video_vae"},
}
CLIP_TYPES = {"krea": "krea2", "qwen": "qwen_image", "h3_image": "minimax", "h3": "minimax"}
LORAS = {"krea": "krea", "qwen": "qwen", "h3_image": "h3", "h3": "h3"}  # family -> the family of its LoRAs, in loras.py


# The folders of ComfyUI that the model nodes read, and that their folder buttons may open.
FOLDERS = ("diffusion_models", "text_encoders", "vae", "loras", "latent_upscale_models", "background_removal")

# GENERATE and EDIT work with two models each, and the file chosen says which. The layers of a main model tell it, whatever
# the name of the file: family -> layers it has, layers it has not. They are the ones that ComfyUI looks for.
_LAYERS = {
    "krea": ({"txtfusion.projector.weight"}, set()),
    "qwen": ({"txt_in.text_norm.weight", "modulation.1.weight", "transformer_blocks.0.attn.norm_q.weight", "img_in.weight", "proj_out.weight"}, set()),
    "h3_image": ({"video_patch_proj.weight", "condition_proj.weight"}, {"audio_patch_proj.weight"})}
# For the other files, and for a main model that cannot be read: field -> family -> what the names of its files contain.
_QWEN, _QWEN_TEXT = r"qwen.?image.?2[._-]?1(?!\d)", r"qwen3.?vl.?8b"
_KREA, _KREA_TEXT, _KREA_VAE = r"krea.?2", r"qwen3.?vl.?4b", r"qwen.?image.?vae"
_EDITORS = {"qwen": _QWEN, "h3_image": r"h3.?image"}
FILES = {
    "krea_model": {"krea": _KREA, "qwen": _QWEN}, "krea_text": {"krea": _KREA_TEXT, "qwen": _QWEN_TEXT}, "krea_vae": {"krea": _KREA_VAE, "qwen": _QWEN},
    "detailer_model": {"krea": _KREA}, "detailer_text": {"krea": _KREA_TEXT}, "detailer_vae": {"krea": _KREA_VAE},
    "edit_model": _EDITORS, "edit_text": {"qwen": _QWEN_TEXT, "h3_image": r"minimax.?h3"}, "edit_vae": _EDITORS,
    "character_model": {"h3_image": _EDITORS["h3_image"]}, "character_text": {"h3_image": r"minimax.?h3"}, "character_vae": {"h3_image": _EDITORS["h3_image"]}}
_MAIN = {fields["unet"] for fields in FLOWS.values() if "unet" in fields}


def _made_for(layers: dict) -> str:
    names = {re.sub(r"^(model\.)?(diffusion_model|model|net)\.", "", name) for name in layers}
    return next((family for family, (has, has_not) in _LAYERS.items() if has <= names and not has_not & names), "")


def file_family(field: str, name: str | None) -> str | None:
    """The model that a file of a picture flow belongs to, or None. The fields offer only the files that have one."""
    if field in _MAIN and name:
        import folder_paths

        path = folder_paths.get_full_path("diffusion_models", name)
        try:
            if path and (family := loras.read(Path(path), _made_for)):
                return family if family in FILES[field] else None
        except OSError:
            pass  # it is being copied now: the name is all there is
    return next((family for family, words in FILES[field].items() if re.search(words, name or "", re.IGNORECASE)), None)


def place(kind: str, name: str | None = None) -> tuple[Path, Path | None]:
    """The folder of a model file, and the file. Without a file, the folder of its kind that holds the most."""
    import folder_paths

    if kind not in FOLDERS:
        raise ValueError("Not a folder of the model nodes")
    if name and name in folder_paths.get_filename_list(kind) and (path := folder_paths.get_full_path(kind, name)):
        return Path(path).parent, Path(path)
    count = lambda folder: sum(1 for file in folder.rglob("*") if file.suffix in folder_paths.supported_pt_extensions) if folder.is_dir() else -1
    return max(map(Path, folder_paths.get_folder_paths(kind)), key=count), None


def stamp() -> str:
    """It changes when a model file is added, removed or replaced: the panel reads the lists again."""
    import folder_paths

    found = []
    for kind in FOLDERS:
        for name in folder_paths.get_filename_list(kind):
            try:
                about = Path(folder_paths.get_full_path(kind, name) or "").stat()
                found.append((kind, name, about.st_mtime_ns, about.st_size))
            except OSError:
                found.append((kind, name))
    return hashlib.sha256(repr(found).encode()).hexdigest()[:16]


class ModelStore:
    def __init__(self, files: dict):
        self.files = dict(files)
        self.family = None
        self.loaded = {}
        _STORES.add(self)

    def key(self) -> dict:
        return dict(sorted(self.files.items()))

    def flow_family(self, flow: str) -> str:
        """The family that a flow uses: for the pictures the main model decides it."""
        fields = FLOWS[flow]
        if "unet" not in fields:
            return flow
        family = file_family(fields["unet"], self.files.get(fields["unet"]))
        if family is None:
            raise ValueError(f"Choose the model of {flow.upper()} in 'Main Models', field '{flow.capitalize()}'")
        for part, kind in (("clip", "text encoder"), ("vae", "VAE")):
            if file_family(fields[part], self.files.get(fields[part])) != family:
                raise ValueError(f"The {kind} chosen for '{flow.capitalize()}' does not go with its main model: choose the one of the same model")
        return family

    def make_room(self, family: str):
        """Frees every other family, of this and of other workflows, before loading this one."""
        released = False
        for store in list(_STORES):
            if store.loaded and (store is not self or store.family != family):
                store.loaded.clear()
                store.family = None
                released = True
        self.family = family
        if released:
            import comfy.model_management

            gc.collect()
            comfy.model_management.cleanup_models_gc()
            comfy.model_management.soft_empty_cache()

    def _once(self, slot: str, build):
        if slot not in self.loaded:
            key = (slot, *sorted(self.files.items()))
            opened = _OPEN.get(key)
            if opened is None:
                opened = _OPEN[key] = build()
            self.loaded[slot] = opened
        return self.loaded[slot]

    def _file(self, field: str) -> str:
        name = self.files.get(field)
        if not name or name == "none":
            raise ValueError(f"No file is chosen for '{field}': look in the model nodes")
        return name

    def _only(self, kind: str, name: str, build):
        """One file of a kind at a time: another H3 model weighs 21 GB. The same file in two flows is opened once."""
        for slot in [slot for slot in self.loaded if slot.startswith(f"{kind}:") and slot != f"{kind}:{name}"]:
            del self.loaded[slot]
            if kind == "unet":
                self.loaded.pop("patched", None)
            gc.collect()
        return self._once(f"{kind}:{name}", build)

    def diffusion(self, flow: str, field: str | None = None):
        self.make_room(self.flow_family(flow))
        name = self._file(field or FLOWS[flow]["unet"])
        return self._only("unet", name, lambda: run_node("UNETLoader", unet_name=name, weight_dtype="default")[0])

    def text(self, flow: str):
        family = self.flow_family(flow)
        self.make_room(family)
        name = self._file(FLOWS[flow]["clip"])
        return self._only("clip", name, lambda: run_node("CLIPLoader", clip_name=name, type=CLIP_TYPES[family])[0])

    def vae(self, flow: str, field: str | None = None):
        self.make_room(self.flow_family(flow))
        name = self._file(field or FLOWS[flow]["vae"])
        return self._once(f"vae:{name}", lambda: run_node("VAELoader", vae_name=name)[0])

    def latent_upscaler(self):
        return self._once("upscaler", lambda: run_node(
            "LatentUpscaleModelLoader", model_name=self._file("h3_latent_upscaler"))[0])

    def background(self):
        # Small, and used between steps of every family: it stays out of the family rule.
        if getattr(self, "_background", None) is None:
            self._background = run_node(
                "LoadBackgroundRemovalModel", bg_removal_name=self._file("background_removal"))[0]
        return self._background

    def patched(self, key, build):
        """The last patched model: LoRAs are read from disk again only when they change."""
        current = self.loaded.get("patched")
        if current is None or current[0] != key:
            self.loaded.pop("patched", None)
            current = self.loaded["patched"] = (key, build())
        return current[1]


def release_video_memory():
    """Empties the video memory between two heavy phases: what is needed next is loaded again from the RAM."""
    import comfy.model_management as management

    management.unload_all_models()
    gc.collect()
    management.soft_empty_cache()


def release_text(clip):
    """Moves the text encoder out of the video memory before a long sampling."""
    import comfy.model_management as management

    patcher = getattr(clip, "patcher", None)
    unload = getattr(management, "unload_model_and_clones", None)
    if patcher is not None and callable(unload):
        unload(patcher)


def apply_loras(model, loras):
    """Ordinary LoRAs, in order."""
    for name, strength in loras or []:
        model = run_node("LoraLoaderModelOnly", model=model, lora_name=name, strength_model=strength)[0]
    return model
