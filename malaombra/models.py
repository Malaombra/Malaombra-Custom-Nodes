"""The model files of a workflow, loaded when a node needs them.

Krea 2, Qwen Image, MiniMax H3 Image and MiniMax H3 together do not fit in the memory of a normal PC. Only one family is
kept at a time, and only one of the two H3 models. The loaded models belong to the output of the
last model node: when ComfyUI empties its cache they are freed with it.
"""
from __future__ import annotations

import gc
import weakref

from .bridge import run_node

_STORES: "weakref.WeakSet[ModelStore]" = weakref.WeakSet()
_OPEN = weakref.WeakValueDictionary()  # a file that is still open somewhere is not read twice

FAMILIES = {
    "krea": {"unet": "krea_model", "clip": "krea_text", "vae": "krea_vae", "clip_type": "krea2"},
    "qwen": {"unet": "qwen_model", "clip": "qwen_text", "vae": "qwen_vae", "clip_type": "qwen_image"},
    "h3_image": {"unet": "h3_image_model", "clip": "h3_text", "vae": "h3_image_vae", "clip_type": "minimax"},
    "h3": {"clip": "h3_text", "vae": "h3_video_vae", "clip_type": "minimax"},
}


class ModelStore:
    def __init__(self, files: dict):
        self.files = dict(files)
        self.family = None
        self.loaded = {}
        _STORES.add(self)

    def key(self) -> dict:
        return dict(sorted(self.files.items()))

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

    def diffusion(self, family: str, field: str | None = None):
        self.make_room(family)
        field = field or FAMILIES[family]["unet"]
        for slot in [slot for slot in self.loaded if slot.startswith("unet:") and slot != f"unet:{field}"]:
            del self.loaded[slot]  # the other H3 model weighs 21 GB
            self.loaded.pop("patched", None)
            gc.collect()
        return self._once(f"unet:{field}", lambda: run_node(
            "UNETLoader", unet_name=self._file(field), weight_dtype="default")[0])

    def text(self, family: str):
        self.make_room(family)
        spec = FAMILIES[family]
        return self._once(f"clip:{family}", lambda: run_node(
            "CLIPLoader", clip_name=self._file(spec["clip"]), type=spec["clip_type"])[0])

    def vae(self, family: str, field: str | None = None):
        self.make_room(family)
        field = field or FAMILIES[family]["vae"]
        return self._once(f"vae:{field}", lambda: run_node("VAELoader", vae_name=self._file(field))[0])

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
