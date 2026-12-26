"""Pictures for the video: from text, from other pictures, cut out, enlarged, joined and approved."""
from __future__ import annotations

from pathlib import Path

import folder_paths
from comfy_api.latest import io

from .malaombra import takes
from .malaombra.bridge import has_node, run_node
from .malaombra.models import apply_loras, release_text
from .malaombra.pictures import SHAPES, board, canvas, crop_square, head_box, parse_colour, plain, resize, subject_box

Models = io.Custom("MALAOMBRA_MODELS")
Loras = io.Custom("MALAOMBRA_LORAS")

CATEGORY = "Malaombra/Images"
AREAS = {"draft (0.5 MP)": 512 * 1024, "normal (1 MP)": 1024 * 1024, "large (2 MP)": 1792 * 1152}
KREA_WEIGHTS = "1.0,1.0,1.0,1.0,1.0,1.0,1.0,2.5,5.0,1.1,4.0,1.0"

TASKS = {
    "character sheet": (
        "Create a character reference sheet of the person in the input image: one wide image with four views of the same person "
        "side by side on a plain light grey studio background. From left to right: full-body front view, full-body left side view, "
        "full-body back view, and a large close-up portrait of the face looking at the camera. Keep the exact face, hair, skin, age "
        "and body type of the input image. The outfit is identical in all four views. Neutral standing pose, relaxed arms, neutral "
        "expression, soft even light. No text, no labels, no other people, no objects."),
    "full body, one view": (
        "Create one full-body studio photograph of the person in the input image, standing upright and facing the camera, arms relaxed, "
        "on a plain light grey background. Keep the exact face, hair, skin, age and body type of the input image. "
        "The whole body from head to feet is visible. Soft even light. No text, no other people, no objects."),
    "face close-up": (
        "Create one close-up studio portrait of the person in the input image: the face looks at the camera and fills the frame from "
        "the collar to the top of the hair, on a plain light grey background. Keep the exact face, hair, skin and age of the input "
        "image. Neutral expression, soft even light. No text, no other people."),
    "place, four angles": (
        "Remove every person from the place in the input image, then create a location reference sheet of that empty place: one wide "
        "image divided in a two by two grid, showing the same empty place from four different camera angles: from the front, from the "
        "left side, from the right side, from the opposite end. Keep the same architecture, windows, furniture, objects, materials, "
        "colors and light in all four views. Eye level. Completely empty of people. No text, no labels."),
    "place, one view": (
        "Remove every person from the place in the input image and show the same empty place in one single wide view. Keep the same "
        "architecture, windows, furniture, objects, materials, colors and light. Eye level. No people, no text."),
    "scene with the input pictures": (
        "Create one single cinematic photograph, not a grid, with the people and the place of the input images. Keep the exact face, "
        "hair and clothes of each person. Only one single view of the place is shown. Realistic scale and contact shadows."),
    "free edit": "",
}


def cut_out(models, image, colour, margin: float, crop: bool):
    """The person over a plain colour. Returns the picture and the outline."""
    import torch

    mask = run_node("RemoveBackground", bg_removal_model=models.background(), image=image[..., :3])[0]
    mask = mask.reshape(image.shape[0], *mask.shape[-2:]).to(image)
    if mask.shape[1:] != image.shape[1:3]:
        mask = torch.nn.functional.interpolate(mask[:, None], size=image.shape[1:3], mode="bilinear")[:, 0]
    background = plain(image.shape[2], image.shape[1], colour).to(image)
    result = image[..., :3] * mask[..., None] + background * (1 - mask[..., None])
    if crop:
        box = subject_box(mask[0])
        if box is None:
            raise ValueError("No person or object was found in the picture")
        left, top, right, bottom = box
        pad = int(max(right - left, bottom - top) * margin)
        left, top = max(0, left - pad), max(0, top - pad)
        right, bottom = min(image.shape[2], right + pad), min(image.shape[1], bottom + pad)
        result, mask = result[:, top:bottom, left:right], mask[:, top:bottom, left:right]
    return result, mask


class TextToImage(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraTextToImage", display_name="Text to Image (Krea 2)", category=CATEGORY,
            description="Invents a person, a place or an object from words. Krea 2 does not read pictures.",
            inputs=[
                Models.Input("models"), Loras.Input("loras", optional=True, tooltip="LoRAs made for Krea 2"),
                io.String.Input("prompt", multiline=True, default=""),
                io.Combo.Input("shape", options=list(SHAPES), default="1:1 square"),
                io.Combo.Input("size", options=list(AREAS), default="normal (1 MP)"),
                io.Int.Input("seed", default=1, min=0, max=0xffffffff, control_after_generate=False),
                io.Int.Input("steps", default=12, min=1, max=60)],
            outputs=[io.Image.Output(display_name="image")])

    @classmethod
    def execute(cls, models, prompt, shape, size, seed, steps, loras=None) -> io.NodeOutput:
        width, height = canvas(shape, AREAS[size])
        latent = run_node("EmptyLatentImage", width=width, height=height, batch_size=1)[0]
        return io.NodeOutput(krea(models, prompt, latent, seed, steps, 1.0, loras))


def krea(models, prompt, latent, seed, steps, denoise, loras):
    clip = models.text("krea")
    words = run_node("CLIPTextEncode", clip=clip, text=prompt)[0]
    empty = run_node("ConditioningZeroOut", conditioning=words)[0]
    if has_node("ConditioningKrea2Rebalance"):
        words = run_node("ConditioningKrea2Rebalance", conditioning=words, preset="custom", multiplier=4.0,
                         per_layer_weights=KREA_WEIGHTS, normalize_taps=False)[0]
    release_text(clip)
    model = apply_loras(models.diffusion("krea"), loras)
    done = run_node("KSampler", model=model, seed=seed, steps=steps, cfg=1.0, sampler_name="euler", scheduler="beta",
                    positive=words, negative=empty, latent_image=latent, denoise=denoise)[0]
    return run_node("VAEDecode", samples=done, vae=models.vae("krea"))[0]


class PictureFromPictures(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraPictureFromPictures", display_name="Picture from Pictures (Qwen 2.1)", category=CATEGORY,
            description="Character sheets, empty places, first frames and free edits, from one or more pictures.",
            inputs=[
                Models.Input("models"), Loras.Input("loras", optional=True, tooltip="LoRAs made for Qwen Image 2.1"),
                io.Autogrow.Input("images", template=io.Autogrow.TemplatePrefix(
                    input=io.Image.Input("image"), prefix="image_", min=1, max=6)),
                io.Combo.Input("task", options=list(TASKS), default="character sheet", tooltip="What to make. The right instructions are added by themselves."),
                io.String.Input("prompt", multiline=True, default="",
                                tooltip="Details to add: clothes that are not visible, light, who stands where. In a free edit, the whole request. The pictures are <image1>, <image2>..."),
                io.Combo.Input("shape", options=list(SHAPES), default="16:9 landscape"),
                io.Combo.Input("size", options=list(AREAS), default="large (2 MP)"),
                io.Int.Input("seed", default=1, min=0, max=0xffffffff, control_after_generate=False),
                io.Boolean.Input("turbo", default=True, label_on="turbo, 6 steps", label_off="full, 30 steps")],
            outputs=[io.Image.Output(display_name="image")])

    @classmethod
    def execute(cls, models, images, task, prompt, shape, size, seed, turbo, loras=None) -> io.NodeOutput:
        text = " ".join(part for part in (TASKS[task], prompt.strip()) if part)
        if not text:
            raise ValueError("Write what to change in the prompt")
        width, height = canvas(shape, AREAS[size])
        clip, vae = models.text("qwen"), models.vae("qwen")
        connected = {name: image[:1] for name, image in images.items() if image is not None}
        positive, negative = run_node("TextEncodeQwenImage21", clip=clip, vae=vae, prompt=text, negative_prompt="",
                                      resolution=1344, images=connected)[:2]
        release_text(clip)
        latent = run_node("EmptyLatentImage", width=width, height=height, batch_size=1)[0]
        model = apply_loras(models.diffusion("qwen"), loras)
        model = run_node("QwenImage21Cache", model=model, device="cpu", dtype="default")[0]
        settings = dict(model=model, seed=seed, positive=positive, negative=negative, latent_image=latent,
                        sampler_name="euler", scheduler="simple", denoise=1.0)
        lora = models.files.get("qwen_turbo")
        if turbo and lora and lora != "none" and has_node("ComicChat Qwen Turbo Sampler"):
            done = run_node("ComicChat Qwen Turbo Sampler", steps=6, cfg=1.0, turbo=True, turbo_lora=lora, **settings)[0]
        else:
            done = run_node("KSampler", steps=30, cfg=4.0, **settings)[0]
        return io.NodeOutput(run_node("VAEDecode", samples=done, vae=vae)[0])


class CutOut(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraCutOut", display_name="Remove Background", category=CATEGORY,
            description="Puts the person on a plain colour, so their background never enters the video.",
            inputs=[
                Models.Input("models"), io.Image.Input("image"),
                io.Boolean.Input("enabled", default=True, tooltip="Off: the picture passes unchanged"),
                io.String.Input("colour", default="#D8D8D8", tooltip="Plain background colour"),
                io.Boolean.Input("crop", default=True, tooltip="Cuts the empty space around the person: more of the picture is used"),
                io.Float.Input("margin", default=0.04, min=0.0, max=0.5, step=0.01)],
            outputs=[io.Image.Output(display_name="image"), io.Mask.Output(display_name="mask")])

    @classmethod
    def execute(cls, models, image, enabled, colour, crop, margin) -> io.NodeOutput:
        if not enabled:
            return io.NodeOutput(image, image.new_ones(image.shape[:3]))
        return io.NodeOutput(*cut_out(models, image, parse_colour(colour), margin, crop))


class FaceCloseUp(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraFaceCloseUp", display_name="Face Close-up", category=CATEGORY,
            description="Cuts the head out of the photo of one person, on a plain background. The face stays the real one: nothing is generated.",
            inputs=[
                Models.Input("models"), io.Image.Input("image", tooltip="A photo of one person, or a portrait"),
                io.Float.Input("zoom", default=1.0, min=0.2, max=4.0, step=0.05, tooltip="Higher is closer to the face"),
                io.Float.Input("move_x", default=0.0, min=-1.0, max=1.0, step=0.02, tooltip="Moves the frame right or left"),
                io.Float.Input("move_y", default=0.0, min=-1.0, max=1.0, step=0.02, tooltip="Moves the frame down or up"),
                io.String.Input("colour", default="#D8D8D8")],
            outputs=[io.Image.Output(display_name="face")])

    @classmethod
    def execute(cls, models, image, zoom, move_x, move_y, colour) -> io.NodeOutput:
        background = parse_colour(colour)
        clean, mask = cut_out(models, image[:1], background, 0, False)
        found = head_box(mask[0].cpu())
        if found is None:
            raise ValueError("No person was found in the picture")
        x, y, side = found
        size = side / zoom
        x += (side - size) / 2 + move_x * side
        y += (side - size) / 2 + move_y * side
        face = crop_square(clean.cpu(), x, y, size, background)
        if face.shape[1] > 1024:
            face = resize(face, 1024, 1024)
        return io.NodeOutput(face)


class ReferenceBoard(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraReferenceBoard", display_name="Join Pictures", category=CATEGORY,
            description="Several pictures in one, never cropped or stretched: two sheets then take one place instead of two.",
            inputs=[
                io.Autogrow.Input("images", template=io.Autogrow.TemplatePrefix(
                    input=io.Image.Input("image", optional=True), prefix="image_", min=1, max=9)),
                io.Combo.Input("layout", options=["auto", "row", "column", "grid"], default="auto"),
                io.Int.Input("max_side", default=2048, min=256, max=8192, step=64),
                io.Int.Input("gap", default=24, min=0, max=256),
                io.String.Input("colour", default="#D8D8D8")],
            outputs=[io.Image.Output(display_name="image")])

    @classmethod
    def execute(cls, images, layout, max_side, gap, colour) -> io.NodeOutput:
        return io.NodeOutput(board([image for image in images.values() if image is not None], layout, parse_colour(colour), gap, max_side))


SEEDVR = {"SeedVR 7B (best)": "7b", "SeedVR 3B (faster)": "3b"}
KREA_DETAIL, RTX = "Krea 2 (invents detail)", "RTX (instant)"


class PictureUpscale(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraPictureUpscale", display_name="Enlarge Picture", category=CATEGORY,
            description="SeedVR rebuilds real detail, Krea 2 invents it, RTX only enlarges.",
            inputs=[
                Models.Input("models"), io.Image.Input("image"),
                io.Combo.Input("method", options=[*SEEDVR, KREA_DETAIL, RTX], default="SeedVR 7B (best)"),
                io.Int.Input("short_side", default=1536, min=256, max=4096, step=64, tooltip="Short side of the result"),
                io.String.Input("prompt", default="Detailed photograph, natural skin and fabric texture, sharp focus.", multiline=True, tooltip="Only for Krea 2"),
                io.Float.Input("strength", default=0.25, min=0.05, max=0.8, step=0.05, tooltip="Only for Krea 2: how much it redraws"),
                io.Int.Input("seed", default=1, min=0, max=0xffffffff, control_after_generate=False)],
            outputs=[io.Image.Output(display_name="image")])

    @classmethod
    def execute(cls, models, image, method, short_side, prompt, strength, seed) -> io.NodeOutput:
        image = image[:1, ..., :3]
        height, width = image.shape[1:3]
        scale = short_side / min(width, height)
        size = [max(16, round(value * scale / 16) * 16) for value in (width, height)]
        if method in SEEDVR:
            files = [name for name in folder_paths.get_filename_list("seedvr2") if SEEDVR[method] in name.lower()]
            if not files or not has_node("SeedVR2VideoUpscaler"):
                raise RuntimeError(f"{method} is not installed")
            models.make_room("seedvr")
            dit = run_node("SeedVR2LoadDiTModel", model=files[0], device="cuda:0", offload_device="cpu")[0]
            vae = run_node("SeedVR2LoadVAEModel", model="ema_vae_fp16.safetensors", device="cuda:0", offload_device="cpu",
                           encode_tiled=True, decode_tiled=True)[0]
            import comfy.model_management

            comfy.model_management.unload_all_models()
            return io.NodeOutput(run_node(
                "SeedVR2VideoUpscaler", image=image, dit=dit, vae=vae, seed=seed, resolution=short_side,
                max_resolution=0, batch_size=1, uniform_batch_size=False, color_correction="lab")[0])
        if method == RTX:
            from contextlib import ExitStack

            with ExitStack() as stack:
                return io.NodeOutput(takes.enlarger(stack, *size)(image[0]).cpu()[None])
        large = resize(image, *size)
        latent = run_node("VAEEncode", pixels=large, vae=models.vae("krea"))[0]
        return io.NodeOutput(krea(models, prompt, latent, seed, max(4, round(12 * strength) + 2), strength, None))


class ApprovedPicture(io.ComfyNode):
    """The result of a stage. Once locked it no longer depends on what comes before it."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraApprovedPicture", display_name="Approved Picture", category=CATEGORY, is_output_node=True,
            description="Shows a picture and passes it on. Lock it when you like it: it is kept as it is, also after a restart, and the nodes before it no longer run.",
            inputs=[
                io.Image.Input("image", optional=True, lazy=True),
                io.Boolean.Input("locked", default=False, label_on="locked", label_off="follows the nodes before it"),
                io.String.Input("file", default="", advanced=True, tooltip="Kept picture, in ComfyUI's input folder. The Lock button fills it.")],
            outputs=[io.Image.Output(display_name="image")])

    @classmethod
    def check_lazy_status(cls, locked, file, image=None):
        return [] if locked and file else ["image"] if image is None else []

    @classmethod
    def validate_inputs(cls, locked, file):
        if locked and file and not folder_paths.exists_annotated_filepath(file):
            return f"The kept picture '{file}' is no longer in the input folder: unlock this node"
        return True

    @classmethod
    def execute(cls, locked, file, image=None) -> io.NodeOutput:
        if locked and file:
            path = Path(folder_paths.get_annotated_filepath(file))
            kept = {"filename": path.name, "subfolder": file.replace("\\", "/").rpartition("/")[0], "type": "input"}
            return io.NodeOutput(takes.load_frame(path), ui={"malaombra_picture": [kept]})
        if image is None:
            raise ValueError("Connect a picture, or lock one")
        # rounded as the kept file will be: locking a picture never changes what follows it
        image = image[:1, ..., :3].clamp(0, 1).mul(255).round().div(255)
        path = takes.folder() / f"picture-{takes.fingerprint(image)}.png"
        if not path.exists():
            takes.save_frame(path, image[0])
        return io.NodeOutput(image, ui={"malaombra_picture": [{**takes.preview(path), "width": image.shape[2], "height": image.shape[1]}]})


NODE_CLASS_MAPPINGS = {node.define_schema().node_id: node for node in (
    TextToImage, PictureFromPictures, CutOut, FaceCloseUp, ReferenceBoard, PictureUpscale, ApprovedPicture)}
NODE_DISPLAY_NAME_MAPPINGS = {name: node.define_schema().display_name for name, node in NODE_CLASS_MAPPINGS.items()}
