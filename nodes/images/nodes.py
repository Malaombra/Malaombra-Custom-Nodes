"""The Image Studio and the steps of the flows it starts: make, edit, join, enlarge, remove the background. Those of the second pass are in nodes/detailer.

The flows are subgraphs of the workflow. Only what ComfyUI has no node for is here; every other step is a core node.
"""
from __future__ import annotations

import json
import math
import re

import folder_paths
import torch
from comfy_api.latest import io
from comfy_execution.graph_utils import ExecutionBlocker

from .malaombra import area, character as person, faces, library, people, presets, shelf, takes, telegram, triggers
from .malaombra.bridge import run_node
from .malaombra import loras as lora_files
from .malaombra.models import FILES, FLOWS, LORAS, apply_loras
from .malaombra.pictures import SHAPES, board, canvas, cover, crop_square, head_box, parse_colour, place, plain, resize, subject_box, within

Models = io.Custom("MALAOMBRA_MODELS")
Loras = io.Custom("MALAOMBRA_LORAS")
Pictures = io.Custom("MALAOMBRA_PICTURES")
BackgroundRemoval = io.Custom("BACKGROUND_REMOVAL")
Seedvr = io.Custom("SEEDVR2_DIT")
WayBack = io.Custom("MALAOMBRA_WAY_BACK")
Person = io.Custom("MALAOMBRA_PERSON")

CATEGORY = "Malaombra/Images"
STEPS = f"{CATEGORY}/Steps"
SIZES = [f"{pixels} px" for pixels in (1024, 1280, 1536, 1920, 2048)]
AUTO, CUSTOM = "automatic", "width × height"

FREE = "none"
# Letter by letter the sentences that the BFS LoRAs were trained with. <image1> is always the base, <image2> the person to put in.
SWAPS = {
    "head swap": (
        "head_swap: start with <image1> as the base image, keeping its lighting, environment, and background. remove the head from "
        "<image1> completely and replace it with the head from <image2>, strictly preserving the hair, eye color, nose structure from "
        "<image2>. copy the direction of the eye, head rotation, micro expressions from <image1>, high quality, sharp details, 4k"),
    "body swap": (
        "body_swap: start with <image1> as the base image, keeping its lighting, environment, and background. replace the body from "
        "<image1> with the body from <image2>, strictly preserving pose, background, lightning and structure from <image2>. copy the "
        "pose, direction of the eye, head rotation, micro expressions from <image1>"),
}
TASKS = {
    FREE: "",
    **SWAPS,
    **{preset: person.SHEETS[group].text for preset, group in person.PRESETS.items()},
    "all views in one picture": (
        "Create a character reference sheet of the person in <pictures>: one wide image with four views of the same person "
        "side by side on a plain light grey studio background. From left to right: full-body front view, full-body left side view, "
        "full-body back view, and a large close-up portrait of the face looking at the camera. Keep the exact face, hair, skin, age "
        "and body type of <pictures>. The outfit is identical in all four views. Neutral standing pose, relaxed arms, neutral "
        "expression, soft even light. No text, no labels, no other people, no objects."),
    "full body, one view": (
        "Create one full-body studio photograph of the person in <pictures>, standing upright and facing the camera, arms relaxed, "
        "on a plain light grey background. Keep the exact face, hair, skin, age and body type of <pictures>. "
        "The whole body from head to feet is visible. Soft even light. No text, no other people, no objects."),
    "face close-up": (
        "Create one close-up studio portrait of the person in <pictures>: the face looks at the camera and fills the frame from "
        "the collar to the top of the hair, on a plain light grey background. Keep the exact face, hair, skin and age of <pictures>. "
        "The person wears the same clothes as in <image1>, and the same glasses if there are any. Neutral expression, soft even light. No text, no other people."),
    "place, four angles": (
        "Remove every person from the place in <pictures>, then create a location reference sheet of that empty place: one wide "
        "image divided in a two by two grid, showing the same empty place from four different camera angles: from the front, from the "
        "left side, from the right side, from the opposite end. Keep the same architecture, windows, furniture, objects, materials, "
        "colors and light in all four views. Eye level. Completely empty of people. No text, no labels."),
    "place, one view": (
        "Remove every person from the place in <pictures> and show the same empty place in one single wide view. Keep the same "
        "architecture, windows, furniture, objects, materials, colors and light. Eye level. No people, no text."),
    "scene with the input pictures": (
        "Create one single cinematic photograph, not a grid, with the people and the place of the input images. Keep the exact face, "
        "hair and clothes of each person. Only one single view of the place is shown. Realistic scale and contact shadows."),
}
# MiniMax H3 Image was taught to read who is who, what stays and what changes, not orders. It knows nothing of those LoRAs
SUBJECT = re.compile(r"<Subject\s*1>", re.IGNORECASE)
H3_TASKS = {
    **TASKS,
    "head swap": (
        "The head of the person in <image2>, with the face, the hair and the skin, is <Subject 1>. The person in <image1>, with the body, "
        "the clothes, the pose and the expression, is <Subject 2>. The place, the light and the framing of <image1> are <Subject 3>. "
        "The target image is a real photograph that shows <Subject 2> in <Subject 3> with the head of <Subject 1>. "
        "<Subject 1> is transferred to <Subject 2>; the identity, facial features, hair, skin and age of <Subject 1> remain. "
        "<Subject 2> is partially preserved; the body, the clothes, the pose, the gaze and the expression remain, while the head changes. "
        "<Subject 3> is fully preserved. The face and the hair of the person who was in <image1> are gone: in their place are the face and "
        "the hair of <Subject 1>, turned the same way, with a natural size on the body, lit by the light of <Subject 3>."),
    "body swap": (
        "The person in <image2>, with the face, the hair, the skin, the body build and the clothes, is <Subject 1>. The pose of the person in "
        "<image1>, with the arms, the hands, what the hands hold, the direction of the head and the gaze, is <Subject 2>. "
        "The place, the light, the camera angle and the framing of <image1> are <Subject 3>. "
        "The target image is the photograph <image1> with another person in it: <Subject 1> in <Subject 3>, in the pose of <Subject 2>. "
        "<Subject 1> is partially preserved; the identity, facial features, hair, skin, age, body build and clothes remain, while the pose of "
        "<image2> is replaced by <Subject 2>. <Subject 2> is fully preserved. <Subject 3> is fully preserved. "
        "<Subject 1> wears the same clothes as in <image2>, with their colours and their print; the clothes that were in <image1> are gone. "
        "The arms and the hands of <Subject 1> are where the arms and the hands are in <image1> and hold the same thing."),
}
TASK_TEXTS = {"qwen": TASKS, "h3_image": H3_TASKS}  # model -> its texts
WIDE, TALL, NEW_PHOTO = "16:9 landscape", "9:16 portrait", "3:4 portrait"
# with the automatic shape these make a picture of another kind; the others keep the size of the base picture
TASK_SHAPES = {"all views in one picture": WIDE, "full body, one view": TALL, "place, four angles": WIDE, "place, one view": WIDE, "scene with the input pictures": WIDE}
TASK_SHEETS = {preset: {"group": group, "width": sheet.width, "height": sheet.height, "faces": sheet.faces, "views": list(sheet.views)}
               for preset, group in person.PRESETS.items() for sheet in [person.SHEETS[group]]}  # what the panel needs to know about them
PRESET_START = 40  # letters: a prompt that begins like a preset still is that preset, also when the rest was changed

MOST_PICTURES = 6
NO_BASE = "none: a new picture"
BASES = [*(str(number) for number in range(1, MOST_PICTURES + 1)), NO_BASE]
DENOISE_HELP = ("How much of the base picture is made again. 1: all of it, as the prompt asks. Lower: the result starts from the picture and stays "
                "closer to it. A new picture starts from the first one")
BASE_HELP = ("With several pictures: the number of the one to edit. The result has its size, and the model is told to change that one and to take "
             "from the others only what you ask")


class Chosen(list):
    """The pictures that a button sent, with what else it asked: the view of a sheet to make, or what each picture gives to a new photo, or the text it was made from."""

    def __init__(self, pictures, sheet=None, roles=(), prompt=""):
        super().__init__(pictures)
        self.sheet, self.roles, self.prompt = sheet, list(roles), prompt
        self.start = None  # what a new picture starts from with less denoise, when it is not the first one as it is


def base_of(count: int, base: str):
    """The place of the base picture among `count`, or None. A picture alone is always the base; a number too high means the first."""
    if count < 2:
        return 0
    if base == NO_BASE:
        return None
    return int(base) - 1 if int(base) <= count else 0


def order_of(count: int, base) -> list:
    """The base picture goes first: for the models it is the one to edit. The others keep their order."""
    return list(range(count)) if base is None else [base, *(place for place in range(count) if place != base)]


def named(text: str, count: int) -> str:
    """<pictures> in the text of a preset is all of them: the more there are of one person or place, the more the model has to know that they go together."""
    names = person.listed([f"<image{number}>" for number in range(1, count + 1)]) if count > 1 else "the input image"
    return re.sub(r"<pictures>", names, text, flags=re.IGNORECASE)


def for_the_model(text: str, order: list) -> str:
    """The names <image1>, <image2>... of the selection, with the numbers of the order in which the model sees the pictures."""
    def renamed(found):
        place = int(found[1]) - 1
        return f"<image{order.index(place) + 1}>" if place in order else found[0]
    return re.sub(r"<image\s*(\d+)>", renamed, text, flags=re.IGNORECASE)


def work_size(width: int, height: int) -> tuple[int, int]:
    """A size where the models work well, with the shape of a picture: at least one megapixel, at most 2048 pixels on the long side.

    Both models read pictures in steps of 32 pixels: with the same steps the result does not shift.
    """
    scale = min(max(1.0, math.sqrt(1024 * 1024 / (width * height))), 2048 / max(width, height))
    return tuple(max(256, int(side * scale / 32 + 0.5) * 32) for side in (width, height))


def picture_size(shape, size, width, height) -> tuple[int, int]:
    if shape == CUSTOM:
        return width // 16 * 16, height // 16 * 16
    a, b = SHAPES[shape]
    long = int(size.split()[0])  # the panel shows the same numbers: keep the two alike
    short = max(256, int(long * min(a, b) / max(a, b) / 16 + 0.5) * 16)
    return (long, short) if a >= b else (short, long)


def own_colour(image, mask):
    """The colour of the subject alone: hair and soft edges lose the old background that shines through them."""
    import torch

    def blur(values, size):
        for kernel, pad in (((size, 1), (size // 2, 0)), ((1, size), (0, size // 2))):
            values = torch.nn.functional.avg_pool2d(values, kernel, stride=1, padding=pad, count_include_pad=False)
        return values

    picture, mask = image[..., :3].movedim(-1, 1), mask[:, None]
    subject = picture
    for size in (91, 7):
        near, share = blur(subject * mask, size), blur(mask, size)
        behind = blur(picture * (1 - mask), size) / (1 - share + 1e-5)
        subject = near / (share + 1e-5)
        subject = (subject + mask * (picture - mask * subject - (1 - mask) * behind)).clamp(0, 1)
    return subject.movedim(1, -1)


def on_plain(image, mask, colour, margin: float, crop: bool):
    """What the mask keeps, over a plain colour, or over nothing when the colour is None. Returns the picture and the outline."""
    import torch

    mask = mask.reshape(image.shape[0], *mask.shape[-2:]).to(image)
    if mask.shape[1:] != image.shape[1:3]:
        mask = torch.nn.functional.interpolate(mask[:, None], size=image.shape[1:3], mode="bilinear")[:, 0]
    if colour is None:
        # what cannot be seen is black: the old background must not stay hidden in the file
        result = torch.cat((own_colour(image, mask) * (mask[..., None] > 0), mask[..., None]), -1)
    else:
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


def family_input(default="generate"):
    return io.Combo.Input("family", options=[flow for flow, fields in FLOWS.items() if "unet" in fields], default=default, tooltip="The flow whose files are opened. They are chosen in the model nodes")


class LoadModel(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraLoadModel", display_name="Load Main Model", category=STEPS,
            description="Opens the main model chosen in the model nodes.",
            inputs=[Models.Input("models"), family_input()], outputs=[io.Model.Output(display_name="model")])

    @classmethod
    def execute(cls, models, family) -> io.NodeOutput:
        return io.NodeOutput(models.diffusion(family))


class LoadText(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraLoadTextEncoder", display_name="Load Text Encoder", category=STEPS,
            description="Opens the text encoder chosen in the model nodes.",
            inputs=[Models.Input("models"), family_input()], outputs=[io.Clip.Output(display_name="clip")])

    @classmethod
    def execute(cls, models, family) -> io.NodeOutput:
        return io.NodeOutput(models.text(family))


class LoadVae(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraLoadVae", display_name="Load VAE", category=STEPS,
            description="Opens the VAE chosen in the model nodes.",
            inputs=[Models.Input("models"), family_input()], outputs=[io.Vae.Output(display_name="vae")])

    @classmethod
    def execute(cls, models, family) -> io.NodeOutput:
        return io.NodeOutput(models.vae(family))


class LoadTools(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraLoadBackgroundRemoval", display_name="Load Background Removal", category=STEPS,
            description="Opens the background removal model chosen in 'Turbo and Tools'.",
            inputs=[Models.Input("models")], outputs=[BackgroundRemoval.Output(display_name="bg_model")])

    @classmethod
    def execute(cls, models) -> io.NodeOutput:
        return io.NodeOutput(models.background())


class QwenTurboFile(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraQwenTurboFile", display_name="Turbo LoRA of the Flow", category=STEPS,
            description="Whether turbo needs a LoRA with the model chosen for this flow, and which one 'Turbo and Tools' has. Only Qwen Image needs it.",
            inputs=[Models.Input("models"), family_input("edit")], outputs=[io.String.Output(display_name="turbo_lora"), io.Boolean.Output(display_name="needed")])

    @classmethod
    def execute(cls, models, family="edit") -> io.NodeOutput:
        if models.flow_family(family) != "qwen":
            return io.NodeOutput("", False)
        name = models.files.get("qwen_turbo")
        if not name or name == "none":
            raise ValueError("No turbo LoRA is chosen for Qwen Image: switch turbo off, or choose its file in 'Turbo and Tools'")
        return io.NodeOutput(name, True)


class IsModel(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraIsModel", display_name="Is It This Model?", category=STEPS,
            description="Says whether a flow works now with this model, for the steps that only one model needs.",
            inputs=[Models.Input("models"), family_input(), io.Combo.Input("model", options=["krea", "qwen", "h3_image"], default="krea")],
            outputs=[io.Boolean.Output(display_name="yes")])

    @classmethod
    def execute(cls, models, family, model) -> io.NodeOutput:
        return io.NodeOutput(models.flow_family(family) == model)


class PresetFiles(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraPresetFiles", display_name="Files of the Preset", category=STEPS,
            description="A character sheet is always made with the model of CHARACTER, that follows several pictures of one person better. Everything else uses that of EDIT.",
            inputs=[io.String.Input("task", force_input=True)], outputs=[io.Combo.Output(display_name="family")])

    @classmethod
    def execute(cls, task) -> io.NodeOutput:
        return io.NodeOutput("character" if task in person.PRESETS else "edit")


class Batch(io.ComfyNode):
    """Only a field: the button of the flow reads it and starts the flow that many times, so no other step runs again when it changes."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraBatch", display_name="How Many Pictures", category=STEPS,
            description="How many pictures the button of the flow makes, one after the other. The Run button of ComfyUI always makes one.",
            inputs=[io.Int.Input("batch", default=1, min=1, max=100, tooltip="How many pictures the button makes, one after the other, each with its own seed. In CHARACTER: for each photo or pose. A character sheet writes here how many pictures it has; with less it makes only the first ones")],
            outputs=[io.Int.Output(display_name="batch")])

    @classmethod
    def execute(cls, batch) -> io.NodeOutput:
        return io.NodeOutput(batch)


class ApplyLoras(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraApplyLoras", display_name="Apply LoRA List", category=STEPS,
            description="Adds the LoRAs of a LoRA List to a model, in order: of a list for several models, those of this one. An empty list changes nothing.",
            inputs=[io.Model.Input("model"), Loras.Input("loras", optional=True),
                    Models.Input("models", optional=True, tooltip="With it, a LoRA made for another model is refused"), family_input()],
            outputs=[io.Model.Output(display_name="model")])

    @classmethod
    def execute(cls, model, loras=None, models=None, family="generate") -> io.NodeOutput:
        return io.NodeOutput(apply_loras(model, loras if models is None else lora_files.for_model(loras, LORAS[models.flow_family(family)])))


class TriggerWords(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraTriggerWords", display_name="Prompt with Trigger Words", category=STEPS,
            description="Writes the trigger words of the active LoRAs before the prompt. Those that are already in it are not repeated. They are written once in the LoRA List, and kept with the LoRA.",
            inputs=[io.String.Input("text", multiline=True, default=""), Loras.Input("loras", optional=True), Models.Input("models", optional=True), family_input()],
            outputs=[io.String.Output(display_name="text")])

    @classmethod
    def execute(cls, text, loras=None, models=None, family="generate") -> io.NodeOutput:
        return io.NodeOutput(triggers.written(text, loras if models is None else lora_files.for_model(loras, LORAS[models.flow_family(family)])))


class EditInstructions(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraEditInstructions", display_name="Edit Instructions", category=STEPS,
            description="The request for the edit. A preset only writes its text in the prompt, where you can change it.",
            inputs=[
                io.Combo.Input("task", display_name="preset", options=list(TASKS), default=FREE, extra_dict={"malaombra_texts": TASK_TEXTS, "malaombra_shapes": TASK_SHAPES, "malaombra_sheets": TASK_SHEETS},
                               tooltip="Writes a ready text in the prompt. With 'none' you write all of it. The three character sheets make a whole series of pictures"),
                io.String.Input("prompt", multiline=True, default="",
                                tooltip="What the model reads: all of it is yours to change. The pictures are <image1>, <image2>..."),
                Pictures.Input("pictures", optional=True, tooltip="Without a preset the model is told which one to edit, and to keep the rest of it"),
                io.Combo.Input("base", options=BASES, default="1", tooltip=BASE_HELP),
                io.Mask.Input("mask", optional=True, tooltip="The model is told where the change belongs")],
            outputs=[io.String.Output(display_name="text"), io.String.Output(display_name="task")])

    @classmethod
    def fingerprint_inputs(cls, task=FREE, **_):
        return json.dumps(presets.texts_of(task))  # whether a prompt is that preset depends on them

    @classmethod
    def execute(cls, task, prompt, base="1", pictures=None, mask=None) -> io.NodeOutput:
        own = presets.texts_of(task)
        text = prompt.strip() or (own or [TASKS[task]])[0]
        if not text:
            raise ValueError("Write what to change in the prompt, or choose a preset")
        if task in person.PRESETS:
            sheet = getattr(pictures, "sheet", None)
            if not sheet or sheet["group"] != person.PRESETS[task]:
                raise ValueError(f"'{task}' starts from its own button: choose the character on the right of EDIT first")
            return io.NodeOutput(person.view_request(text, sheet["group"], sheet["view"], len(pictures)), task)
        if not any(text.startswith(known[:PRESET_START]) for known in (*(texts[task] for texts in TASK_TEXTS.values()), *own)):
            task = FREE  # the text of the preset was replaced: this is an edit like the others
        count = len(pictures or [])
        if count > MOST_PICTURES:
            raise ValueError(f"An edit works on up to {MOST_PICTURES} pictures together and {count} are selected")
        base = base_of(count, base)
        if task not in SWAPS:
            text = for_the_model(text, order_of(count, base))
        elif count < 2:
            raise ValueError(f"The preset '{task}' needs two pictures: the base, and one with the person to put in")
        text = named(text, count)
        if task == FREE and count and base is not None:
            painted, box = area.over(mask, pictures[base])
            told = SUBJECT.search(text)  # this way of writing already says what to edit and what stays: an order would only confuse it
            if box:  # what is outside is safe; without the place what is added may end there, cut
                rest = f"The change belongs in the {area.side_of(painted, box)} of <image1> and fits what is around it."
            else:  # without these words MiniMax H3 Image often makes a new picture, that only resembles this one; with stronger ones Qwen Image may change nothing
                rest = "Keep the rest of <image1> as it is: the people keep the same faces, skin, hair, pose and framing."
            if not told:
                text = f"Edit <image1>. {text}\n\n{rest}"
            elif box:
                text = f"{text}\n\n{rest}"
        return io.NodeOutput(text, task)


class PictureSize(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraPictureSize", display_name="Picture Size", category=STEPS,
            description="Turns a shape and a size into pixels.",
            inputs=[
                io.Combo.Input("shape", options=[*SHAPES, CUSTOM], default="1:1 square"),
                io.Combo.Input("size", options=SIZES, default="1280 px", tooltip="Pixels of the long side. The shape gives the other one"),
                io.Int.Input("width", default=1344, min=256, max=4096, step=16, tooltip="Only with the shape 'width × height'"),
                io.Int.Input("height", default=768, min=256, max=4096, step=16, tooltip="Only with the shape 'width × height'")],
            outputs=[io.Int.Output(display_name="width"), io.Int.Output(display_name="height")])

    @classmethod
    def execute(cls, shape, size, width, height) -> io.NodeOutput:
        return io.NodeOutput(*picture_size(shape, size, width, height))


class EditSize(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraEditSize", display_name="Size of the Edit", category=STEPS,
            description="An edit has the size of its base picture. The model gets it at a size that suits it, first among the pictures; "
                        "with a mask it gets only the piece around the mask. 'Put the Edit Back' brings the result to its size and place.",
            inputs=[
                Pictures.Input("pictures"),
                io.String.Input("task", force_input=True, tooltip="With the automatic shape, some presets have a shape of their own"),
                io.Combo.Input("base", options=BASES, default="1", tooltip=BASE_HELP),
                io.Combo.Input("shape", options=[AUTO, *SHAPES, CUSTOM], default=AUTO,
                               tooltip="Automatic: exactly the size of the base picture. Presets that make a sheet or a new view have their own shape"),
                io.Combo.Input("size", options=SIZES, default="1536 px", tooltip="Pixels of the long side, when the size is not that of the base picture"),
                io.Int.Input("width", default=1344, min=256, max=4096, step=16, tooltip="Only with the shape 'width × height'"),
                io.Int.Input("height", default=768, min=256, max=4096, step=16, tooltip="Only with the shape 'width × height'"),
                io.Mask.Input("mask", optional=True, tooltip="Of the base picture: only this part changes. It counts without a preset and with the automatic shape"),
                io.Float.Input("denoise", default=1.0, min=0.05, max=1.0, step=0.01, optional=True, tooltip=DENOISE_HELP)],
            outputs=[io.Int.Output(display_name="width"), io.Int.Output(display_name="height"), Pictures.Output(display_name="pictures"),
                     io.Mask.Output(display_name="mask"), WayBack.Output(display_name="way back"), io.Float.Output(display_name="denoise")])

    @classmethod
    def execute(cls, pictures, task, base, shape, size, width, height, mask=None, denoise=1.0) -> io.NodeOutput:
        if task in person.PRESETS:  # all the pictures show the same person: none of them is the base
            sheet = person.SHEETS[person.PRESETS[task]]
            made = (sheet.width, sheet.height) if shape == AUTO else picture_size(shape, size, width, height)
            return io.NodeOutput(*made, cls.starting(pictures, made, denoise), None, {}, denoise)
        base = base_of(len(pictures), base)
        pictures = [pictures[place] for place in order_of(len(pictures), base)]
        if shape != AUTO or task in TASK_SHAPES:
            made = picture_size(TASK_SHAPES[task] if shape == AUTO else shape, size, width, height)
            denoise = 1.0 if base is None else denoise
            return io.NodeOutput(*made, cls.starting(pictures, made, denoise), None, {}, denoise)
        picture = pictures[0]
        painted, box = area.over(mask if task == FREE and base is not None else None, picture)
        if not box:
            exact = picture.shape[2], picture.shape[1]
            work = work_size(*exact)
            if base is not None:
                pictures[0] = resize(picture, *work)
            return io.NodeOutput(*work, pictures, None, {"size": exact}, 1.0 if base is None else denoise)
        work = work_size(box[2] - box[0], box[3] - box[1])
        pictures[0], inside = area.cut(picture, painted, box, *work)
        return io.NodeOutput(*work, pictures, inside, {"picture": picture, "mask": painted, "box": box}, denoise)

    @staticmethod
    def starting(pictures, made, denoise):
        """A new picture has a size of its own: with less denoise the first one covers it, without being stretched. The model still reads it whole."""
        if denoise < 1:
            pictures = Chosen(pictures, getattr(pictures, "sheet", None), getattr(pictures, "roles", ()))
            pictures.start = cover(pictures[0], *made)
        return pictures


class InsideMask(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraInsideMask", display_name="Where the Edit Starts", category=STEPS,
            description="With a mask the model starts from the picture and changes only that part, so it follows what is around. "
                        "With less denoise it starts from the picture too. Otherwise it starts from nothing.",
            inputs=[io.Latent.Input("latent"), io.Vae.Input("vae"), Pictures.Input("pictures"), io.Mask.Input("mask", optional=True),
                    io.Float.Input("denoise", default=1.0, min=0.0, max=1.0, step=0.01, optional=True, tooltip="From 'Size of the Edit'")],
            outputs=[io.Latent.Output(display_name="latent")])

    @classmethod
    def execute(cls, latent, vae, pictures, mask=None, denoise=1.0) -> io.NodeOutput:
        if mask is None and denoise >= 1:
            return io.NodeOutput(latent)
        inside = {} if mask is None else {"noise_mask": mask[:, None]}
        start = getattr(pictures, "start", None)
        samples = vae.encode((pictures[0] if start is None else start)[..., :3])
        if start is not None:
            wanted, made = latent["samples"].shape[-2:], samples.shape[-2:]
            if wanted != made and all(abs(a - b) <= 1 for a, b in zip(wanted, made)):  # H3 Image works in larger steps: see h3_side
                step = round(start.shape[1] / made[0])
                samples = vae.encode(cover(start, wanted[1] * step, wanted[0] * step)[..., :3])
        return io.NodeOutput({"samples": samples, **inside})


class PutBack(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraPutBack", display_name="Put the Edit Back", category=STEPS,
            description="Brings the result to the exact size of the base picture. With a mask it goes in its place, and every pixel outside stays as it was.",
            inputs=[io.Image.Input("image"), WayBack.Input("way_back", tooltip="From 'Size of the Edit'")],
            outputs=[io.Image.Output(display_name="image")])

    @classmethod
    def execute(cls, image, way_back) -> io.NodeOutput:
        if "box" in way_back:
            return io.NodeOutput(area.put_back(way_back["picture"], image, way_back["mask"], way_back["box"]))
        return io.NodeOutput(resize(image, *way_back["size"]) if "size" in way_back else image)


REFERENCE = 1344 * 1344  # pixels: where Qwen Image 2.1 still sees the small things of a reference


class SplitPictures(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraSplitPictures", display_name="Selected Pictures", category=STEPS,
            description="The pictures for Qwen Image, one for each output. The one to edit has already the size of the result; the others get the size of a reference.",
            inputs=[Pictures.Input("pictures"), io.Int.Input("width", force_input=True), io.Int.Input("height", force_input=True)],
            outputs=[io.Image.Output(id=f"image_{number}", display_name=f"image {number}") for number in range(1, MOST_PICTURES + 1)])

    @classmethod
    def execute(cls, pictures, width, height) -> io.NodeOutput:
        if len(pictures) > MOST_PICTURES:
            raise ValueError(f"An edit works on up to {MOST_PICTURES} pictures together and {len(pictures)} are selected")
        pictures = [picture if picture.shape[1:3] == (height, width) else resize(picture, *canvas((picture.shape[2], picture.shape[1]), REFERENCE)) for picture in pictures]
        return io.NodeOutput(*pictures, *[None] * (MOST_PICTURES - len(pictures)))


H3_STEP = 32  # MiniMax H3 Image makes sizes that are multiples of this


def h3_side(pixels: int) -> int:
    return max(H3_STEP, int(pixels / H3_STEP + 0.5) * H3_STEP)  # the panel shows the same numbers: keep the two alike


class ReadForH3(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraH3ImageText", display_name="Read Text and Pictures (H3 Image)", category=STEPS,
            description="Gives the request and the selected pictures to MiniMax H3 Image. The names <image1>, <image2>... become those that it knows.",
            inputs=[
                io.Clip.Input("clip"), io.Vae.Input("vae", tooltip="The VAE of H3 Image. The one of the video does not work"), Pictures.Input("pictures"),
                io.String.Input("text", force_input=True), io.Int.Input("width", force_input=True), io.Int.Input("height", force_input=True)],
            outputs=[io.Conditioning.Output(display_name="positive"), io.Latent.Output(display_name="empty picture")])

    @classmethod
    def execute(cls, clip, vae, pictures, text, width, height) -> io.NodeOutput:
        prompt = re.sub(r"<image\s*(\d+)>", r"<Picture \1>", text, flags=re.IGNORECASE)
        return io.NodeOutput(*run_node(
            "MiniMaxH3ImageConditioning", clip=clip, vae=vae, prompt=prompt, width=h3_side(width), height=h3_side(height),
            images={f"image_{number}": picture for number, picture in enumerate(pictures, 1)}))


def stamps(files: dict) -> list:
    return [(group, path.name, path.stat().st_mtime_ns) for group, paths in files.items() for path in paths]


class CharacterSheet(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraCharacterSheet", display_name="Character Sheet", category=CATEGORY,
            description="Your characters: the sheet of each one (face, body, emotions), its new photos and its dataset. The chosen one goes into CHARACTER.",
            inputs=[io.String.Input("sheet", default="{}", advanced=True, tooltip="The chosen character, as the panel writes it. Its pictures are in the folder of the Image Studio")],
            outputs=[Person.Output(display_name="character")])

    @staticmethod
    def files(sheet) -> dict:
        name = json.loads(sheet or "{}").get("current")
        return {group: people.files(name, group) for group in people.SHEET} if name in people.names() else {}

    @classmethod
    def fingerprint_inputs(cls, sheet="{}"):
        return json.dumps(stamps(cls.files(sheet)))

    @classmethod
    def execute(cls, sheet="{}") -> io.NodeOutput:
        return io.NodeOutput(cls.files(sheet))


def alone(picture, models):
    """The person of a picture on plain grey. When nobody is found, the picture as it is."""
    outline = run_node("RemoveBackground", bg_removal_model=models.background(), image=picture)[0]
    return on_plain(picture, outline, parse_colour("#C8C8C8"), 0, False)[0].cpu() if outline.max() > 0.5 else picture


class CharacterPhoto(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraCharacterPhoto", display_name="Character in a Photo", category=STEPS,
            description="Writes the request for MiniMax H3 Image: the person of the sheet takes the place of the one in the photo, or is in a new photo with the pose, the outfit or the place of other pictures.",
            inputs=[
                Person.Input("character", tooltip="From the Character Sheet"),
                Pictures.Input("pictures", optional=True, tooltip="The photo to do again, or what gives the pose, the outfit and the place. Without them the photo is new"),
                io.String.Input("prompt", multiline=True, default="", tooltip="With a photo: only what is different, or nothing. Without a photo: what the new one shows"),
                io.Combo.Input("clothes", options=person.CLOTHES, default=person.OF_PHOTO, tooltip="Whose clothes the person wears. An outfit picture always wins. Only with those of the character its whole body goes in: otherwise only the head is taken from the sheet"),
                io.Combo.Input("shape", options=[AUTO, *SHAPES, CUSTOM], default=AUTO, tooltip="Automatic: exactly the size of the photo, or the shape of the pose picture. Without them it is 3:4 portrait"),
                io.Combo.Input("size", options=SIZES, default="1536 px", tooltip="Pixels of the long side, when the size is not that of the photo"),
                io.Int.Input("width", default=1024, min=256, max=4096, step=16, tooltip="Only with the shape 'width × height'"),
                io.Int.Input("height", default=1344, min=256, max=4096, step=16, tooltip="Only with the shape 'width × height'"),
                io.Float.Input("denoise", default=1.0, min=0.05, max=1.0, step=0.01, tooltip="How much of the photo is made again. Lower: closer to the photo, "
                               "and so to the person who was in it. It counts when the result has the size of the photo"),
                Models.Input("models", optional=True, tooltip="With them, only the person of a pose picture goes in: otherwise its room often stays")],
            outputs=[io.String.Output(display_name="text"), io.Int.Output(display_name="width"), io.Int.Output(display_name="height"), Pictures.Output(display_name="pictures"),
                     Pictures.Output(display_name="photo"), WayBack.Output(display_name="way back"), io.Float.Output(display_name="denoise")])

    @classmethod
    def execute(cls, character, prompt, clothes, shape, size, width, height, denoise, pictures=None, models=None) -> io.NodeOutput:
        pictures = pictures or []
        roles = getattr(pictures, "roles", None) or [person.PHOTO] * len(pictures)
        if len(set(roles)) < len(pictures):
            raise ValueError("One photo, one pose, one outfit and one place at a time")
        given = dict(sorted(zip(roles, pictures), key=lambda item: person.ROLES.index(item[0])))
        heads, whole = person.choose(character or {}, clothes == person.OF_CHARACTER and person.OUTFIT not in given)
        sheet = [library.open_picture(path) for path in heads]
        if not faces.missing():
            sheet = faces.heads(sheet) or sheet  # or the clothes of the sheet come along with the person
        sheet += [library.open_picture(path) for path in whole]
        if not sheet:
            raise ValueError("The character has no pictures yet: make its sheet in EDIT, or add your own in CHARACTER SHEET")
        text = person.request(len(sheet), list(given), clothes, prompt)
        photo, pose, back = given.get(person.PHOTO), given.get(person.POSE), {}
        if pose is not None and models is not None and (person.PLACE in given or prompt.strip()):  # something else says where it is
            given[person.POSE] = alone(pose, models)
        if photo is not None and shape == AUTO:
            exact = photo.shape[2], photo.shape[1]
            made, back = work_size(*exact), {"size": exact}
            photo = given[person.PHOTO] = resize(photo, *made)
        else:
            photo, denoise = None, 1.0
            if pose is not None and shape == AUTO:  # a pose fits the frame it was in
                scale = int(size.split()[0]) / max(pose.shape[1:3])
                made = tuple(max(256, int(side * scale / 32 + 0.5) * 32) for side in (pose.shape[2], pose.shape[1]))
            else:
                made = picture_size(NEW_PHOTO if shape == AUTO else shape, size, width, height)
        return io.NodeOutput(text, *made, [*sheet, *given.values()], [] if photo is None else [photo], back, denoise)


class PlainBackground(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraPlainBackground", display_name="Subject on a Plain Colour", category=STEPS,
            description="Keeps what the mask shows and puts it on a plain colour, or on nothing: then the picture is transparent.",
            inputs=[
                io.Image.Input("image"), io.Mask.Input("mask"),
                io.String.Input("colour", default="#D8D8D8", tooltip="Plain background colour"),
                io.Boolean.Input("crop", default=False, tooltip="Cuts the empty space around the subject. Off, the picture keeps its size"),
                io.Float.Input("margin", default=0.04, min=0.0, max=0.5, step=0.01, tooltip="Only with crop: the space left around the subject"),
                io.Boolean.Input("transparent", default=False, tooltip="No background at all: a PNG with transparency")],
            outputs=[io.Image.Output(display_name="image"), io.Mask.Output(display_name="mask")])

    @classmethod
    def execute(cls, image, mask, colour, crop, margin, transparent=False) -> io.NodeOutput:
        return io.NodeOutput(*on_plain(image, mask, None if transparent else parse_colour(colour), margin, crop))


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
        image = image[:1, ..., :3]
        outline = run_node("RemoveBackground", bg_removal_model=models.background(), image=image)[0]
        clean, mask = on_plain(image, outline, background, 0, False)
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
                Pictures.Input("pictures", tooltip="From the Image Studio, in the order of their numbers"),
                io.Combo.Input("layout", options=["column", "row", "grid", "custom"], default="column",
                               tooltip="One above the other, side by side, or both. Custom: a sheet where you move every picture"),
                io.Int.Input("max_side", default=2048, min=256, max=8192, step=64, tooltip="The longest side of the result, in pixels"),
                io.Int.Input("gap", default=24, min=0, max=256, tooltip="Pixels between the pictures. In a custom layout they snap to this distance"),
                io.Color.Input("colour", default="#FFFFFF", tooltip="The background"),
                io.String.Input("sheet", default="", advanced=True, tooltip="The custom layout, written by the sheet")],
            outputs=[io.Image.Output(display_name="image")])

    @classmethod
    def execute(cls, pictures, layout, max_side, gap, colour, sheet="") -> io.NodeOutput:
        if layout == "custom":
            return io.NodeOutput(place(pictures, json.loads(sheet or "{}"), parse_colour(colour), gap, max_side))
        return io.NodeOutput(board(pictures, layout, parse_colour(colour), gap, max_side))


def short_side_input():
    return io.Int.Input("short_side", default=1536, min=256, max=4096, step=16, tooltip="Short side of the result")


def enlarged_size(image, short_side: int) -> list[int]:
    height, width = image.shape[1:3]
    return [max(16, round(value * short_side / min(width, height) / 16) * 16) for value in (width, height)]


FACTORS = {"× 2": 2, "× 4": 4, "× 8": 8}
LIMITS = {"2K (2048 px)": 2048, "4K (4096 px)": 4096}


def enlarged_side(width: int, height: int, factor: int, limit: int) -> int:
    """The short side after enlarging, or 0 when the picture is within 5% of the limit."""
    short, long = sorted((width, height))
    if long * 1.05 > limit:
        return 0
    if long * factor <= limit:
        return round(short * factor / 16) * 16
    return max(16, int(short * limit / long / 16) * 16)


class EnlargeSize(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraEnlargeSize", display_name="How Much to Enlarge", category=STEPS,
            description="Multiplies the size of a picture, up to 2K or 4K on the long side.",
            inputs=[
                io.Image.Input("image"),
                io.Combo.Input("upscale", options=list(FACTORS), default="× 2", tooltip="How many times larger each side becomes"),
                io.Combo.Input("up_to", options=list(LIMITS), default="2K (2048 px)", tooltip="The long side never goes over this")],
            outputs=[io.Int.Output(display_name="short_side")])

    @classmethod
    def execute(cls, image, upscale, up_to) -> io.NodeOutput:
        side = enlarged_side(image.shape[2], image.shape[1], FACTORS[upscale], LIMITS[up_to])
        if not side:
            raise ValueError(f"The picture is already {up_to.split()[0]}: there is nothing to enlarge")
        return io.NodeOutput(side)


class ResizePicture(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraResizePicture", display_name="Resize to Short Side", category=STEPS,
            description="Enlarges a picture without new detail. The next steps add it.",
            inputs=[io.Image.Input("image"), short_side_input()], outputs=[io.Image.Output(display_name="image")])

    @classmethod
    def execute(cls, image, short_side) -> io.NodeOutput:
        return io.NodeOutput(resize(image[:1], *enlarged_size(image, short_side)))


class RtxEnlarge(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraRtxEnlarge", display_name="RTX Enlarge", category=STEPS,
            description="The enlarger of NVIDIA cards: immediate, and nothing is redrawn.",
            inputs=[io.Image.Input("image"), short_side_input()], outputs=[io.Image.Output(display_name="image")])

    @classmethod
    def execute(cls, image, short_side) -> io.NodeOutput:
        from contextlib import ExitStack

        with ExitStack() as stack:
            return io.NodeOutput(takes.enlarger(stack, *enlarged_size(image, short_side))(image[0, ..., :3]).cpu()[None])


class FreeMemory(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraFreeMemory", display_name="Free Memory", category=STEPS,
            description="Puts away the models of the other flows before a heavy step. The picture passes unchanged.",
            inputs=[io.Image.Input("image"), Models.Input("models")], outputs=[io.Image.Output(display_name="image")])

    @classmethod
    def execute(cls, image, models) -> io.NodeOutput:
        import comfy.model_management

        models.make_room("tools")
        comfy.model_management.unload_all_models()
        return io.NodeOutput(image[:1, ..., :3])


def seedvr_files() -> list[str]:
    """The SeedVR models on this PC, the best one first. The list of the original node also names files that it would download."""
    try:
        files = folder_paths.get_filename_list("seedvr2")
    except KeyError:
        files = []
    return sorted((name for name in files if name.endswith((".safetensors", ".gguf")) and "vae" not in name.lower()), key=lambda name: ("7b" not in name.lower(), "sharp" in name.lower(), name))


EVERY_BLOCK = 36  # of the 7B model. The 3B has 32, and SeedVR counts only those that are there


class LoadSeedvr(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        files = seedvr_files() or ["none"]
        return io.Schema(
            node_id="MalaombraLoadSeedvr", display_name="Load SeedVR", category=STEPS,
            description="Opens a SeedVR model that is already on this PC. Nothing is downloaded.",
            inputs=[io.Combo.Input("file", options=files, default=files[0])], outputs=[Seedvr.Output(display_name="dit")])

    @classmethod
    def execute(cls, file) -> io.NodeOutput:
        if file not in seedvr_files():
            raise ValueError("This SeedVR model is not on this PC: choose another file or another method")
        # One block at a time on the video card. The whole 7B model takes 15 GB there, and a square 4K picture then goes over 24 GB:
        # Windows moves the rest to the RAM and one step lasts many minutes. In pieces it needs 13 GB, with the same pixels and the same time.
        return io.NodeOutput(run_node("SeedVR2LoadDiTModel", model=file, device="cuda:0", offload_device="cpu", blocks_to_swap=EVERY_BLOCK)[0])


METHODS = {"faithful (real detail)": "seedvr", "creative (invents detail)": "krea", "instant (nothing redrawn)": "rtx"}


class OneBranch(io.ComfyNode):
    """A choice between branches that all make a picture. The others do not run."""

    NAME = TITLE = ABOUT = ""
    BRANCHES: tuple = ()

    @classmethod
    def choice(cls):
        """The field that chooses."""
        raise NotImplementedError

    @classmethod
    def more(cls):
        """Other fields that the choice needs."""
        return []

    @classmethod
    def branch(cls, given: dict) -> str:
        raise NotImplementedError

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=cls.NAME, display_name=cls.TITLE, category=STEPS, description=cls.ABOUT,
            inputs=[cls.choice(), *cls.more(), *[io.Image.Input(name, optional=True, lazy=True) for name in cls.BRANCHES]],
            outputs=[io.Image.Output(display_name="image")])

    @classmethod
    def check_lazy_status(cls, **given):
        name = cls.branch(given)
        return [name] if name in given and given[name] is None else []

    @classmethod
    def execute(cls, **given) -> io.NodeOutput:
        name = cls.branch(given)
        if given.get(name) is None:
            raise ValueError(f"Nothing is connected to '{name}'")
        return io.NodeOutput(given[name])


class ChooseMethod(OneBranch):
    NAME, TITLE, ABOUT = "MalaombraEnlargeMethod", "Enlarge Method", "Only the branch of the chosen method runs."
    BRANCHES = tuple(METHODS.values())

    @classmethod
    def choice(cls):
        return io.Combo.Input("method", options=list(METHODS), default=next(iter(METHODS)))

    @classmethod
    def branch(cls, given):
        return METHODS[given["method"]]


class ChooseEditor(OneBranch):
    NAME, TITLE, ABOUT = "MalaombraEditModel", "Model of the Edit", "Only the branch of the model chosen in 'Main Models' runs."
    BRANCHES = tuple(FILES["edit_model"])

    @classmethod
    def choice(cls):
        return Models.Input("models")

    @classmethod
    def more(cls):
        return [family_input("edit")]

    @classmethod
    def branch(cls, given):
        return given["models"].flow_family(given.get("family", "edit"))


MADE = {"generate": "Generated", "edit": "Edited", "character": "Character", "join": "Joined", "upscale": "Enlarged", "background": "No background", "detailer": "Detailed"}


PAINTED = ("edit", "detailer")  # the flows that may work only inside a mask
HEAD_SHARE = 0.6  # a picture where the head takes more than this is already a close-up
MOST_REFERENCES = 8


def for_a_sheet(pictures: list, sheet: dict) -> list:
    """The pictures a view is made from: those that were sent, and what keeps the series alike."""
    group = person.SHEETS[sheet["group"]]
    if group.faces:  # the face once more, from near: the person comes out more alike
        return pictures if faces.missing() else [*pictures, *faces.heads(pictures, HEAD_SHARE)][:max(MOST_REFERENCES, len(pictures))]
    first = next(iter(group.views))
    if sheet["view"] == first:
        return pictures
    try:  # the clothes and the shoes that a portrait does not show are those of the first view
        return [*pictures, library.open_picture(people.find(sheet["character"], sheet["group"], f"{first}.png"))]
    except FileNotFoundError:
        raise ValueError(f"The other views follow the '{first}' one, that is not there: make it first") from None


class ImageStudio(io.ComfyNode):
    """The bench of the pictures. Its buttons send the chosen pictures to one flow at a time."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraImageStudio", display_name="Image Studio", category=CATEGORY,
            description="Two carousels, your pictures and the results. The buttons send the chosen pictures to a flow; the result comes back here.",
            inputs=[
                io.String.Input("state", default="", advanced=True, tooltip="The two carousels, as the panel writes them"),
                io.String.Input("request", default="", advanced=True, tooltip="What the last button asked for")],
            outputs=[Pictures.Output(display_name="edit"), Pictures.Output(display_name="join"),
                     io.Image.Output(display_name="upscale"), io.Image.Output(display_name="background"), Pictures.Output(display_name="character"), Pictures.Output(display_name="detailer")])

    @classmethod
    def execute(cls, state="", request="") -> io.NodeOutput:
        wanted = json.loads(request or "{}")
        flow = wanted.get("flow")
        pictures = [library.shown_picture(file, transparent=flow == "join") for file in wanted.get("pictures") or []]
        sheet = wanted.get("sheet") if flow == "edit" else None
        pictures = Chosen(for_a_sheet(pictures, sheet) if sheet and pictures else pictures, sheet, wanted.get("roles") or (), str(wanted.get("prompt") or ""))
        if most := wanted.get("most"):  # a test of the settings may be smaller than the picture
            pictures[:] = [within(picture, int(most)) for picture in pictures]
        if flow == "join" and len(pictures) < 2:
            raise ValueError("Select at least two pictures to join")
        # the flows that were not asked for stay still, also when the whole workflow runs
        ready = lambda name, result: result() if flow == name and (pictures or name == "character") else ExecutionBlocker(None)
        return io.NodeOutput(ready("edit", lambda: pictures), ready("join", lambda: pictures),
                             ready("upscale", lambda: pictures[0]), ready("background", lambda: pictures[0]), ready("character", lambda: pictures), ready("detailer", lambda: pictures))


class StudioInput(io.ComfyNode):
    """The beginning of a flow. The pictures of the Image Studio pass through it, so they are seen before they go in."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraStudioInput", display_name="Input of a Flow", category=CATEGORY,
            description="Shows the pictures that go into a flow. They pass through unchanged. For an edit a mask can be painted on the base picture, and for the second pass on each one.",
            inputs=[
                io.AnyType.Input("pictures", tooltip="From the Image Studio: several pictures for edit and join, one at a time for the others. For a character also none"),
                io.Combo.Input("flow", options=[flow for flow in MADE if flow != "generate"], default="edit", tooltip="The flow that these pictures go into"),
                io.String.Input("mask", default="", advanced=True, tooltip="The mask painted on one of the pictures")],
            outputs=[io.AnyType.Output(display_name="pictures"), io.Mask.Output(display_name="mask")])

    @classmethod
    def execute(cls, pictures, flow, mask="") -> io.NodeOutput:
        painted = area.read(mask) if flow in PAINTED else None
        if painted is None or painted[0] >= len(pictures):
            return io.NodeOutput(pictures, None)
        picture = pictures[painted[0]]
        return io.NodeOutput(pictures, area.paint(painted[1], picture.shape[2], picture.shape[1])[None])


def present(pictures) -> list:
    """The files of these pictures that are still in the folder."""
    found = []
    for picture in pictures or []:
        try:
            found.append(shelf.find(picture.get("filename")))
        except (FileNotFoundError, ValueError):
            pass
    return found


class StudioResult(io.ComfyNode):
    """The end of a flow. It gives the picture back to the Image Studio without a wire: ComfyUI does not run loops."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraStudioResult", display_name="To the Image Studio", category=CATEGORY, is_output_node=True,
            description="Puts the result of a flow in the right carousel of the Image Studio. The pictures of a character go to its sheet instead.",
            inputs=[
                io.Image.Input("image", lazy=True),
                io.Combo.Input("flow", options=list(MADE), default="generate", tooltip="The button of the Image Studio that starts this flow"),
                io.String.Input("request", default="", advanced=True, tooltip="What the button asked for")],
            outputs=[])

    @classmethod
    def check_lazy_status(cls, image=None, flow="generate", request=""):
        sheet = json.loads(request or "{}").get("sheet")
        return [] if image is not None or sheet and people.settled(sheet) else ["image"]

    @classmethod
    def execute(cls, image=None, flow="generate", request="") -> io.NodeOutput:
        asked = json.loads(request or "{}")
        sheet, about = asked.get("sheet"), asked.get("about") or {}
        if image is None:  # a try that was not needed: nothing ran
            return io.NodeOutput(ui={"malaombra_picture": [{"flow": flow, "sheet": sheet, "skipped": True}]})
        image = image[:1, ..., :4].clamp(0, 1)
        if sheet:
            made, kept = people.store_view(image, sheet, about, present(asked.get("pictures")))
            return io.NodeOutput(ui={"malaombra_picture": [{"flow": flow, "sheet": sheet, "kept": kept, "score": made.get("score")}]})
        if flow == "character":
            path, made = people.store_new(image, asked.get("person"), about)
            return io.NodeOutput(ui={"malaombra_picture": [{
                "flow": flow, "person": asked["person"], "filename": path.name, "score": made.get("score"), "why": made.get("why"), "width": image.shape[2], "height": image.shape[1]}]})
        path = shelf.store(image, MADE[flow], about, draft=bool(asked.get("draft")))
        telegram.made(flow, path.name, bool(asked.get("draft")), asked.get("album"))
        return io.NodeOutput(ui={"malaombra_picture": [{
            "flow": flow, "width": image.shape[2], "height": image.shape[1],
            "file": {"filename": path.name, "type": "studio"}, "then": asked.get("then")}]})


NODE_CLASS_MAPPINGS = {node.define_schema().node_id: node for node in (
    ImageStudio, StudioInput, StudioResult, LoadModel, LoadText, LoadVae, LoadTools, QwenTurboFile, IsModel, PresetFiles, Batch, ApplyLoras, TriggerWords, EditInstructions, PictureSize, EditSize, InsideMask, PutBack,
    SplitPictures, ReferenceBoard, PlainBackground, EnlargeSize, ResizePicture, RtxEnlarge, LoadSeedvr, FreeMemory, ChooseMethod, ChooseEditor, ReadForH3, FaceCloseUp, CharacterSheet, CharacterPhoto)}
NODE_DISPLAY_NAME_MAPPINGS = {name: node.define_schema().display_name for name, node in NODE_CLASS_MAPPINGS.items()}
