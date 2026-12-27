"""Models, LoRAs, the reference slots of a scene and the Director."""
from __future__ import annotations

import json

import folder_paths
from comfy_api.latest import InputImpl, io

from .malaombra import cast as casting
from .malaombra import h3, library, loras, takes, triggers
from .malaombra.loras import read_loras
from .malaombra.models import FILES, ModelStore, file_family
from .malaombra.pictures import SHAPES

Models = io.Custom("MALAOMBRA_MODELS")
Loras = io.Custom("MALAOMBRA_LORAS")
Take = io.Custom("MALAOMBRA_TAKE")
References = io.Custom("MALAOMBRA_REFERENCES")

CATEGORY = "Malaombra/Studio"

# field, folder, words that pick the default, label, tooltip
MAIN = [
    ("krea_model", "diffusion_models", "krea2_turbo fp8", "Generate", "Pictures from text, with Krea 2 or Qwen Image 2.1. Its text encoder, VAE, LoRAs and turbo follow by themselves"),
    ("edit_model", "diffusion_models", "qwen_image_2.1 int8", "Edit", "Pictures from other pictures, with Qwen Image 2.1 or MiniMax H3 Image. Its text encoder, VAE, LoRAs and turbo follow by themselves"),
    ("h3_reference_model", "diffusion_models", "h3 ref2va", "Video from references", "Video from reference pictures, and character swap"),
    ("h3_frames_model", "diffusion_models", "h3 fl2va", "Video from frames", "Video from the first and the last frame"),
    ("character_model", "diffusion_models", "h3 image", "Character", "New photos of the same person, with MiniMax H3 Image: it follows many pictures together"),
    ("detailer_model", "diffusion_models", "krea2_turbo fp8", "Detailer", "The second pass over a finished picture, with Krea 2")]
TEXT = [
    ("krea_text", "text_encoders", "qwen3vl_4b fp8", "Generate", "Reads the prompts of GENERATE. It follows the main model of Generate"),
    ("edit_text", "text_encoders", "qwen3vl_8b", "Edit", "Reads the prompts and pictures of EDIT. It follows the main model of Edit"),
    ("h3_text", "text_encoders", "minimax_h3 nvfp4", "Video", "Reads the prompts and pictures of the video"),
    ("character_text", "text_encoders", "minimax_h3 nvfp4", "Character", "Reads the prompt and the pictures of CHARACTER. It follows the main model of Character"),
    ("detailer_text", "text_encoders", "qwen3vl_4b fp8", "Detailer", "Reads the prompt of the DETAILER. It follows the main model of Detailer")]
VAES = [
    ("krea_vae", "vae", "qwen_image_vae", "Generate", "Turns the work of GENERATE into a picture. It follows the main model of Generate"),
    ("edit_vae", "vae", "qwen_image_2.1_vae", "Edit", "Turns the work of EDIT into a picture. It follows the main model of Edit"),
    ("h3_video_vae", "vae", "h3_video_vae", "Video, frames", "Turns the work of the video model into frames"),
    ("h3_audio_vae", "vae", "h3_audio_vae", "Video, sound", "Turns the work of the video model into sound"),
    ("character_vae", "vae", "h3_image", "Character", "Turns the work of CHARACTER into a picture. It follows the main model of Character"),
    ("detailer_vae", "vae", "qwen_image_vae", "Detailer", "Opens and closes the pictures of the DETAILER. It follows the main model of Detailer")]
TOOLS = [
    ("qwen_turbo", "loras", "qwen-image-2.1 turbo 6step", "Turbo of Qwen Image", "LoRA of the turbo switch, wherever Qwen Image 2.1 works. Krea 2 Turbo needs none, H3 Image has its own six steps"),
    ("h3_reference_turbo", "loras", "h3_ref2v_turbo_8step", "Turbo of the video, references", "LoRA of the test takes made from references"),
    ("h3_frames_turbo", "loras", "h3_fl2v_turbo_8step", "Turbo of the video, frames", "LoRA of the test takes made from frames"),
    ("h3_latent_upscaler", "latent_upscale_models", "h3_latent_upscaler", "Upscaler of the final shots", "Enlarges the test take before the final shot"),
    ("background_removal", "background_removal", "birefnet", "Background removal", "Cuts people out of their background")]


def pick(files: list, words: str):
    wanted = words.lower().split()
    for name in files:
        if all(word in name.lower() for word in wanted):
            return name
    for name in files:
        if wanted[0] in name.lower():
            return name
    return "none"


class ModelFiles(io.ComfyNode):
    """One kind of model file. The nodes are chained and the last one carries all the choices."""

    NAME = TITLE = ABOUT = ""
    FIELDS: list = []

    @classmethod
    def define_schema(cls):
        inputs = [Models.Input("more", optional=True, tooltip="The model node before this one")]
        for field, folder, words, label, tooltip in cls.FIELDS:
            files, extra = folder_paths.get_filename_list(folder), {"malaombra_folder": folder}
            if field in FILES:  # only the models that the flow has steps for
                extra["malaombra_kinds"] = {name: family for name in files if (family := file_family(field, name))}
                files = [*extra["malaombra_kinds"]]
            inputs.append(io.Combo.Input(field, display_name=label, options=["none", *files], default=pick(files, words), tooltip=tooltip, extra_dict=extra))
        return io.Schema(
            node_id=cls.NAME, display_name=cls.TITLE, category=CATEGORY, inputs=inputs,
            description=f"{cls.ABOUT} Each file is loaded only when a node needs it.", outputs=[Models.Output(display_name="models")])

    @classmethod
    def execute(cls, more=None, **files) -> io.NodeOutput:
        return io.NodeOutput(ModelStore({**(more.files if more is not None else {}), **files}))


class StudioModels(ModelFiles):
    NAME, TITLE, FIELDS = "MalaombraStudioModels", "Main Models", MAIN
    ABOUT = "The models that make pictures and video."


class StudioTextEncoders(ModelFiles):
    NAME, TITLE, FIELDS = "MalaombraStudioTextEncoders", "Text Encoders", TEXT
    ABOUT = "The models that read the prompts, one for each main model."


class StudioVaes(ModelFiles):
    NAME, TITLE, FIELDS = "MalaombraStudioVaes", "VAE", VAES
    ABOUT = "The decoders, one for each main model."


class StudioTools(ModelFiles):
    NAME, TITLE, FIELDS = "MalaombraStudioTools", "Turbo and Tools", TOOLS
    ABOUT = "The turbo LoRAs behind the turbo switches, and the small models of the tools."


class StudioLoras(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraStudioLoras", display_name="LoRA List", category=CATEGORY,
            description="Every installed LoRA that goes with the main model of a flow: open one to switch it on and to write its trigger words, that go in the prompt by themselves. Each main model has its own list, that comes back with it. Drop a safetensors file on it to install it. The turbo LoRAs are not here.",
            inputs=[
                Loras.Input("more", optional=True, tooltip="Another list, applied before this one"),
                io.Combo.Input("stage", options=loras.CHOICES, default=loras.ANY, tooltip="The flow these LoRAs are for. Files made for a model that it does not have are refused"),
                io.String.Input("rows", default="[]", advanced=True, tooltip="The list, as the panel writes it: name, strength and enabled of each LoRA that was touched"),
                io.String.Input("others", default="{}", optional=True, advanced=True, tooltip="The same for the other models that this flow works with, as the panel writes it")],
            outputs=[Loras.Output(display_name="loras")])

    @staticmethod
    def chosen(rows) -> list:
        return read_loras(rows, folder_paths.get_filename_list("loras"))

    @classmethod
    def fingerprint_inputs(cls, rows="[]", others="{}", **_):
        """The trigger words are not in the workflow: a prompt made before they changed must not come back."""
        names = [str(row.get("name")) for part in (json.loads(rows or "[]"), *json.loads(others or "{}").values()) for row in part if row.get("enabled", True)]
        return json.dumps(triggers.listing(names))

    @classmethod
    def execute(cls, rows="[]", stage=loras.ANY, more=None, others="{}") -> io.NodeOutput:
        chosen = cls.chosen(rows)
        loras.check([name for name, _ in chosen], loras.STAGES.get(stage, ()))
        return io.NodeOutput(loras.joined(more, chosen, json.loads(others or "{}")))


class SceneReferences(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraSceneReferences", display_name="Scene References", category=CATEGORY,
            description="The nine reference pictures of one scene, and its first and last frame. The Image Studio fills them. Write @1, @2... in the prompt to name them.",
            inputs=[io.String.Input("slots", default="{}", advanced=True, tooltip="The slots, as the panel writes them")],
            outputs=[References.Output(display_name="references"), io.Image.Output(display_name="first_frame"), io.Image.Output(display_name="last_frame")])

    @classmethod
    def execute(cls, slots="{}") -> io.NodeOutput:
        data = json.loads(slots or "{}")
        frame = lambda key, name: library.kept_picture(data[key]["file"], name) if (data.get(key) or {}).get("file") else None
        return io.NodeOutput(casting.read_slots(data, library.kept_picture), frame("first", "the first frame"), frame("last", "the last frame"))


class StudioDirector(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraStudioDirector", display_name="Director", category=CATEGORY, is_output_node=True,
            description="The whole video: the look of every scene, the timeline and the finished film.",
            inputs=[
                Take.Input("take", optional=True, lazy=True, tooltip="From the Shot node. Its takes reach the timeline by themselves."),
                io.Audio.Input("music", optional=True, tooltip="Music under the whole film"),
                io.String.Input("title", default="My video", tooltip="Name of the saved files"),
                io.Combo.Input("shape", options=list(SHAPES), default="16:9 landscape"),
                io.String.Input("style", default="Live-action photograph, realistic, natural light.", multiline=True,
                                tooltip="Look of every scene"),
                io.String.Input("sound", default="Natural sound of the scene, no music.", multiline=True, tooltip="Sound of every scene"),
                io.Combo.Input("test_size", options=list(h3.TEST_AREAS), default="normal (0.5 MP)", tooltip="Size of the test takes"),
                io.Combo.Input("output", options=list(takes.OUTPUT_HEIGHTS), default="1080p", tooltip="Size of the final shots"),
                io.Int.Input("final_steps", default=8, min=1, max=50, tooltip="Steps of the final shot, without the turbo LoRA"),
                io.Float.Input("final_strength", default=0.25, min=0.05, max=1.0, step=0.05,
                               tooltip="How much the final shot redraws the test take. Low: same take. High: more detail, but it can change."),
                io.Float.Input("music_volume", default=0.3, min=0.0, max=2.0, step=0.05),
                io.Int.Input("crf", default=14, min=0, max=35, advanced=True, tooltip="Film: lower keeps more detail and makes a larger file"),
                io.String.Input("state", default="", advanced=True, tooltip="The scenes of this video. The panel keeps it."),
            ],
            outputs=[io.Video.Output(display_name="film")])

    @classmethod
    def check_lazy_status(cls, **values):
        return []  # the film is made of the takes of the timeline: joining it never makes a scene again

    @classmethod
    def execute(cls, title, music_volume, crf, state, music=None, **look) -> io.NodeOutput:
        ready = []
        for number, scene in enumerate(json.loads(state or "{}").get("scenes") or [], 1):
            if not scene.get("enabled", True):
                continue
            take = h3.stored_take((scene.get("take") or {}).get("key"))
            if take is None:
                raise ValueError(f"Scene {number} has no take: choose it in the timeline and make it, or switch it off")
            ready.append(take)
        if not ready:
            raise ValueError("The timeline has no scene to join")
        key = takes.fingerprint("film", [take["key"] for take in ready], crf, music_volume if music is not None else 0, music)
        path = takes.folder() / f"{key}.mp4"
        info = takes.film_info(ready) if path.exists() else takes.join_takes(ready, path, crf, music, music_volume)
        return io.NodeOutput(InputImpl.VideoFromFile(str(path)), ui={"malaombra_film": [{
            **info, "seconds": round(info["frames"] / takes.FPS, 2), "shots": len(ready), "title": title.strip() or "video",
            "tests": sum(take["quality"] == h3.TEST for take in ready), "video": takes.preview(path)}]})


NODE_CLASS_MAPPINGS = {node.define_schema().node_id: node for node in (
    StudioModels, StudioTextEncoders, StudioVaes, StudioTools, StudioLoras, SceneReferences, StudioDirector)}
NODE_DISPLAY_NAME_MAPPINGS = {name: node.define_schema().display_name for name, node in NODE_CLASS_MAPPINGS.items()}

from .malaombra.routes import register  # noqa: E402

register()
