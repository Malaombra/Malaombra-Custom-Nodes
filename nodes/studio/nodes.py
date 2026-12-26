"""Models, LoRAs, the cast and the Director: what every scene of a video shares."""
from __future__ import annotations

import folder_paths
from comfy_api.latest import InputImpl, io
from comfy_api.latest._io import _DynamicGroup

from .malaombra import cast as casting
from .malaombra import h3, library, takes
from .malaombra.models import ModelStore
from .malaombra.pictures import SHAPES

Models = io.Custom("MALAOMBRA_MODELS")
Loras = io.Custom("MALAOMBRA_LORAS")
Take = io.Custom("MALAOMBRA_TAKE")

CATEGORY = "Malaombra/Studio"

# field, folder, words that pick the default, tooltip
FILES = [
    ("krea_model", "diffusion_models", "krea2_turbo fp8", "Krea 2: pictures from text"),
    ("krea_text", "text_encoders", "qwen3vl_4b fp8", "Text encoder of Krea 2"),
    ("krea_vae", "vae", "qwen_image_vae", "VAE of Krea 2"),
    ("qwen_model", "diffusion_models", "qwen_image_2.1 int8", "Qwen Image 2.1: sheets and pictures from other pictures"),
    ("qwen_text", "text_encoders", "qwen3vl_8b", "Text encoder of Qwen Image"),
    ("qwen_vae", "vae", "qwen_image_2.1_vae", "VAE of Qwen Image"),
    ("qwen_turbo", "loras", "qwen-image-2.1 turbo 6step", "Turbo LoRA of Qwen Image: pictures in 6 steps"),
    ("h3_reference_model", "diffusion_models", "h3 ref2va", "MiniMax H3 for references and character swap"),
    ("h3_frames_model", "diffusion_models", "h3 fl2va", "MiniMax H3 for first and last frame"),
    ("h3_text", "text_encoders", "minimax_h3 nvfp4", "Text encoder of MiniMax H3"),
    ("h3_video_vae", "vae", "h3_video_vae", "Video VAE of MiniMax H3"),
    ("h3_audio_vae", "vae", "h3_audio_vae", "Audio VAE of MiniMax H3"),
    ("h3_reference_turbo", "loras", "h3_ref2v_turbo_8step", "Turbo LoRA of the test takes made from references"),
    ("h3_frames_turbo", "loras", "h3_fl2v_turbo_8step", "Turbo LoRA of the test takes made from frames"),
    ("h3_latent_upscaler", "latent_upscale_models", "h3_latent_upscaler", "Enlarges the test take before the final shot"),
    ("background_removal", "background_removal", "birefnet", "Cuts people out of their background"),
]


def pick(files: list, words: str):
    wanted = words.lower().split()
    for name in files:
        if all(word in name.lower() for word in wanted):
            return name
    for name in files:
        if wanted[0] in name.lower():
            return name
    return "none"


class StudioModels(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        inputs = []
        for field, folder, words, tooltip in FILES:
            files = folder_paths.get_filename_list(folder)
            inputs.append(io.Combo.Input(field, options=["none", *files], default=pick(files, words), tooltip=tooltip))
        return io.Schema(
            node_id="MalaombraStudioModels", display_name="Studio Models", category=CATEGORY,
            description="The files of every model of the studio. Each one is loaded only when a node needs it.",
            inputs=inputs, outputs=[Models.Output(display_name="models")])

    @classmethod
    def execute(cls, **files) -> io.NodeOutput:
        return io.NodeOutput(ModelStore(files))


class StudioLoras(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraStudioLoras", display_name="LoRA List", category=CATEGORY,
            description="Any number of LoRAs for one stage. Choose LoRAs made for the model of that stage. The turbo LoRAs of the test takes are not added here.",
            inputs=[
                Loras.Input("more", optional=True, tooltip="Another list, applied before this one"),
                _DynamicGroup.Input("loras", min=0, max=20, group_name="LoRA", template=[
                    io.Combo.Input("lora_name", options=folder_paths.get_filename_list("loras")),
                    io.Float.Input("strength", default=1.0, min=-5.0, max=5.0, step=0.05),
                    io.Boolean.Input("enabled", default=True),
                ])],
            outputs=[Loras.Output(display_name="loras")])

    @classmethod
    def execute(cls, loras=None, more=None) -> io.NodeOutput:
        rows = [(row["lora_name"], float(row["strength"])) for row in loras or []
                if row.get("lora_name") and row.get("enabled") and row.get("strength")]
        return io.NodeOutput([*(more or []), *rows])


class StudioCharacter(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraStudioCharacter", display_name="Character", category=CATEGORY, is_output_node=True,
            description="Puts one person in the cast of the Director, or updates the person with the same name. Every picture takes one of the 9 places of MiniMax H3.",
            inputs=[
                io.String.Input("name", default="Anna", tooltip="Write @name in the prompt of a scene to call this person"),
                io.String.Input("description", default="", multiline=True, tooltip="A few words: hair, clothes, age. English works best."),
                io.Image.Input("sheet", tooltip="Character sheet: body and clothes, on a plain background"),
                io.Image.Input("face", optional=True, tooltip="Close-up of the face. Keeps the likeness, takes one more place."),
                io.Audio.Input("voice", optional=True, tooltip="A few seconds of this person's voice")],
            outputs=[])

    @classmethod
    def execute(cls, name, description, sheet, face=None, voice=None) -> io.NodeOutput:
        if not casting.mention_name(name):
            raise ValueError("Give the character a name")
        return io.NodeOutput(ui={"malaombra_person": [{
            "name": name.strip(), "description": description.strip(), "sheet": library.keep_picture(sheet),
            "face": None if face is None else library.keep_picture(face),
            "voice": None if voice is None else library.keep_sound(voice)}]})


class StudioPlace(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraStudioPlace", display_name="Place", category=CATEGORY, is_output_node=True,
            description="Puts one place in the Director, or updates the place with the same name. Its picture takes one of the 9 places of MiniMax H3.",
            inputs=[
                io.String.Input("name", default="Workshop", tooltip="Write @name in the prompt of a scene to use this place"),
                io.String.Input("description", default="", multiline=True, tooltip="A few words: objects, light, materials"),
                io.Image.Input("image")],
            outputs=[])

    @classmethod
    def execute(cls, name, description, image) -> io.NodeOutput:
        if not casting.mention_name(name):
            raise ValueError("Give the place a name")
        return io.NodeOutput(ui={"malaombra_place": [{
            "name": name.strip(), "description": description.strip(), "image": library.keep_picture(image)}]})


class CastPicture(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraCastPicture", display_name="Picture from the Cast", category=CATEGORY,
            description="A picture of a person or a place that is already in the Director, to use it in another picture.",
            inputs=[
                io.String.Input("name", default="Anna", tooltip="Name of the person or place, as in the Director"),
                io.Combo.Input("kind", options=["character sheet", "face close-up", "place picture"], default="character sheet"),
                io.String.Input("studio", default="", advanced=True, tooltip="Filled by the Director when the node runs")],
            outputs=[io.Image.Output(display_name="image")])

    @classmethod
    def execute(cls, name, kind, studio="") -> io.NodeOutput:
        return io.NodeOutput(library.find(library.read(studio), name, kind))


class StudioDirector(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraStudioDirector", display_name="Director", category=CATEGORY, is_output_node=True,
            description="The whole video: its cast, its places, the look of every scene, the timeline and the finished film.",
            inputs=[
                Take.Input("take", optional=True, lazy=True, tooltip="From the Shot node. Its takes reach the timeline by themselves."),
                io.Audio.Input("music", optional=True, tooltip="Music under the whole film"),
                io.String.Input("title", default="My video", tooltip="Name of the saved files"),
                io.Combo.Input("shape", options=list(SHAPES), default="16:9 landscape"),
                io.String.Input("style", default="Live-action photograph, realistic, natural light.", multiline=True,
                                tooltip="Look of every scene"),
                io.String.Input("sound", default="Natural sound of the scene, no music.", multiline=True, tooltip="Sound of every scene"),
                io.Combo.Input("merge", options=casting.MERGES, default=casting.MERGE_NONE,
                               tooltip="Puts more people in one picture: fewer pictures make a lighter generation"),
                io.Combo.Input("test_size", options=list(h3.TEST_AREAS), default="normal (0.5 MP)", tooltip="Size of the test takes"),
                io.Combo.Input("output", options=list(takes.OUTPUT_HEIGHTS), default="1080p", tooltip="Size of the final shots"),
                io.Int.Input("final_steps", default=8, min=1, max=50, tooltip="Steps of the final shot, without the turbo LoRA"),
                io.Float.Input("final_strength", default=0.25, min=0.05, max=1.0, step=0.05,
                               tooltip="How much the final shot redraws the test take. Low: same take. High: more detail, but it can change."),
                io.Float.Input("music_volume", default=0.3, min=0.0, max=2.0, step=0.05),
                io.String.Input("board_colour", default="#D8D8D8", advanced=True, tooltip="Background of the merged pictures"),
                io.Int.Input("crf", default=14, min=0, max=35, advanced=True, tooltip="Film: lower keeps more detail and makes a larger file"),
                io.String.Input("state", default="", advanced=True, tooltip="Cast, places and scenes of this video. The panel keeps it."),
            ],
            outputs=[io.Video.Output(display_name="film")])

    @classmethod
    def check_lazy_status(cls, **values):
        return []  # the film is made of the takes of the timeline: joining it never makes a scene again

    @classmethod
    def execute(cls, title, music_volume, crf, state, music=None, **look) -> io.NodeOutput:
        ready = []
        for number, scene in enumerate(library.read(state or '{"cast": []}').get("scenes") or [], 1):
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
    StudioModels, StudioLoras, StudioCharacter, StudioPlace, CastPicture, StudioDirector)}
NODE_DISPLAY_NAME_MAPPINGS = {name: node.define_schema().display_name for name, node in NODE_CLASS_MAPPINGS.items()}

from .malaombra.routes import register  # noqa: E402

register()
