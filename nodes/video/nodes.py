"""The shot: one node makes every scene of a video, one at a time, as the Director asks."""
from __future__ import annotations

from comfy_api.latest import InputImpl, io

from .malaombra import h3, library, takes

Models = io.Custom("MALAOMBRA_MODELS")
Loras = io.Custom("MALAOMBRA_LORAS")
Take = io.Custom("MALAOMBRA_TAKE")
References = io.Custom("MALAOMBRA_REFERENCES")

CATEGORY = "Malaombra/Video"


def send(node_id, **state):
    from server import PromptServer

    PromptServer.instance.send_sync("malaombra.studio", {"node": str(node_id), **state}, PromptServer.instance.client_id)


def card(take: dict) -> dict:
    folder = takes.folder()
    return {**{key: take[key] for key in ("key", "test_key", "frames", "width", "height", "quality", "seed", "mode", "pictures")},
            "seconds": round(take["frames"] / takes.FPS, 2), "video": takes.preview(folder / f"{take['key']}.mp4"),
            "picture": takes.preview(folder / f"{take['key']}-first.png")}


class StudioShot(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraStudioShot", display_name="Shot", category=CATEGORY, is_output_node=True,
            description="Makes the scene chosen in the timeline of the Director, in its own way. People and place come from the reference slots, the look of the video from the Director.",
            hidden=[io.Hidden.unique_id],
            inputs=[
                Models.Input("models"),
                Loras.Input("loras", optional=True, tooltip="LoRAs made for MiniMax H3. The turbo LoRA of the test takes is added by itself."),
                References.Input("references", optional=True, tooltip="The nine slots of this scene. Call them @1, @2... in the prompt."),
                io.Image.Input("first_frame", optional=True, lazy=True, tooltip="The video starts from this picture"),
                io.Image.Input("last_frame", optional=True, lazy=True, tooltip="The video ends on this picture"),
                io.Video.Input("source_video", optional=True, lazy=True, tooltip="Video whose people are replaced"),
                io.Audio.Input("audio", optional=True, lazy=True, tooltip="Voice, sound or music to follow. Call it <Audio 1> in the prompt."),
                io.Combo.Input("mode", options=h3.MODES, default=h3.MODE_REFERENCE),
                io.Combo.Input("start", options=h3.STARTS, default=h3.START_NEW, tooltip="How this scene joins the one before it"),
                io.Combo.Input("quality", options=h3.QUALITIES, default=h3.TEST,
                               tooltip="Test take: small, with the turbo LoRA. Final shot: the same take, redrawn at full size without it."),
                io.Int.Input("seconds", default=5, min=3, max=120, tooltip="Up to 15 seconds in one piece; longer scenes are made of clips joined without cuts"),
                io.String.Input("prompt", multiline=True, default="", tooltip="What happens. Call the pictures with the number of their slot, @1, or with their name, @anna. In long scenes, a line with --- starts the text of the next 10 seconds."),
                io.Int.Input("seed", default=1, min=0, max=0xffffffff, control_after_generate=False, tooltip="Another number, another take"),
                io.Float.Input("source_start", default=0.0, min=0.0, max=3600.0, step=0.1, advanced=True, tooltip="Second of the source video where the swap begins"),
                io.String.Input("studio", default="", advanced=True, tooltip="Filled by the Director when the scene is made"),
            ],
            outputs=[Take.Output(display_name="take"), io.Video.Output(display_name="video"), io.Image.Output(display_name="last_frame")])

    @classmethod
    def check_lazy_status(cls, mode, start, **values):
        needed = set()
        if start == h3.START_NEW and mode in h3.FROM_FIRST_FRAME:
            needed.add("first_frame")
        if mode == h3.MODE_FRAMES:
            needed.add("last_frame")
        if mode in (h3.MODE_REFERENCE, h3.MODE_REFERENCE_FRAME):
            needed.add("audio")
        if mode == h3.MODE_SWAP:
            needed.add("source_video")
        return [key for key in needed if key in values and values[key] is None]

    @classmethod
    def execute(cls, models, mode, start, quality, seconds, prompt, seed, source_start=0.0, studio="", loras=None, references=None, **media) -> io.NodeOutput:
        node_id = cls.hidden.unique_id
        data = library.read(studio)
        project = library.project(data, models, references)
        settings = {"mode": mode, "start": start, "quality": quality, "seconds": seconds, "prompt": prompt,
                    "seed": seed, "source_start": source_start, "loras": loras or []}
        # What this mode does not use may still arrive, already made for another scene: it must not change the take.
        used = cls.check_lazy_status(mode, start, **dict.fromkeys(media))
        media = {key: value for key, value in media.items() if value is not None and key in used}
        scene = data.get("scene")
        report = lambda phase, step, index, total: send(node_id, scene=scene, phase=phase, step=step, index=index, total=total)
        take = h3.Shot(project, settings, media, data.get("previous"), report).render()
        shown = {**card(take), "scene": scene, "signature": data.get("signature")}
        return io.NodeOutput({**take, "title": project["title"]}, InputImpl.VideoFromFile(take["path"]),
                             takes.load_frame(take["last_frame"]), ui={"malaombra_take": [shown]})


NODE_CLASS_MAPPINGS = {node.define_schema().node_id: node for node in (StudioShot,)}
NODE_DISPLAY_NAME_MAPPINGS = {name: node.define_schema().display_name for name, node in NODE_CLASS_MAPPINGS.items()}
