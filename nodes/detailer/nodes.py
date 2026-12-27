"""The steps of DETAILER, the second pass over a finished picture. It makes the picture again starting from itself, so it goes after any flow."""
from __future__ import annotations

import comfy.samplers
from comfy_api.latest import io

from .malaombra import detail, triggers
from .malaombra.bridge import run_node
from .malaombra.loras import for_model
from .malaombra.models import LORAS

Models = io.Custom("MALAOMBRA_MODELS")
Loras = io.Custom("MALAOMBRA_LORAS")
Pictures = io.Custom("MALAOMBRA_PICTURES")
Detail = io.Custom("MALAOMBRA_DETAIL")

STEPS = "Malaombra/Images/Steps"
FLOW = "detailer"
# It names nothing that the picture may not have. "Detailed skin" and the like give Krea 2 pores that are too large.
NEUTRAL = "The same picture, sharp and natural, with real materials and soft natural light."


class DetailerPrompt(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraDetailerPrompt", display_name="Prompt of the Detailer", category=STEPS,
            description="What the picture shows. Without a text it is the prompt of GENERATE, when the picture comes from there by itself, or a neutral one. The trigger words of the LoRAs are added.",
            inputs=[
                Pictures.Input("pictures"),
                io.String.Input("prompt", multiline=True, default="", tooltip="What the picture shows, in a few words. It can stay empty. Do not ask for 'detailed skin': the pores become too large"),
                Loras.Input("loras", optional=True), Models.Input("models", optional=True)],
            outputs=[io.String.Output(display_name="text")])

    @classmethod
    def execute(cls, pictures, prompt="", loras=None, models=None) -> io.NodeOutput:
        text = prompt.strip() or getattr(pictures, "prompt", "").strip() or NEUTRAL
        return io.NodeOutput(triggers.written(text, for_model(loras, LORAS[models.flow_family(FLOW)]) if models is not None else loras))


class DetailerParts(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraDetailerParts", display_name="Parts to Make Again", category=STEPS,
            description="Enlarges the picture and cuts out what the model makes again: all of it, every face, or the painted mask. Small parts are made larger than they are, so they get more detail.",
            inputs=[
                Pictures.Input("pictures"),
                io.Combo.Input("way", display_name="preset", options=list(detail.WAYS), extra_dict={"malaombra_ways": detail.WAYS},
                               tooltip="Fills the fields below, that you can still change"),
                io.Combo.Input("area", options=[detail.WHOLE, detail.FACES], default=detail.WHOLE,
                               tooltip="Faces: only the heads are made again, each one from near. A mask painted in INPUT wins over this"),
                io.Combo.Input("enlarge", options=list(detail.FACTORS), default="× 1", tooltip=f"The size of the result. No side goes over {detail.LONGEST} pixels"),
                io.Mask.Input("mask", optional=True)],
            outputs=[Detail.Output(display_name="parts")])

    @classmethod
    def execute(cls, pictures, way, area, enlarge, mask=None) -> io.NodeOutput:
        return io.NodeOutput(detail.plan(pictures[0], detail.FACTORS[enlarge], area, mask))


class DetailerPasses(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraDetailerPasses", display_name="Make the Parts Again", category=STEPS,
            description="Every part starts from itself and is made again a little, once or more times.",
            inputs=[
                Detail.Input("parts"), io.Model.Input("model"), io.Vae.Input("vae"), io.Conditioning.Input("positive"), io.Conditioning.Input("negative"),
                io.Float.Input("denoise", default=0.1, min=0.01, max=1.0, step=0.01, tooltip="How much is made again. Up to 0.12: the person stays. From 0.2 the skin gets spots and years, from 0.3 it is another face"),
                io.Int.Input("passes", default=1, min=1, max=4, tooltip="How many times, each one from the result of the one before. Spots and wrinkles grow with every pass"),
                io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff, control_after_generate=True),
                io.Int.Input("steps", default=8, min=1, max=100, tooltip="All of them are used, also with a low denoise"),
                io.Float.Input("cfg", default=1.0, min=0.0, max=30.0, step=0.1, tooltip="1 for Krea 2 Turbo: higher takes twice the time"),
                io.Combo.Input("sampler_name", options=comfy.samplers.KSampler.SAMPLERS, default="euler"),
                io.Combo.Input("scheduler", options=comfy.samplers.KSampler.SCHEDULERS, default="beta")],
            outputs=[Detail.Output(display_name="parts")])

    @classmethod
    def execute(cls, parts, model, vae, positive, negative, denoise, passes, seed, steps, cfg, sampler_name, scheduler) -> io.NodeOutput:
        made = []
        for piece in detail.pieces(parts):
            latent = run_node("VAEEncode", pixels=piece, vae=vae)[0]
            for turn in range(passes):
                latent = run_node("KSampler", model=model, seed=seed + turn, steps=steps, cfg=cfg, sampler_name=sampler_name, scheduler=scheduler,
                                  positive=positive, negative=negative, latent_image=latent, denoise=denoise)[0]
            made.append(run_node("VAEDecode", vae=vae, samples=latent)[0].cpu())
        return io.NodeOutput(detail.with_made(parts, made))


class DetailerResult(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MalaombraDetailerResult", display_name="What to Keep of the New Parts", category=STEPS,
            description="Puts the new parts back in the picture, with the colours that were there. Or takes only their fine texture: shapes, colours and light stay those of the picture. Changing it does not make the parts again.",
            inputs=[
                Detail.Input("parts"),
                io.Boolean.Input("only_texture", default=False, tooltip="On: only pores, single hairs and threads come from the new parts. The face stays the same"),
                io.Float.Input("texture", default=1.0, min=0.0, max=3.0, step=0.05, tooltip="How much of that texture. 0: the picture as it was, 1: that of the new parts, more: stronger")],
            outputs=[io.Image.Output(display_name="image")])

    @classmethod
    def execute(cls, parts, only_texture, texture) -> io.NodeOutput:
        return io.NodeOutput(detail.put_together(parts, only_texture, texture))


NODE_CLASS_MAPPINGS = {node.define_schema().node_id: node for node in (DetailerPrompt, DetailerParts, DetailerPasses, DetailerResult)}
NODE_DISPLAY_NAME_MAPPINGS = {name: node.define_schema().display_name for name, node in NODE_CLASS_MAPPINGS.items()}
