"""A whole folder through ENLARGE."""
from __future__ import annotations

import json

from comfy_api.latest import io

from .malaombra import batches


class BatchEnlarge(io.ComfyNode):
    """One picture for each job. The panel asks for them; the results go in a folder of their own, not in the carousels."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=batches.NODE, display_name="Enlarge a Folder", category="Malaombra/Images", is_output_node=True,
            description="Enlarges all the pictures of a folder with the settings of ENLARGE. Those that already have the chosen size are skipped. The results go in Output/batch-upscale-<date and time> of the Image Studio.",
            inputs=[
                io.Image.Input("image", lazy=True, tooltip="The result of ENLARGE"),
                io.String.Input("folder", default="", advanced=True, tooltip="The folder and the size, as the panel writes them"),
                io.String.Input("request", default="", advanced=True, tooltip="The picture that the panel asks for")],
            outputs=[])

    @classmethod
    def check_lazy_status(cls, image=None, folder="", request=""):
        return ["image"] if image is None and json.loads(request or "{}").get(batches.KEY) else []

    @classmethod
    def execute(cls, image=None, folder="", request="") -> io.NodeOutput:
        if image is not None and (asked := json.loads(request or "{}")).get(batches.KEY):
            batches.store(image[:1, ..., :3].clamp(0, 1), asked)
        return io.NodeOutput()


NODE_CLASS_MAPPINGS = {batches.NODE: BatchEnlarge}
NODE_DISPLAY_NAME_MAPPINGS = {batches.NODE: "Enlarge a Folder"}
