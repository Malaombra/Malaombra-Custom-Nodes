"""The test grid: the same edit with other samplers, schedulers or numbers, side by side."""
from __future__ import annotations

import json
import time

from comfy_api.latest import io

from .malaombra import trials

_started: dict[str, float] = {}  # request -> when ComfyUI began it
_last = {"grid": None}  # the grid of the picture before: the first one of a grid also loads the models


class TestGrid(io.ComfyNode):
    """One cell of a grid for each job. The panel asks for them and shows them; nothing goes in the carousels."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=trials.NODE, display_name="Test Grid", category="Malaombra/Images", is_output_node=True,
            description="Makes the same edit again with other values, for example each sampler with each scheduler, and shows the pictures side by side. They stay in the folder Tests of the Image Studio, out of the carousels.",
            inputs=[
                io.Image.Input("image", lazy=True, tooltip="The result of EDIT"),
                io.String.Input("grid", default="", advanced=True, tooltip="What changes along the columns and the rows, as the panel writes it"),
                io.String.Input("request", default="", advanced=True, tooltip="The cell that the panel asks for")],
            outputs=[])

    @classmethod
    def fingerprint_inputs(cls, request="", **_):
        _started.clear()
        _started[request] = time.monotonic()  # ComfyUI asks this when a job begins
        return request

    @classmethod
    def check_lazy_status(cls, image=None, grid="", request=""):
        return ["image"] if image is None and trials.wanted(json.loads(request or "{}")) else []

    @classmethod
    def execute(cls, image=None, grid="", request="") -> io.NodeOutput:
        asked = json.loads(request or "{}")
        if image is None or not trials.wanted(asked):
            return io.NodeOutput()
        began, same = _started.pop(request, None), _last["grid"] == asked["grid"]
        _last["grid"] = asked["grid"]
        trials.store(image[:1, ..., :3].clamp(0, 1), asked, time.monotonic() - began if began and same else None)
        return io.NodeOutput()


NODE_CLASS_MAPPINGS = {trials.NODE: TestGrid}
NODE_DISPLAY_NAME_MAPPINGS = {trials.NODE: "Test Grid"}
