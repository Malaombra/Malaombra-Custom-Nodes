"""The node with the settings of Telegram. The bot sends the pictures: see malaombra/telegram.py."""
from __future__ import annotations

from comfy_api.latest import io

from .malaombra import telegram


class Telegram(io.ComfyNode):
    """Only a panel: nothing of it is in the workflow, so nobody who gets the workflow finds the bot or the group."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id=telegram.NODE, display_name="Telegram", category="Malaombra/Images",
            description="Sends pictures of the Image Studio to a group or a channel of Telegram, with a bot of yours: with the button Telegram under the carousels, or by itself when a flow is done.",
            inputs=[], outputs=[])

    @classmethod
    def execute(cls) -> io.NodeOutput:
        return io.NodeOutput()


NODE_CLASS_MAPPINGS = {telegram.NODE: Telegram}
NODE_DISPLAY_NAME_MAPPINGS = {telegram.NODE: "Telegram"}
