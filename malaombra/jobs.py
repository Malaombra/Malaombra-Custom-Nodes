"""The jobs of ComfyUI's queue that work for one of the panels: each has the number of its test grid or batch in the request of its last node."""
from __future__ import annotations

import json


def asked_by(prompt, node: str, key: str) -> str:
    for step in (prompt if isinstance(prompt, dict) else {}).values():
        if isinstance(step, dict) and step.get("class_type") == node:
            try:
                return json.loads(step["inputs"].get("request") or "{}").get(key) or ""
            except (AttributeError, KeyError, TypeError, ValueError):
                return ""
    return ""


def waiting(queue, node: str, key: str) -> dict:
    """name -> how many of its pictures are still in the queue, also the one that is being made."""
    count: dict[str, int] = {}
    for item in [item for part in queue.get_current_queue_volatile() for item in part]:
        if name := asked_by(item[2], node, key):
            count[name] = count.get(name, 0) + 1
    return count


def stop(queue, node: str, key: str, name: str):
    """Takes the pictures of one name out of the queue. The other jobs stay."""
    while queue.delete_queue_item(lambda item: asked_by(item[2], node, key) == name):
        pass
    for item in queue.get_current_queue_volatile()[0]:
        if asked_by(item[2], node, key) == name:
            if hasattr(queue, "interrupt_if_running"):
                queue.interrupt_if_running(item[1])
            else:
                import nodes

                nodes.interrupt_processing()
