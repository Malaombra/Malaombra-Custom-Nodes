"""Runs nodes that are already installed, whichever node API they were written for."""
from __future__ import annotations


def run_node(class_type: str, **inputs) -> tuple:
    import nodes

    node = nodes.NODE_CLASS_MAPPINGS.get(class_type)
    if node is None:
        raise RuntimeError(f"This node needs '{class_type}', which is not installed in ComfyUI")
    if hasattr(node, "define_schema"):
        output = node.execute(**inputs)
        return tuple(output.result or ())
    output = getattr(node(), node.FUNCTION)(**inputs)
    return tuple(output["result"] if isinstance(output, dict) else output)


def has_node(class_type: str) -> bool:
    import nodes

    return class_type in nodes.NODE_CLASS_MAPPINGS
