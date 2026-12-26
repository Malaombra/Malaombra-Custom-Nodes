"""Plain picture work: tensors in [0, 1] shaped [1, height, width, 3]."""
from __future__ import annotations

import math
import re

import torch

SHAPES = {
    "16:9 landscape": (16, 9), "9:16 portrait": (9, 16), "1:1 square": (1, 1),
    "4:3 landscape": (4, 3), "3:4 portrait": (3, 4), "21:9 cinema": (21, 9),
}


def canvas(shape, area: int, multiple: int = 32) -> tuple[int, int]:
    """The largest size with this shape, a name or (width, height), whose area does not exceed `area`."""
    a, b = SHAPES[shape] if isinstance(shape, str) else shape
    best = None
    ideal = math.sqrt(area * a / b)
    for width in range(max(multiple, int(ideal * 0.85) // multiple * multiple), int(ideal * 1.1) + multiple, multiple):
        height = max(multiple, round(width * b / a / multiple) * multiple)
        if width * height > area:
            continue
        error = abs(math.log((width / height) / (a / b)))
        score = error * 3 + (1 - width * height / area)
        if best is None or score < best[0]:
            best = (score, width, height)
    return best[1], best[2]


def parse_colour(text: str) -> tuple[float, float, float]:
    match = re.fullmatch(r"#?([0-9a-fA-F]{6})", text.strip())
    if not match:
        raise ValueError(f"'{text}' is not a colour: write it as #D8D8D8")
    return tuple(int(match[1][i:i + 2], 16) / 255 for i in (0, 2, 4))


def plain(width: int, height: int, colour) -> torch.Tensor:
    return torch.tensor(colour, dtype=torch.float32).view(1, 1, 1, 3).expand(1, height, width, 3).clone()


def resize(image: torch.Tensor, width: int, height: int) -> torch.Tensor:
    import comfy.utils

    if image.shape[1:3] == (height, width):
        return image[..., :3]
    return comfy.utils.common_upscale(
        image[..., :3].movedim(-1, 1), width, height, "lanczos", "disabled").movedim(1, -1).clamp(0, 1)


def subject_box(mask: torch.Tensor, threshold: float = 0.5):
    """(left, top, right, bottom) of what the mask keeps, or None when it keeps nothing."""
    solid = mask > threshold
    rows = torch.nonzero(solid.sum(1) > max(1, mask.shape[1] * 0.004)).flatten()
    columns = torch.nonzero(solid.sum(0) > max(1, mask.shape[0] * 0.004)).flatten()
    if not len(rows) or not len(columns):
        return None
    return int(columns[0]), int(rows[0]), int(columns[-1]) + 1, int(rows[-1]) + 1


def head_box(mask: torch.Tensor):
    """A square around the head of one upright person, read from the outline alone.

    From the top of the outline down, the head widens and then narrows at the neck before the
    shoulders. Without a visible neck, as with long hair, the usual proportions are used.
    """
    box = subject_box(mask)
    if box is None:
        return None
    left, top, right, bottom = box
    solid = (mask[top:bottom] > 0.5).float()
    widths = solid.sum(1)
    height = bottom - top
    smooth = max(1, height // 60)
    widths = torch.nn.functional.avg_pool1d(
        widths.view(1, 1, -1), 2 * smooth + 1, 1, smooth, count_include_pad=False).flatten()
    search = widths[:max(8, int(height * 0.7))]
    neck = None
    for row in range(max(4, height // 25), len(search) - 1):
        above = float(search[:row].max())
        below = float(search[row:min(len(search), row + max(6, int(row * 0.6)))].max())
        if search[row] < above * 0.82 and below > above * 1.25 and search[row] <= search[row + 1]:
            neck = row
            break
    if neck is None:
        shape = height / (right - left)
        neck = int(height * (0.15 if shape > 2.2 else 0.4 if shape > 1.6 else 0.75))
    rows = solid[:max(4, neck)].sum(0)
    columns = torch.nonzero(rows > 0).flatten()
    centre = float(columns.float().mean()) if len(columns) else (left + right) / 2
    span = float(columns[-1] - columns[0]) if len(columns) else 0
    # hair wider than the head stays in; a portrait is never followed below its own edge
    side = min(max(neck * 1.35, span * 1.06), max(neck * 1.35, height * 1.1))
    return centre - side / 2, top - side * 0.08, side


def crop_square(image: torch.Tensor, x: float, y: float, side: float, colour) -> torch.Tensor:
    """A square crop that may leave the picture: what is outside takes the background colour."""
    side = max(16, int(round(side)))
    x, y = int(round(x)), int(round(y))
    output = plain(side, side, colour)
    height, width = image.shape[1:3]
    left, top, right, bottom = max(0, x), max(0, y), min(width, x + side), min(height, y + side)
    if right <= left or bottom <= top:
        raise ValueError("The crop is outside the picture: reduce the shift")
    output[:, top - y:bottom - y, left - x:right - x] = image[:, top:bottom, left:right, :3]
    return output


def board(images: list, layout: str = "auto", colour=(0.85, 0.85, 0.85), gap: int = 24, max_side: int = 2048) -> torch.Tensor:
    """Several pictures in one. Nothing is cropped or stretched."""
    images = [image[:1, ..., :3] for image in images]
    if not images:
        raise ValueError("Connect at least one picture")
    if len(images) == 1 and layout == "auto":
        image = images[0]
        scale = min(1.0, max_side / max(image.shape[1:3]))
        return resize(image, max(1, round(image.shape[2] * scale)), max(1, round(image.shape[1] * scale)))
    if layout == "row":
        rows = [images]
    elif layout == "column":
        rows = [[image] for image in images]
    else:
        ratios = [image.shape[2] / image.shape[1] for image in images]
        best = None
        for per_row in range(1, len(images) + 1):
            candidate = [images[i:i + per_row] for i in range(0, len(images), per_row)]
            sums = [sum(ratios[i:i + per_row]) for i in range(0, len(images), per_row)]
            shape = 1 / sum(1 / value for value in sums)
            score = abs(math.log(shape / 1.5))
            if best is None or score < best[0]:
                best = (score, candidate)
        rows = best[1]
    # every picture of a row has the same height, and every row the same width
    ratios = [sum(image.shape[2] / image.shape[1] for image in row) for row in rows]
    width = max_side
    for _ in range(2):
        heights = [(width - gap * (len(row) + 1)) / ratio for row, ratio in zip(rows, ratios)]
        total = sum(heights) + gap * (len(rows) + 1)
        if total <= max_side:
            break
        width = int(width * max_side / total)
    # no picture is enlarged beyond its own pixels
    needed = max(height / image.shape[1] for row, height in zip(rows, heights) for image in row)
    if needed > 1:
        width = max(64, int(width / needed))
        heights = [(width - gap * (len(row) + 1)) / ratio for row, ratio in zip(rows, ratios)]
    heights = [max(8, int(height)) for height in heights]
    output = plain(width, sum(heights) + gap * (len(rows) + 1), colour)
    y = gap
    for row, height in zip(rows, heights):
        x = gap
        for image in row:
            cell = max(8, int(height * image.shape[2] / image.shape[1]))
            cell = min(cell, width - x)
            output[:, y:y + height, x:x + cell] = resize(image, cell, height)
            x += cell + gap
        y += height + gap
    return output
