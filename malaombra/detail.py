"""The second pass over a finished picture: which parts are made again, at the size where the model works, and what of the new ones is kept."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import math

import torch

from . import area, faces
from .pictures import resize

WHOLE, FACES = "whole picture", "faces"
FACTORS = {"× 1": 1.0, "× 1.5": 1.5, "× 2": 2.0}
LONGEST = 4096  # pixels: no picture grows over this
MOST = 2048 * 2048  # pixels that the model makes at once
LEAST, PART = 1024 * 1024, 1536 * 1536  # a smaller picture, or a smaller part of one, is made at this size and then shrunk
CLOSER = 4  # how many times larger, at most
LIGHT = (0.299, 0.587, 0.114)

# preset -> what it writes in the fields, that stay free to change. Measured with the face score on one portrait: 84, 75 and 95. With a
# denoise of 0.2 at the same size it was 65 to 71, and with 0.4 in two passes 48: Krea 2 Turbo adds spots and years to a face
WAYS = {
    "light: the person stays": {"enlarge": "× 1", "denoise": 0.1, "passes": 1, "only_texture": False},
    "strong: more new detail": {"enlarge": "× 1.5", "denoise": 0.2, "passes": 1, "only_texture": False},
    "only the texture": {"enlarge": "× 1", "denoise": 0.2, "passes": 1, "only_texture": True, "texture": 1.0},
}


@dataclass
class Part:
    box: tuple  # left, top, right, bottom in the picture
    size: tuple  # width and height at which the model makes it
    share: torch.Tensor | None = None  # how much of the new one is used at each point; None: all of it


@dataclass
class Plan:
    picture: torch.Tensor  # already with the size of the result
    parts: list
    made: list = field(default_factory=list)  # the new parts, in the same order


def grown(width: int, height: int, factor: float) -> tuple[int, int]:
    """The size of the result. The panel shows the same numbers: keep the two alike."""
    factor = max(1.0, min(factor, LONGEST / max(width, height)))
    return int(width * factor + 0.5), int(height * factor + 0.5)


def working(width: int, height: int, least: int) -> tuple[int, int]:
    """The size at which the model makes a part, in steps of 16 pixels."""
    pixels = width * height
    scale = math.sqrt(min(MOST, max(pixels, min(least, pixels * CLOSER ** 2))) / pixels)
    return tuple(max(64, int(side * scale / 16 + 0.5) * 16) for side in (width, height))


def rounded(box, width: int, height: int) -> torch.Tensor:
    """A mask (height, width) that is full in the middle of a box and fades towards its border, with round corners."""
    left, top, right, bottom = box
    across = ((torch.arange(width) + 0.5) - (left + right) / 2).abs() / ((right - left) / 2)
    down = ((torch.arange(height) + 0.5) - (top + bottom) / 2).abs() / ((bottom - top) / 2)
    far = (across[None] ** 3 + down[:, None] ** 3) ** (1 / 3)
    share = ((1 - far) / 0.25).clamp(0, 1)
    return share * share * (3 - 2 * share)


def plan(picture: torch.Tensor, factor: float, where: str, mask: torch.Tensor | None) -> Plan:
    """What the second pass has to make. A painted mask wins over the choice of the part."""
    picture = resize(picture[:1], *grown(picture.shape[2], picture.shape[1], factor)).cpu()
    height, width = picture.shape[1:3]
    painted, box = area.over(mask, picture)
    if box:
        left, top, right, bottom = box
        near = area.fading(box)
        share = area.soften(area.grow(painted[top:bottom, left:right], 2 * near), near)
        return Plan(picture, [Part(box, working(right - left, bottom - top, PART), share)])
    if where != FACES:
        return Plan(picture, [Part((0, 0, width, height), working(width, height, LEAST))])
    if problem := faces.missing():
        raise ValueError(problem.replace("The face score", "The area 'faces'"))
    parts = []
    for head in faces.head_boxes(picture):
        share = rounded(head, width, height)
        left, top, right, bottom = box = area.piece((share > 0).float())
        parts.append(Part(box, working(right - left, bottom - top, PART), share[top:bottom, left:right]))
    if not parts:
        raise ValueError("No face was found in this picture: choose the area 'whole picture', or paint a mask in INPUT")
    return Plan(picture, parts)


def pieces(todo: Plan):
    """The parts as pictures, each at the size where the model makes it."""
    for part in todo.parts:
        left, top, right, bottom = part.box
        yield resize(todo.picture[:, top:bottom, left:right], *part.size)


def with_made(todo: Plan, made: list) -> Plan:
    return replace(todo, made=made)


def blur(picture: torch.Tensor, pixels: int) -> torch.Tensor:
    """A picture (1, height, width, colours) without what is smaller than some pixels."""
    pixels = max(1, min(pixels, min(picture.shape[1:3]) - 1))
    side, pool, values = 2 * pixels + 1, torch.nn.functional.avg_pool2d, picture.movedim(-1, 1)
    for _ in range(2):  # twice a mean: nearly a Gaussian blur
        values = torch.nn.functional.pad(values, (pixels,) * 4, mode="replicate")
        values = pool(pool(values, (1, side), 1), (side, 1), 1)
    return values.movedim(1, -1)


def fine(picture: torch.Tensor) -> torch.Tensor:
    """The texture alone, in black and white: pores, single hairs, threads. Colours, light and shapes are not in it."""
    light = (picture * picture.new_tensor(LIGHT)).sum(-1, keepdim=True)
    return light - blur(light, max(1, round(max(picture.shape[1:3]) / 700)))


def taken(old: torch.Tensor, made: torch.Tensor, only_texture: bool, texture: float) -> torch.Tensor:
    """What of a new part goes in the picture: its texture, or all of it with the colours and the light that were there."""
    (tall, wide), (made_tall, made_wide) = old.shape[1:3], made.shape[1:3]
    new = resize(made, wide, tall)
    # a part over MOST was made smaller: what the model could not see is not lost
    seen = resize(resize(old, made_wide, made_tall), wide, tall) if made_wide * made_tall < wide * tall * 0.9 else old
    if only_texture:
        return (old + texture * (fine(new) - fine(seen))).clamp(0, 1)
    return (new + blur(old - new, max(8, max(wide, tall) // 24)) + (old - seen)).clamp(0, 1)


def put_together(done: Plan, only_texture: bool = False, texture: float = 1.0) -> torch.Tensor:
    """The picture with its new parts. What is outside them stays as it was."""
    result = done.picture.clone()
    for part, made in zip(done.parts, done.made, strict=True):
        left, top, right, bottom = part.box
        old = done.picture[:, top:bottom, left:right]
        new = taken(old, made[:1].to(old), only_texture, texture)
        now = result[:, top:bottom, left:right]
        result[:, top:bottom, left:right] = new if part.share is None else now + (new - now) * part.share[None, ..., None]
    return result
