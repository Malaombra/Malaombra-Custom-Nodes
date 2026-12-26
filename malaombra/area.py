"""The part of a picture that an edit may change: the painted mask, the piece to work on, and how it goes back."""
from __future__ import annotations

import json

import numpy as np
import torch

from .pictures import resize

LEAST = 384  # pixels: a smaller piece shows a model too little of what is around


def paint(strokes: list, width: int, height: int) -> torch.Tensor:
    """The mask that these strokes draw, 1 where the edit may work. The same brush as web/mask.js: every measure is a part of the width."""
    from PIL import Image, ImageDraw

    page = Image.new("L", (width, height))
    draw = ImageDraw.Draw(page)
    for stroke in strokes:
        colour, thick = 0 if stroke.get("erase") else 255, max(1.0, float(stroke["size"]) * width)
        numbers = [float(number) * width for number in stroke["points"]]
        points = list(zip(numbers[::2], numbers[1::2]))
        for start, end in zip(points, points[1:]):
            draw.line([start, end], fill=colour, width=max(1, round(thick)))
        for x, y in points:
            draw.ellipse([x - thick / 2, y - thick / 2, x + thick / 2, y + thick / 2], fill=colour)
    return torch.from_numpy(np.asarray(page, dtype=np.float32) / 255)


def read(text: str):
    """What the INPUT node keeps: (the place of the picture, its strokes), or None when nothing is painted."""
    saved = json.loads(text or "null")
    if not isinstance(saved, dict) or not any(not stroke.get("erase") for stroke in saved.get("strokes") or []):
        return None
    return int(saved.get("picture", 0)), saved["strokes"]


def grow(mask: torch.Tensor, pixels: int) -> torch.Tensor:
    """A mask (height, width) larger by some pixels on every side."""
    # a mean that is not zero, first along the rows, then along the columns: max_pool2d takes minutes on a large picture
    side, pool, painted = 2 * pixels + 1, torch.nn.functional.avg_pool2d, (mask[None, None] > 0.5).float()
    painted = (pool(painted, (1, side), 1, (0, pixels)) > 1e-5).float()
    return (pool(painted, (side, 1), 1, (pixels, 0)) > 1e-5)[0, 0].float()


def soften(mask: torch.Tensor, pixels: int) -> torch.Tensor:
    """The same mask with an edge that fades over some pixels."""
    side, pool = 2 * pixels + 1, torch.nn.functional.avg_pool2d
    for _ in range(2):  # twice a mean: nearly a Gaussian blur
        padded = torch.nn.functional.pad(mask[None, None], (pixels,) * 4, mode="replicate")
        mask = pool(pool(padded, (1, side), 1), (side, 1), 1)[0, 0]
    return mask


def piece(mask: torch.Tensor):
    """(left, top, right, bottom) of the piece to work on: the mask and what is around it. None when the mask is empty."""
    rows, columns = (torch.nonzero(mask.amax(side) > 0.5).flatten() for side in (1, 0))
    if not len(rows):
        return None
    height, width = mask.shape
    top, bottom, left, right = int(rows[0]), int(rows[-1]) + 1, int(columns[0]), int(columns[-1]) + 1
    around = max(right - left, bottom - top)  # half of the longest side, on every side
    wide, tall = min(width, max(LEAST, right - left + around)), min(height, max(LEAST, bottom - top + around))
    x = min(max(0, (left + right - wide) // 2), width - wide)
    y = min(max(0, (top + bottom - tall) // 2), height - tall)
    return x, y, x + wide, y + tall


def over(mask, picture: torch.Tensor):
    """The first mask of a batch with the size of this picture, and its piece. (None, None) when there is no mask or it is empty."""
    if mask is None:
        return None, None
    painted = torch.nn.functional.interpolate(mask[:1, None].float(), tuple(picture.shape[1:3]), mode="nearest")[0, 0]
    box = piece(painted)
    return (painted, box) if box else (None, None)


def side_of(mask: torch.Tensor, box) -> str:
    """Where the painted area is in its piece, in words: at the border of a picture it is not in the middle."""
    left, top, right, bottom = box
    rows, columns = (torch.nonzero(mask.amax(side) > 0.5).flatten() for side in (1, 0))
    down = (int(rows[0] + rows[-1]) / 2 - top) / (bottom - top)
    across = (int(columns[0] + columns[-1]) / 2 - left) / (right - left)
    words = ["upper" if down < 0.4 else "lower" if down > 0.6 else "", "left" if across < 0.4 else "right" if across > 0.6 else ""]
    return " ".join([*filter(None, words), "part"]) if any(words) else "middle"


def fading(box) -> int:
    """How soft the edge is. It ends at four times these pixels from the painted area."""
    left, top, right, bottom = box
    return max(2, round(max(right - left, bottom - top) / 200))


def cut(picture: torch.Tensor, mask: torch.Tensor, box, width: int, height: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The piece at the size where the model works, and where it may work: the painted area with its edge."""
    left, top, right, bottom = box
    inside = grow(mask[top:bottom, left:right], 4 * fading(box))
    inside = torch.nn.functional.interpolate(inside[None, None], (height, width), mode="bilinear")[0]
    return resize(picture[:, top:bottom, left:right], width, height), inside


def put_back(picture: torch.Tensor, made: torch.Tensor, mask: torch.Tensor, box) -> torch.Tensor:
    """The picture with the edited piece inside the mask. Every other pixel stays as it was."""
    left, top, right, bottom = box
    made = resize(made, right - left, bottom - top)
    # the edge fades outside the painted area, so all of it is new
    near = fading(box)
    share = soften(grow(mask[top:bottom, left:right], 2 * near), near)[None, ..., None]
    result = picture[:1, ..., :3].clone()
    old = result[:, top:bottom, left:right]
    result[:, top:bottom, left:right] = torch.where(share > 0, old + (made[:1].to(old) - old) * share.to(old), old)
    return torch.cat([result, picture[:1, ..., 3:]], -1)
