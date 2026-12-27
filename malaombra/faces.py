"""How much the people of a picture still look like themselves: finds the faces, reads each one, and compares them.

SCRFD finds the faces and their five points, LVFace turns each face into 512 numbers that change little with light, pose and
expression, and much with the person. Both run on the processor, so they never wait for the graphics card. What was read stays
in memory only: nothing about a face is written on the disk.
"""
from __future__ import annotations

from collections import OrderedDict
import os
from pathlib import Path
import threading

import numpy as np

FOLDER = "detection"
FILES = {"finder": ("scrfd_10g_bnkps.onnx", "https://huggingface.co/fal/AuraFace-v1"),
         "reader": ("LVFace-B_Glint360K.onnx", "https://huggingface.co/bytedance-research/LVFace")}
SIDE = 640  # pixels: the size that SCRFD was made for
SURE, OVERLAP = 0.5, 0.4
FACE = 112  # pixels of a face for LVFace, with the eyes, the nose and the mouth always in the same place
POINTS = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)
SMALL = 40  # pixels between the ends of a face: below, the answer says little
MOST = 6  # faces of a picture, the largest first
AT_ONCE = 16  # results in one question

_open: dict = {}
_read: OrderedDict = OrderedDict()  # (name, date, size) -> faces
_lock = threading.Lock()


def file(part: str) -> Path | None:
    """Where one of the two models is: in any folder that ComfyUI knows for `detection`, also inside a folder of its own."""
    import folder_paths

    name = FILES[part][0]
    for root in folder_paths.get_folder_paths(FOLDER):
        found = next(Path(root).rglob(name), None) if Path(root).is_dir() else None
        if found:
            return found
    return None


def missing() -> str:
    """What is not installed yet, in words. Empty when the score can work."""
    lost = [f"{name} from {source}" for part, (name, source) in FILES.items() if file(part) is None]
    if lost:
        return f"The face score needs {' and '.join(lost)} in the folder models/{FOLDER}"
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return "The face score needs the Python package onnxruntime in the environment of ComfyUI"
    return ""


def session(part: str):
    if part not in _open:
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.log_severity_level = 3
        options.intra_op_num_threads = max(1, (os.cpu_count() or 2) // 2)  # the rest is for ComfyUI
        _open[part] = onnxruntime.InferenceSession(str(file(part)), options, providers=["CPUExecutionProvider"])
    return _open[part]


def boxes_of(outputs, scale: float):
    """The answers of SCRFD, one group for each step of its grid, as (box, points, confidence) in pixels of the picture."""
    count, found = len(outputs) // 3, []
    for level, step in enumerate((8, 16, 32)[:count]):
        sure, sides, points = outputs[level].reshape(-1), outputs[level + count].reshape(-1, 4), outputs[level + 2 * count].reshape(-1, 5, 2)
        cells = SIDE // step
        rows, columns = np.divmod(np.arange(cells * cells).repeat(2), cells)  # two anchors in each cell
        centre = np.stack([columns, rows], 1).astype(np.float32) * step
        for at in np.flatnonzero(sure >= SURE):
            x, y = centre[at]
            left, top, right, bottom = sides[at] * step
            found.append((np.array([x - left, y - top, x + right, y + bottom]) / scale, (centre[at] + points[at] * step) / scale, float(sure[at])))
    return found


def alone(found):
    """One answer for each face: of those that lie on each other the surest stays."""
    kept = []
    for face in sorted(found, key=lambda face: -face[2]):
        box = face[0]
        area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
        for other, _, _ in kept:
            width, height = min(box[2], other[2]) - max(box[0], other[0]), min(box[3], other[3]) - max(box[1], other[1])
            shared = max(0.0, width) * max(0.0, height)
            if shared > OVERLAP * (area + (other[2] - other[0]) * (other[3] - other[1]) - shared):
                break
        else:
            kept.append(face)
    return kept


def find(picture) -> list:
    """The faces of a PIL picture. One that fills the frame is found when there is empty space around it."""
    from PIL import Image

    for room in (1.0, 2.0):
        scale = SIDE / (max(picture.size) * room)
        small = picture.resize([max(1, round(side * scale)) for side in picture.size], Image.Resampling.LANCZOS if scale < 1 else Image.Resampling.BICUBIC)
        sheet = Image.new("RGB", (SIDE, SIDE))
        corner = tuple(int((SIDE - side) / 2) for side in small.size) if room > 1 else (0, 0)
        sheet.paste(small, corner)
        values = (np.asarray(sheet, np.float32)[..., ::-1] - 127.5) / 128  # SCRFD reads blue, green, red
        model = session("finder")
        found = alone(boxes_of(model.run(None, {model.get_inputs()[0].name: np.ascontiguousarray(values.transpose(2, 0, 1)[None])}), scale))
        if found:
            shift = np.array(corner, np.float32) / scale
            return [(box - np.tile(shift, 2), points - shift, sure) for box, points, sure in found]
    return []


def upright(points) -> np.ndarray:
    """The turn, the size and the shift that bring five points to their places: the least squares of Umeyama, as ArcFace does."""
    centre, goal = points.mean(0), POINTS.mean(0)
    here, there = points - centre, POINTS - goal
    left, sizes, right = np.linalg.svd(there.T @ here / len(points))
    sign = np.array([1.0, np.sign(np.linalg.det(left) * np.linalg.det(right))])
    turn = left @ np.diag(sign) @ right
    turn = turn * (sizes * sign).sum() / here.var(0).sum()
    return np.hstack([turn, (goal - turn @ centre)[:, None]])


def cut(picture, points):
    """The face alone, upright, always of the same size."""
    from PIL import Image

    matrix = upright(points)
    size = float(np.sqrt(abs(np.linalg.det(matrix[:, :2]))))
    if size < 0.5:  # first a smaller picture: taking few points of a large one would lose the detail between them
        picture = picture.reduce(int(1 / size))
        matrix[:, :2] *= int(1 / size)
    back = np.linalg.inv(np.vstack([matrix, [0, 0, 1]]))[:2]
    return picture.transform((FACE, FACE), Image.Transform.AFFINE, back.flatten(), Image.Resampling.BICUBIC)


def side_view(points) -> float:
    """How much a face looks to one side: 0 to the front, 1 or more in profile."""
    eyes = points[1] - points[0]
    along = float(np.dot(points[2] - points[0], eyes) / max(1e-6, np.dot(eyes, eyes)))
    return abs(along - 0.5) * 2


def looks_down(points) -> float:
    """Where the nose is between the eyes and the mouth: about the middle for a face that looks at the camera."""
    eyes, mouth = (points[0] + points[1]) / 2, (points[3] + points[4]) / 2
    down = mouth - eyes
    return float(np.dot(points[2] - eyes, down) / max(1e-6, np.dot(down, down)))


def read(picture) -> list[dict]:
    """The faces of a PIL picture, the largest first: where, how large, and the numbers that tell the person."""
    picture = picture.convert("RGB")
    found = sorted(find(picture), key=lambda face: -(face[0][2] - face[0][0]) * (face[0][3] - face[0][1]))[:MOST]
    if not found:
        return []
    faces = np.stack([(np.asarray(cut(picture, points), np.float32) - 127.5) / 127.5 for _, points, _ in found]).transpose(0, 3, 1, 2)
    model = session("reader")
    # the mirrored face says the same person: the sum of the two is steadier
    numbers = [model.run(None, {model.get_inputs()[0].name: np.ascontiguousarray(side)})[0] for side in (faces, faces[..., ::-1])]
    numbers = numbers[0] + numbers[1]
    numbers /= np.linalg.norm(numbers, axis=1, keepdims=True)
    return [{"box": box, "size": float(min(box[2] - box[0], box[3] - box[1])), "side": side_view(points), "down": looks_down(points), "numbers": one} for (box, points, _), one in zip(found, numbers)]


def around(box, size: tuple[int, int]) -> tuple[int, int, int, int]:
    """The whole head around a face, hair included and almost no clothes, inside a picture of this size."""
    left, top, right, bottom = map(float, box)
    side = max(right - left, bottom - top)
    return (max(0, int(left - side * 0.75)), max(0, int(top - side * 0.65)), min(size[0], int(right + side * 0.75)), min(size[1], int(bottom + side * 0.3)))


def photo(picture):
    """A tensor of ComfyUI as a PIL picture."""
    from PIL import Image

    return Image.fromarray((picture[0, ..., :3].clamp(0, 1).cpu().numpy() * 255 + 0.5).astype(np.uint8))


def heads(pictures: list, share: float = 1.0) -> list:
    """The head of the largest face of each picture, as tensors. Pictures without a face are left out, and those where the head takes more than `share`."""
    import torch

    found = []
    for picture in pictures:
        image = photo(picture)
        with _lock:
            faces = find(image)
        if faces:
            left, top, right, bottom = around(max((box for box, _, _ in faces), key=lambda box: (box[2] - box[0]) * (box[3] - box[1])), image.size)
            head = picture[:1, top:bottom, left:right, :3]
            if min(head.shape[1:3]) < 8 or (right - left) * (bottom - top) > share * image.width * image.height:
                continue
            grow = 768 / max(head.shape[1:3])
            if grow > 1:
                size = [max(1, round(side * grow)) for side in head.shape[1:3]]
                head = torch.nn.functional.interpolate(head.movedim(-1, 1), size=size, mode="bicubic", antialias=True).movedim(1, -1).clamp(0, 1)
            found.append(head)
    return found


def faces_of(path: Path) -> list[dict]:
    """The faces of a file, read once for each version of it."""
    from PIL import Image, ImageOps

    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    with _lock:  # one at a time: the processor is also of ComfyUI
        if key not in _read:
            with Image.open(path) as picture:
                _read[key] = read(ImageOps.exif_transpose(picture))
            while len(_read) > 2000:
                _read.popitem(last=False)
        _read.move_to_end(key)
        return _read[key]


# How alike two faces are, from 0 to 100. The measures come from pictures made here: the same photo saved again, darker, turned or
# in grey stays above 85; an edit that keeps the person above 75; one that puts in another person falls below 35. Two different
# photos of one person are less alike than a photo and its edit, so a reference has a scale of its own.
SCALES = {"photo": (75, 45), "person": (50, 35)}  # the same person from the first number up, another one below the second
TURNED, TILTED = 0.35, 0.12  # how much the angle of two faces may differ: beyond, the number is lower than it should be


def says(score: int, scale: str) -> str:
    same, other = SCALES[scale]
    return "same" if score >= same else "close" if score >= other else "changed"


def doubt(face: dict, others: list) -> str:
    """Why the number says little: a tiny face, or none of the others is seen from the same angle. Empty when it can be trusted."""
    if min(face["size"], max(other["size"] for other in others)) < SMALL:
        return "a very small face says little"
    apart = lambda other: abs(face["side"] - other["side"]) > TURNED or abs(face["down"] - other["down"]) > TILTED
    return "seen from another angle, so the number is lower than it should be" if all(map(apart, others)) else ""


def answer(score: float, scale: str, face: dict, others: list) -> dict:
    points = max(0, min(100, round(score * 100)))
    found = says(points, scale)
    return {"score": points, "says": found, "why": "" if found == "same" else doubt(face, others)}


def main_faces(faces: list) -> list:
    """The people of a picture, without the small faces behind them."""
    return [face for face in faces if face["size"] >= faces[0]["size"] / 3]


def as_photo(before: list, after: list) -> dict | None:
    """The same shot before and after: every person is looked for in the result, and the one that changed most counts."""
    pairs, free = [], list(range(len(after)))
    alike = sorted(((float(old["numbers"] @ new["numbers"]), a, b) for a, old in enumerate(main_faces(before)) for b, new in enumerate(after)), reverse=True) if before else []
    done = set()
    for score, a, b in alike:
        if a not in done and b in free:
            done.add(a)
            free.remove(b)
            pairs.append(answer(score, "photo", after[b], [before[a]]))
    return min(pairs, key=lambda pair: pair["score"]) if pairs else None


def as_person(references: list[list], after: list) -> dict | None:
    """One person in one or more other pictures: the result is compared with all of them together."""
    known = [face for faces in references for face in main_faces(faces)] if any(references) else []
    if not known or not after:
        return None
    clear = [face for face in known if face["size"] >= SMALL and face["side"] < 1] or known  # a profile has half of the face
    together = np.sum([face["numbers"] for face in clear], 0)
    together /= np.linalg.norm(together)
    score, face = max(((float(together @ face["numbers"]), face) for face in after), key=lambda pair: pair[0])
    return answer(score, "person", face, known)


def alike(picture, references: list[Path]) -> dict:
    """How much the face of a new picture looks like one person: what is written in its file. Empty when nothing can be compared."""
    if missing() or not any(known := [faces_of(path) for path in references]):
        return {}
    with _lock:
        found = read(photo(picture))
    said = as_person(known, found)
    return {key: said[key] for key in ("score", "says", "why") if said[key] != ""} if said else {"score": 0, "says": "changed", "why": "no face found"}


def compare(result: Path, before: Path | None, others: list[Path], character: list[Path]) -> dict:
    """What the panel shows for one result. `of` says with what the first number was measured."""
    after = faces_of(result)
    if not after:
        return {"none": "no face in the result"}
    lines = []
    if character:
        lines.append(("character", as_person([faces_of(path) for path in character], after)))
    if before:
        lines.append(("photo", as_photo(faces_of(before), after)))
    lines += [(path.name, as_person([faces_of(path)], after)) for path in others]
    lines = [{"of": of, **line} for of, line in lines if line]
    if not lines:
        return {"none": "no face to compare it with"}
    # a swap must look like the picture that gives the person: when the first one is lost, another that is found counts
    first = lines[0] if lines[0]["of"] == "character" or lines[0]["says"] != "changed" else max(lines, key=lambda line: (line["says"] != "changed", line["score"]))
    return {**first, "all": lines}


def measure(results) -> list[dict]:
    """The answers for the results of the Image Studio. An original that was deleted is left out."""
    from . import shelf

    lost = missing()
    if lost:
        raise ValueError(lost)
    if not isinstance(results, list) or len(results) > AT_ONCE or not all(isinstance(asked, dict) for asked in results):
        raise ValueError(f"Say which results to measure, up to {AT_ONCE} at a time")

    def there(names):
        for name in names or []:
            try:
                yield shelf.find(name)
            except (FileNotFoundError, ValueError):
                pass

    answers = []
    for asked in results:
        result, before = next(there([asked.get("filename")]), None), next(there([asked.get("before")]), None)
        others = [path for path in there(asked.get("from")) if path != before]
        answers.append(compare(result, before, others, list(there(asked.get("character")))) if result else {"none": "the result is gone"})
    return answers
