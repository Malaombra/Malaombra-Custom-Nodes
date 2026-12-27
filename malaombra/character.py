"""The character of the Character Studio: the pictures of one person, and the request that puts that person in a photo.

MiniMax H3 Image follows the pictures best when the request says who is in each one, what the result shows and what of each
part stays or changes. A description of the photo in words was tried too: the face came out less alike.
"""
from __future__ import annotations

import json
import re

MOST = 8  # pictures of one character: the model takes more, but each one makes it slower
OF_PHOTO, OF_CHARACTER, OF_PROMPT = CLOTHES = ["of the photo", "of the character", "as the prompt says"]
LOOKS = "the identity, facial features, hair, skin, age and body build"


def pictures_of(sheet: str) -> tuple[str, list[str]]:
    """The name and the picture files of the chosen character of a sheet, as the panel writes it."""
    data = json.loads(sheet or "{}")
    chosen = next((one for one in data.get("characters") or [] if one.get("name") == data.get("current")), None) or {}
    return str(chosen.get("name") or ""), [str(name) for name in chosen.get("pictures") or []]


def listed(names: list[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def request(count: int, photo: bool, clothes: str, wish: str) -> str:
    """The request for `count` pictures of the character, followed by the photo when there is one."""
    wish = wish.strip()
    if re.search(r"<Subject\s*1>", wish, re.IGNORECASE):
        return wish  # it was written whole by hand
    sheet = listed([f"<Picture {number}>" for number in range(1, count + 1)])
    who = f"The person in {sheet} is <Subject 1>."
    ending = wish if not wish or wish[-1] in ".!?" else f"{wish}."
    own = clothes == OF_CHARACTER
    if not photo:
        if not wish:
            raise ValueError("Without a photo to do again, write in the prompt what the new photo shows")
        kept = f"{LOOKS} remain, with the same clothes" if own else f"{LOOKS} remain, while the clothes change"
        return (f"{who} The target image is one single real photograph of <Subject 1>, not a sheet with more views. <Subject 1> is partially preserved; "
                f"{kept}, and the pose, the expression, the place and the light are new. In the new photograph: {ending}")
    at = f"<Picture {count + 1}>"
    changed = wish and f"In the target image there is also this change: {ending}"
    if own:  # the whole pictures of the sheet go in, with their poses: the request has to hold the pose of the photo tighter
        return " ".join(filter(None, [
            f"The person in {sheet}, with the face, the hair, the skin, the body build and the clothes, is <Subject 1>.",
            f"The pose of the person in {at}, with the arms, the hands, what the hands hold, the direction of the head and the gaze, is <Subject 2>.",
            f"The place, the light, the camera angle and the framing of {at} are <Subject 3>.",
            f"The target image is the photograph {at} with another person in it: <Subject 1> in <Subject 3>, in the pose of <Subject 2>.",
            f"<Subject 1> is partially preserved; {LOOKS} and the clothes remain, while the pose is replaced by <Subject 2>.",
            "<Subject 2> is fully preserved. <Subject 3> is fully preserved.",
            f"<Subject 1> wears the same clothes as in {sheet}, with their colours; the clothes that were in {at} are gone.",
            f"The arms and the hands of <Subject 1> are where the arms and the hands are in {at} and hold the same thing.", changed]))
    from_photo = clothes == OF_PHOTO
    return " ".join(filter(None, [
        who, f"The pose, the gesture, the expression and the gaze of the person in {at} are <Subject 2>.",
        f"The place, the light, the camera angle and the framing of {at} are <Subject 3>.",
        from_photo and f"The clothes worn in {at} are <Subject 4>.",
        f"The target image is a real photograph that shows <Subject 1> in <Subject 3> instead of the person who is in {at}, with <Subject 2>{' and wearing <Subject 4>' if from_photo else ''}.",
        f"<Subject 1> is partially preserved; {LOOKS} remain, while the pose and the expression and the clothes change.",
        "<Subject 2> is transferred to <Subject 1>.",
        from_photo and "<Subject 4> is transferred to <Subject 1> and fits the body of <Subject 1>.",
        "<Subject 3> is fully preserved.",
        f"The face and the hair of the person who was in {at} are gone: in their place are the face and the hair of <Subject 1>, lit by the light of <Subject 3>.",
        changed]))
