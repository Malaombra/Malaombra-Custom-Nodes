"""The words for MiniMax H3 Image: the pictures of a character sheet, and a new photo of that character.

It follows the pictures best when the request says who is in each one, what the result shows and what of each part stays or
changes. A description of the photo in words was tried too: the face came out less alike.
"""
from __future__ import annotations

from pathlib import Path
import re
from typing import NamedTuple

LOOKS = "the identity, facial features, hair, skin, age and body build"


def listed(names: list[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


# -- the sheet: every view is a picture of its own -------------------------------------------


class Sheet(NamedTuple):
    width: int
    height: int
    faces: bool  # whether the face is large enough to say how much it looks like the person
    views: dict  # name of the view, that is also the name of its file -> what it shows. The first one is the front
    text: str


_LEFT, _RIGHT = "the left side of the picture", "the right side of the picture"
_KEPT = "the identity, facial features, eye colour, hair, skin, marks of the skin, age and glasses"
_STUDIO = "Plain light grey seamless background, soft even studio light"
_WORN = "<Subject 1> wears the clothes of <image1>, that are visible at the neck and on the shoulders. "  # with photos in different clothes the shoulders came out bare


def _head(side):
    return (f"the head turned halfway to {side}: a three-quarter view, the nose points to {side}, both eyes visible, eyes looking where the nose points",
            f"the head turned fully to {side}: an exact side profile, the nose points to {side}, only one eye and one ear visible")


def _body(side):
    return (f"in a three-quarter front view: the whole body turned halfway to {side}, the nose, the chest and the toes point to {side} and a little towards the camera",
            f"in an exact side view: the whole body turned to {side}, the nose, the chest and the toes point to {side}, only one arm and one side of the face visible",
            f"in a three-quarter back view: seen from behind, the body turned halfway to {side}, the back faces the camera, the toes point away and to {side}, at most the edge of the cheek is visible")


SHEETS = {
    "face": Sheet(1024, 1024, True, {
        "front": "the face straight to the camera, seen exactly from the front, eyes looking into the lens",
        "three-quarter left": _head(_LEFT)[0], "three-quarter right": _head(_RIGHT)[0], "profile left": _head(_LEFT)[1], "profile right": _head(_RIGHT)[1],
        "from above": "the head tilted down and the face still straight to the camera, seen from above the forehead: the top of the head is visible, the eyes look up into the lens",
        "from below": "the head tilted back and the face still straight to the camera, seen from below the chin: the underside of the jaw and the nostrils are visible, the eyes look down into the lens",
    }, ("The person in <pictures> is <Subject 1>. The target image is one single close-up photograph of <Subject 1>, the head and the shoulders, with <view>. "
        f"<Subject 1> is partially preserved; {_KEPT} remain, while the pose, the light and the background change. {_WORN}Relaxed neutral expression, mouth closed. "
        f"{_STUDIO} from the front, 85 mm lens, sharp focus, natural skin texture with pores. One person, one view, no text.")),
    "body": Sheet(832, 1216, False, {
        "front": "seen exactly from the front: the face, the chest and the toes point at the camera",
        "front left": _body(_LEFT)[0], "left": _body(_LEFT)[1], "back left": _body(_LEFT)[2],
        "back": "seen exactly from behind: the back of the head, the back and the heels face the camera, the face is not visible",
        "back right": _body(_RIGHT)[2], "right": _body(_RIGHT)[1], "front right": _body(_RIGHT)[0],
    }, ("The person in <pictures> is <Subject 1>. The target image is one single full-length photograph of <Subject 1>, from the top of the head to the soles of the shoes, <view>. "
        f"<Subject 1> is partially preserved; {_KEPT}, the body build, the clothes and the shoes remain, while the pose, the light and the background change. "
        f"Standing upright, the arms relaxed at the sides, the feet on the floor. {_STUDIO}, camera at the height of the hips, 50 mm lens, sharp focus. "
        "One person, one view, some empty space above the head and below the feet, no text.")),
    "emotions": Sheet(1024, 1024, True, {
        "smile": "smiling warmly with the mouth closed: the corners of the mouth raised, the eyes slightly narrowed",
        "laugh": "laughing out loud: the mouth wide open, the upper teeth visible, the cheeks raised, the eyes narrowed",
        "surprised": "surprised: the eyebrows high, the eyes wide open, the mouth open in a round shape",
        "thoughtful": "thoughtful: the eyes looking up to one side, the lips pressed lightly, one eyebrow a little higher",
        "sad": "sad: the inner ends of the eyebrows raised, the eyes wet, the corners of the mouth down",
        "angry": "angry: the eyebrows pulled down and together, the eyes hard, the jaw tight, the lips pressed",
        "scared": "scared: the eyebrows raised and pulled together, the eyes wide open, the mouth half open and tense",
        "disgusted": "disgusted: the nose wrinkled, the upper lip raised, the eyes narrowed",
    }, ("The person in <pictures> is <Subject 1>. The target image is one single close-up photograph of <Subject 1>, the head and the shoulders, seen from the front, "
        "eyes and head towards the camera, and <Subject 1> is <view>. "
        f"<Subject 1> is partially preserved; {_KEPT} remain, while the expression, the light and the background change. {_WORN}The expression is strong, natural and easy to read. "
        f"{_STUDIO} from the front, 85 mm lens, sharp focus, natural skin texture with pores. One person, one view, no text.")),
}
PRESETS = {f"character sheet: {group}": group for group in SHEETS}  # the presets of EDIT that make a group


def view_request(text: str, group: str, view: str, count: int) -> str:
    """The request for one view: the text of the preset, also when it was changed by hand, with its two places filled in."""
    words = SHEETS[group].views[view]
    if "<view>" not in text:
        text = f"{text.rstrip()} In this photograph <Subject 1> is shown so: <view>."
    return text.replace("<pictures>", listed([f"<image{number}>" for number in range(1, count + 1)])).replace("<view>", words)


# -- a new photo of the character ------------------------------------------------------------

OF_PHOTO, OF_CHARACTER, OF_PROMPT = CLOTHES = ["of the photo", "of the character", "as the prompt says"]
# what a picture of INPUT gives: a photo is done again with the character in it, the others lend one thing to a new photo
POSE, OUTFIT, PLACE, PHOTO = ROLES = ["pose", "outfit", "place", "photo"]  # in this order: the model takes the last one as the scene


def choose(files: dict[str, list[Path]], own: bool) -> tuple[list[Path], list[Path]]:
    """The pictures of the sheet that go in, as (those of which only the head is needed, whole ones). More of them make it slower, not better."""
    faces = files.get("face") or files.get("emotions") or []
    body = files.get("body") or []
    if own:
        return (faces[:3], body[:2]) if body else ([], faces[:4])
    return (faces[:4] or body[:3]), []


def request(count: int, roles: list[str], clothes: str, wish: str) -> str:
    """The request for `count` pictures of the character, followed by one picture for each of the roles."""
    wish = wish.strip()
    if re.search(r"<Subject\s*1>", wish, re.IGNORECASE):
        return wish  # it was written whole by hand
    sheet = listed([f"<Picture {number}>" for number in range(1, count + 1)])
    at = {role: f"<Picture {count + place}>" for place, role in enumerate(roles, 1)}
    ending = wish if not wish or wish[-1] in ".!?" else f"{wish}."
    own = clothes == OF_CHARACTER and OUTFIT not in at
    write = _again if PHOTO in at else _new
    if write is _new and not wish and not at:
        raise ValueError("Without a picture in INPUT, write in the prompt what the new photo shows")
    return " ".join(filter(None, write(sheet, at, own, clothes == OF_PHOTO, ending)))


def _new(sheet, at, own, _, ending):
    pose, outfit, place = at.get(POSE), at.get(OUTFIT), at.get(PLACE)
    replaced = " and ".join(filter(None, (pose and "the pose is replaced by <Subject 2>", outfit and "the clothes by <Subject 4>" if pose else outfit and "the clothes are replaced by <Subject 4>", not own and not outfit and "the clothes change")))
    new = f"{'' if pose else 'the pose, '}the expression, the place and the light are new"
    return (
        f"The person in {sheet}{', with the face, the hair, the skin, the body build and the clothes,' if own else ''} is <Subject 1>.",
        pose and f"The pose of the person in {pose}, with the arms, the hands, the legs, the direction of the head and the framing, is <Subject 2>.",
        place and f"The place and the light of {place} are <Subject 3>.",
        outfit and f"The clothes in {outfit} are <Subject 4>.",
        f"The target image is one single real photograph of <Subject 1>{' in <Subject 3>' if place else ''}{', in the pose of <Subject 2>' if pose else ''}{', wearing <Subject 4>' if outfit else ''}, not a sheet with more views.",
        f"<Subject 1> is partially preserved; {LOOKS}{' and the clothes' if own else ''} remain, while {f'{replaced}, and ' if replaced else ''}{new}.",
        # without "only" and "every garment" the clothes of the pose stay, above all when it is a picture of the same person
        pose and f"<Subject 2> is transferred to <Subject 1>: only the position of the body. The face, the hair and all the clothes of the person who was in {pose} are gone{f', and so are the furniture, the room and the light of {pose}' if place else ''}.",
        place and f"<Subject 3> is fully preserved: everything around <Subject 1> is what {place} shows, lit by its light.",
        outfit and f"<Subject 4> is transferred to <Subject 1>: every garment that is worn in {outfit}, with its shape, pattern, colours and fabric, fits the body of <Subject 1>. The person, the pose and the place of {outfit} are gone.",
        ending and f"In the new photograph: {ending}")


def _again(sheet, at, own, from_photo, ending):
    photo, outfit = at[PHOTO], at.get(OUTFIT)
    changed = ending and f"In the target image there is also this change: {ending}"
    gone = f"The face and the hair of the person who was in {photo} are gone: in their place are the face and the hair of <Subject 1>, lit by the light of <Subject 3>."
    if own or outfit:  # other pictures go in with a pose of their own: the request has to hold the pose of the photo tighter
        return (
            f"The person in {sheet}{', with the face, the hair, the skin, the body build and the clothes,' if own else ''} is <Subject 1>.",
            outfit and f"The clothes in {outfit} are <Subject 4>.",
            f"The pose of the person in {photo}, with the arms, the hands, what the hands hold, the direction of the head and the gaze, is <Subject 2>.",
            f"The place, the light, the camera angle and the framing of {photo} are <Subject 3>.",
            f"The target image is the photograph {photo} with another person in it: <Subject 1> in <Subject 3>, in the pose of <Subject 2>{', wearing <Subject 4>' if outfit else ''}.",
            f"<Subject 1> is partially preserved; {LOOKS}{' and the clothes' if own else ''} remain, while the pose is replaced by <Subject 2>{'' if own else ' and the clothes by <Subject 4>'}.",
            "<Subject 2> is fully preserved. <Subject 3> is fully preserved.",
            own and f"<Subject 1> wears the same clothes as in {sheet}, with their colours; the clothes that were in {photo} are gone.",
            outfit and f"<Subject 4> is transferred to <Subject 1>: only the garments, with their shape, colours and fabric. The pose, the furniture and the place of {outfit} are gone, and so are the clothes that were in {photo}.",
            f"The arms and the hands of <Subject 1> are where the arms and the hands are in {photo} and hold the same thing.", outfit and gone, changed)
    return (
        f"The person in {sheet} is <Subject 1>.",
        f"The pose, the gesture, the expression and the gaze of the person in {photo} are <Subject 2>.",
        f"The place, the light, the camera angle and the framing of {photo} are <Subject 3>.",
        from_photo and f"The clothes worn in {photo} are <Subject 4>.",
        f"The target image is a real photograph that shows <Subject 1> in <Subject 3> instead of the person who is in {photo}, with <Subject 2>{' and wearing <Subject 4>' if from_photo else ''}.",
        f"<Subject 1> is partially preserved; {LOOKS} remain, while the pose and the expression and the clothes change.",
        "<Subject 2> is transferred to <Subject 1>.",
        from_photo and "<Subject 4> is transferred to <Subject 1> and fits the body of <Subject 1>.",
        "<Subject 3> is fully preserved.", gone, changed)
