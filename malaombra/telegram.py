"""Sends pictures of the Image Studio to one group or channel of Telegram, with a bot of the user.

The address of every call holds the token, so no error of the network is ever shown or logged as it is.
"""
from __future__ import annotations

import http.client
import io
import json
import logging
import os
from pathlib import Path
import queue
import re
import ssl
import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

from . import shelf, vault
from .kept import Kept

NODE = "MalaombraTelegram"
API = "https://api.telegram.org"
SECRET = "Malaombra Image Studio: Telegram bot"  # the name in the Credential Manager
TOKEN = r"\d{3,20}:[\w-]{20,100}"
PLACES = ("group", "supergroup", "channel")
NEWS = json.dumps(["message", "channel_post", "my_chat_member"])  # what Telegram has to tell: it remembers what another program asked for
FLOWS = ("generate", "edit", "detailer", "join", "upscale", "background")  # those that give their pictures to the carousels
WAYS = {"file": "document", "photo": "photo"}
START = {"auto": False, "flows": ["upscale"], "way": "file"}
ALBUM, HEAVIEST = 10, 49_000_000  # what Telegram takes at once: pictures, and bytes
LONGEST = 2560  # pixels of the long side of a photo: Telegram makes it smaller in any case
CLEAN = {b"IHDR", b"PLTE", b"IDAT", b"IEND", b"tRNS", b"gAMA", b"cHRM", b"sRGB", b"iCCP", b"sBIT", b"cICP", b"pHYs"}

_kept = Kept("telegram.json", "settings of Telegram", lambda one: True)


class Refused(ValueError):
    """What Telegram answered. `moved` is the new number of a group that changed it, `wait` the seconds to wait."""

    def __init__(self, text, code=0, moved=None, wait=0):
        super().__init__(text)
        self.code, self.moved, self.wait = code, moved, wait


# -- the calls ----------------------------------------------------------------------

def _trusted():
    context = ssl.create_default_context()  # the certificates of Windows, also those of an antivirus
    try:
        import certifi

        context.load_verify_locations(certifi.where())
    except (ImportError, OSError):
        pass
    return context


def _form(fields: dict, files: dict):
    if not files:
        return urllib.parse.urlencode(fields).encode(), "application/x-www-form-urlencoded"
    mark = os.urandom(16).hex()
    parts = [f'--{mark}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{text}\r\n'.encode() for name, text in fields.items()]
    for name, (title, data) in files.items():
        parts += [f'--{mark}\r\nContent-Disposition: form-data; name="{name}"; filename="{title}"\r\nContent-Type: application/octet-stream\r\n\r\n'.encode(), data, b"\r\n"]
    return b"".join((*parts, f"--{mark}--\r\n".encode())), f"multipart/form-data; boundary={mark}"


def call(method: str, fields: dict | None = None, files: dict | None = None, *, token=None, patience=0):
    """One request to the bot. `patience` is how many times it may wait when Telegram asks to slow down."""
    token = token or vault.read(SECRET)
    if not token:
        raise Refused("First paste the token of your bot in the TELEGRAM node")
    body, kind = _form(fields or {}, files or {})  # sent in pieces: the time runs out for a piece, not for all of it
    while True:
        try:
            with urllib.request.urlopen(urllib.request.Request(f"{API}/bot{token}/{method}", io.BytesIO(body), {"Content-Type": kind, "Content-Length": str(len(body))}), timeout=120, context=_trusted()) as answer:
                return json.loads(answer.read())["result"]
        except urllib.error.HTTPError as error:
            refused = _why(error)
        except (OSError, http.client.HTTPException, ValueError, KeyError):
            refused = Refused("Telegram does not answer. Is the internet working? If pictures were on their way, look there before sending them again")
        if not refused.wait or patience <= 0:
            raise refused from None
        patience -= 1
        time.sleep(min(refused.wait, 90) + 1)


def _why(error) -> Refused:
    try:
        said = json.loads(error.read())
        text, more = str(said.get("description") or ""), said.get("parameters") or {}
    except (OSError, http.client.HTTPException, ValueError, AttributeError):
        text, more = "", {}
    if error.code in (401, 404):
        return Refused("Telegram does not know this token: copy it again from @BotFather", error.code)
    if error.code == 413:
        return Refused("Too large for Telegram: send it as a photo", error.code)
    if error.code == 409:
        return Refused("Another program is using this bot: make one only for the studio", error.code)
    if re.search(r"kicked|not a member|chat not found|not enough rights|have no rights|CHAT_WRITE_FORBIDDEN|need administrator", text, re.I):
        return Refused(f"The bot cannot write there: add it again, in a channel as an administrator that can post ({text})", error.code, more.get("migrate_to_chat_id"))
    return Refused(f"Telegram refused: {text or error.code}", error.code, more.get("migrate_to_chat_id"), more.get("retry_after") or 0)


# -- the settings -------------------------------------------------------------------

def settings() -> dict:
    kept = _kept.read()
    mine = {**START, **kept.get("sending", {})}
    place = kept.get("place") or {}
    return {
        "auto": mine["auto"] is True, "flows": [flow for flow in FLOWS if flow in (mine["flows"] if isinstance(mine["flows"], list) else ())], "way": mine["way"] if mine["way"] in WAYS else "file",
        "bot": str((kept.get("bot") or {}).get("name") or ""), "place": {"id": place["id"], "title": str(place.get("title") or "")} if isinstance(place.get("id"), int) else None}


def save(change) -> dict:
    """Keeps what the panel changed: the place, or how to send."""
    if not isinstance(change, dict):
        raise ValueError("Nothing to save")
    place, now = change.get("place"), settings()
    if place is not None:
        if not isinstance(place, dict) or not isinstance(place.get("id"), int) or isinstance(place["id"], bool):
            raise ValueError("Not a group or a channel")
        _kept.write("place", {"id": place["id"], "title": str(place.get("title") or "")[:200]})
    more = {name: change[name] for name in START if name in change}
    if more:
        if not isinstance(more.get("auto", False), bool) or more.get("way", "file") not in WAYS or not isinstance(more.get("flows", []), list) or not all(flow in FLOWS for flow in more.get("flows", [])):
            raise ValueError("These settings do not exist")
        _kept.write("sending", {**{name: now[name] for name in START}, **more})
    return state()


def connect(token) -> dict:
    """Tries the token, then gives it to Windows. An empty one is forgotten."""
    token = token.strip() if isinstance(token, str) else ""
    post.text = post.kind = ""
    if not token:
        vault.forget(SECRET)
        _kept.write("bot", {})
        _kept.write("place", {})
        return state()
    if not re.fullmatch(TOKEN, token):
        raise ValueError("This is not a token: it is a number, two points and a long word, as @BotFather wrote it")
    bot = "@" + str(call("getMe", token=token).get("username") or "bot")
    vault.write(SECRET, token, bot)
    if bot != settings()["bot"]:
        _kept.write("place", {})  # another bot is not in the same places
    _kept.write("bot", {"name": bot})
    return state()


_seen: dict[str, dict] = {}  # bot -> the places that Telegram named since ComfyUI started


def places() -> dict:
    """The groups and the channels where the bot is. Telegram tells only what happened in the last day, so the chosen one is always there."""
    now = settings()
    found = _seen.setdefault(now["bot"], {})
    if now["place"]:
        found.setdefault(now["place"]["id"], now["place"])
    news = call("getUpdates", {"limit": 100, "allowed_updates": NEWS})
    for _ in range(20):  # a hundred at a time; asking for the next ones drops those before
        _note(found, news)
        if len(news) < 100:
            break
        news = call("getUpdates", {"limit": 100, "allowed_updates": NEWS, "offset": news[-1]["update_id"] + 1})
    return {"places": list(found.values())}


def choose(text) -> dict:
    """The place of a link: of one of its messages, or of a public group or channel. It does not need the news of Telegram."""
    text = text.strip() if isinstance(text, str) else ""
    private = re.search(r"(?:^|/)c/(\d{5,15})(?:/|$)", text)
    number, public = re.fullmatch(r"-\d{5,20}", text), re.fullmatch(r"@(\w{4,40})|(?:https?://)?(?:t|telegram)\.me/(?:s/)?(\w{4,40})(?:[/?].*)?", text)
    if re.search(r"t\.me/(\+|joinchat/)", text):
        raise ValueError("An invitation does not say which place it is. Copy the link of a message there instead")
    if not (private or number or public):
        raise ValueError("Paste the link of a message of that group or channel, or its public @name")
    chat = call("getChat", {"chat_id": int(f"-100{private[1]}") if private else int(text) if number else f"@{public[1] or public[2]}"})
    if chat.get("type") not in PLACES:
        raise ValueError("This is not a group or a channel")
    return save({"place": {"id": chat["id"], "title": chat.get("title") or str(chat["id"])}})


def _note(found: dict, news: list):
    for one in news:
        for kind in ("message", "edited_message", "channel_post", "edited_channel_post", "my_chat_member"):
            said = one.get(kind) or {}
            chat = said.get("chat") or {}
            if chat.get("type") not in PLACES:
                continue
            if said.get("migrate_to_chat_id") or (said.get("new_chat_member") or {}).get("status") in ("left", "kicked"):
                found.pop(chat["id"], None)
            else:
                found[chat["id"]] = {"id": chat["id"], "title": str(chat.get("title") or chat["id"])}


# -- the pictures -------------------------------------------------------------------

def bare(data: bytes) -> bytes:
    """A PNG without the texts inside it (prompt, workflow, notes). The pixels are not touched."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Not a PNG")
    parts, at = [data[:8]], 8
    while at < len(data):
        if at + 12 > len(data):
            raise ValueError("This picture is damaged")
        length, kind = struct.unpack(">I4s", data[at:at + 8])
        end = at + 12 + length
        if end > len(data):
            raise ValueError("This picture is damaged")
        if kind in CLEAN:
            parts.append(data[at:end])
        at = end
        if kind == b"IEND":
            break
    return b"".join(parts)


def ready(path: Path, way: str) -> tuple[str, bytes]:
    """The end of the name and the bytes to send: nothing in them says how, where or by whom the picture was made."""
    from PIL import Image, ImageOps

    if way == "file" and path.suffix.lower() == ".png":
        data = path.read_bytes()
        if data[:4] == b"\x89PNG":
            return ".png", bare(data)
    try:
        with Image.open(path) as opened:
            picture, profile = ImageOps.exif_transpose(opened), opened.info.get("icc_profile") if opened.mode in ("RGB", "RGBA", "P") else None
            clear = "A" in picture.getbands() or "transparency" in picture.info
            whole = way == "file" and (clear or opened.format not in ("JPEG", "MPO"))
            picture = picture.convert("RGBA" if clear else "RGB")
    except (OSError, SyntaxError, Image.DecompressionBombError):
        raise ValueError(f"'{path.name}' cannot be opened") from None
    picture.info.clear()
    out = io.BytesIO()
    if whole:
        picture.save(out, "PNG", icc_profile=profile)
        return ".png", out.getvalue()
    if way == "photo":
        if max(picture.size) > 20 * min(picture.size):
            raise ValueError("This picture is too long and narrow to be a photo: send it as a file")
        picture.thumbnail((LONGEST, LONGEST), Image.LANCZOS)
    if clear:
        plain = Image.new("RGB", picture.size, "white")
        plain.paste(picture, mask=picture.getchannel("A"))
        picture = plain
    picture.save(out, "JPEG", quality=95, subsampling=0, icc_profile=profile)
    return ".jpg", out.getvalue()


def deliver(names, way: str, place: int):
    """Sends pictures, those that fit together in one album."""
    kind, sent, bunch, weight, left = WAYS[way], 0, [], 0, []

    def go():
        nonlocal place, sent, bunch, weight
        files = {f"p{index}": (f"picture-{index + 1}{end}", data) for index, (end, data) in enumerate(bunch)}
        if len(bunch) == 1:
            method, fields, files = "send" + kind.capitalize(), {}, {kind: files["p0"]}
        else:
            method, fields = "sendMediaGroup", {"media": json.dumps([{"type": kind, "media": f"attach://{name}"} for name in files])}
        try:
            call(method, {"chat_id": place, **fields}, files, patience=5)
        except Refused as error:
            if not isinstance(error.moved, int):
                raise
            place = _moved(place, error.moved)
            call(method, {"chat_id": place, **fields}, files, patience=5)
        sent, bunch, weight = sent + len(bunch), [], 0

    try:
        for name in names:
            try:
                end, data = ready(shelf.find(name), way)
                if len(data) > HEAVIEST:
                    raise ValueError("A file for Telegram can have up to 50 MB: send this picture as a photo")
            except (ValueError, OSError) as error:  # the others go
                left.append(str(error) if isinstance(error, (ValueError, FileNotFoundError)) else f"'{name}' could not be read")
                continue
            if bunch and (len(bunch) == ALBUM or weight + len(data) > HEAVIEST):
                go()
            bunch.append((end, data))
            weight += len(data)
        if bunch:
            go()
    except Refused as error:
        raise ValueError(f"{sent} of {len(names)} sent. {error}" if sent else str(error)) from None
    if left:
        raise ValueError(f"{sent} of {len(names)} sent. {left[0]}" if sent else left[0])


def _moved(old: int, new: int) -> int:
    """A group that grew has another number from now on."""
    now = settings()["place"]
    if now and now["id"] == old:
        _kept.write("place", {**now, "id": new})
    return new


# -- the post office ----------------------------------------------------------------

class Post:
    """Sends in the background, one thing after the other: no flow waits for it."""

    PAUSE, QUIET = 2, 2  # seconds between two looks, and how many looks without any job of a series close its album

    def __init__(self):
        self._jobs, self._lock, self._thread = queue.Queue(), threading.Lock(), None
        self._albums: dict[str, dict] = {}
        self.text, self.kind, self.pressed = "", "", False

    def say(self, text, kind, by_itself):
        self.text, self.kind, self.pressed = text, kind, not by_itself
        tell()

    def send(self, names, by_itself=False):
        with self._lock:
            if not self._thread or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._work, name="malaombra-telegram", daemon=True)
                self._thread.start()
        self._jobs.put((list(names), by_itself))

    def collect(self, name, series: str, of: int):
        """A picture of a series waits for the others: they arrive together."""
        with self._lock:
            album = self._albums.setdefault(series, {"names": [], "left": of, "quiet": 0})
            album["names"].append(name)
            album["left"] -= 1
            album["quiet"] = 0
            full = album["left"] <= 0 or len(album["names"]) >= ALBUM
            names = album["names"] if full else []
            if album["left"] <= 0:
                del self._albums[series]
            elif full:
                album["names"] = []
        self.send(names, True)  # also when it is empty: it wakes who looks at the albums

    def _look(self):
        """Closes the albums that nothing more can reach: a job failed, or was stopped."""
        with self._lock:
            open_now = list(self._albums)
        coming = {series for series in open_now if still_coming(series)}
        for series in open_now:
            with self._lock:
                album = self._albums.get(series)
                if not album:
                    continue
                album["quiet"] = 0 if series in coming else album["quiet"] + 1
                if album["quiet"] < self.QUIET:
                    continue
                del self._albums[series]
            if album["names"]:
                self.send(album["names"], True)

    def _work(self):
        while True:
            try:
                names, by_itself = self._jobs.get(timeout=self.PAUSE if self._albums else None)
            except queue.Empty:
                try:
                    self._look()
                except Exception as error:  # the next look may do better: the pictures stay in their album
                    logging.warning("Image Studio: the queue could not be read for Telegram (%s)", type(error).__name__)
                continue
            if not names:
                continue
            count = f"{len(names)} pictures" if len(names) > 1 else "1 picture"
            try:
                now = settings()
                if by_itself and not now["auto"]:
                    continue  # switched off meanwhile
                if not now["place"]:
                    raise ValueError("First choose a group or a channel in the TELEGRAM node")
                self.say(f"Sending {count} to {now['place']['title']}…", "work", by_itself)
                deliver(names, now["way"], now["place"]["id"])
                done, kind = f"{count} sent to {now['place']['title']}", "ok"
            except Exception as error:  # whatever happens, the next ones are sent; an unknown error is not shown: it could hold the token
                known = isinstance(error, ValueError)
                done, kind = f"Telegram: {error}" if known else f"Telegram: it did not work ({type(error).__name__})", "bad"
                logging.warning("Image Studio: pictures not sent to Telegram (%s)", type(error).__name__)
            self.say(done, kind, by_itself)


post = Post()


def still_coming(series: str) -> bool:
    """Whether ComfyUI has a job of this series, running or waiting."""
    from server import PromptServer

    running, queued = PromptServer.instance.prompt_queue.get_current_queue_volatile()
    ends = (job[2].get(end) or {} for job in (*running, *queued) for end in job[4])  # a job brings the whole workflow, but only these are made
    return any(series in str(end.get("inputs", {}).get("request", "")) for end in ends)


def state() -> dict:
    """For the panel. Without the token, that Windows may have lost, the bot must be connected again."""
    now = settings()
    return {**now, "bot": now["bot"] if now["bot"] and vault.read(SECRET) else "", "text": post.text, "kind": post.kind, "pressed": post.pressed}


def tell():
    """Something changed. What it is, only the browsers of this PC may ask."""
    from server import PromptServer

    PromptServer.instance.send_sync("malaombra.telegram", {})


def send(names) -> dict:
    """The button under the carousels."""
    if not isinstance(names, list) or not names:
        raise ValueError("Choose a picture first")
    names = list(dict.fromkeys(names))
    for name in names:
        shelf.find(name)
    now = settings()
    if not now["bot"] or not now["place"]:
        raise ValueError("First choose the bot and the place in the TELEGRAM node")
    post.send(names)
    return state()


def made(flow: str, name: str, draft: bool, album=None):
    """A flow has a new picture. A draft is not sent: it is a try. Nothing that goes wrong here stops the flow."""
    try:
        now = settings()
        if draft or not now["auto"] or flow not in now["flows"]:
            return
        if isinstance(album, dict) and re.fullmatch(r"[\w-]{4,40}", str(album.get("id"))) and isinstance(album.get("of"), int) and album["of"] > 1:
            post.collect(name, album["id"], album["of"])
        else:
            post.send([name], True)
    except Exception as error:
        logging.warning("Image Studio: a picture was not sent to Telegram (%s)", type(error).__name__)
