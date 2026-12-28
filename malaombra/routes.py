"""What the buttons ask the server: save a video, and keep, show, load and paste the pictures of the Image Studio."""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path
import re
import shutil

from . import batches, choose_folder, faces, gallery, loras, models, people, presets, shelf, telegram, trials, triggers
from .takes import FOLDER

SAVED = "MiniMax Studio"


def preview_file(root: Path, name) -> Path:
    """A finished preview of the studio, and nothing else on the disk."""
    if not isinstance(name, str) or not re.fullmatch(r"[\w-]+\.(mp4|png)", name):
        raise ValueError("Not a preview of the studio")
    path = root / FOLDER / name
    if not path.is_file():
        raise FileNotFoundError("The preview is no longer there: run the node again")
    return path


def free_name(folder: Path, title: str, suffix: str) -> Path:
    stem = re.sub(r"[^\w -]+", "", title).strip()[:80] or "video"
    number = 1
    while (path := folder / f"{stem}_{number:03d}{suffix}").exists():
        number += 1
    return path


def about(path: Path) -> dict:
    return {"filename": path.name, "type": "studio", "folder": path.parent.name}


def register():
    from aiohttp import web
    import folder_paths
    from server import PromptServer

    routes = PromptServer.instance.routes
    try:
        shelf.tidy()
    except OSError as error:
        logging.warning("Image Studio: the folder could not be tidied: %s", error)

    async def answer(work, *values):
        try:
            return web.json_response(await asyncio.to_thread(work, *values))
        except FileNotFoundError as error:
            return web.json_response({"error": str(error)}, status=404)
        except ValueError as error:
            return web.json_response({"error": str(error)}, status=400)
        except OSError:
            return web.json_response({"error": "The file could not be read or written"}, status=500)

    def here(request):
        """The clipboard and the folders are those of this PC, so only this PC may ask for them."""
        if request.remote not in ("127.0.0.1", "::1"):
            raise web.HTTPForbidden()

    @routes.post("/malaombra/studio/save")
    async def save(request):
        data = await request.json()

        def work():
            source = preview_file(Path(folder_paths.get_temp_directory()), data.get("filename"))
            folder = Path(folder_paths.get_output_directory()) / SAVED
            folder.mkdir(parents=True, exist_ok=True)
            target = free_name(folder, str(data.get("title") or ""), source.suffix)
            shutil.copyfile(source, target)
            return {"filename": target.name, "subfolder": folder.name}

        return await answer(work)

    @routes.get("/malaombra/studio/picture")
    async def picture(request):
        try:
            return web.FileResponse(shelf.find(request.query.get("filename")))
        except (ValueError, FileNotFoundError):
            return web.json_response({"gone": True}, status=404)

    @routes.get("/malaombra/studio/list")
    async def pictures(request):
        return await answer(gallery.listing, request.query.get("stamp", ""))

    @routes.get("/malaombra/studio/presets")
    async def changed_presets(request):
        return await answer(lambda: {"presets": presets.changed()})

    @routes.post("/malaombra/studio/presets")
    async def save_preset(request):
        here(request)
        data = await request.json()
        data = data if isinstance(data, dict) else {}
        return await answer(lambda: {"presets": presets.remove(data.get("name")) if data.get("remove") is True else presets.save(data.get("name"), data.get("texts"), data.get("fields"))})

    @routes.post("/malaombra/studio/faces")
    async def likeness(request):
        data = await request.json()
        return await answer(lambda: {"faces": faces.measure(data.get("results") if isinstance(data, dict) else None)})

    drawing = asyncio.Semaphore(4)  # a folder opened for the first time asks for many small pictures together

    @routes.get("/malaombra/studio/small")
    async def small(request):
        try:
            async with drawing:
                path = await asyncio.to_thread(lambda: gallery.small(shelf.find(request.query.get("filename"))))
        except (ValueError, OSError):
            return web.json_response({"gone": True}, status=404)
        return web.FileResponse(path, headers={"Cache-Control": "max-age=604800"})  # its address changes with the file

    @routes.get("/malaombra/studio/people")
    async def characters(request):
        return await answer(people.listing, request.query.get("stamp", ""))

    @routes.get("/malaombra/studio/people/picture")
    async def character_picture(request):
        asked = request.query
        try:
            path = people.find(asked.get("name"), asked.get("group"), asked.get("filename"))
            if asked.get("small"):
                async with drawing:
                    path = await asyncio.to_thread(gallery.small, path)
        except (ValueError, OSError):
            return web.json_response({"gone": True}, status=404)
        return web.FileResponse(path, headers={"Cache-Control": "max-age=604800"})  # its address changes with the file

    actions = {  # what the buttons of the CHARACTER SHEET do, and the fields that each one sends
        "create": (people.create, "name"), "rename": (people.rename, "name", "to"), "delete": (people.delete, "name"), "bring": (people.bring, "name", "filenames"),
        "add": (people.add, "name", "group", "filenames"), "remove": (people.remove, "name", "group", "filenames"), "empty": (people.empty, "name", "group"),
        "keep": (people.keep, "name", "filenames"), "out": (people.out, "name", "group", "filename"), "open": (people.reveal, "name")}

    @routes.post("/malaombra/studio/people/{action}")
    async def character_action(request):
        here(request)
        action, *fields = actions.get(request.match_info["action"]) or (None,)
        if action is None:
            raise web.HTTPNotFound()
        data = await request.json()
        return await answer(action, *(data.get(field) for field in fields))

    @routes.get("/malaombra/studio/tests")
    async def tests(request):
        return await answer(trials.listing, PromptServer.instance.prompt_queue, request.query.get("stamp", ""))

    @routes.get("/malaombra/studio/tests/picture")
    async def test_picture(request):
        asked = request.query
        try:
            path = trials.picture(asked.get("id"), int(asked.get("column", "")), int(asked.get("row", "")))
            if asked.get("small"):
                async with drawing:
                    path = await asyncio.to_thread(gallery.small, path)
        except (ValueError, OSError):
            return web.json_response({"gone": True}, status=404)
        return web.FileResponse(path, headers={"Cache-Control": "max-age=604800"})  # its address changes with the file

    @routes.post("/malaombra/studio/tests/{action}")
    async def test_action(request):
        here(request)
        data, queue = await request.json(), PromptServer.instance.prompt_queue
        data = data if isinstance(data, dict) else {}
        action = {"new": lambda: trials.create(data), "stop": lambda: trials.stop(queue, data.get("id")), "remove": lambda: trials.remove(queue, data.get("id")),
                  "failed": lambda: trials.fail(data.get("id"), data.get("column"), data.get("row"), data.get("message"))}.get(request.match_info["action"])
        if action is None:
            raise web.HTTPNotFound()
        return await answer(action)

    @routes.get("/malaombra/studio/batch")
    async def batch(request):
        return await answer(batches.state, PromptServer.instance.prompt_queue)

    @routes.post("/malaombra/studio/batch/{action}")
    async def batch_action(request):
        here(request)
        data, queue = await request.json(), PromptServer.instance.prompt_queue
        data = data if isinstance(data, dict) else {}
        action = {"choose": lambda: choose_folder.choose(str(data.get("start") or "")), "new": lambda: batches.create(data), "stop": lambda: batches.stop(queue, data.get("id")),
                  "open": lambda: batches.show(data.get("id"))}.get(request.match_info["action"])
        if action is None:
            raise web.HTTPNotFound()
        return await answer(action)

    @routes.post("/malaombra/studio/remove")
    async def remove(request):
        here(request)
        data = await request.json()
        return await answer(gallery.remove, data.get("filenames"))

    @routes.post("/malaombra/studio/load")
    async def load(request):
        data = await request.read()
        return await answer(lambda: about(shelf.add(data, Path(request.query.get("title") or "").stem)))

    @routes.post("/malaombra/studio/keep")
    async def keep(request):
        data = await request.json()
        return await answer(lambda: about(shelf.keep(data.get("filename"))))

    @routes.post("/malaombra/studio/open")
    async def show(request):
        here(request)
        data = await request.json()
        return await answer(lambda: shelf.show(data.get("filename")) or {})

    @routes.get("/malaombra/studio/telegram")
    async def telegram_state(request):
        here(request)
        return await answer(telegram.state)

    @routes.post("/malaombra/studio/telegram/{what:token|places|place|save|send}")
    async def telegram_do(request):
        here(request)
        data = await request.json()
        what = request.match_info["what"]
        return await answer({"token": lambda: telegram.connect(data.get("token")), "places": telegram.places, "place": lambda: telegram.choose(data.get("link")),
                             "save": lambda: telegram.save(data), "send": lambda: telegram.send(data.get("filenames"))}[what])

    @routes.get("/malaombra/studio/models")
    async def model_files(request):
        return await answer(lambda: {"stamp": models.stamp()})

    @routes.post("/malaombra/studio/models/open")
    async def model_folder(request):
        here(request)
        data = await request.json()
        return await answer(lambda: shelf.reveal(*models.place(data.get("folder"), data.get("name"))) or {})

    @routes.get("/malaombra/studio/loras")
    async def lora_files(request):
        return await answer(lambda: {"files": loras.listing(), "models": {family: loras.model_name(family) for family in loras.FAMILIES},
                                       "pictures": {family: name for family, (name, _) in loras.PICTURES.items()}, "types": loras.TYPES})

    @routes.post("/malaombra/studio/loras/words")
    async def lora_words(request):
        here(request)
        data = await request.json()
        return await answer(lambda: {"words": triggers.save(data.get("name"), data.get("words"))})

    @routes.post("/malaombra/studio/loras/open")
    async def lora_folder(request):
        here(request)
        data = await request.json()
        return await answer(lambda: shelf.reveal(loras.place(data.get("model"), data.get("stage"))) or {})

    @routes.post("/malaombra/studio/loras/look")
    async def lora_look(request):
        data = await request.read()
        return await answer(lambda: {"family": loras.look(data, request.query.get("model", ""))})

    @routes.post("/malaombra/studio/loras/add")
    async def lora_add(request):
        here(request)
        if not request.content_length:
            raise web.HTTPLengthRequired()
        work = loras.add(request.content.iter_chunked(1 << 20), request.query.get("title", ""), request.content_length, request.query.get("model", ""), request.query.get("stage", ""))
        try:
            return web.json_response(await work)
        except ValueError as error:
            return web.json_response({"error": str(error)}, status=400)
        except OSError:
            return web.json_response({"error": "The file could not be written in the LoRA folder: is the disk full?"}, status=500)

    @routes.get("/malaombra/studio/clipboard")
    async def clipboard(request):
        here(request)
        return await answer(shelf.clipboard)

    @routes.post("/malaombra/studio/paste")
    async def paste(request):
        here(request)
        return await answer(lambda: {"pictures": [about(path) for path in shelf.paste()]})
