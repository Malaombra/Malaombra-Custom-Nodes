"""The Save and Lock buttons: they copy one preview out of the temporary folder."""
from __future__ import annotations

import asyncio
from pathlib import Path
import re
import shutil

from .takes import FOLDER

SAVED, KEPT = "MiniMax Studio", "malaombra"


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


def register():
    from aiohttp import web
    import folder_paths
    from server import PromptServer

    routes = PromptServer.instance.routes

    async def copy(request, folder: Path, name_of):
        try:
            data = await request.json()
            source = preview_file(Path(folder_paths.get_temp_directory()), data.get("filename"))
            folder.mkdir(parents=True, exist_ok=True)
            target = name_of(data, source)
            await asyncio.to_thread(shutil.copyfile, source, target)
        except (ValueError, FileNotFoundError) as error:
            return web.json_response({"error": str(error)}, status=400)
        except OSError:
            return web.json_response({"error": "The file could not be written"}, status=500)
        return web.json_response({"filename": target.name, "subfolder": folder.name})

    @routes.post("/malaombra/studio/save")
    async def save(request):
        folder = Path(folder_paths.get_output_directory()) / SAVED
        return await copy(request, folder, lambda data, source: free_name(folder, str(data.get("title") or ""), source.suffix))

    @routes.post("/malaombra/studio/keep")
    async def keep(request):
        folder = Path(folder_paths.get_input_directory()) / KEPT
        return await copy(request, folder, lambda data, source: folder / source.name)
