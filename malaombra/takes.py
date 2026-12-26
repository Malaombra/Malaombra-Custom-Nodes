"""Finished takes on disk, in ComfyUI's temporary folder: a long video never sits in memory."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import hashlib
import json
import logging
from pathlib import Path
import wave

import torch

FPS = 24
OUTPUT_HEIGHTS = {"as generated": 0, "1080p": 1080, "1440p": 1440, "4K": 2160}
FOLDER = "malaombra-studio"
BT709 = 1


def folder() -> Path:
    import folder_paths

    path = Path(folder_paths.get_temp_directory()) / FOLDER
    path.mkdir(parents=True, exist_ok=True)
    return path


def fingerprint(*values) -> str:
    """One name for one result: the same settings, pictures and sounds always give the same name."""
    digest = hashlib.sha256()

    def add(value):
        if isinstance(value, torch.Tensor):
            data = value.detach().cpu().contiguous()
            digest.update(str((data.dtype, tuple(data.shape))).encode())
            digest.update(data.view(-1).view(torch.uint8).numpy().tobytes() if data.numel() else b"")
        elif isinstance(value, dict):
            for key in sorted(value, key=str):
                digest.update(str(key).encode())
                add(value[key])
        elif isinstance(value, (list, tuple)):
            digest.update(str(len(value)).encode())
            for item in value:
                add(item)
        else:
            digest.update(json.dumps(value, sort_keys=True, default=str).encode())
        digest.update(b"|")

    add(values)
    return digest.hexdigest()[:20]


def output_size(width: int, height: int, wanted: str) -> tuple[int, int]:
    """1080p means a 1080 short side; wide pictures also fill 1920. Never smaller than the source."""
    short, long = min(width, height), max(width, height)
    edge = OUTPUT_HEIGHTS[wanted]
    if not edge:
        return width, height
    scale = edge / short
    if long / short >= 1.5:
        scale = max(scale, edge * 16 / 9 / long)
    if scale <= 1:
        return width, height
    return tuple(max(edge, round(value * scale / 8) * 8) for value in (width, height))


@contextmanager
def _rtx(width: int, height: int):
    import comfy.model_management
    import nvvfx

    device = comfy.model_management.get_torch_device()
    if device.type != "cuda":
        raise RuntimeError("RTX Video Super Resolution needs an NVIDIA GPU")
    index = device.index if device.index is not None else torch.cuda.current_device()
    with torch.cuda.device(device), nvvfx.VideoSuperRes(quality=nvvfx.QualityLevel["HIGHBITRATE_ULTRA"], device=index) as effect:
        effect.output_width, effect.output_height = width, height
        effect.load()

        def enlarge(frame):
            planes = frame.to(device=device, dtype=torch.float32).movedim(-1, 0).contiguous()
            # The library writes the next frame in the same memory.
            return torch.from_dlpack(effect.run(planes).image).clone().movedim(0, -1).clamp_(0.0, 1.0)

        yield enlarge


def enlarger(stack: ExitStack, width: int, height: int):
    """One method for the whole video: NVIDIA RTX where it exists, otherwise Lanczos."""
    try:
        return stack.enter_context(_rtx(width, height))
    except (ImportError, OSError, RuntimeError) as error:
        from .pictures import resize

        logging.warning("Malaombra Studio: RTX Video unavailable (%s), using Lanczos", type(error).__name__)
        return lambda frame: resize(frame[None], width, height)[0]


class VideoWriter:
    """H.264 file written one frame at a time. The sound is added at the end."""

    def __init__(self, path: Path, width: int, height: int, crf: int, sample_rate: int | None):
        import av

        self._av = av
        self.path, self.size, self.frames = path, (width, height), 0
        self._file = av.open(str(path), "w", options={"movflags": "+faststart"})
        self._video = self._file.add_stream("libx264", rate=FPS, options={"crf": str(crf), "preset": "medium"})
        context = self._video.codec_context
        context.width, context.height, context.pix_fmt = width, height, "yuv420p"
        context.colorspace = context.color_primaries = context.color_trc = BT709
        context.color_range = 1
        self._sound = self._file.add_stream("aac", rate=sample_rate, layout="stereo") if sample_rate else None
        self._rate = sample_rate

    def add(self, frame: torch.Tensor):
        import comfy.model_management

        comfy.model_management.throw_exception_if_processing_interrupted()
        pixels = frame[..., :3].mul(255).round().clamp(0, 255).byte().contiguous().cpu().numpy()
        picture = self._av.VideoFrame.from_ndarray(pixels, format="rgb24")
        self.add_picture(picture.reformat(format="yuv420p", dst_colorspace=BT709))

    def add_picture(self, picture):
        picture.pts, picture.time_base = self.frames, self._video.codec_context.time_base
        self.frames += 1
        self._file.mux(self._video.encode(picture))

    def close(self, waveform: torch.Tensor | None = None):
        self._file.mux(self._video.encode())
        if self._sound is not None and waveform is not None:
            data = waveform.contiguous().float().cpu().numpy()
            for start in range(0, data.shape[1], self._rate):
                piece = self._av.AudioFrame.from_ndarray(data[:, start:start + self._rate].copy(order="C"), format="fltp", layout="stereo")
                piece.sample_rate, piece.pts = self._rate, start
                self._file.mux(self._sound.encode(piece))
            self._file.mux(self._sound.encode())
        self._file.close()

    def abort(self):
        self._file.close()
        self.path.unlink(missing_ok=True)


def fit_sound(audio: dict, frames: int) -> tuple[torch.Tensor, int]:
    """Stereo sound exactly as long as the frames: cut, or completed with silence."""
    rate = int(audio["sample_rate"])
    waveform = audio["waveform"][0].float()
    waveform = waveform[:2] if waveform.shape[0] >= 2 else waveform.expand(2, -1)
    wanted = round(frames * rate / FPS)
    if waveform.shape[1] < wanted:
        waveform = torch.nn.functional.pad(waveform, (0, wanted - waveform.shape[1]))
    return waveform[:, :wanted].clamp(-1, 1), rate


def write_wav(path: Path, waveform: torch.Tensor, rate: int):
    with wave.open(str(path), "wb") as file:
        file.setnchannels(2)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes(waveform.T.mul(32767).round().short().contiguous().cpu().numpy().tobytes())


def read_wav(path: Path) -> tuple[torch.Tensor, int]:
    import numpy

    with wave.open(str(path), "rb") as file:
        data = numpy.frombuffer(file.readframes(file.getnframes()), dtype=numpy.int16).copy()
        return torch.from_numpy(data).float().div(32767).view(-1, 2).T, file.getframerate()


def preview(path: Path) -> dict:
    return {"filename": path.name, "subfolder": FOLDER, "type": "temp"}


def save_frame(path: Path, frame: torch.Tensor, **more):
    from PIL import Image

    Image.fromarray(frame[..., :4].mul(255).round().clamp(0, 255).byte().cpu().numpy()).save(path, **more)


def load_frame(path: Path) -> torch.Tensor:
    import numpy
    from PIL import Image

    with Image.open(path) as image:
        return torch.from_numpy(numpy.array(image.convert("RGB"))).float().div(255)[None]


def film_info(takes: list) -> dict:
    """Size and length of the film made of these takes: the largest take decides the size."""
    width, height = max(((take["width"], take["height"]) for take in takes), key=lambda size: size[0] * size[1])
    return {"frames": sum(take["frames"] for take in takes), "width": width, "height": height}


def join_takes(takes: list, target: Path, crf: int, music=None, music_volume: float = 0.3) -> dict:
    """Every take one after the other. Takes of another size are fitted inside the largest one."""
    import av

    width, height = (film_info(takes)[side] for side in ("width", "height"))
    rate = 48000
    partial = target.with_suffix(".part.mp4")
    writer = VideoWriter(partial, width, height, crf, rate)
    sounds = []
    try:
        import comfy.audio
        import comfy.model_management
        import comfy.utils

        progress = comfy.utils.ProgressBar(sum(take["frames"] for take in takes))
        for take in takes:
            with av.open(take["path"]) as source:
                count = 0
                for picture in source.decode(video=0):
                    comfy.model_management.throw_exception_if_processing_interrupted()
                    if (picture.width, picture.height) != (width, height):
                        picture = letterbox(picture, width, height)
                    writer.add_picture(picture)
                    count += 1
                    progress.update(1)
            waveform, source_rate = read_wav(Path(take["sound"]))
            if source_rate != rate:
                waveform = comfy.audio.resample(waveform[None], source_rate, rate)[0]
            sounds.append(fit_sound({"waveform": waveform[None], "sample_rate": rate}, count)[0])
        sound = torch.cat(sounds, dim=1)
        if music is not None:
            waveform = music["waveform"]
            if int(music["sample_rate"]) != rate:
                waveform = comfy.audio.resample(waveform, int(music["sample_rate"]), rate)
            sound = (sound + fit_sound({"waveform": waveform, "sample_rate": rate}, writer.frames)[0] * music_volume).clamp(-1, 1)
        writer.close(sound)
    except BaseException:
        writer.abort()
        raise
    partial.replace(target)
    return {"frames": writer.frames, "width": width, "height": height}


def letterbox(picture, width: int, height: int):
    import av
    import numpy

    scale = min(width / picture.width, height / picture.height)
    inner = [max(2, round(value * scale / 2) * 2) for value in (picture.width, picture.height)]
    pixels = picture.reformat(width=inner[0], height=inner[1], format="rgb24", interpolation="LANCZOS").to_ndarray()
    if tuple(inner) != (width, height):
        full = numpy.zeros((height, width, 3), dtype=numpy.uint8)
        x, y = (width - inner[0]) // 2, (height - inner[1]) // 2
        full[y:y + inner[1], x:x + inner[0]] = pixels
        pixels = full
    return av.VideoFrame.from_ndarray(pixels, format="rgb24").reformat(format="yuv420p", dst_colorspace=BT709)
