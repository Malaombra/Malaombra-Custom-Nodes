"""MiniMax H3 shots: a fast test take, then the final shot built on that same take."""
from __future__ import annotations

from contextlib import ExitStack
import json
import math
from pathlib import Path

import torch

from . import cast as casting
from . import takes
from .bridge import has_node, run_node
from . import triggers
from .models import apply_loras, release_text, release_video_memory
from .pictures import canvas, resize

FPS = takes.FPS
CONTEXT_FRAMES, CONTEXT_VIDEO, CONTEXT_AUDIO = 39, 12, 65  # the same instant on the three clocks of H3
LONGEST_CLIP = 362

MODE_IMAGE, MODE_FRAMES, MODE_REFERENCE, MODE_REFERENCE_FRAME, MODE_SWAP = (
    "image to video", "first and last frame", "references to video", "references + first frame", "character swap")
MODES = [MODE_REFERENCE, MODE_REFERENCE_FRAME, MODE_IMAGE, MODE_FRAMES, MODE_SWAP]
FROM_FIRST_FRAME = (MODE_IMAGE, MODE_FRAMES, MODE_REFERENCE_FRAME)
START_NEW, START_FRAME, START_FLOW = ("new scene", "last frame of the previous shot", "seamless continuation")
STARTS = [START_NEW, START_FRAME, START_FLOW]
TEST, FINAL = "test take", "final shot"
QUALITIES = [TEST, FINAL]

TEST_AREAS = {"fast (0.3 MP)": 736 * 416, "normal (0.5 MP)": 960 * 544}
FINAL_AREA = 1344 * 768  # the largest picture H3 was trained on
TURBO_STEPS = 8


def aligned(frames: int) -> int:
    return frames + (5 - frames % 17) % 17


def clip_lengths(seconds: int, overlap_first: bool = False) -> list[int]:
    """Frames of each generated clip. Up to 15 seconds is one clip; longer shots overlap by 39 frames."""
    total = seconds * FPS
    lead = CONTEXT_FRAMES if overlap_first else 0
    if aligned(total + lead) <= LONGEST_CLIP:
        return [aligned(total + lead)]
    count = math.ceil(seconds / 10)
    result, remaining = [], total
    for index in range(count):
        overlap = CONTEXT_FRAMES if index or overlap_first else 0
        frames = aligned(max(73, math.ceil(remaining / (count - index)) + overlap))
        result.append(frames)
        remaining -= frames - overlap
    return result


def continue_latent(target: dict, previous) -> dict:
    """The last 39 frames of the previous clip, with their sound, become the untouchable start of this one."""
    from comfy.nested_tensor import NestedTensor

    video, audio = (part.clone() for part in target["samples"].tensors)
    old_video, old_audio = previous
    if old_video.shape[3:] != video.shape[3:]:
        raise ValueError("A seamless continuation needs the same shape and size as the previous shot")
    masks = target.get("noise_mask")
    if masks is not None:
        video_mask, audio_mask = (part.clone() for part in masks.tensors)
    else:
        video_mask = torch.ones((1, 1, *video.shape[2:]))
        audio_mask = torch.ones((1, 1, 2, audio.shape[-1]))
    video[:, :, :CONTEXT_VIDEO] = old_video[:, :, -CONTEXT_VIDEO:].to(video)
    video_mask[:, :, :CONTEXT_VIDEO] = 0
    if masks is None:
        audio[..., :CONTEXT_AUDIO] = old_audio[..., -CONTEXT_AUDIO:].to(audio)
        audio_mask[..., :CONTEXT_AUDIO] = 0
        # the sound is released over the last 0.2 seconds, without a step
        ticks = torch.arange(1, 9, dtype=torch.float32) / 8
        audio_mask[..., CONTEXT_AUDIO - 8:CONTEXT_AUDIO] = (1 - torch.cos(torch.pi * ticks)) / 2
    return {**target, "samples": NestedTensor((video, audio)), "noise_mask": NestedTensor((video_mask, audio_mask))}


def keep_sound(target: dict, sound_latent) -> dict:
    """The sound of the source video stays as it is: only the pictures are generated."""
    from comfy.nested_tensor import NestedTensor

    video, audio = (part.clone() for part in target["samples"].tensors)
    length = min(audio.shape[-1], sound_latent.shape[-1])
    audio[..., :length] = sound_latent[..., :length].to(audio)
    audio_mask = torch.ones((1, 1, 2, audio.shape[-1]))
    audio_mask[..., :length] = 0
    return {**target, "samples": NestedTensor((video, audio)),
            "noise_mask": NestedTensor((torch.ones((1, 1, *video.shape[2:])), audio_mask))}


def stored_take(key) -> dict | None:
    """A finished take that is still whole in the temporary folder."""
    if not isinstance(key, str) or not key.isalnum():
        return None
    folder = takes.folder()
    path = folder / f"{key}.json"
    if not path.exists():
        return None
    take = json.loads(path.read_text(encoding="utf-8"))
    needed = [take["path"], take["sound"], take["last_frame"], folder / f"{key}-end.pt"]
    return take if all(Path(name).exists() for name in needed) else None


def cover(image: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Centre crop to the shape of the shot, so nothing is stretched."""
    h, w = image.shape[1:3]
    if w * height > h * width:
        side = round(h * width / height)
        image = image[:, :, (w - side) // 2:(w - side) // 2 + side]
    else:
        side = round(w * height / width)
        image = image[:, (h - side) // 2:(h - side) // 2 + side]
    return resize(image, width, height)


def source_clip(video, start: float, frames: int, width: int, height: int):
    """Frames at 24 per second and sound of a stretch of an existing video."""
    trimmed = video.as_trimmed(start, (frames + 2) / FPS, strict_duration=False) or video
    parts = trimmed.get_components()
    rate = float(parts.frame_rate)
    available = parts.images.shape[0]
    wanted = min(frames, int(available / rate * FPS + 0.5))
    if wanted < 22:
        raise ValueError(f"The source video has no usable frames from second {start:g}")
    index = [min(available - 1, int(i * rate / FPS + 0.5)) for i in range(wanted)]
    index += [index[-1]] * (frames - wanted)
    return cover(parts.images[index], width, height), parts.audio


class Shot:
    """One shot of the project, from its settings to a file."""

    def __init__(self, project: dict, settings: dict, media: dict, previous: dict | None, report):
        self.project, self.settings, self.media, self.previous = project, settings, media, previous
        self.report = report
        self.store = project["models"]
        self.mode, self.start = settings["mode"], settings["start"]
        self.swap = self.mode == MODE_SWAP
        self.uses_references = self.mode in (MODE_REFERENCE, MODE_REFERENCE_FRAME, MODE_SWAP)
        self.model_field = "h3_reference_model" if self.uses_references else "h3_frames_model"
        self.turbo_field = "h3_reference_turbo" if self.uses_references else "h3_frames_turbo"
        self.flow = self.start == START_FLOW
        # a character swap keeps the place and the look of its video
        self.references = [item for item in project["references"] if not self.swap or item["kind"] in ("person", "face")]
        self.lengths = clip_lengths(settings["seconds"], self.flow)
        self.texts = casting.split_parts(settings["prompt"], len(self.lengths))
        self.loras = [*project.get("loras", []), *(settings.get("loras") or [])]
        self.words = triggers.of(self.loras)
        self.sizes = {TEST: canvas(project["shape"], TEST_AREAS[project["test_size"]]),
                      FINAL: canvas(project["shape"], FINAL_AREA)}
        self._check()

    def _check(self):
        if self.start != START_NEW and self.previous is None:
            raise ValueError(f"'{self.start}' needs a scene with a take before this one")
        if self.start != START_NEW and not all(stored_take(self.previous.get(k)) for k in ("key", "test_key")):
            raise ValueError("The take of the scene before this one is no longer there: generate that scene again")
        if self.mode in FROM_FIRST_FRAME and self.start == START_NEW and self.media.get("first_frame") is None:
            raise ValueError(f"'{self.mode}' needs a picture in 'first_frame', or a start from the previous shot")
        if self.mode == MODE_FRAMES and self.media.get("last_frame") is None:
            raise ValueError("'first and last frame' needs a picture in 'last_frame'")
        if self.swap and self.media.get("source_video") is None:
            raise ValueError("'character swap' needs the video to change in 'source_video'")
        if self.uses_references:
            casting.check_names(self.references, self.settings["prompt"])
            if self.swap and not self.references:
                raise ValueError("'character swap' needs at least one character in the slots of the scene")
            if not (self.references or self.media.get("first_frame") is not None):
                raise ValueError("'references to video' needs a picture in the slots of the scene")

    # -- names -----------------------------------------------------------------

    def key(self, quality: str) -> str:
        project = self.project
        shared = {**{k: project[k] for k in ("style", "sound", "shape")}, "references": self.references}
        values = [shared, self.loras, self.store.key(), self.media, self.sizes[TEST],
                  {k: v for k, v in self.settings.items() if k not in ("quality", "loras", "number")}]
        if self.start != START_NEW:
            values.append(self._previous_key(quality))
        if quality == FINAL:
            values.append([project["final_steps"], project["final_strength"], project["output"]])
        if self.words:  # without them a take keeps the key that it had before LoRAs had words
            values.append(self.words)
        return takes.fingerprint(quality, values)

    # -- conditioning ----------------------------------------------------------

    def _source_start(self, index: int) -> float:
        """Second of the source video where this clip begins, counting the overlap with the clip before it."""
        frames = sum(length - CONTEXT_FRAMES for length in self.lengths[:index]) - (CONTEXT_FRAMES if self.flow else 0)
        return max(0.0, self.settings["source_start"] + frames / FPS)

    def _previous_key(self, quality: str) -> str:
        return self.previous["test_key" if quality == TEST else "key"]

    def _condition(self, index: int, quality: str):
        width, height = self.sizes[quality]
        length, text = self.lengths[index], self.texts[index]
        if (len(self.lengths) > 1 or self.flow) and not self.swap:
            text = casting.one_take(text, goes_on=bool(index or self.flow))
        first = self.media.get("first_frame") if index == 0 and self.start == START_NEW else None
        if index == 0 and self.start == START_FRAME:
            first = takes.load_frame(takes.folder() / f"{self._previous_key(quality)}-last.png")
        last = self.media.get("last_frame") if index == len(self.lengths) - 1 and self.mode == MODE_FRAMES else None
        store = self.store
        clip, vae, audio_vae = store.text("h3"), store.vae("h3"), store.vae("h3", "h3_audio_vae")
        project = self.project
        if not self.uses_references:
            prompt = casting.frame_prompt(project, text, project["references"], first is not None, last is not None)
            prompt = triggers.written(prompt, self.loras)
            return run_node(
                "MiniMaxH3ImageToVideo", clip=clip, vae=vae, prompt=prompt, width=width, height=height, length=length,
                first_frame=None if first is None else cover(first, width, height),
                last_frame=last)
        audio = None if self.swap else self.media.get("audio")
        pictures = [item["image"] for item in self.references]
        prompt = casting.reference_prompt(project, text, self.references, sound=audio is not None, swap=self.swap,
                                          starts_from_frame=first is not None and not self.swap)
        prompt = triggers.written(prompt, self.loras)
        self.prompt, self.pictures = prompt, len(pictures)
        inputs = {"ref_images": {f"ref_image_{i}": picture for i, picture in enumerate(pictures)},
                  "ref_audios": {} if audio is None else {"ref_audio_0": audio}}
        sound = None
        if self.swap:
            frames, sound = source_clip(self.media["source_video"], self._source_start(index), length, width, height)
            inputs["ref_videos"] = {"ref_video_0": frames}
            if sound is not None:
                inputs["ref_video_audios"] = {"ref_video_audio_0": sound}
        positive, latent = run_node(
            "MiniMaxH3ReferenceToVideo", clip=clip, vae=vae, audio_vae=audio_vae, prompt=prompt,
            width=width, height=height, length=length, ref_image_size="match", **inputs)
        if first is not None and not self.swap:
            positive = run_node("MiniMaxH3AddGuide", positive=positive, latent=latent, frame_idx=0, vae=vae, image=first[:1])[0]
        if sound is not None:
            from comfy_extras.nodes_minimax_h3 import _encode_ref_audio

            latent = keep_sound(latent, _encode_ref_audio(audio_vae, sound)[0])
        return positive, latent

    # -- sampling --------------------------------------------------------------

    def _model(self, turbo: bool):
        base = self.store.diffusion("h3", self.model_field)
        turbo_file = self.store.files[self.turbo_field]
        loras = ([(turbo_file, 1.0)] if turbo else []) + self.loras

        def build():
            model = base
            for name, strength in loras:
                if has_node("ComicChatH3MaskedLoRA") and has_node("MiniMaxH3TurboLoRA"):
                    model = run_node("ComicChatH3MaskedLoRA", model=model, lora_name=name, strength=strength)[0]
                else:
                    model = apply_loras(model, [(name, strength)])
            if has_node("ModelAttentionBackend"):
                model = run_node("ModelAttentionBackend", model=model, attention="comfy kitchen attention")[0]
            if turbo and has_node("BlockSparseAttention"):
                model = run_node(
                    "BlockSparseAttention", model=model, selection={"selection": "sol-attn", "tau": 1.3},
                    start_percent=0.3, end_percent=1.0, dense_blocks="0-1", min_tokens=12288, extra_tokens=256)[0]
            return model

        return self.store.patched((self.model_field, tuple(loras), turbo), build)

    def _sample(self, model, positive, latent, turbo: bool, steps: int, denoise: float, seed: int):
        if turbo and has_node("MiniMaxH3TurboSampler"):
            sampler = run_node("MiniMaxH3TurboSampler")[0]
        else:
            sampler = run_node("KSamplerSelect", sampler_name="euler" if turbo else "res_multistep")[0]
        sigmas = run_node("BasicScheduler", model=model, scheduler="simple", steps=steps, denoise=denoise)[0]
        guider = run_node("BasicGuider", model=model, conditioning=positive)[0]
        noise = run_node("RandomNoise", noise_seed=seed)[0]
        return run_node("SamplerCustomAdvanced", noise=noise, guider=guider, sampler=sampler, sigmas=sigmas,
                        latent_image=latent)[0]

    def _previous_latent(self, quality: str):
        """The end of the previous shot, at the size of this phase."""
        width, height = self.sizes[quality]
        video, audio = torch.load(takes.folder() / f"{self._previous_key(quality)}-end.pt", weights_only=True)
        if video.shape[3:] != (height // 16, width // 16):
            from comfy.nested_tensor import NestedTensor

            video, audio = self._enlarge({"samples": NestedTensor((video, audio))}, quality)["samples"].tensors
        return video, audio

    def _enlarge(self, latent: dict, quality: str) -> dict:
        width, height = self.sizes[quality]
        return run_node("MiniMaxH3LatentUpscaleWithModel", model=self.store.latent_upscaler(),
                        samples={"samples": latent["samples"]}, width=width, height=height)[0]

    def _generate(self, quality: str, test: list | None) -> list:
        """One latent per clip. The final shot starts from the clips of the test take."""
        turbo = quality == TEST
        if not turbo:
            # the test model with its turbo LoRA and the decoders leave before the full model enters
            self.store.loaded.pop("patched", None)
            release_video_memory()
        self.report(quality, "text", 0, len(self.lengths))
        conditions = [self._condition(i, quality) for i in range(len(self.lengths))]
        release_text(self.store.text("h3"))
        model = self._model(turbo)
        result = []
        for index, (positive, empty) in enumerate(conditions):
            self.report(quality, "sampling", index, len(conditions))
            latent = empty
            if not turbo:
                from comfy.nested_tensor import NestedTensor

                grown = self._enlarge({"samples": NestedTensor(test[index])}, quality)["samples"]
                # voices and lips stay those of the test take
                latent = keep_sound({**empty, "samples": grown}, grown.tensors[1])
            if index:
                latent = continue_latent(latent, result[-1])
            elif self.flow:
                latent = continue_latent(latent, self._previous_latent(quality))
            seed = self.settings["seed"] + index
            done = self._sample(model, positive, latent, turbo,
                                TURBO_STEPS if turbo else self.project["final_steps"],
                                1.0 if turbo else self.project["final_strength"], seed)
            result.append(tuple(part.cpu().clone() for part in done["samples"].tensors))
        return result

    # -- files -----------------------------------------------------------------

    def _write(self, quality: str, latents: list, key: str) -> dict:
        from comfy.nested_tensor import NestedTensor

        folder = takes.folder()
        vae, audio_vae = self.store.vae("h3"), self.store.vae("h3", "h3_audio_vae")
        width, height = self.sizes[quality]
        out_width, out_height = takes.output_size(width, height, self.project["output"]) if quality == FINAL else (width, height)
        path, partial = folder / f"{key}.mp4", folder / f"{key}.part.mp4"
        writer, sounds, last, first = None, [], None, None
        with ExitStack() as stack:
            grow = (lambda frame: frame) if (out_width, out_height) == (width, height) else None
            try:
                for index, latent in enumerate(latents):
                    self.report(quality, "frames", index, len(latents))
                    samples = {"samples": NestedTensor(latent)}
                    audio = run_node("VAEDecodeAudio", samples=samples, vae=audio_vae)[0]
                    images = run_node("VAEDecode", samples=samples, vae=vae)[0]
                    skip = CONTEXT_FRAMES if index or self.flow else 0
                    waveform, rate = takes.fit_sound(audio, images.shape[0])
                    if writer is None:
                        writer = takes.VideoWriter(partial, out_width, out_height, 12 if quality == FINAL else 16, rate)
                    if grow is None:
                        import comfy.model_management

                        comfy.model_management.soft_empty_cache()
                        grow = takes.enlarger(stack, out_width, out_height)
                    if first is None:
                        first = images[skip].clone()
                    for frame in images[skip:]:
                        writer.add(grow(frame))
                    last = images[-1].clone()
                    sounds.append(waveform[:, round(skip * rate / FPS):])
                    del images
                sound = torch.cat(sounds, dim=1)
                if self.swap:
                    original = self._source_sound(writer.frames)
                    if original is not None:
                        import comfy.audio

                        data, source_rate = original
                        sound = data if source_rate == rate else comfy.audio.resample(data[None], source_rate, rate)[0]
                sound = takes.fit_sound({"waveform": sound[None], "sample_rate": rate}, writer.frames)[0]
                writer.close(sound)
            except BaseException:
                if writer is not None:
                    writer.abort()
                raise
        partial.replace(path)
        takes.write_wav(folder / f"{key}.wav", sound, rate)
        takes.save_frame(folder / f"{key}-first.png", first)
        takes.save_frame(folder / f"{key}-last.png", last)
        return {"key": key, "path": str(path), "sound": str(folder / f"{key}.wav"),
                "first_frame": str(folder / f"{key}-first.png"), "last_frame": str(folder / f"{key}-last.png"),
                "frames": writer.frames, "width": out_width, "height": out_height, "quality": quality,
                "seed": self.settings["seed"], "mode": self.mode,
                "prompt": getattr(self, "prompt", self.settings["prompt"]), "pictures": getattr(self, "pictures", 0)}

    def _source_sound(self, frames: int):
        audio = self.media["source_video"].as_trimmed(
            self.settings["source_start"], frames / FPS, strict_duration=False)
        audio = (audio or self.media["source_video"]).get_components().audio
        return None if audio is None else takes.fit_sound(audio, frames)

    def _stored(self, key: str):
        return stored_take(key)

    def _phase(self, quality: str, test_take: dict | None) -> dict:
        key = self.key(quality)
        take = self._stored(key)
        if take:
            return take
        test = torch.load(takes.folder() / f"{test_take['key']}-all.pt", weights_only=True) if test_take else None
        latents = self._generate(quality, test)
        take = self._write(quality, latents, key)
        folder = takes.folder()
        torch.save(latents[-1], folder / f"{key}-end.pt")
        if quality == TEST:
            torch.save(latents, folder / f"{key}-all.pt")
        take["test_key"] = test_take["key"] if test_take else key
        (folder / f"{key}.json").write_text(json.dumps(take), encoding="utf-8")
        return take

    def render(self) -> dict:
        test = self._phase(TEST, None)
        return test if self.settings["quality"] == TEST else self._phase(FINAL, test)
