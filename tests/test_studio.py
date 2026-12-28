"""Rules of the studio that need no model. Run with ComfyUI's Python and COMFYUI_PATH set."""
from __future__ import annotations

import importlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from time import sleep as time_sleep  # the tests of Telegram put another one in its place
import types
import unittest

ROOT = Path(__file__).resolve().parents[1]
COMFY = os.environ.get("COMFYUI_PATH")
if not COMFY:
    raise unittest.SkipTest("Set COMFYUI_PATH to the ComfyUI folder")
sys.argv = [sys.argv[0]]
sys.path.insert(0, COMFY)

import torch  # noqa: E402
import folder_paths  # noqa: E402

pack = types.ModuleType("malaombra_pack")
pack.__path__ = [str(ROOT)]
sys.modules["malaombra_pack"] = pack
cast = importlib.import_module("malaombra_pack.malaombra.cast")
h3 = importlib.import_module("malaombra_pack.malaombra.h3")
pictures = importlib.import_module("malaombra_pack.malaombra.pictures")
detail = importlib.import_module("malaombra_pack.malaombra.detail")
library = importlib.import_module("malaombra_pack.malaombra.library")
shelf = importlib.import_module("malaombra_pack.malaombra.shelf")
faces = importlib.import_module("malaombra_pack.malaombra.faces")
character = importlib.import_module("malaombra_pack.malaombra.character")
gallery = importlib.import_module("malaombra_pack.malaombra.gallery")
people = importlib.import_module("malaombra_pack.malaombra.people")
loras = importlib.import_module("malaombra_pack.malaombra.loras")
models = importlib.import_module("malaombra_pack.malaombra.models")
triggers = importlib.import_module("malaombra_pack.malaombra.triggers")
routes = importlib.import_module("malaombra_pack.malaombra.routes")
takes = importlib.import_module("malaombra_pack.malaombra.takes")
trials = importlib.import_module("malaombra_pack.malaombra.trials")
batches = importlib.import_module("malaombra_pack.malaombra.batches")
telegram = importlib.import_module("malaombra_pack.malaombra.telegram")
vault = importlib.import_module("malaombra_pack.malaombra.vault")


def picture(name="", owner=""):
    return torch.zeros(1, 100, 200, 3)


def slots(**filled):
    """s1="Anna" fills slot 1 with that name; a dictionary gives more."""
    return {key.lstrip("s"): {"file": "x.png", **(item if isinstance(item, dict) else {"name": item})} for key, item in filled.items()}


def references(**filled):
    return cast.read_slots(slots(**filled), picture)


def project(found=(), **more):
    return {"references": list(found), "style": "", "sound": "", "shape": "16:9 landscape", "test_size": "normal (0.5 MP)", "output": "1080p",
            "final_steps": 8, "final_strength": 0.25, "loras": [], "models": None, **more}


class References(unittest.TestCase):
    def test_numbers_and_names_reach_the_right_picture(self):
        found = references(s2={"name": "Marco Rossi", "note": "red shirt."}, s1="Anna", s5="Workshop", s6={"note": "oil painting"}, s7={"face_of": "1"}, s8={"name": "Box", "note": "the box of @2"})
        text = cast.reference_prompt(project(), "@anna greets @2 and takes @box in the @workshop. Look of @6", found)
        self.assertIn("<Subject 1> is Anna, the person in <Picture 1> and the face close-up in <Picture 5>, one single person.", text)
        self.assertIn("<Subject 2> is Marco Rossi, the person in <Picture 2>, one single person: red shirt.", text)
        self.assertIn("<Subject 3> is the place Workshop, shown in <Picture 3>.", text)
        self.assertIn("<Picture 4>: gives only the artistic style", text)
        self.assertIn("<Picture 6>: the box of <Subject 2>.", text)
        self.assertIn("<Subject 1> greets <Subject 2> and takes <Picture 6> in the <Subject 3>. Look of <Picture 4>.", text)

    def test_a_joined_picture_shows_several_people(self):
        found = references(s1={"name": "Anna, Marco", "parts": 2, "layout": "column"}, s2={"parts": 2, "layout": "row"})
        text = cast.reference_prompt(project(), "@marco looks at @1a, then @2 arrive", found)
        self.assertIn("<Subject 2> is Marco, the person at the bottom in <Picture 1>", text)
        self.assertIn("<Subject 3> is Character 2a, the person on the left in <Picture 2>", text)
        self.assertIn("<Subject 2> looks at <Subject 1>, then <Subject 3> and <Subject 4> arrive.", text)
        with self.assertRaisesRegex(ValueError, "up to 4 people"):
            references(s1={"parts": 3, "layout": "row"}, s2={"parts": 2, "layout": "row"})

    def test_places_chosen_by_hand_become_words(self):
        self.assertEqual(cast.spots_of(2, [[0.8, 0.5], [0.2, 0.6]]), ["on the right", "on the left"])
        self.assertEqual(cast.spots_of(2, [[0.5, 0.2], [0.55, 0.8]]), ["at the top", "at the bottom"])
        self.assertEqual(cast.spots_of(3, [[0.9, 0.5], [0.1, 0.5], [0.5, 0.52]]), ["third from the left", "first from the left", "second from the left"])
        self.assertEqual(cast.spots_of(3, [[0.2, 0.5], [0.8, 0.2], [0.8, 0.8]]), ["on the left", "at the top right", "at the bottom right"])
        crowded = cast.spots_of(4, [[0.1, 0.1], [0.3, 0.12], [0.9, 0.9], [0.1, 0.9]])
        self.assertEqual(crowded[1], "second from left to right and from top to bottom")
        self.assertEqual(cast.spots_of(3, [[0.2, 0.5], [0.8, 0.5]]), ["", "", ""])  # a picture that was already joined

    def test_all_nine_slots(self):
        found = references(**{f"s{n}": "" for n in range(1, 10)}, first="")
        self.assertEqual([item["slot"] for item in found], list(range(1, 10)))
        self.assertEqual(cast.labels(found)["9"], "<Picture 9>")

    def test_unknown_names_are_explained(self):
        found = references(s1="Anna")
        cast.check_names(found, "@Anna and @1 talk")
        for text in ("@luca enters", "@3 enters"):
            with self.assertRaisesRegex(ValueError, "Available: @1 @anna"):
                cast.check_names(found, text)

    def test_frames_use_plain_names(self):
        text = cast.frame_prompt(project(), "@1 waves at @workshop", references(s1="Anna", s5="Workshop"), True, False)
        self.assertEqual(text, "The video starts from the given first frame. Anna waves at Workshop.")

    def test_complete_prompts_are_kept(self):
        self.assertEqual(cast.reference_prompt(project(), "subject_definitions:\n@anna is here", references(s1="Anna")), "subject_definitions:\n<Subject 1> is here")

    def test_long_and_continued_scenes_ask_for_no_cut(self):
        self.assertIn("already in progress", cast.one_take("He laughs.", True))
        self.assertNotIn("already in progress", cast.one_take("He laughs.", False))
        for text in ("subject_definitions:\nx", "Cut to a close-up of @anna.", "Shot 2: he runs."):
            self.assertEqual(cast.one_take(text, True), text)

    def test_long_shot_parts(self):
        self.assertEqual(cast.split_parts("a\n---\nb", 3), ["a", "b", "b"])
        self.assertEqual(cast.split_parts("a\n---\nb\n---\nc", 2), ["a", "b\nc"])


class Lengths(unittest.TestCase):
    def test_every_length_is_valid_and_long_enough(self):
        for flow in (False, True):
            for seconds in range(3, 121):
                lengths = h3.clip_lengths(seconds, flow)
                self.assertTrue(all(length % 17 == 5 and 73 <= length <= h3.LONGEST_CLIP for length in lengths), (seconds, lengths))
                visible = sum(lengths) - 39 * (len(lengths) - (0 if flow else 1))
                self.assertGreaterEqual(visible, seconds * 24)
                self.assertLess(visible, seconds * 24 + 60)
        self.assertEqual(len(h3.clip_lengths(15)), 1)

    def test_sizes(self):
        self.assertEqual(pictures.canvas("16:9 landscape", h3.FINAL_AREA), (1344, 768))
        self.assertEqual(takes.output_size(1344, 768, "1080p"), (1920, 1096))
        for shape in pictures.SHAPES:
            for area in [*h3.TEST_AREAS.values(), h3.FINAL_AREA]:
                width, height = pictures.canvas(shape, area)
                a, b = pictures.SHAPES[shape]
                self.assertTrue(width % 32 == height % 32 == 0 and width * height <= area)
                self.assertLess(abs(width / height / (a / b) - 1), 0.09, (shape, width, height))


class Pictures(unittest.TestCase):
    def test_board_never_crops_or_leaves_the_limit(self):
        images = [torch.full((1, h, w, 3), v) for w, h, v in ((300, 200, 0.1), (100, 400, 0.5), (500, 500, 0.9))]
        for layout in ("auto", "row", "column", "grid"):
            result = pictures.board(images, layout, max_side=700)
            self.assertLessEqual(max(result.shape[1:3]), 700)
            for value in (0.1, 0.5, 0.9):
                self.assertTrue(((result - value).abs() < 0.02).any(), (layout, value))

    def test_pictures_placed_by_hand(self):
        red, blue = torch.zeros(1, 100, 50, 3), torch.zeros(1, 100, 100, 3)
        red[..., 0] = blue[..., 2] = 1
        at = lambda result, x, y: [round(float(value), 2) for value in result[0, y, x]]
        sheet = {"size": [1, 0.5], "boxes": {"2": [{"x": 0.5, "y": 0, "w": 0.25, "h": 0.5, "z": 1}, {"x": 0.4, "y": 0.1, "w": 0.3, "h": 0.3, "z": 0}]}}
        result = pictures.place([red, blue], sheet, (1.0, 1.0, 1.0), 0, 1000)
        self.assertEqual(tuple(result.shape), (1, 500, 1000, 3))
        self.assertEqual([at(result, 100, 250), at(result, 420, 250), at(result, 600, 250), at(result, 760, 250)], [[1, 1, 1], [0, 0, 1], [1, 0, 0], [1, 1, 1]])
        self.assertEqual(tuple(pictures.place([red, blue], sheet, (1.0, 1.0, 1.0), 0, 500).shape), (1, 250, 500, 3))  # everything follows max_side
        # a picture of another shape stays whole in the box, and a box out of the sheet comes back
        away = {"size": [1, 1], "boxes": {"1": [{"x": 0.9, "y": -0.2, "w": 0.4, "h": 0.4, "z": 0}]}}
        result = pictures.place([red], away, (1.0, 1.0, 1.0), 0, 100)
        self.assertEqual([at(result, 79, 10), at(result, 81, 1), at(result, 99, 38), at(result, 90, 41)], [[1, 1, 1], [1, 0, 0], [1, 0, 0], [1, 1, 1]])

    def test_pictures_arrange_themselves_inside_the_sheet(self):
        for count in range(1, 10):
            ratios = [0.5, 1.8, 1, 0.7, 2.5, 1, 0.4, 1.2, 1][:count]
            for width, height in ((1000, 562), (562, 1000), (300, 300)):
                boxes = pictures.arrange(ratios, width, height, 20)
                for index, (x, y, w, h) in enumerate(boxes):
                    self.assertAlmostEqual(w / h, ratios[index])
                    self.assertTrue(x >= 19.99 and y >= 19.99 and x + w <= width - 19.99 and y + h <= height - 19.99)
                    for a, b, c, d in boxes[:index]:
                        self.assertTrue(x >= a + c or a >= x + w or y >= b + d or b >= y + h)

    def test_a_transparent_picture_shows_the_sheet(self):
        image = torch.ones(1, 40, 40, 4)
        image[..., :3] = 0
        image[:, :, 20:, 3] = 0
        for result in (pictures.place([image], {"size": [1, 1]}, (0.0, 1.0, 0.0), 0, 40), pictures.board([image, image], "row", (0.0, 1.0, 0.0), 0, 80)):
            self.assertEqual([round(float(value), 2) for value in result[0, 20, 30]], [0, 1, 0])
            self.assertEqual([round(float(value), 2) for value in result[0, 20, 5]], [0, 0, 0])

    def test_head_of_an_upright_figure(self):
        mask = torch.zeros(1000, 500)
        y, x = torch.meshgrid(torch.arange(1000), torch.arange(500), indexing="ij")
        mask[((y - 160) / 70) ** 2 + ((x - 250) / 50) ** 2 < 1] = 1
        mask[210:260, 230:270] = 1
        mask[255:900, 140:360] = 1
        left, top, side = pictures.head_box(mask)
        self.assertTrue(left < 205 and left + side > 295 and top <= 95 and 225 <= top + side <= 330, (left, top, side))

    def test_portrait_with_long_hair_keeps_hair_and_chin(self):
        y, x = torch.meshgrid(torch.arange(1000), torch.arange(1000), indexing="ij")
        hair = ((y - 420) / 340) ** 2 + ((x - 500) / 330) ** 2 < 1
        shoulders = (y > 640) & ((x - 500).abs() < 260 + (y - 640) * 0.7)
        left, top, side = pictures.head_box((hair | shoulders).float())
        self.assertTrue(left <= 175 and left + side >= 825 and top <= 85 and 760 <= top + side <= 1100, (left, top, side))

    def test_crop_outside_the_picture_is_filled(self):
        self.assertEqual(pictures.crop_square(torch.ones(1, 50, 50, 3), -10, -10, 40, (0, 0, 0)).shape, (1, 40, 40, 3))


class Files(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        folder_paths.set_temp_directory(self.temp.name)

    def take(self, name, width, height, frames, tone):
        path = takes.folder() / f"{name}.mp4"
        writer = takes.VideoWriter(path, width, height, 12, 32000)
        for _ in range(frames):
            writer.add(torch.full((height, width, 3), tone))
        sound, rate = takes.fit_sound({"waveform": torch.full((1, 1, 10), 0.2), "sample_rate": 32000}, frames)
        writer.close(sound)
        takes.write_wav(path.with_suffix(".wav"), sound, rate)
        return {"path": str(path), "sound": str(path.with_suffix(".wav")), "width": width, "height": height, "frames": frames}

    def test_film_joins_takes_of_different_sizes(self):
        import av

        target = takes.folder() / "film.mp4"
        info = takes.join_takes([self.take("a", 320, 192, 24, 0.2), self.take("b", 160, 160, 12, 0.8)], target, 14)
        self.assertEqual(info, {"frames": 36, "width": 320, "height": 192})
        with av.open(str(target)) as file:
            frames = [frame.to_ndarray(format="rgb24") for frame in file.decode(video=0)]
            self.assertAlmostEqual(float(file.streams.audio[0].duration * file.streams.audio[0].time_base), 1.5, delta=0.1)
        self.assertEqual(len(frames), 36)
        self.assertAlmostEqual(frames[5].mean(), 51, delta=4)
        self.assertAlmostEqual(frames[30][:, 100:220].mean(), 204, delta=4)
        self.assertLess(frames[30][:, :40].mean(), 4)

    def test_fingerprint_follows_content(self):
        picture = torch.rand(1, 8, 8, 3)
        self.assertEqual(takes.fingerprint({"a": picture, "b": 1}), takes.fingerprint({"b": 1, "a": picture.clone()}))
        self.assertNotEqual(takes.fingerprint(picture), takes.fingerprint(picture + 0.01))

    def test_only_previews_can_be_copied(self):
        root = Path(self.temp.name)
        (takes.folder() / "good.mp4").write_bytes(b"x")
        self.assertTrue(routes.preview_file(root, "good.mp4").is_file())
        for name in ("../good.mp4", "a/b.mp4", "C:\\x.mp4", "good.json", None, ""):
            with self.assertRaises(ValueError):
                routes.preview_file(root, name)
        self.assertEqual(routes.free_name(root, "../My: film", ".mp4").name, "My film_001.mp4")

    def test_continuation_keeps_the_end_of_the_previous_clip(self):
        from comfy.nested_tensor import NestedTensor

        target = {"samples": NestedTensor((torch.zeros(1, 24, 22, 4, 6), torch.zeros(1, 32, 2, 121)))}
        previous = (torch.rand(1, 24, 37, 4, 6), torch.rand(1, 32, 2, 207))
        result = h3.continue_latent(target, previous)
        video, audio = result["samples"].tensors
        self.assertTrue(torch.equal(video[:, :, :12], previous[0][:, :, -12:]) and torch.equal(audio[..., :65], previous[1][..., -65:]))
        kept = h3.continue_latent(h3.keep_sound(target, torch.ones(1, 32, 2, 121)), previous)
        self.assertTrue(bool((kept["samples"].tensors[1] == 1).all()) and not kept["noise_mask"].tensors[1].any())


class Shots(unittest.TestCase):
    def shot(self, data=None, media=None, previous=None, **settings):
        class Store:
            files = {}

            def key(self):
                return {"m": 1}

        data = data or project(references(s1="Anna"))
        data["models"] = Store()
        return h3.Shot(data, {"mode": h3.MODE_REFERENCE, "start": h3.START_NEW, "quality": h3.TEST, "seconds": 5, "prompt": "hi", "seed": 1,
                              "source_start": 0.0, **settings}, media or {}, previous, print)

    def test_final_settings_do_not_change_the_test_take(self):
        one = self.shot()
        other = self.shot(project(references(s1="Anna"), final_steps=20, output="4K"), quality=h3.FINAL)
        self.assertEqual(one.key(h3.TEST), other.key(h3.TEST))
        self.assertNotEqual(one.key(h3.FINAL), other.key(h3.FINAL))
        self.assertNotEqual(one.key(h3.TEST), self.shot(seed=2).key(h3.TEST))

    def test_a_final_previous_scene_keeps_this_test_take(self):
        before = {"key": "t", "test_key": "t"}
        after = {"key": "f", "test_key": "t"}
        self.addCleanup(setattr, h3, "stored_take", h3.stored_take)
        h3.stored_take = lambda key: {"found": key}
        first, second = (self.shot(start=h3.START_FLOW, previous=take) for take in (before, after))
        self.assertEqual(first.key(h3.TEST), second.key(h3.TEST))
        self.assertNotEqual(first.key(h3.FINAL), second.key(h3.FINAL))

    def test_missing_material_is_explained(self):
        for settings, words in (({"mode": h3.MODE_IMAGE}, "first_frame"), ({"mode": h3.MODE_SWAP}, "source_video"), ({"start": h3.START_FLOW}, "scene with a take before"),
                                ({"start": h3.START_FLOW, "previous": {"key": "gone", "test_key": "gone"}}, "no longer there")):
            with self.assertRaisesRegex(ValueError, words):
                self.shot(previous=settings.pop("previous", None), **settings)
        with self.assertRaisesRegex(ValueError, "needs a picture"):
            self.shot(project())

    def test_a_swap_takes_only_the_people(self):
        shot = self.shot(project(references(s1="Anna", s5="Beach", s6="", s7={"face_of": 1})), mode=h3.MODE_SWAP, media={"source_video": object()})
        self.assertEqual([item["kind"] for item in shot.references], ["person", "face"])
        with self.assertRaisesRegex(ValueError, "at least one character"):
            self.shot(project(references(s5="Beach")), mode=h3.MODE_SWAP, media={"source_video": object()})

    def test_swap_clips_follow_the_source(self):
        shot = self.shot(mode=h3.MODE_SWAP, seconds=30, source_start=2.0, media={"source_video": object()})
        self.assertEqual(shot._source_start(0), 2.0)
        self.assertAlmostEqual(shot._source_start(1), 2 + (shot.lengths[0] - 39) / 24)

    def test_the_trigger_words_of_the_loras_are_in_the_prompt_and_in_the_key(self):
        sent = []
        self.addCleanup(setattr, h3, "run_node", h3.run_node)
        self.addCleanup(setattr, triggers, "of", triggers.of)
        h3.run_node = lambda name, **inputs: sent.append(inputs["prompt"]) or ([], {})

        def made(*words):
            triggers.of = lambda loras: list(words) if loras else []
            for settings, media in (({}, {}), ({"mode": h3.MODE_IMAGE}, {"first_frame": torch.zeros(1, 64, 64, 3)})):
                shot = self.shot(loras=[("a.safetensors", 1.0)], media=media, **settings)
                shot.store.text = shot.store.vae = lambda *_: None
                shot._condition(0, h3.TEST)
            return shot.key(h3.TEST)

        plain, with_words, others = made(), made("mlb style"), made("mlb style", "red coat")
        self.assertEqual([text.startswith("mlb style, ") for text in sent], [False, False, True, True, True, True])
        self.assertEqual(sent[2:4], ["mlb style, " + text for text in sent[:2]])
        self.assertEqual(len({plain, with_words, others}), 3)  # a take made without the words is not used again
        self.assertEqual(plain, made())


def load_nodes(folder: str):
    # the module imports its helpers as ComfyUI's loader names them
    sys.modules["malaombra_pack.malaombra"] = importlib.import_module("malaombra_pack.malaombra")
    spec = importlib.util.spec_from_file_location(f"malaombra_pack.{folder}_nodes", ROOT / f"nodes/{folder}/nodes.py")
    module = importlib.util.module_from_spec(spec)
    register, routes.register = routes.register, lambda: None
    try:
        spec.loader.exec_module(module)
    finally:
        routes.register = register
    return module


class Nodes(unittest.TestCase):
    def test_model_nodes_add_up(self):
        studio = load_nodes("studio")
        text = studio.StudioTextEncoders.execute(krea_text="a").result[0]
        self.assertEqual(studio.StudioModels.execute(more=text, krea_model="b").result[0].files, {"krea_text": "a", "krea_model": "b"})
        fields = [name for kind in (studio.MAIN, studio.TEXT, studio.VAES, studio.TOOLS) for name, *_ in kind]
        self.assertEqual(len(fields), len(set(fields)))

    def test_picture_sizes(self):
        images = load_nodes("images")
        self.assertEqual(images.picture_size(images.CUSTOM, "", 1000, 777), (992, 768))
        self.assertEqual([images.picture_size("16:9 landscape", size, 0, 0) for size in images.SIZES],
                         [(1024, 576), (1280, 720), (1536, 864), (1920, 1088), (2048, 1152)])
        for shape, (a, b) in pictures.SHAPES.items():
            width, height = images.picture_size(shape, "1280 px", 0, 0)
            self.assertTrue(max(width, height) == 1280 and width % 16 == height % 16 == 0 and abs(width / height / (a / b) - 1) < 0.02, shape)

    def test_enlarging_multiplies_and_stops_at_the_limit(self):
        images = load_nodes("images")
        self.assertEqual(images.enlarged_side(1024, 576, 2, 2048), 1152)
        self.assertEqual(images.enlarged_side(1280, 720, 4, 2048), 1152)
        self.assertEqual(images.enlarged_side(1280, 720, 2, 4096), 1440)
        self.assertEqual(images.enlarged_side(512, 512, 8, 4096), 4096)
        self.assertEqual(images.enlarged_side(1152, 2048, 2, 2048), 0)
        self.assertEqual(images.enlarged_side(640, 480, 2, images.LIMITS["1K (1024 px)"]), 768)
        self.assertEqual(images.enlarged_side(2368, 4070, 4, 4096), 0)  # cropped after 4K: it must not come out smaller
        for width, height, factor in ((1000, 667, 4), (750, 1000, 8), (1333, 999, 2)):
            for limit in images.LIMITS.values():
                side = images.enlarged_side(width, height, factor, limit)
                self.assertLessEqual(max(images.enlarged_size(torch.zeros(1, height, width, 3), side)), limit)
        node = lambda width, height: images.EnlargeSize.execute(torch.zeros(1, height, width, 3), "× 2", "2K (2048 px)").result
        self.assertEqual(node(1024, 576), (1152,))
        with self.assertRaisesRegex(ValueError, "already 2K"):
            node(2048, 1152)

    def test_the_steps_of_the_flows(self):
        images = load_nodes("images")
        tall = torch.zeros(1, 600, 400, 3)
        self.assertLessEqual(set(images.TASK_SHAPES), set(images.TASKS))
        first, second, *others = images.SplitPictures.execute([tall, torch.zeros(1, 1200, 800, 3)], 400, 600).result
        self.assertIs(first, tall)  # the one to edit has already the size of the result
        self.assertEqual((second.shape, others), ((1, 1632, 1088, 3), [None] * 4))
        with self.assertRaisesRegex(ValueError, "up to 6"):
            images.SplitPictures.execute([tall] * 7, 400, 600)
        # the preset is already in the prompt, so only the prompt counts; an empty one still means the preset
        edit = lambda *given: images.EditInstructions.execute(*given).result
        sheet = images.named(images.TASKS["all views in one picture"], 1)
        self.assertIn("the person in the input image: one wide image", sheet)
        self.assertEqual(edit("all views in one picture", f" {sheet} Red scarf "), (f"{sheet} Red scarf", "all views in one picture"))
        self.assertEqual(edit("all views in one picture", sheet.replace("light grey", "white"))[1], "all views in one picture")
        # another text in its place is an edit like the others, that keeps the size of the picture
        self.assertEqual(edit("all views in one picture", " Red scarf "), ("Red scarf", "none"))
        self.assertTrue(all(len(text) > images.PRESET_START for name, text in images.TASKS.items() if name != images.FREE))
        self.assertEqual(edit("face close-up", ""), (images.named(images.TASKS["face close-up"], 1), "face close-up"))
        [task] = [item for item in images.EditInstructions.define_schema().inputs if item.id == "task"]
        self.assertEqual(task.as_dict()["malaombra_texts"], images.TASK_TEXTS)
        self.assertEqual(set(images.TASK_TEXTS), set(models._EDITORS))
        self.assertTrue(all(list(texts) == list(images.TASKS) for texts in images.TASK_TEXTS.values()))
        self.assertTrue(all(len(text) > images.PRESET_START for name, text in images.H3_TASKS.items() if name != images.FREE))
        swap = images.H3_TASKS["head swap"]
        self.assertEqual(images.EditInstructions.execute("head swap", swap, "1", [0] * 2).result, (swap, "head swap"))
        with self.assertRaisesRegex(ValueError, "what to change"):
            edit("none", " ")
        self.assertEqual(images.enlarged_size(tall, 1024), [1024, 1536])

    def test_an_edit_has_the_size_of_its_base_picture(self):
        images = load_nodes("images")
        tall, wide, tiny = torch.zeros(1, 1350, 1080, 3), torch.zeros(1, 1044, 4030, 3), torch.zeros(1, 90, 64, 3)
        edit = lambda given, base="1", task="none", shape=images.AUTO: images.EditSize.execute(given, task, base, shape, "1536 px", 640, 480).result[:5]
        size = lambda *given, **more: (*edit(*given, **more)[:2], edit(*given, **more)[4])
        self.assertEqual(size([tall]), (1088, 1344, {"size": (1080, 1350)}))
        self.assertEqual(size([tall, wide], "2"), (2048, 544, {"size": (4030, 1044)}))
        self.assertEqual(size([tall, wide], "5"), size([tall]))  # that picture is not there: the first
        self.assertEqual(size([tall, wide], images.NO_BASE), size([tall]))
        # a sheet, a shape or a size of the user are not brought back to the picture
        self.assertEqual(size([tall], task="all views in one picture"), (1536, 864, {}))
        self.assertEqual(size([tall], shape="1:1 square"), (1536, 1536, {}))
        self.assertEqual(size([tall], shape=images.CUSTOM), (640, 480, {}))
        # the model gets the base first, at the size of the result: with another size the picture shifts
        for given, base in (([tall, wide], "2"), ([wide, tiny, tall], "1")):
            width, height, seen, mask, _ = edit(given, base)
            self.assertEqual((seen[0].shape, mask), ((1, height, width, 3), None))
            self.assertIs(seen[1], given[1 if base == "1" else 0])
        self.assertIs(edit([tall, wide], images.NO_BASE)[2][0], tall)
        for given in (tall, wide, tiny):
            width, height, back = size([given])
            self.assertTrue(width % 32 == height % 32 == 0 and max(width, height) <= 2048 and min(width, height) >= 256)
            self.assertEqual(images.PutBack.execute(torch.zeros(1, height, width, 3), back).result[0].shape, given.shape)
        made = torch.zeros(1, 16, 16, 3)
        self.assertIs(images.PutBack.execute(made, {}).result[0], made)

    def test_the_model_knows_which_picture_to_edit(self):
        images = load_nodes("images")
        text = lambda count, base, task="none", ask="Give him the hat of <image1> and <Image 2>": images.EditInstructions.execute(task, ask, base, [0] * count).result[0]
        self.assertRegex(text(1, "3"), r"^Edit <image1>\. Give him the hat of <image1> and <Image 2>\n\nKeep the rest of <image1> .* framing\.$")  # there is no second one
        self.assertRegex(text(3, "2"), r"^Edit <image1>\. Give him the hat of <image2> and <image1>\n\nKeep .* framing\.$")
        self.assertRegex(text(2, "6"), r"^Edit <image1>\. Give him the hat of <image1> and <image2>\n")
        self.assertEqual(text(3, images.NO_BASE), "Give him the hat of <image1> and <image2>")
        self.assertRegex(text(3, "2", "all views in one picture"), r"^Edit <image1>\. Give")  # that preset was replaced by hand
        self.assertEqual(images.EditInstructions.execute("all views in one picture", "", "2", [0] * 3).result[1], "all views in one picture")
        # these show one person or one place: with more pictures the model is told that they go together
        for task in ("all views in one picture", "full body, one view", "face close-up", "place, four angles", "place, one view"):
            one, more = text(1, "1", task, ""), text(3, "2", task, "")
            self.assertTrue("in the input image" in one and "in <image1>, <image2> and <image3>" in more and "<pictures>" not in one + more, task)
        self.assertEqual(images.EditInstructions.execute("none", "x", "1", None).result, ("x", "none"))
        told = "[The person] in <image2> is <Subject 1>. <Subject 1> is fully preserved."
        self.assertEqual(text(2, "2", ask=told), told.replace("<image2>", "<image1>"))  # it already says what stays: no order is added

    def test_a_swap_reads_the_sentence_of_its_lora(self):
        images = load_nodes("images")
        two = [torch.zeros(1, 1024, 768, 3), torch.zeros(1, 640, 1280, 3)]
        for task, text in images.SWAPS.items():
            # the base is <image1> for the model whichever it is in the selection, so the sentence never changes
            for base in ("1", "2"):
                self.assertEqual(images.EditInstructions.execute(task, f"{text} Red shoes", base, two).result, (f"{text} Red shoes", task))
            self.assertRegex(text, rf"^{task.replace(' ', '_')}: start with <image1> as the base image, .* from <image2>")
            with self.assertRaisesRegex(ValueError, "needs two pictures"):
                images.EditInstructions.execute(task, "", "1", two[:1])
            width, height, seen, _, back = images.EditSize.execute(two, task, "2", images.AUTO, "1536 px", 640, 480).result[:5]
            self.assertEqual((back["size"], seen[0].shape[1:3], seen[1].shape), ((1280, 640), (height, width), two[0].shape))

    def test_an_edit_inside_a_mask(self):
        images = load_nodes("images")
        picture = torch.rand(1, 1200, 900, 3)
        # a stroke at the centre, with its eraser: x and y are parts of the width
        strokes = [{"size": 0.1, "points": [0.4, 0.6, 0.6, 0.6]}, {"size": 0.05, "points": [0.6, 0.6], "erase": True}]
        given = [torch.zeros(1, 64, 64, 3), picture]
        same, mask = images.StudioInput.execute(given, "edit", json.dumps({"picture": 1, "strokes": strokes})).result
        self.assertIs(same, given)
        self.assertEqual((mask.shape, float(mask[0, 540, 450]), float(mask[0, 540, 540]), float(mask[0, 600, 450])), ((1, 1200, 900), 1, 0, 0))
        for text in ("", "null", json.dumps({"picture": 1, "strokes": []}), json.dumps({"picture": 1, "strokes": strokes[1:]}), json.dumps({"picture": 2, "strokes": strokes})):
            self.assertIsNone(images.StudioInput.execute(given, "edit", text).result[1])
        self.assertIsNone(images.StudioInput.execute(given, "join", json.dumps({"picture": 1, "strokes": strokes})).result[1])

        edit = lambda mask, task="none", base="2", shape=images.AUTO: images.EditSize.execute(given, task, base, shape, "1536 px", 640, 480, mask).result[:5]
        width, height, seen, inside, back = edit(mask)
        left, top, right, bottom = back["box"]
        self.assertTrue(left < 315 and right > 585 and top < 495 and bottom > 585 and right - left < 900 and bottom - top < 1200)
        self.assertEqual((seen[0].shape, inside.shape), ((1, height, width, 3), (1, height, width)))
        self.assertTrue(width * height > 900_000 and 0.02 < float(inside.mean()) < 0.6)
        result = images.PutBack.execute(torch.ones(1, height, width, 3), back).result[0]
        self.assertEqual(result.shape, picture.shape)
        self.assertTrue(bool((result[0][mask[0] > 0] > 0.99).all()))  # all that was painted is new
        changed = (result != picture).any(-1)[0]
        self.assertTrue(torch.equal(result[0][~changed], picture[0][~changed]) and int(changed.sum()) < 4 * int(mask.sum()))
        # the sampler may touch no less than what is put back
        again = torch.nn.functional.interpolate(inside[None], (bottom - top, right - left), mode="nearest")[0, 0] > 0
        self.assertFalse(bool((changed[top:bottom, left:right] & ~again).any()))
        self.assertFalse(bool(changed[:top].any() or changed[bottom:].any() or changed[:, :left].any() or changed[:, right:].any()))

        # the model is told where it is in the piece that it sees
        words = lambda mask, base="2": images.EditInstructions.execute("none", "A pin", base, given, mask).result[0]
        corner = torch.zeros(1, 1200, 900)
        corner[:, :80, 850:] = 1
        self.assertEqual("Edit <image1>. A pin\n\nThe change belongs in the middle of <image1> and fits what is around it.", words(mask))
        self.assertIn(" in the upper right part of <image1> and", words(corner))
        for other in (words(None), words(torch.zeros(1, 1200, 900)), words(mask, images.NO_BASE)):
            self.assertNotIn("belongs", other)

        # it does not count for a picture of another kind, and an empty one is no mask
        for other in (edit(mask, "face close-up"), edit(mask, shape="1:1 square"), edit(mask, base=images.NO_BASE), edit(torch.zeros(1, 1200, 900))):
            self.assertTrue(other[3] is None and "box" not in other[4])

    def test_the_sampler_starts_from_the_picture_only_with_a_mask(self):
        images = load_nodes("images")
        vae = types.SimpleNamespace(encode=lambda picture: picture.mean(-1))
        self.assertEqual(images.InsideMask.execute("empty", vae, [0]).result, ("empty",))
        given = [torch.ones(1, 64, 32, 4), 0]
        [latent] = images.InsideMask.execute("empty", vae, given, torch.ones(1, 64, 32)).result
        self.assertEqual((latent["samples"].shape, latent["noise_mask"].shape), ((1, 64, 32), (1, 1, 64, 32)))
        # less denoise needs something to start from, with a mask or without
        self.assertEqual(images.InsideMask.execute("empty", vae, given, None, 1.0).result, ("empty",))
        self.assertEqual(list(images.InsideMask.execute("empty", vae, given, None, 0.9).result[0]), ["samples"])
        self.assertEqual(list(images.InsideMask.execute("empty", vae, given, torch.ones(1, 64, 32), 0.5).result[0]), ["samples", "noise_mask"])
        # a new picture has a size of its own: the first one covers it, and is not stretched
        wide = torch.zeros(1, 300, 600, 3)
        wide[:, :, 140:460] = 1
        for task, given in (("none", [wide]), ("character sheet: face", images.Chosen([wide], {"view": "front"}))):
            width, height, seen, _, _, denoise = images.EditSize.execute(given, task, "1", images.CUSTOM, "1024 px", 512, 512, None, 0.9).result
            [latent] = images.InsideMask.execute({"samples": torch.zeros(1, 1, 64, 32)}, vae, seen, None, denoise).result
            self.assertEqual((latent["samples"].shape, bool(latent["samples"].min() > 0.9)), ((1, width, height), True))
            self.assertTrue(seen[0] is wide and getattr(seen, "sheet", None) == getattr(given, "sheet", None))
        # H3 Image makes 32 pixels at a time, so 700 becomes 704 for it: the start has the size that it samples
        blocks = types.SimpleNamespace(encode=lambda picture: picture.mean(-1)[:, None, 8::16, 8::16])
        seen = images.EditSize.execute([wide], "none", "1", images.CUSTOM, "1024 px", 1000, 700, None, 0.8).result[2]
        empty = {"samples": torch.zeros(1, 1, images.h3_side(700) // 16, images.h3_side(1000) // 16)}
        [latent] = images.InsideMask.execute(empty, blocks, seen, None, 0.8).result
        self.assertEqual(latent["samples"].shape, empty["samples"].shape)

    def test_less_denoise_needs_a_picture_to_start_from(self):
        images = load_nodes("images")
        two = [torch.zeros(1, 1024, 768, 3), torch.zeros(1, 640, 1280, 3)]
        mask = torch.zeros(1, 1024, 768)
        mask[:, 200:300, 200:300] = 1
        denoise = lambda task="none", base="1", shape=images.AUTO, mask=None: images.EditSize.execute(two, task, base, shape, "1536 px", 640, 480, mask, 0.6).result[5]
        self.assertEqual((denoise(), denoise(base="2"), denoise("body swap"), denoise(mask=mask)), (0.6, 0.6, 0.6, 0.6))
        self.assertEqual((denoise("all views in one picture"), denoise("character sheet: face"), denoise(shape="1:1 square"), denoise(shape=images.CUSTOM)), (0.6, 0.6, 0.6, 0.6))
        # without a base it begins from nothing: noise that is not complete would leave it grey
        self.assertEqual((denoise(base=images.NO_BASE), denoise(base=images.NO_BASE, shape="1:1 square")), (1, 1))
        self.assertEqual(images.EditSize.execute(two, "none", "1", images.AUTO, "1536 px", 640, 480).result[5], 1)

    def test_the_piece_around_a_mask(self):
        area = importlib.import_module("malaombra_pack.malaombra.area")
        def piece(width, height, left, top, right, bottom):
            mask = torch.zeros(height, width)
            mask[top:bottom, left:right] = 1
            return area.piece(mask)
        self.assertEqual(piece(2000, 2000, 900, 900, 1100, 1100), (800, 800, 1200, 1200))  # what is around, on every side
        self.assertEqual(piece(2000, 2000, 1000, 1000, 1010, 1010), (813, 813, 1197, 1197))  # never too small
        self.assertEqual(piece(2000, 2000, 0, 0, 200, 200), (0, 0, 400, 400))  # at a corner it stays in the picture
        self.assertEqual(piece(2000, 2000, 500, 990, 1500, 1010), (0, 490, 2000, 1510))  # a long line is not a strip
        self.assertEqual(piece(300, 200, 0, 0, 300, 200), (0, 0, 300, 200))
        self.assertIsNone(piece(300, 200, 0, 0, 0, 0))
        all_of_it = area.put_back(torch.zeros(1, 200, 300, 3), torch.ones(1, 200, 300, 3), torch.ones(200, 300), (0, 0, 300, 200))
        self.assertEqual(float(all_of_it.min()), 1)
        dot = torch.zeros(9, 9)
        dot[4, 1] = 1
        self.assertEqual([[int(number) for number in row] for row in area.grow(dot, 2)], [[int(2 <= y <= 6 and x <= 3) for x in range(9)] for y in range(9)])
        # a mask over most of a photo of a phone
        photo, mask, began = torch.zeros(1, 4000, 3000, 3), torch.zeros(4000, 3000), time.monotonic()
        mask[300:3700, 300:2700] = 1
        box = area.piece(mask)
        area.put_back(photo, area.cut(photo, mask, box, 1536, 2048)[0], mask, box)
        self.assertLess(time.monotonic() - began, 20)

    def test_the_pictures_pass_through_the_input_of_a_flow(self):
        images = load_nodes("images")
        given = [torch.zeros(1, 8, 8, 3)]
        self.assertIs(images.StudioInput.execute(given, "edit").result[0], given)
        flows = lambda node: next(item for item in node.define_schema().inputs if item.id == "flow").options
        self.assertEqual(["generate", *flows(images.StudioInput)], flows(images.StudioResult))  # only the first needs no picture

    def test_only_the_chosen_way_to_enlarge_runs(self):
        images = load_nodes("images")
        chosen = next(name for name, branch in images.METHODS.items() if branch == "krea")
        self.assertEqual(images.ChooseMethod.check_lazy_status(method=chosen, seedvr=None, krea=None, rtx=None), ["krea"])
        self.assertEqual(images.ChooseMethod.check_lazy_status(method=chosen, seedvr=None, krea=1, rtx=None), [])
        self.assertEqual(images.ChooseMethod.execute(method=chosen, krea=7).result, (7,))
        with self.assertRaisesRegex(ValueError, "Nothing is connected"):
            images.ChooseMethod.execute(method=chosen)

    def test_the_file_of_the_edit_says_which_model_runs(self):
        images, store = load_nodes("images"), models.ModelStore
        qwen = {"edit_model": "qwen_image_2.1_int8.safetensors", "edit_text": "qwen3vl_8b_int8.safetensors", "edit_vae": "qwen_image_2.1_vae.safetensors"}
        h3_image = {"edit_model": "sub/MiniMax-H3-Image.safetensors", "edit_text": "qwen3vl_32b_minimax_h3_nvfp4.safetensors", "edit_vae": "minimax_h3_image_vae.safetensors"}
        for files, family in ((qwen, "qwen"), (h3_image, "h3_image")):
            chosen, given = store(files), dict.fromkeys(images.ChooseEditor.BRANCHES)
            self.assertEqual(chosen.flow_family("edit"), family)
            self.assertEqual(images.ChooseEditor.check_lazy_status(models=chosen, **given), [family])
            self.assertEqual(images.ChooseEditor.execute(models=chosen, **{**given, family: 7}).result, (7,))
            self.assertEqual(set(models.FLOWS["edit"].values()), set(files))
        with self.assertRaisesRegex(ValueError, "Choose the model of EDIT"):
            store({**qwen, "edit_model": "none"}).flow_family("edit")
        with self.assertRaisesRegex(ValueError, "text encoder chosen for 'Edit'"):
            store({**h3_image, "edit_text": qwen["edit_text"]}).flow_family("edit")
        with self.assertRaisesRegex(ValueError, "VAE chosen for 'Edit'"):
            store({**qwen, "edit_vae": h3_image["edit_vae"]}).flow_family("edit")

    def test_the_file_of_generate_says_which_model_runs(self):
        images, store, opened = load_nodes("images"), models.ModelStore, []
        krea = {"krea_model": "krea2_turbo_fp8.safetensors", "krea_text": "qwen3vl_4b_fp8.safetensors", "krea_vae": "qwen_image_vae.safetensors"}
        edit = {"edit_model": "qwen_image_2.1_int8.safetensors", "edit_text": "qwen3vl_8b_int8.safetensors", "edit_vae": "qwen_image_2.1_vae.safetensors"}
        qwen = dict(zip(krea, edit.values()))
        for files, family in ((krea, "krea"), (qwen, "qwen")):
            chosen = store({**files, "qwen_turbo": "turbo.safetensors"})
            self.assertEqual(chosen.flow_family("generate"), family)
            self.assertEqual([images.IsModel.execute(chosen, "generate", model).result[0] for model in ("krea", "qwen", "h3_image")], [family == "krea", family == "qwen", False])
            self.assertEqual(images.QwenTurboFile.execute(chosen, "generate").result, ("turbo.safetensors", True) if family == "qwen" else ("", False))
        with self.assertRaisesRegex(ValueError, "Choose the model of GENERATE"):
            store({}).flow_family("generate")
        with self.assertRaisesRegex(ValueError, "text encoder chosen for 'Generate'"):
            store({**qwen, "krea_text": krea["krea_text"]}).flow_family("generate")
        with self.assertRaisesRegex(ValueError, "No turbo LoRA is chosen for Qwen Image"):
            images.QwenTurboFile.execute(store(qwen), "generate")
        kept = models.run_node
        self.addCleanup(setattr, models, "run_node", kept)
        models.run_node = lambda node, **given: opened.append((node, *given.values())) or [type("Opened", (), {})()]
        both = store({**qwen, **edit})
        self.assertIs(both.diffusion("generate"), both.diffusion("edit"))  # the same file is opened once for the two flows
        self.assertIs(both.text("generate"), both.text("edit"))
        self.assertEqual([name for name, *_ in opened], ["UNETLoader", "CLIPLoader"])
        self.assertEqual(opened[1][-1], "qwen_image")
        both.files["krea_model"] = "qwen_image_2.1_other.safetensors"
        both.diffusion("generate")
        self.assertEqual([slot for slot in both.loaded if slot.startswith("unet:")], ["unet:qwen_image_2.1_other.safetensors"])

    def test_generate_and_edit_have_one_field_with_only_their_own_models(self):
        studio, listed = load_nodes("studio"), folder_paths.get_filename_list
        files = ["krea2_turbo_fp8.safetensors", "minimax_h3_image_int8.safetensors", "minimax_h3_ref2va_int8.safetensors", "qwen_image_2.1_bf16.safetensors",
                 "qwen_image_2.1_int8.safetensors", "qwen_image_2512.safetensors", "qwen_image_edit_2509.safetensors"]
        folder_paths.get_filename_list = lambda folder: files
        try:
            fields = {item.id: item for item in studio.StudioModels.define_schema().inputs}
        finally:
            folder_paths.get_filename_list = listed
        self.assertEqual([name for name, item in fields.items() if (item.display_name or "").startswith("Edit")], ["edit_model"])
        self.assertEqual(fields["edit_model"].options, ["none", files[1], files[3], files[4]])
        self.assertEqual(fields["edit_model"].default, files[4])
        self.assertEqual(fields["edit_model"].extra_dict["malaombra_kinds"], {files[1]: "h3_image", files[3]: "qwen", files[4]: "qwen"})
        self.assertEqual(fields["krea_model"].options, ["none", files[0], files[3], files[4]])
        self.assertEqual(fields["krea_model"].default, files[0])
        panel, follower = ((ROOT / "web" / name).read_text("utf-8") for name in ("image_studio.js", "models.js"))
        for family in models.CLIP_TYPES:
            if family != "h3":
                self.assertIn(f"{family}: ", panel)
                self.assertIn(f'{family}: "{models.LORAS[family]}"', follower)

    def test_the_templates_of_the_prompt_hold_nothing_that_comfyui_would_read(self):
        written = re.findall(r"^const [A-Z_]+ = `([^`]+)`", (ROOT / "web" / "template.js").read_text("utf-8"), re.MULTILINE)
        self.assertEqual(len(written), 8)
        for text in written:
            self.assertIsNone(re.search(r"[{}()|\\]|//|/\*", text), text)  # choices, weights and comments
            self.assertTrue(all(line.count("[") == line.count("]") > 0 for line in text.splitlines()), text)
        table = re.search(r"const TEXTS = (.+);", (ROOT / "web" / "template.js").read_text("utf-8"))[1]
        for field, flow in (("krea_model", "generate"), ("edit_model", "edit"), ("character_model", "character")):  # every model of a flow has its own
            row = re.search(rf"{flow}: \{{(.+?)\}}", table)[1]
            self.assertEqual(re.findall(r"(\w+): \[", row), list(models.FILES[field]))
        for text in written:
            self.assertEqual("<Subject 1>" in text, "The target image shows" in text)

    def character_node(self):
        """The node, with pictures that say their name by their size."""
        images = load_nodes("images")
        self.addCleanup(setattr, images.library, "open_picture", images.library.open_picture)
        images.library.open_picture = lambda path: torch.zeros(1, 64, int(path), 3)
        self.addCleanup(setattr, faces, "missing", faces.missing)
        faces.missing = lambda: "not installed"
        return images

    def test_a_character_goes_in_a_photo(self):
        images = self.character_node()
        sheet, photo = {"face": [70, 71, 72, 73, 74], "body": [80, 81, 82]}, torch.zeros(1, 1000, 800, 3)
        make = lambda pictures=None, prompt="", clothes=character.OF_PHOTO, shape="automatic", denoise=0.9, who=sheet: images.CharacterPhoto.execute(
            who, prompt, clothes, shape, "1536 px", 1024, 1344, denoise, pictures).result
        widths = lambda given: [picture.shape[2] for picture in given]
        text, width, height, given, base, back, denoise = make([photo])
        self.assertTrue(text.startswith("The person in <Picture 1>, <Picture 2>, <Picture 3> and <Picture 4> is <Subject 1>."))
        self.assertIn("instead of the person who is in <Picture 5>", text)
        self.assertEqual((widths(given)[:4], given[4].shape[1:3], len(base), back, denoise), ([70, 71, 72, 73], (height, width), 1, {"size": (800, 1000)}, 0.9))
        self.assertEqual(width * 1000 // 800 // 32, height // 32)
        # another shape is a new picture: the photo is only looked at
        text, width, height, given, base, back, denoise = make([photo], shape="1:1 square")
        self.assertEqual((width, height, len(given), back, denoise), (1536, 1536, 5, {}, 1.0))
        text, width, height, given, base, back, denoise = make(prompt="She runs on a beach")
        self.assertEqual((width, height, len(given), base, back, denoise), (1152, 1536, 4, [], {}, 1.0))
        self.assertTrue(text.endswith("In the new photograph: She runs on a beach."))
        self.assertEqual(widths(make([photo], clothes=character.OF_CHARACTER)[3])[:5], [70, 71, 72, 80, 81])  # its clothes are those of the body
        self.assertEqual(widths(make([photo], who={"face": [], "body": [80]})[3])[:1], [80])
        for wrong, words in ((dict(), "write in the prompt"), (dict(pictures=[photo], who={}), "no pictures yet"), (dict(pictures=[photo, photo]), "One photo, one pose")):
            with self.assertRaisesRegex(ValueError, words):
                make(**wrong)

    def test_pictures_lend_the_pose_the_outfit_and_the_place(self):
        images = self.character_node()
        wide, tall = torch.zeros(1, 1000, 3000, 3), torch.zeros(1, 1500, 1000, 3)
        make = lambda roles, clothes=character.OF_CHARACTER, prompt="": images.CharacterPhoto.execute(
            {"face": [70], "body": [80]}, prompt, clothes, "automatic", "1536 px", 1024, 1344, 0.5, images.Chosen([tall if role in ("pose", "photo") else wide for role in roles], roles=roles)).result
        text, width, height, given, base, back, denoise = make(["place", "outfit", "pose"])
        self.assertEqual((width, height, base, back, denoise), (1024, 1536, [], {}, 1.0))  # the shape of the pose
        self.assertEqual([picture.shape[2] for picture in given], [70, 1000, 3000, 3000])  # an outfit wins over the clothes of the sheet: only its head goes in
        for part in ("The pose of the person in <Picture 2>", "The clothes in <Picture 3> are <Subject 4>", "The place and the light of <Picture 4>", "in <Subject 3>, in the pose of <Subject 2>, wearing <Subject 4>"):
            self.assertIn(part, text)
        self.assertNotIn("False", text)
        # with a photo the outfit goes before it: H3 Image takes the last picture as the scene
        text, _, _, given, base, back, denoise = make(["photo", "outfit"])
        self.assertIn("The clothes in <Picture 2> are <Subject 4>", text)
        self.assertIn("the photograph <Picture 3> with another person in it", text)
        self.assertEqual((given[1].shape[2], given[2] is base[0], back, denoise), (3000, True, {"size": (1000, 1500)}, 0.5))
        self.assertEqual(make(["place"], prompt="x")[1:3], (1152, 1536))

    def test_a_pose_leaves_its_room_behind(self):
        images = self.character_node()
        pose, place, outline = torch.ones(1, 64, 64, 3), torch.zeros(1, 48, 48, 3), torch.zeros(1, 64, 64)
        outline[:, 16:48, 16:48] = 1
        asked = []
        images.run_node = lambda name, **inputs: asked.append(name) or [outline]
        models = type("Models", (), {"background": lambda self: "the outline model"})()
        make = lambda roles, prompt="", models=models: images.CharacterPhoto.execute(
            {"face": [70]}, prompt, character.OF_PROMPT, "automatic", "1024 px", 1024, 1344, 1.0, images.Chosen([place if role == "place" else pose for role in roles], roles=roles), models).result
        text, _, _, given, *_ = make(["pose", "place"])
        self.assertTrue(given[1][0, 32, 32].eq(1).all() and torch.allclose(given[1][0, 2, 2], torch.full((3,), 200 / 255), atol=0.01))
        self.assertTrue(given[2] is place)
        self.assertIn("the room and the light of <Picture 2>", text)
        self.assertIn("everything around <Subject 1> is what <Picture 3> shows", text)
        self.assertFalse(make(["pose"], "in a library")[3][1].eq(1).all())
        self.assertEqual(asked, ["RemoveBackground"] * 2)
        # nothing else says where the person is, or a workflow without the wire: the picture goes in whole
        self.assertTrue(make(["pose"])[3][1] is pose and make(["pose", "place"], models=None)[3][1] is pose)
        self.assertEqual(len(asked), 2)
        outline[:] = 0  # nobody was found
        self.assertTrue(make(["pose", "place"])[3][1] is pose)

    def test_only_the_head_goes_in_with_the_clothes_of_the_photo(self):
        import numpy as np

        for name in ("find", "missing"):
            self.addCleanup(setattr, faces, name, getattr(faces, name))
        faces.find = lambda image: [] if image.size[0] == 64 else [(np.array([10, 10, 20, 20]), None, 1), (np.array([400, 100, 500, 220]), None, 1)]
        body, back = torch.rand(1, 1200, 800, 3), torch.zeros(1, 64, 64, 3)
        self.assertEqual(faces.around((400, 100, 500, 220), (800, 1200)), (310, 22, 590, 256))
        self.assertEqual(faces.around((0, 0, 100, 100), (110, 90)), (0, 0, 110, 90))
        self.assertEqual([tuple(head.shape[1:3]) for head in faces.heads([body, back])], [(642, 768)])  # the back has no face to show
        self.assertEqual(faces.heads([body], 0.05), [])  # already a close-up
        images = self.character_node()
        images.library.open_picture = lambda path: path
        faces.missing = lambda: ""
        given = lambda clothes, who: len(images.CharacterPhoto.execute(who, "x", clothes, "automatic", "1536 px", 1024, 1344, 1.0).result[3])
        self.assertEqual(given(character.OF_PHOTO, {"face": [body, back]}), 1)
        self.assertEqual(given(character.OF_PHOTO, {"face": [back, back]}), 2)  # no face at all: the pictures as they are
        self.assertEqual(given(character.OF_CHARACTER, {"face": [body, back], "body": [back]}), 2)

    def test_the_request_for_a_character_says_whose_clothes(self):
        ask = lambda clothes, wish="", roles=("photo",): character.request(2, list(roles), clothes, wish)
        self.assertIn("The clothes worn in <Picture 3> are <Subject 4>.", ask(character.OF_PHOTO))
        for clothes in character.CLOTHES:
            text = ask(clothes, "laughing!")
            self.assertEqual("<Subject 4>" in text, clothes == character.OF_PHOTO)
            self.assertEqual("wears the same clothes as in <Picture 1> and <Picture 2>" in text, clothes == character.OF_CHARACTER)
            self.assertTrue(text.endswith("there is also this change: laughing!"))
            for roles in ((), ("pose",), ("outfit",), ("place",), ("outfit", "photo"), ("pose", "outfit", "place")):
                self.assertNotRegex(ask(clothes, "x", roles), "False|None|  ")
        self.assertIn("body build and the clothes remain, while the pose, the expression", ask(character.OF_CHARACTER, "x", ()))
        self.assertEqual(ask(character.OF_PHOTO, "It is <subject 1>, whole"), "It is <subject 1>, whole")
        self.assertEqual(character.listed(["a"]), "a")

    def test_a_character_sheet_is_a_series_of_views(self):
        images = load_nodes("images")
        self.assertEqual({group: len(sheet.views) for group, sheet in character.SHEETS.items()}, {"face": 7, "body": 8, "emotions": 8})
        for preset, group in character.PRESETS.items():
            sheet = character.SHEETS[group]
            self.assertEqual((sheet.text.count("<view>"), sheet.text.count("<pictures>"), sheet.width % 32, sheet.height % 32), (1, 1, 0, 0))
            self.assertTrue(all(re.fullmatch(r"[a-z -]+", view) for view in sheet.views))  # they are names of files
            self.assertEqual(images.TASK_SHEETS[preset]["views"], list(sheet.views))
        batch = images.Batch.define_schema().inputs[0]
        self.assertTrue(all(batch.min <= len(sheet.views) <= batch.max for sheet in character.SHEETS.values()))  # a sheet writes its number there
        panel = (ROOT / "web" / "people.js").read_text("utf-8"), (ROOT / "web" / "image_studio.js").read_text("utf-8")
        self.assertIn(f"const GROUPS = {json.dumps(list(character.SHEETS))};", panel[0])
        self.assertIn(f"const MOST = {batch.max};", panel[1])
        self.assertEqual(set(re.findall(r"(\w+): \"", re.search(r"const ROLES = \{(.+)\};", panel[1])[1])), set(character.ROLES))
        chosen = images.Chosen([0, 0], {"group": "body", "view": "back"})
        make = lambda prompt="", task="character sheet: body", pictures=chosen: images.EditInstructions.execute(task, prompt, "2", pictures).result
        text, task = make()
        self.assertTrue(text.startswith("The person in <image1> and <image2> is <Subject 1>."))
        self.assertIn("seen exactly from behind", text)
        self.assertNotRegex(text, "<view>|<pictures>")
        self.assertEqual(task, "character sheet: body")
        self.assertIn("a red coat. In this photograph <Subject 1> is shown so: seen exactly from behind", make("Only a red coat.")[0])  # written by hand, without its place
        for wrong in (dict(pictures=[0]), dict(task="character sheet: face")):
            with self.assertRaisesRegex(ValueError, "its own button"):
                make(**wrong)
        size = lambda shape="automatic": images.EditSize.execute(chosen, "character sheet: body", "2", shape, "1024 px", 0, 0).result
        self.assertEqual(size()[:4], (832, 1216, chosen, None))
        self.assertEqual(size("1:1 square")[:2], (1024, 1024))
        # it is always made with the files of CHARACTER
        self.assertEqual([images.PresetFiles.execute(task).result for task in ("character sheet: face", "none", "head swap")], [("character",), ("edit",), ("edit",)])
        self.assertEqual(images.ChooseEditor.branch({"models": types.SimpleNamespace(flow_family=lambda flow: flow), "family": "character"}), "character")

    def test_the_face_score_says_who_changed(self):
        import numpy as np

        def face(*direction, size=200, side=0.0, down=0.5):
            numbers = np.array(direction, float)
            return {"box": (0, 0, size, size), "size": size, "side": side, "down": down, "numbers": numbers / np.linalg.norm(numbers)}

        anna, bruno = face(1, 0, 0), face(0, 1, 0)
        self.assertEqual(faces.as_photo([anna], [face(1, 0.1, 0)])["says"], "same")
        self.assertEqual(faces.as_photo([anna], [face(1, 1.2, 0)])["says"], "close")
        self.assertEqual(faces.as_photo([anna], [bruno]), {"score": 0, "says": "changed", "why": ""})
        both = faces.as_photo([anna, bruno], [face(0, 1, 0.1), face(0, 0, 1)])  # Bruno is the same, Anna is not there any more
        self.assertEqual((both["score"], both["says"]), (0, "changed"))
        self.assertEqual(faces.as_photo([anna, bruno], [bruno, anna])["score"], 100)  # whoever stands where
        self.assertIn("small", faces.as_photo([face(1, 0, 0, size=20)], [bruno])["why"])
        self.assertIn("angle", faces.as_photo([anna], [face(1, 2, 0, side=0.9)])["why"])
        self.assertEqual(faces.as_photo([face(1, 0, 0, side=0.9)], [face(1, 0.1, 0, side=0.9)])["why"], "")
        self.assertEqual(faces.main_faces([anna, face(0, 1, 0, size=50)]), [anna])
        # a person of a sheet: the faces of all the pictures together, without a profile when there is another
        sheet = [[face(1, 0.2, 0)], [face(1, -0.2, 0)], [face(0, 0, 1, side=1.4)], []]
        self.assertEqual(faces.as_person(sheet, [bruno, anna])["score"], 100)
        self.assertIsNone(faces.as_person([[]], [anna]))
        self.assertIsNone(faces.as_person(sheet, []))

    def test_a_result_is_compared_with_what_it_was_made_from(self):
        import numpy as np

        known = {"anna": (1, 0), "bruno": (0, 1), "anna2": (1, 0.3), "nobody": None}
        of = lambda path: [] if known[path.name] is None else [{"size": 200, "side": 0, "down": 0.5, "numbers": np.array(known[path.name], float) / np.linalg.norm(known[path.name])}]
        self.addCleanup(setattr, faces, "faces_of", faces.faces_of)
        faces.faces_of = of
        path = Path
        self.assertEqual(faces.compare(path("nobody"), path("anna"), [], []), {"none": "no face in the result"})
        self.assertEqual(faces.compare(path("anna"), path("nobody"), [], []), {"none": "no face to compare it with"})
        edit = faces.compare(path("anna2"), path("anna"), [], [])
        self.assertEqual((edit["of"], edit["says"], len(edit["all"])), ("photo", "same", 1))
        swap = faces.compare(path("anna2"), path("bruno"), [path("nobody"), path("anna")], [])
        self.assertEqual((swap["of"], swap["says"]), ("anna", "same"))  # the person of the other picture went in
        self.assertEqual([line["of"] for line in swap["all"]], ["photo", "anna"])
        character = faces.compare(path("anna2"), path("bruno"), [], [path("anna"), path("nobody")])
        self.assertEqual((character["of"], character["says"], character["all"][1]["says"]), ("character", "same", "changed"))
        lost = faces.compare(path("bruno"), path("anna"), [], [path("anna")])
        self.assertEqual((lost["of"], lost["says"]), ("character", "changed"))

    def test_the_face_score_says_what_is_missing(self):
        self.addCleanup(setattr, faces, "missing", faces.missing)
        faces.missing = lambda: "The model file is not there"
        with self.assertRaisesRegex(ValueError, "not there"):
            faces.measure([])
        faces.missing = lambda: ""
        for wrong in ("x", None, ["x"], [{}] * (faces.AT_ONCE + 1)):
            with self.assertRaisesRegex(ValueError, "which results"):
                faces.measure(wrong)
        with tempfile.TemporaryDirectory() as folder:
            self.addCleanup(setattr, shelf, "find", shelf.find)
            shelf.find = lambda name: (_ for _ in ()).throw(FileNotFoundError(name))
            self.assertEqual(faces.measure([{"filename": "gone.png", "before": "x.png"}]), [{"none": "the result is gone"}])

    def test_a_model_added_by_the_user_is_known_by_its_layers(self):
        with tempfile.TemporaryDirectory() as folder:
            here, other = Path(folder) / "models", Path(folder) / "empty"
            other.mkdir()
            (here / "mine").mkdir(parents=True)
            kept = folder_paths.folder_names_and_paths["diffusion_models"]
            self.addCleanup(folder_paths.folder_names_and_paths.__setitem__, "diffusion_models", kept)
            self.addCleanup(folder_paths.filename_list_cache.pop, "diffusion_models", None)
            folder_paths.folder_names_and_paths["diffusion_models"] = ([str(other), str(here)], kept[1])
            write = lambda name, layers: (here / name).write_bytes(safetensors({layer: [1] for layer in layers}))
            qwen, h3_image = (models._LAYERS[family][0] for family in ("qwen", "h3_image"))
            write("mine/My portraits.safetensors", ["model.diffusion_model." + layer for layer in qwen])
            write("pictures.safetensors", h3_image)
            write("film.safetensors", h3_image | {"audio_patch_proj.weight"})
            write("something.safetensors", ["blocks.0.weight"])
            (here / "qwen_image_2.1_old.ckpt").write_bytes(b"not a list of layers")
            write("text.safetensors", models._LAYERS["krea"][0])
            self.assertEqual([models.file_family(field, "text.safetensors") for field in ("krea_model", "edit_model")], ["krea", None])
            family = lambda name: models.file_family("edit_model", name)
            mine = str(Path("mine") / "My portraits.safetensors")
            self.assertEqual([family(name) for name in (mine, "pictures.safetensors", "film.safetensors", "something.safetensors", "qwen_image_2.1_old.ckpt", "gone.safetensors", None)],
                             ["qwen", "h3_image", None, None, "qwen", None, None])
            self.assertEqual(models.place("diffusion_models", mine), (here / "mine", here / mine))
            self.assertEqual(models.place("diffusion_models", "none"), (here, None))  # not the empty folder that comes first
            self.assertEqual(models.place("diffusion_models", "../secret.txt"), (here, None))
            before = models.stamp()
            self.assertEqual(models.stamp(), before)
            write("something.safetensors", ["blocks.0.weight", "blocks.1.weight"])
            self.assertNotEqual(models.stamp(), before)
        with self.assertRaisesRegex(ValueError, "Not a folder"):
            models.place("custom_nodes")

    def test_every_model_row_has_a_folder_that_may_be_opened(self):
        studio = load_nodes("studio")
        for node in (studio.StudioModels, studio.StudioTextEncoders, studio.StudioVaes, studio.StudioTools):
            for item in node.define_schema().inputs[1:]:
                self.assertIn(item.extra_dict["malaombra_folder"], models.FOLDERS)

    def test_h3_image_reads_the_pictures_by_its_own_names(self):
        images, seen = load_nodes("images"), {}
        images.run_node = lambda name, **given: seen.update(given, node=name) or ("read", "empty")
        pictures = [torch.zeros(1, 8, 8, 3), torch.ones(1, 8, 8, 3)]
        result = images.ReadForH3.execute("clip", "vae", pictures, "Put <image2> in <Image 1>.", 1280, 720).result
        self.assertEqual(result, ("read", "empty"))
        self.assertEqual((seen["node"], seen["prompt"]), ("MiniMaxH3ImageConditioning", "Put <Picture 2> in <Picture 1>."))
        self.assertEqual((seen["width"], seen["height"]), (1280, 736))
        self.assertEqual(list(seen["images"]), ["image_1", "image_2"])
        self.assertIs(seen["images"]["image_2"], pictures[1])
        with self.assertRaisesRegex(ValueError, "up to 6 pictures"):
            images.EditInstructions.execute("none", "x", "1", pictures * 4)
        images.ReadForH3.execute("clip", "vae", pictures * 4, "x", 1024, 1024)  # a character has more
        self.assertEqual(len(seen["images"]), 8)

    def test_removing_the_background_keeps_the_size(self):
        images = load_nodes("images")
        defaults = {item.id: item.default for item in images.PlainBackground.define_schema().inputs if hasattr(item, "default")}
        mask = torch.zeros(1, 64, 96)
        mask[:, 20:40, 30:50] = 1
        for transparent in (False, True):
            picture, _ = images.PlainBackground.execute(torch.rand(1, 64, 96, 3), mask, defaults["colour"], defaults["crop"], defaults["margin"], transparent).result
            self.assertEqual(picture.shape[1:3], (64, 96))

    def test_only_seedvr_files_of_this_pc_are_offered(self):
        images = load_nodes("images")
        self.addCleanup(setattr, images.folder_paths, "get_filename_list", images.folder_paths.get_filename_list)
        images.folder_paths.get_filename_list = lambda folder: [".validation_cache.json", "ema_vae.safetensors", "seedvr2_3b.safetensors", "seedvr2_7b_sharp.safetensors", "seedvr2_7b.safetensors"]
        self.assertEqual(images.seedvr_files(), ["seedvr2_7b.safetensors", "seedvr2_7b_sharp.safetensors", "seedvr2_3b.safetensors"])
        with self.assertRaisesRegex(ValueError, "not on this PC"):
            images.LoadSeedvr.execute("seedvr2_7b_other.gguf")

    def test_seedvr_goes_on_the_video_card_in_pieces(self):
        from unittest import mock

        images = load_nodes("images")
        with mock.patch.object(images, "seedvr_files", lambda: ["seedvr2_7b.safetensors"]), mock.patch.object(images, "run_node", return_value=("dit",)) as run:
            self.assertEqual(images.LoadSeedvr.execute("seedvr2_7b.safetensors").result, ("dit",))
        given = run.call_args.kwargs
        self.assertEqual((given["blocks_to_swap"], given["offload_device"]), (36, "cpu"))  # all of them, or a 4K picture does not fit

    def test_plain_background_keeps_the_subject(self):
        images = load_nodes("images")
        image, mask = torch.ones(1, 40, 40, 3), torch.zeros(1, 40, 40)
        mask[:, 10:30, 15:25] = 1
        result, outline = images.on_plain(image, mask, (0.0, 0.0, 0.0), 0, True)
        self.assertEqual(tuple(result.shape), (1, 20, 10, 3))
        self.assertTrue(bool((result == 1).all()))
        result, _ = images.on_plain(image, mask, (0.0, 0.0, 0.0), 0, False)
        self.assertEqual(float(result[0, 0, 0, 0]), 0)

    def test_transparent_keeps_only_the_subject(self):
        images = load_nodes("images")
        red, green = torch.tensor([0.9, 0.1, 0.1]), torch.tensor([0.1, 0.8, 0.1])
        mask = torch.zeros(1, 60, 60)
        mask[:, 20:40, 20:40], mask[:, 20:40, 40] = 1, 0.5
        image = red * mask[..., None] + green * (1 - mask[..., None])
        result, _ = images.PlainBackground.execute(image, mask, "not read", False, 0, True).result
        self.assertEqual(tuple(result.shape), (1, 60, 60, 4))
        self.assertTrue(torch.equal(result[..., 3], mask))
        self.assertFalse(bool(result[mask == 0].any()))
        self.assertTrue(torch.allclose(result[0, 30, 30, :3], red, atol=0.02))
        self.assertTrue(torch.allclose(result[0, 30, 40, :3], red, atol=0.1))  # half green in the photo

    def test_only_the_chosen_flow_gets_pictures(self):
        images = load_nodes("images")
        self.addCleanup(setattr, images.library, "shown_picture", images.library.shown_picture)
        images.library.shown_picture = lambda file, transparent=False: file
        blocked = lambda flow, count: [type(value).__name__ == "ExecutionBlocker" for value in images.ImageStudio.execute(
            request=json.dumps({"flow": flow, "pictures": list(range(count))})).result]
        only = lambda place: [at != place for at in range(6)]
        self.assertEqual([blocked(flow, 1) for flow in ("edit", "upscale", "detailer")], [only(0), only(2), only(5)])
        self.assertEqual(blocked("generate", 0), [True] * 6)
        self.assertEqual([blocked("character", count) for count in (0, 1)], [only(4)] * 2)  # a new photo needs none
        with self.assertRaisesRegex(ValueError, "at least two"):
            blocked("join", 1)


class Shelf(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(folder_paths.set_input_directory, folder_paths.get_input_directory())
        self.addCleanup(setattr, folder_paths, "base_path", folder_paths.base_path)
        self.base = Path(self.temp.name)
        folder_paths.base_path = str(self.base / "ComfyUI")
        folder_paths.set_input_directory(str(self.base / "ComfyUI/input"))
        (self.base / "ComfyUI/input").mkdir(parents=True)

    def file(self, colour, kind="PNG"):
        import io
        from PIL import Image

        data = io.BytesIO()
        Image.new("RGB", (12, 8), colour).save(data, kind)
        return data.getvalue()

    def names(self):
        return sorted(path.relative_to(shelf.root()).as_posix() for path in shelf.files())

    def test_a_folder_to_enlarge(self):
        from PIL import Image

        node, bench = load_nodes("batch").BatchEnlarge, load_nodes("images").ImageStudio
        place = self.base / "photos"
        (place / "inside").mkdir(parents=True)
        for name, size in {"a.jpg": (600, 400), "a.png": (100, 100), "large.png": (2048, 100), "larger.webp": (100, 3000), "nearly.png": (2000, 9), "inside/no.png": (9, 9)}.items():
            Image.new("RGB", size, "red").save(place / name)
        (place / "broken.png").write_bytes(b"no")
        (place / "notes.txt").write_text("no")
        for bad in ({}, {"folder": "photos", "to": "2K (2048 px)"}, {"folder": str(place), "to": "9K"}, {"folder": str(place / "gone"), "to": "2K (2048 px)"}):
            with self.assertRaises(ValueError):
                batches.create(bad)
        made = batches.create({"folder": f'"{place}"', "to": "2K (2048 px)"})
        self.assertRegex(made["id"], r"^batch-upscale-\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d$")
        self.assertEqual(made["factors"], ["× 4", "× 8"])
        self.assertNotEqual(batches.create({"folder": str(place), "to": "4K (4096 px)"})["id"], made["id"])
        batches._batches.popitem()

        asked = lambda at: {"batch": made["id"], "at": at}
        job = {"7": {"class_type": batches.NODE, "inputs": {"request": json.dumps(asked(1))}}}
        queue = types.SimpleNamespace(get_current_queue_volatile=lambda: ([], [(1, "x", job)]))
        found = bench.execute(request=json.dumps({"flow": "upscale", "batch": asked(0)})).result[2]
        self.assertEqual(tuple(found.shape), (1, 400, 600, 3))
        self.assertEqual(node.check_lazy_status(None, "", json.dumps(asked(0))), ["image"])
        self.assertEqual(node.check_lazy_status(None), [])
        node.execute(found, "", json.dumps(asked(0)))
        batches.store(found, asked(1))
        self.assertEqual(sorted(path.name for path in (shelf.root() / "Output" / made["id"]).iterdir()), ["a (2).png", "a.png"])
        self.assertEqual(self.names(), [])  # not in the carousels
        now = batches.state(queue)
        self.assertEqual([now[key] for key in ("total", "done", "waiting", "skipped", "unread", "stopped")], [2, 2, 1, 3, 1, False])
        for wrong in ({"batch": "../x", "at": 0}, asked(2), asked("0")):
            with self.assertRaises(ValueError):
                batches.store(found, wrong)
        with self.assertRaisesRegex(ValueError, "Nothing to enlarge: 3 already there"):
            (place / "a.jpg").unlink(), (place / "a.png").unlink()
            with self.assertRaisesRegex(ValueError, "'a.jpg' can no longer be opened"):
                batches.picture(asked(0))
            batches.create({"folder": str(place), "to": "2K (2048 px)"})

    def test_a_grid_of_tests(self):
        grid = load_nodes("grid").TestGrid
        job = lambda name, column=0, row=0: {"7": {"class_type": trials.NODE, "inputs": {"image": ["3", 0], "request": json.dumps({"grid": name, "column": column, "row": row})}}}

        class Queue:
            running, queue, stopped = [], [], []

            def get_current_queue_volatile(self):
                return self.running, list(self.queue)

            def delete_queue_item(self, function):
                found = next((item for item in self.queue if function(item)), None)
                return bool(found) and not self.queue.remove(found)

            def interrupt_if_running(self, job):
                self.stopped.append(job)

        queue, sides = Queue(), {"columns": {"field": "scheduler", "label": "scheduler", "values": ["simple", "beta"]}, "rows": {"field": "steps", "label": "steps", "values": [8, 20]}}
        self.assertEqual(trials.listing(queue)["tests"], [])
        name, other = trials.create({**sides, "note": "cfg 1"})["id"], trials.create(sides)["id"]
        self.assertNotEqual(name, other)
        queue.running, queue.queue = [(1, "a", job(name))], [(2, "b", job(name, 1)), (3, "c", {"1": {"class_type": "KSampler", "inputs": {}}}), (4, "d", job(other))]
        self.assertEqual(trials.waiting(queue), {name: 2, other: 1})

        run = lambda **cell: grid.execute(torch.full((1, 20, 30, 3), 0.5), request=json.dumps({"grid": name, "column": 0, "row": 0, **cell}))
        ask = lambda **cell: grid.check_lazy_status(request=json.dumps({"grid": name, "column": 0, "row": 0, **cell}))
        self.assertEqual((ask(), ask(column=2), ask(grid="20200101-000000"), ask(grid="../Output"), grid.check_lazy_status()), (["image"], [], [], [], []))
        for cell in ({}, {"row": 1}):
            grid.fingerprint_inputs(request=json.dumps({"grid": name, "column": 0, "row": 0, **cell}))
            run(**cell)
        run(column=5)  # not in the grid: nothing is written
        self.assertEqual(ask(), [])  # it is there: it is not made again
        trials.fail(name, 1, 1, "This sampler does not work")
        found = next(test for test in trials.listing(queue)["tests"] if test["id"] == name)
        self.assertEqual((found["waiting"], found["note"], sorted(found["cells"]), found["cells"]["1-1"]), (2, "cfg 1", ["0-0", "0-1", "1-1"], {"problem": "This sampler does not work"}))
        self.assertEqual((found["cells"]["0-0"]["width"], "seconds" in found["cells"]["0-0"], "seconds" in found["cells"]["0-1"]), (30, False, True))  # the first one also loads the models
        stamp = trials.listing(queue)["stamp"]
        self.assertEqual(trials.listing(queue, stamp), {"stamp": stamp})
        self.assertEqual(self.names(), [])  # never in the carousels
        self.assertEqual(trials.picture(name, 0, 1).parent.parent, trials.root())
        with self.assertRaises(FileNotFoundError):
            trials.picture(name, 1, 1)

        trials.stop(queue, name)
        self.assertEqual(([item[1] for item in queue.queue], queue.stopped), (["c", "d"], ["a"]))  # the other jobs stay
        for bad in ({}, {**sides, "rows": {"field": "steps", "values": []}}, {**sides, "rows": {"field": "a/b", "values": [1]}}, {**sides, "rows": {"field": "seed", "values": list(range(501))}}):
            with self.assertRaises(ValueError):
                trials.create(bad)
        for path in ("..", "../Output", None, "20200101-000000/.."):
            with self.assertRaises(ValueError):
                trials.remove(queue, path)

    def test_a_cell_is_written_whole_and_only_a_changed_grid_is_read_again(self):
        from unittest import mock

        queue, side = types.SimpleNamespace(get_current_queue_volatile=lambda: ([], [])), {"field": "steps", "label": "steps", "values": [8, 20]}
        name = trials.create({"columns": side, "rows": {"field": "", "values": [""]}})["id"]
        asked = lambda column: {"grid": name, "column": column, "row": 0}

        def half(path, *_, **__):
            path.write_bytes(b"half")
            raise OSError("disk full")

        with mock.patch.object(trials.takes, "save_frame", half), self.assertRaises(OSError):
            trials.store(torch.rand(1, 8, 12, 3), asked(0))
        self.assertTrue(trials.wanted(asked(0)))
        self.assertEqual([path.name for path in trials.place(name).iterdir()], [trials.PLAN])
        trials.store(torch.rand(1, 8, 12, 3), asked(0))
        self.assertEqual(list(trials.listing(queue)["tests"][0]["cells"]), ["0-0"])
        with mock.patch.object(trials.gallery, "about", side_effect=AssertionError("read again")):
            self.assertEqual(list(trials.listing(queue)["tests"][0]["cells"]), ["0-0"])
        trials.fail(name, 1, 0, "no")
        self.assertEqual(trials.listing(queue)["tests"][0]["cells"]["1-0"], {"problem": "no"})

    def test_a_smaller_picture_for_a_test(self):
        images, sizes = load_nodes("images"), lambda found: [tuple(one.shape[1:3]) for one in found]
        path = shelf.store(torch.rand(1, 300, 200, 3), "Edited")
        run = lambda **more: images.ImageStudio.execute(request=json.dumps({"flow": "edit", "pictures": [{"filename": path.name, "type": "studio"}], **more})).result[0]
        self.assertEqual((sizes(run()), sizes(run(most=150)), sizes(run(most=1000))), ([(300, 200)], [(150, 100)], [(300, 200)]))

    def test_the_presets_that_the_user_changed(self):
        presets = importlib.import_module("malaombra_pack.malaombra.presets")
        images = load_nodes("images")
        made = lambda task, prompt="", count=1: images.EditInstructions.execute(task, prompt, "1", [0] * count).result
        self.assertEqual((presets.changed(), presets.texts_of("face close-up")), ({}, []))
        stock = made("face close-up")
        before = images.EditInstructions.fingerprint_inputs(task="face close-up", prompt="x")
        mine = "A passport photo of the person in <pictures>, on a white wall."
        self.assertEqual(made("face close-up", mine)[1], "none")  # not yet a preset: an edit like the others
        kept = presets.save("face close-up", {"qwen": mine, "h3_image": mine}, {"shape": "3:4 portrait", "denoise": 0.9})
        self.assertEqual(kept, presets.changed())
        self.assertNotEqual(images.EditInstructions.fingerprint_inputs(task="face close-up", prompt="x"), before)  # or the answer of before would come back
        self.assertEqual(made("face close-up", mine, 2), ("A passport photo of the person in <image1> and <image2>, on a white wall.", "face close-up"))
        self.assertEqual(made("face close-up")[0], images.named(mine, 1))
        self.assertEqual(made("face close-up", stock[0]), stock)  # a prompt written with the original text still is that preset
        presets.save("body swap", {"qwen": "Everyone in <pictures> stays."}, {})  # the names of the pictures are written in every preset
        self.assertTrue(made("body swap", count=2)[0].startswith("Everyone in <image1> and <image2> stays."))
        presets.save("body swap", {}, {})
        presets.save("place, one view", {"qwen": "My place."}, {})
        self.assertEqual(presets.remove("place, one view")["place, one view"], {"removed": True})  # its text goes too
        self.assertEqual(presets.texts_of("place, one view"), [])
        for name in ("none", None, "", "x\n"):
            with self.assertRaises(ValueError):
                presets.remove(name)
        presets.save("place, one view", {}, {})
        presets.save("head swap", {}, {"denoise": 1})
        self.assertEqual(set(presets.changed()), {"face close-up", "head swap"})
        self.assertEqual(set(presets.save("face close-up", {}, {})), {"head swap"})  # the original one again
        self.assertEqual(made("face close-up"), stock)
        for name, texts, fields in (("none", {"qwen": "x"}, {}), ("x\n", {}, {}), (None, {}, {}), ("a", {"qwen": " "}, {}), ("a", {"../q": "x"}, {}), ("a", {"qwen": "x" * 20001}, {}), ("a", ["x"], {}), ("a", {}, {"steps": 4}), ("a", {}, {"width": "8"}), ("a", {}, {"batch": True})):
            with self.assertRaises(ValueError):
                presets.save(name, texts, fields)
        self.assertEqual([path.name for path in shelf.root().iterdir() if path.is_file()], ["presets.json"])
        self.assertEqual(self.names(), [])  # it is not among the pictures
        for damaged in ('{"face close-up": {"texts": ["x"]}}', "{ not json"):
            (shelf.root() / "presets.json").write_text(damaged, "utf-8")
            with self.assertLogs(level="WARNING"):
                self.assertEqual((presets.changed(), presets.texts_of("face close-up")), ({}, []))
        with self.assertRaisesRegex(ValueError, "damaged"):  # the other presets that are in it are not thrown away
            presets.save("head swap", {"qwen": "x"}, {})

    def test_the_folder_is_next_to_a_portable_comfyui(self):
        self.assertEqual(shelf.root(), self.base / "ComfyUI/Image Studio")
        (self.base / "python_embeded").mkdir()
        self.assertEqual(shelf.root(), self.base / "Image Studio")

    def test_the_same_picture_is_stored_once(self):
        red = self.file((255, 0, 0))
        first = shelf.add(red, "My photo: 1")
        self.assertEqual(shelf.add(red, "another name"), first)
        self.assertNotEqual(shelf.add(self.file((0, 255, 0)), "My photo: 1"), first)
        self.assertEqual(self.names(), ["Input/My photo 1 (2).png", "Input/My photo 1.png"])
        with self.assertRaisesRegex(ValueError, "not a picture"):
            shelf.add(b"text", "notes")

    def test_saving_moves_the_result_and_its_name_stays_valid(self):
        image = torch.full((1, 8, 12, 3), 0.5)
        made = shelf.store(image, "Edited", draft=True)
        self.assertEqual(made.parent.name, "Drafts")
        kept = shelf.keep(made.name)
        self.assertEqual((shelf.find(made.name), shelf.keep(made.name), len(self.names())), (kept, kept, 1))
        self.assertEqual(kept.parent.name, "Output")
        self.assertEqual(library.shown_picture({"filename": made.name}).shape, (1, 8, 12, 3))
        self.assertEqual(library.kept_picture(f"Image Studio/{made.name}", "slot 1").shape, (1, 8, 12, 3))

    def test_a_picture_made_again_is_another_file(self):
        image = torch.full((1, 8, 12, 3), 0.5)
        made = [shelf.store(image, title, draft=draft).name for title, draft in (("Edited", False), ("Edited", False), ("Enlarged", True))]
        self.assertEqual((len(set(made)), len(self.names())), (3, 3))
        for name in made:
            self.assertRegex(name, r"-[0-9a-f]{16}\.png$")  # what the start looks for among the drafts

    def test_a_result_is_saved_unless_a_draft_was_asked(self):
        images = load_nodes("images")
        make = lambda shade, **asked: images.StudioResult.execute(torch.full((1, 8, 12, 3), shade), "edit", json.dumps({"flow": "edit", **asked}))
        make(0.2)
        make(0.4, draft=True)
        folders = lambda: [name.split("/")[0] for name in self.names()]
        self.assertEqual(folders(), ["Drafts", "Output"])
        make(0.4)  # the same settings again, now to keep
        self.assertEqual(folders(), ["Drafts", "Output", "Output"])

    def test_a_start_empties_the_drafts_and_takes_the_old_pictures(self):
        made = shelf.store(torch.zeros(1, 8, 12, 3), "Edited", draft=True)
        saved = shelf.store(torch.ones(1, 8, 12, 3), "Edited")
        (made.parent / "mine.png").write_bytes(self.file((1, 2, 3)))
        shelf.old_folder().mkdir()
        (shelf.old_folder() / "old.png").write_bytes(self.file((9, 9, 9)))
        shelf.tidy()
        self.assertEqual(self.names(), ["Drafts/mine.png", "Input/old.png", f"Output/{saved.name}"])
        self.assertFalse(shelf.old_folder().exists())
        self.assertTrue(library.kept_file("malaombra/old.png", "slot 1").is_file())

    def test_a_transparent_result_stays_transparent(self):
        from PIL import Image

        images = load_nodes("images")
        image = torch.ones(1, 8, 12, 4)
        image[:, :, :6] = 0
        images.StudioResult.execute(image, "background", "")
        [item] = gallery.listing()["outputs"]
        self.assertTrue(item["clear"])
        with Image.open(shelf.find(item["filename"])) as saved:
            self.assertEqual((saved.mode, saved.getpixel((0, 0)), saved.getpixel((9, 0))), ("RGBA", (0, 0, 0, 0), (255, 255, 255, 255)))
        shown = library.shown_picture({"filename": item["filename"]})
        self.assertAlmostEqual(float(shown[0, 0, 0, 0]), 216 / 255, delta=0.01)

    def test_only_pictures_of_the_studio_are_found(self):
        (self.base / "ComfyUI/secret.png").write_bytes(b"x")
        for name in ("../secret.png", "..\\secret.png", "C:\\x.png", "notes.txt", "", None, 'a".png'):
            with self.assertRaises(ValueError):
                shelf.find(name)
        with self.assertRaises(FileNotFoundError):
            shelf.find("gone.png")

    def test_the_carousels_list_the_folder(self):
        import os
        import time

        first = shelf.add(self.file((1, 2, 3)), "first")
        if sys.platform != "win32":
            os.utime(first, (time.time() - 60,) * 2)
        time.sleep(0.05)
        shelf.add(self.file((3, 2, 1), "JPEG"), "second")
        about = {"note": "Generated → Enlarged", "seed": 7, "before": "first.png"}
        made = shelf.store(torch.zeros(1, 8, 12, 3), "Enlarged", about, draft=True)
        seen = gallery.listing()
        self.assertEqual([item["filename"] for item in seen["inputs"]], ["second.jpg", "first.png"])
        [result] = seen["outputs"]
        self.assertLessEqual({**about, "filename": made.name, "folder": "Drafts", "width": 12, "height": 8}.items(), result.items())
        self.assertEqual(gallery.listing(seen["stamp"]), {"stamp": seen["stamp"]})

        shelf.keep(made.name)
        saved = gallery.listing(seen["stamp"])
        self.assertEqual((saved["outputs"][0]["folder"], saved["outputs"][0]["seed"]), ("Output", 7))
        (shelf.folder("Output") / "FIRST.png").write_bytes(self.file((4, 4, 4)))  # the name of another picture
        (shelf.folder("Input") / "half.png").write_bytes(self.file((5, 5, 5))[:20])  # still being copied
        (shelf.folder("Input") / "notes.txt").write_text("no")
        seen = gallery.listing()
        self.assertEqual((len(seen["inputs"]), len(seen["outputs"]), seen["twins"]), (2, 1, ["FIRST.png"]))

    def test_small_pictures_stay_out_of_the_folder(self):
        import io
        from PIL import Image

        data, exif = io.BytesIO(), Image.Exif()
        exif[274] = 6  # a phone held upright
        Image.new("RGB", (1600, 1200), (9, 9, 9)).save(data, "JPEG", exif=exif)
        photo = shelf.add(data.getvalue(), "phone")
        self.addCleanup(folder_paths.set_temp_directory, folder_paths.get_temp_directory())
        folder_paths.set_temp_directory(str(self.base / "temp"))
        small = gallery.small(shelf.find(photo.name))
        with Image.open(small) as picture:
            self.assertEqual(picture.size, (384, 512))
        self.assertEqual((gallery.small(shelf.find(photo.name)), self.names()), (small, ["Input/phone.jpg"]))
        self.assertEqual([(item["width"], item["height"]) for item in gallery.listing()["inputs"]], [(1200, 1600)])

    def test_deleting_moves_to_the_recycle_bin(self):
        moved = []
        self.addCleanup(setattr, gallery, "recycle", gallery.recycle)
        gallery.recycle = moved.append
        first, second = shelf.add(self.file((1, 1, 1)), "a"), shelf.add(self.file((2, 2, 2)), "b")
        with self.assertRaises(FileNotFoundError):
            gallery.remove(["a.png", "gone.png"])
        for wrong in ([], None, ["../a.png"]):
            with self.assertRaises(ValueError):
                gallery.remove(wrong)
        self.assertEqual(moved, [])
        self.assertEqual((gallery.remove(["a.png", "b.png", "a.png"]), moved), ({"removed": 2}, [first, second]))

    def test_the_folder_opens_on_the_picture(self):
        opened = []
        self.addCleanup(setattr, shelf.subprocess, "Popen", shelf.subprocess.Popen)
        shelf.subprocess.Popen = opened.append
        path = shelf.add(self.file((5, 5, 5)), "a b")
        shelf.show(path.name)
        shelf.show()
        self.assertTrue(str(path) in str(opened[0]).replace("\\\\", "\\") and len(opened) == 2, opened)
        if sys.platform == "win32":
            self.assertEqual(opened, [f'explorer /select,"{path}"', f'explorer "{shelf.root()}"'])

    def test_paste_takes_a_picture_or_copied_files(self):
        from PIL import Image

        self.addCleanup(setattr, shelf, "copied", shelf.copied)
        shelf.copied = lambda: Image.new("RGB", (4, 4), (7, 7, 7))
        self.assertEqual(shelf.paste(), shelf.paste())
        outside = self.base / "holiday.jpg"
        outside.write_bytes(self.file((8, 8, 8), "JPEG"))
        shelf.copied = lambda: [outside]
        self.assertEqual(shelf.paste()[0].name, "holiday.jpg")
        self.assertEqual(self.names(), ["Input/Pasted.png", "Input/holiday.jpg"])
        shelf.copied = lambda: None
        with self.assertRaisesRegex(ValueError, "No picture"):
            shelf.paste()
        self.assertEqual(set(shelf.clipboard()), {"number", "picture"})


class Loras(unittest.TestCase):
    def test_list_keeps_order_and_skips_what_is_off(self):
        module = load_nodes("studio")
        rows = json.dumps([{"name": "b", "strength": 0.5, "enabled": True}, {"name": "a", "strength": 1, "enabled": False},
                           {"name": "c", "strength": 0, "enabled": True}, {"name": "a", "strength": -1}])
        self.assertEqual(module.read_loras(rows, ["a", "b", "c"]), [("b", 0.5), ("a", -1.0)])
        self.assertEqual(module.read_loras("", []), [])
        with self.assertRaisesRegex(ValueError, "'b' is no longer installed"):
            module.read_loras(rows, ["a"])


def safetensors(layers: dict) -> bytes:
    """The beginning of a file with these layers: name -> shape."""
    head = json.dumps({name: {"dtype": "BF16", "shape": shape, "data_offsets": [0, 0]} for name, shape in layers.items()}).encode()
    return len(head).to_bytes(8, "little") + head


def lora_file(*layers, bare=False) -> bytes:
    """A small safetensors file: name of the layer, size going in, size going out."""
    header = {"__metadata__": {"format": "pt"}}
    for name, inside, outside in layers:
        for part, shape in (("lora_A", [1, inside]), ("lora_B", [outside, 1])):
            header[name if bare else f"{name}.{part}.weight"] = {"dtype": "F32", "shape": shape, "data_offsets": [0, 4]}
    text = json.dumps(header).encode()
    return len(text).to_bytes(8, "little") + text + b"1234"


KREA = ("diffusion_model.blocks.0.attn.wq", 6144, 6144)
QWEN = ("transformer.transformer_blocks.0.attn.to_q", 4096, 4096)
H3 = ("diffusion_model.blocks.0.attn.qkv_proj", 5376, 21504)
OLD_QWEN = ("diffusion_model.transformer_blocks.0.attn.to_q", 3072, 3072)


class LoraFiles(unittest.TestCase):
    def setUp(self):
        import folder_paths

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "loras"
        self.root.mkdir()
        self.addCleanup(folder_paths.folder_names_and_paths.__setitem__, "loras", folder_paths.folder_names_and_paths["loras"])
        self.addCleanup(folder_paths.filename_list_cache.pop, "loras", None)
        folder_paths.folder_names_and_paths["loras"] = ([str(self.root)], {".safetensors"})
        folder_paths.filename_list_cache.pop("loras", None)

    def add(self, data, title, model, size=None, stage="generate"):
        import asyncio

        async def chunks():
            for start in range(0, len(data), 50):
                yield data[start:start + 50]

        return asyncio.run(loras.add(chunks(), title, size or len(data), model, stage))

    def names(self):
        return sorted(path.relative_to(self.root).as_posix() for path in self.root.rglob("*") if path.is_file())

    def test_the_model_is_read_from_the_layers(self):
        of = lambda *layers: loras.family(loras.parse(lora_file(*layers)))
        self.assertEqual([of(KREA), of(QWEN), of(H3), of(OLD_QWEN)], ["krea", "qwen", "h3", loras.OTHER])
        self.assertEqual(of(("transformer.transformer_blocks.3.attn.to_q", 6144, 6144), ("transformer.text_fusion.refiner_blocks.0.attn.to_q", 2560, 2560)), "krea")
        self.assertEqual(of(("lora_unet_blocks_3_mlp_fc1", 5376, 28672)), "h3")
        self.assertEqual(of(("lora_unet_input_blocks_1_1_proj_in", 320, 320)), loras.OTHER)
        self.assertEqual(loras.family({"transformer_blocks.0.attn.to_q.lokr_w1": [8, 8]}), "")
        with self.assertRaisesRegex(ValueError, "not a LoRA"):
            loras.family({"blocks.0.attn.wq.weight": [6144, 6144]})
        for data in (b"", b"12345678", lora_file(KREA)[:40], b"\xff" * 90):
            with self.assertRaisesRegex(ValueError, "safetensors"):
                loras.parse(data)

    def test_a_file_of_another_model_is_refused_before_and_after_the_copy(self):
        with self.assertRaisesRegex(ValueError, "made for Krea 2, and this list is for Qwen Image 2.1"):
            loras.look(lora_file(KREA)[:-4], "qwen")
        with self.assertRaisesRegex(ValueError, "made for another model"):
            self.add(lora_file(OLD_QWEN), "old.safetensors", "qwen")
        self.assertEqual(self.names(), [])
        self.assertEqual(loras.look(lora_file(OLD_QWEN), ""), loras.OTHER)

    def test_a_new_file_goes_with_those_of_its_model(self):
        (self.root / "image/Qwen 2.1").mkdir(parents=True)
        first = self.add(lora_file(QWEN), "../My: style.safetensors", "qwen")
        self.assertEqual((first["name"].replace("\\", "/"), first["family"], first["already"]), ("image/Qwen 2.1/My style.safetensors", "qwen", False))
        self.assertEqual(self.add(lora_file(QWEN), "other name.safetensors", "qwen"), {**first, "already": True})
        self.add(lora_file(QWEN, QWEN[:1] + (4096, 8)), "My style.safetensors", "qwen")
        self.add(lora_file(KREA), "k.safetensors", "krea")
        self.add(lora_file(OLD_QWEN), "o.safetensors", "")
        self.assertEqual(self.names(), ["image/Krea 2/k.safetensors", "image/Qwen 2.1/My style (2).safetensors", "image/Qwen 2.1/My style.safetensors", "image/o.safetensors"])

    def test_every_list_has_its_folder(self):
        for folder in ("Image/Qwen 2.1/turbo", "video/Minimax/turbo", "tatami", "Qwen Image 2.1"):
            (self.root / folder).mkdir(parents=True)
        place = lambda model, stage: loras.place(model, stage).relative_to(self.root).as_posix()
        self.assertEqual((place("qwen", "generate"), place("h3", "video")), ("Image/Qwen 2.1", "video/Minimax"))
        self.assertEqual(place("qwen", "edit"), "edit/Qwen 2.1")  # the name that it has under image
        self.assertEqual((place("krea", "generate"), place("h3", "edit"), place("krea", "detailer")), ("Image/Krea 2", "edit/MiniMax H3 Image", "Image/Krea 2"))
        self.assertEqual((place("", "edit"), place("qwen", ""), place("qwen", None)), ("edit", ".", "."))
        (self.root / "edit/h3 image").mkdir(parents=True)
        self.assertEqual(place("h3", "edit"), "edit/h3 image")
        self.assertEqual([loras.kind(name) for name in ("edit\\Qwen 2.1\\a.safetensors", "Video/a.safetensors", "tatami/a.safetensors", "a.safetensors", "edit")], ["edit", "video", "", "", ""])
        self.assertEqual([loras.model_name("h3", stage) for stage in ("video", "edit", "")], ["MiniMax H3", "MiniMax H3 Image", "MiniMax H3"])

    def test_an_interrupted_copy_leaves_nothing(self):
        data = lora_file(KREA)
        with self.assertRaisesRegex(ValueError, "stopped before the end"):
            self.add(data, "k.safetensors", "krea", len(data) + 9)
        self.assertEqual(self.names(), [])

    def test_the_list_refuses_the_wrong_model_when_it_runs(self):
        name = self.add(lora_file(KREA), "k.safetensors", "krea")["name"]
        [listed] = loras.listing()
        self.assertEqual({key: listed[key] for key in ("name", "family", "type", "words")}, {"name": name, "family": "krea", "type": "image", "words": ""})
        node = load_nodes("studio").StudioLoras
        rows = lambda on: json.dumps([{"name": name, "strength": 0.5, "enabled": on}])
        self.assertEqual(node.execute(rows(True), "generate").result[0], [(name, 0.5)])
        self.assertEqual(node.execute(rows(False), "edit").result[0], [])
        with self.assertRaisesRegex(ValueError, "does not work here.*Krea 2, and this list is for Qwen Image 2.1 or MiniMax H3"):
            node.execute(rows(True), "edit")
        images, kept = load_nodes("images"), models.run_node
        self.addCleanup(setattr, models, "run_node", kept)
        models.run_node = lambda node, **given: [f"{given['model']}+{given['strength_model']}"]
        self.assertEqual(images.ApplyLoras.execute("model", [(name, 0.5)]).result, ("model+0.5",))
        chosen = types.SimpleNamespace(flow_family={"generate": "krea", "edit": "h3_image"}.get)
        self.assertEqual(images.ApplyLoras.execute("model", [(name, 0.5)], chosen, "generate").result, ("model+0.5",))
        with self.assertRaisesRegex(ValueError, "made for Krea 2, and this list is for MiniMax H3"):  # the model changed, the list did not
            images.ApplyLoras.execute("model", [(name, 0.5)], chosen, "edit")

    def test_one_list_can_serve_two_models(self):
        qwen, h3_file = self.add(lora_file(QWEN), "q.safetensors", "qwen")["name"], self.add(lora_file(H3), "h.safetensors", "h3", stage="edit")["name"]
        row = lambda name, on=True: {"name": name, "strength": 0.5, "enabled": on}
        make = lambda rows, others: load_nodes("studio").StudioLoras.execute(json.dumps(rows), "edit", None, json.dumps(others)).result[0]
        both = make([row(qwen)], {"h3": [row(h3_file)]})  # EDIT with Qwen, CHARACTER with H3 Image
        self.assertEqual((loras.for_model(both, "qwen"), loras.for_model(both, "h3")), ([(qwen, 0.5)], [(h3_file, 0.5)]))
        self.assertEqual(loras.for_model(make([row(qwen)], {"h3": [row(h3_file, False)]}), "h3"), [])
        self.assertEqual(loras.for_model(None, "h3"), [])
        with self.assertRaisesRegex(ValueError, "does not work here"):
            loras.for_model(make([row(qwen)], {}), "h3")  # without its own list the other one is not used in silence
        with self.assertRaisesRegex(ValueError, "no longer installed"):
            loras.for_model(make([], {"h3": [row("gone.safetensors")]}), "h3")

    def test_a_list_after_another_one_has_the_loras_of_both_for_every_model(self):
        node = load_nodes("studio").StudioLoras
        qwen, still = (self.add(lora_file(QWEN, QWEN[:1] + (4096, rank)), f"q{rank}.safetensors", "qwen")["name"] for rank in (4, 8))
        one = self.add(lora_file(H3), "h.safetensors", "h3")["name"]
        row = lambda name: {"name": name, "strength": 1.0, "enabled": True}
        run = lambda rows, others, more=None, stage="edit": node.execute(json.dumps([row(name) for name in rows]), stage, more, json.dumps({model: [row(name) for name in names] for model, names in others.items()})).result[0]
        first = run([qwen], {"h3": [one]})
        both = run([still], {"h3": []}, first)
        self.assertEqual((loras.for_model(both, "qwen"), loras.for_model(both, "h3")), ([(qwen, 1.0), (still, 1.0)], [(one, 1.0)]))
        # a list for any model has everything in its rows: each model takes its own
        self.assertEqual(loras.for_model(run([], {"h3": []}, run([one], {}, stage=loras.ANY)), "h3"), [(one, 1.0)])
        self.assertEqual(loras.for_model(run([], {"h3": []}, run([qwen], {}, stage=loras.ANY)), "h3"), [])

    def test_the_trigger_words_stay_with_the_file(self):
        self.addCleanup(setattr, shelf, "root", shelf.root)
        shelf.root = lambda: Path(self.temp.name) / "Image Studio"
        studio, images = load_nodes("studio").StudioLoras, load_nodes("images")
        name = self.add(lora_file(KREA), "k.safetensors", "krea")["name"]
        other = self.add(lora_file(KREA, ("diffusion_model.blocks.1.attn.wq", 6144, 6144)), "z.safetensors", "krea")["name"]
        rows = lambda *names: json.dumps([{"name": one, "strength": 1, "enabled": True} for one in names])
        before = studio.fingerprint_inputs(rows=rows(name), others="{}")
        self.assertEqual(triggers.save(name, " mlb style,, a red coat \nmlb style. "), "mlb style, a red coat")
        self.assertNotEqual(studio.fingerprint_inputs(rows=rows(name), others="{}"), before)  # or the prompt of before would come back
        self.assertEqual({one["name"]: one["words"] for one in loras.listing()}, {name: "mlb style, a red coat", other: ""})
        moved = self.root / "image/renamed.safetensors"
        (self.root / name).rename(moved)
        folder_paths.filename_list_cache.pop("loras", None)
        moved = str(moved.relative_to(self.root))
        chosen = [(moved, 1.0), (other, 1.0)]
        self.assertEqual(triggers.of(chosen), ["mlb style", "a red coat"])
        self.assertEqual(triggers.of([(other, 1.0)]), [])
        write = lambda text, active=chosen: images.TriggerWords.execute(text, active).result[0]
        self.assertEqual(write("A woman in A RED COAT."), "mlb style, A woman in A RED COAT.")
        self.assertEqual(write("mlb styles"), "mlb style, a red coat, mlb styles")  # another word that begins like it
        self.assertEqual((write(" "), write("As it is", [(other, 1.0)]), write("As it is", None)), ("mlb style, a red coat", "As it is", "As it is"))
        self.assertEqual(triggers.save(moved, " "), "")
        self.assertEqual(json.loads((shelf.root() / "loras.json").read_text("utf-8")), {})
        for wrong in (("gone.safetensors", "x"), (None, "x"), (moved, "x" * 1001), (moved, None)):
            with self.assertRaises(ValueError):
                triggers.save(*wrong)


class Detailer(unittest.TestCase):
    def test_the_sizes(self):
        self.assertEqual(detail.grown(1000, 1500, 1.5), (1500, 2250))
        self.assertEqual(detail.grown(3000, 1500, 2), (4096, 2048))
        self.assertEqual(detail.grown(5000, 1000, 2), (5000, 1000))  # it never gets smaller
        self.assertEqual(detail.working(832, 1216, detail.LEAST), (848, 1232))
        for size in ((4096, 2048), (300, 200), (100, 90)):
            width, height = detail.working(*size, detail.PART)
            self.assertEqual((width % 16, height % 16), (0, 0))
            self.assertLess(width * height, detail.MOST * 1.03)
            self.assertLess(width / size[0], detail.CLOSER + 0.2)
        panel = (ROOT / "web" / "image_studio.js").read_text("utf-8")
        self.assertIn(f"{detail.LONGEST} / Math.max(item.width, item.height)", panel)

    def test_only_the_mask_is_made_again(self):
        picture, mask = torch.full((1, 600, 800, 3), 0.5), torch.zeros(1, 600, 800)
        mask[:, 200:300, 300:420] = 1
        todo = detail.plan(picture, 1.0, detail.FACES, mask)  # the mask wins over the faces
        [part], [piece] = todo.parts, list(detail.pieces(todo))
        self.assertEqual(piece.shape[1:3], part.size[::-1])
        noise = torch.rand(piece.shape, generator=torch.Generator().manual_seed(1))
        result = detail.put_together(detail.with_made(todo, [noise]))
        self.assertEqual(result.shape, picture.shape)
        self.assertGreater(float((result - picture)[:, 210:290, 310:410].abs().mean()), 0.01)
        outside = (result - picture).abs().amax(-1)[0]
        outside[170:330, 270:450] = 0
        self.assertEqual(float(outside.max()), 0)

    def test_what_is_kept_of_the_new_picture(self):
        spots = torch.rand((1, 400, 400, 1), generator=torch.Generator().manual_seed(2)).expand(1, 400, 400, 3) * 0.1
        old, new = torch.full((1, 400, 400, 3), 0.4), torch.full((1, 400, 400, 3), 0.6) * torch.tensor([1.0, 0.8, 0.7]) + spots
        whole, texture = detail.taken(old, new, False, 1.0), detail.taken(old, new, True, 1.0)
        for made in (whole, texture):  # the colour of the original, the spots of the new one
            self.assertTrue(torch.allclose(made.mean((0, 1, 2)), old.mean((0, 1, 2)), atol=0.01))
            self.assertGreater(float(made.std()), 0.01)
        self.assertTrue(torch.allclose(detail.taken(old, new, True, 0.0), old))
        self.assertGreater(float(detail.taken(old, new, True, 2.0).std()), float(texture.std()) * 1.5)
        self.assertTrue(torch.allclose(detail.taken(old, old, True, 1.0), old, atol=1e-5))

    def test_a_picture_larger_than_the_model_keeps_its_detail(self):
        old = torch.rand((1, 400, 600, 3), generator=torch.Generator().manual_seed(3)) * 0.4 + 0.3
        small = detail.resize(old, 300, 200)  # what a model that changes nothing gives back
        for only_texture in (True, False):
            self.assertLess(float((detail.taken(old, small, only_texture, 1.0) - old).abs().mean()), 0.01)
        self.assertGreater(float((detail.resize(small, 600, 400) - old).abs().mean()), 0.05)

    def test_every_face_is_made_from_near(self):
        self.addCleanup(setattr, faces, "missing", faces.missing)
        self.addCleanup(setattr, faces, "head_boxes", faces.head_boxes)
        picture = torch.zeros(1, 1000, 1000, 3)
        faces.missing, faces.head_boxes = lambda: "", lambda one: [(100, 100, 300, 300), (700, 600, 800, 700)]
        first, second = detail.plan(picture, 1.0, detail.FACES, None).parts
        self.assertGreaterEqual(first.box[2] - first.box[0], 200)
        self.assertEqual(float(first.share.max()), 1)
        self.assertEqual(float(first.share[0, 0]), 0)
        self.assertGreater(second.size[0], second.box[2] - second.box[0])
        faces.head_boxes = lambda one: []
        with self.assertRaisesRegex(ValueError, "No face was found"):
            detail.plan(picture, 1.0, detail.FACES, None)
        faces.missing = lambda: "The face score needs a file"
        with self.assertRaisesRegex(ValueError, "The area 'faces' needs a file"):
            detail.plan(picture, 1.0, detail.FACES, None)

    def test_the_steps(self):
        steps, images, calls = load_nodes("detailer"), load_nodes("images"), []

        def run(node, **given):
            calls.append((node, given))
            return [{"VAEEncode": given.get("pixels"), "KSampler": given.get("latent_image"), "VAEDecode": given.get("samples")}[node]]

        steps.run_node = run
        [way] = [item for item in steps.DetailerParts.define_schema().inputs if item.id == "way"]
        fields = {item.id: item for node in steps.NODE_CLASS_MAPPINGS.values() for item in node.define_schema().inputs}
        for name, fills in way.as_dict()["malaombra_ways"].items():
            self.assertIn(name, way.options)
            for field, value in fills.items():
                limits = fields[field]
                self.assertTrue(value in limits.options if hasattr(limits, "options") and limits.options else getattr(limits, "min", None) is None or limits.min <= value <= limits.max, (name, field))
        picture = torch.rand(1, 1040, 1040, 3)
        parts = steps.DetailerParts.execute([picture], way.options[0], detail.WHOLE, "× 1").result[0]
        made = steps.DetailerPasses.execute(parts, "model", "vae", "yes", "no", 0.3, 2, 7, 8, 1.0, "euler", "beta").result[0]
        self.assertEqual([name for name, _ in calls], ["VAEEncode", "KSampler", "KSampler", "VAEDecode"])
        self.assertEqual([given["seed"] for name, given in calls if name == "KSampler"], [7, 8])
        self.assertEqual(parts.made, [])  # what ComfyUI remembers of the step before is not touched
        self.assertTrue(torch.allclose(steps.DetailerResult.execute(made, False, 1.0).result[0], picture, atol=0.01))
        text = lambda prompt, *given: steps.DetailerPrompt.execute(images.Chosen([picture], prompt=prompt), *given).result[0]
        self.assertEqual((text("A red door"), text("A red door", "Mine"), text("")), ("A red door", "Mine", steps.NEUTRAL))

    def test_generate_can_ask_for_the_second_pass(self):
        panel = (ROOT / "web" / "image_studio.js").read_text("utf-8")
        made = load_nodes("images").MADE
        self.assertEqual(set(re.findall(r"(\w+): ", re.search(r"const FLOWS = \{(.+)\};", panel)[1])), set(made))


class Library(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(folder_paths.set_input_directory, folder_paths.get_input_directory())
        folder_paths.set_input_directory(self.temp.name)

    def test_pictures_open_as_the_eye_sees_them(self):
        from PIL import Image

        photo = Image.new("RGB", (60, 40), (255, 0, 0))
        turned = photo.getexif()
        turned[0x0112] = 6  # a phone held upright
        photo.save(Path(self.temp.name) / "photo.jpg", exif=turned)
        self.assertEqual(library.kept_picture("photo.jpg", "slot 1").shape, (1, 60, 40, 3))
        Image.new("RGBA", (8, 8), (0, 0, 0, 0)).save(Path(self.temp.name) / "clear.png")
        self.assertAlmostEqual(float(library.kept_picture("clear.png", "slot 1").mean()), 216 / 255, delta=0.01)

    def test_the_look_comes_from_the_director(self):
        data = library.read(json.dumps({"shape": "1:1 square", "title": "T", "final_steps": 6}))
        result = library.project(data, "models", None)
        self.assertEqual((result["shape"], result["final_steps"], result["references"]), ("1:1 square", 6, []))

    def test_only_the_input_folder_is_read(self):
        outside = Path(self.temp.name).parent / "outside-malaombra-test.png"
        for name in ("../outside-malaombra-test.png", str(outside), 7):
            with self.assertRaisesRegex(ValueError, "not a file of ComfyUI's input folder"):
                library.kept_file(name, "slot 1")
        with self.assertRaisesRegex(ValueError, "slot 1 is no longer"):
            library.kept_file("gone.png", "slot 1")
        for text in ("", "{", "[]", "{}"):
            with self.assertRaisesRegex(ValueError, "add a Director"):
                library.read(text)

    def test_a_stored_take_needs_all_its_files(self):
        folder_paths.set_temp_directory(self.temp.name)
        folder = takes.folder()
        take = {"path": str(folder / "abc.mp4"), "sound": str(folder / "abc.wav"), "last_frame": str(folder / "abc-last.png")}
        (folder / "abc.json").write_text(json.dumps(take), encoding="utf-8")
        for name in ("abc.mp4", "abc.wav", "abc-last.png"):
            (folder / name).write_bytes(b"x")
        self.assertIsNone(h3.stored_take("abc"))
        (folder / "abc-end.pt").write_bytes(b"x")
        self.assertEqual(h3.stored_take("abc"), take)
        for key in (None, "", "../abc", "nope"):
            self.assertIsNone(h3.stored_take(key))


class Vault(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "win32", "the Credential Manager is of Windows")
    def test_a_secret_is_kept_and_forgotten(self):
        name = f"Malaombra test {os.getpid()}"
        self.addCleanup(vault.forget, name)
        self.assertIsNone(vault.read(name))
        vault.write(name, "123:synthetic-é", "@somebody")
        self.assertEqual("123:synthetic-é", vault.read(name))
        vault.write(name, "456:other", "@somebody")
        self.assertEqual("456:other", vault.read(name))
        vault.forget(name)
        vault.forget(name)  # twice is not an error
        self.assertIsNone(vault.read(name))


class Telegram(unittest.TestCase):
    """A small server answers instead of Telegram. The token is synthetic, and Windows is not asked to keep it."""

    TOKEN = "123456:synthetic-token-for-the-tests"

    def setUp(self):
        Shelf.setUp(self)
        import http.server
        import threading

        test, self.calls, self.answers, self.secrets, self.said, self.jobs = self, [], {}, {}, [], []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                _, token, method = self.path.split("/")
                test.calls.append((method, token, test.read_form(self.headers["Content-Type"], body)))
                waiting = test.answers.get(method) or []
                status, answer = waiting.pop(0) if waiting else (200, {"ok": True, "result": {"username": "synthetic_bot"} if method == "getMe" else []})
                data = json.dumps(answer).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.swap(telegram, "API", f"http://127.0.0.1:{server.server_port}")
        self.swap(vault, "read", self.secrets.get)
        self.swap(vault, "write", lambda name, secret, user: self.secrets.update({name: secret}))
        self.swap(vault, "forget", lambda name: self.secrets.pop(name, None))
        self.swap(telegram.time, "sleep", lambda seconds: self.said.append(seconds))
        self.swap(telegram, "tell", lambda: None)
        self.still_coming = telegram.still_coming
        self.swap(telegram, "still_coming", lambda series: series in self.jobs)
        self.swap(telegram, "post", telegram.Post())
        self.swap(telegram, "_seen", {})
        telegram.Post.PAUSE, pause = 0.05, telegram.Post.PAUSE
        self.addCleanup(setattr, telegram.Post, "PAUSE", pause)

    def swap(self, owner, name, new):
        self.addCleanup(setattr, owner, name, getattr(owner, name))
        setattr(owner, name, new)

    @staticmethod
    def read_form(kind, body):
        if "urlencoded" in kind:
            from urllib.parse import parse_qsl
            return dict(parse_qsl(body.decode()))
        mark, found = kind.split("boundary=")[1].encode(), {}
        for part in body.split(b"--" + mark)[1:-1]:
            head, data = part[2:-2].split(b"\r\n\r\n", 1)
            name, title = re.search(rb'name="([^"]*)"(?:; filename="([^"]*)")?', head).groups()
            found[name.decode()] = (title.decode(), data) if title else data.decode()
        return found

    def ready(self, **sending):
        telegram.connect(self.TOKEN)
        telegram.save({"place": {"id": -100, "title": "Synthetic"}, **sending})
        self.calls.clear()

    def drawn(self, colour, name="Edited", size=(40, 30), mode="RGB", **more):
        from PIL import Image

        path = shelf.folder(shelf.OUTPUT) / f"{name}.png"
        Image.new(mode, size, colour).save(path, pnginfo=gallery.noted({"note": "a secret prompt"}), **more)
        return path.name

    def until(self, done):
        end = time.time() + 10
        while not done():
            self.assertLess(time.time(), end, f"nothing came: {self.calls and [call[0] for call in self.calls]} {telegram.post.text}")
            time_sleep(0.01)

    def test_the_token_is_tried_and_never_written_in_a_file(self):
        self.assertRaisesRegex(ValueError, "not a token", telegram.connect, "hello")
        self.assertEqual([], self.calls)
        self.answers["getMe"] = [(401, {"ok": False, "description": "Unauthorized"})]
        with self.assertRaisesRegex(ValueError, "does not know this token") as refused:
            telegram.connect(self.TOKEN)
        self.assertNotIn(self.TOKEN, str(refused.exception))
        self.assertEqual({}, self.secrets)
        answer = telegram.connect(f"  {self.TOKEN}\n")
        self.assertEqual("@synthetic_bot", answer["bot"])
        self.assertEqual({telegram.SECRET: self.TOKEN}, self.secrets)
        self.ready(auto=True)
        self.assertNotIn("synthetic-token", json.dumps(telegram.state()) + "".join(path.read_text("utf-8") for path in shelf.root().glob("*.json")))
        self.secrets.clear()  # somebody took it away from Windows
        self.assertEqual("", telegram.state()["bot"])
        self.assertEqual("Synthetic", telegram.connect(self.TOKEN)["place"]["title"])
        self.assertIsNone(telegram.connect("")["place"])
        self.assertEqual({}, self.secrets)

    def test_no_error_shows_the_token(self):
        self.ready()
        telegram.API = "http://127.0.0.1:9"  # nobody answers
        with self.assertRaisesRegex(ValueError, "does not answer") as refused:
            telegram.call("getMe")
        import traceback
        self.assertNotIn("synthetic-token", "".join(traceback.format_exception(refused.exception)))

    def test_the_places_of_the_bot(self):
        self.ready()
        chat = lambda number, kind="channel": {"id": number, "type": kind, "title": f"Place {number}"}
        self.answers["getUpdates"] = [(200, {"ok": True, "result": [
            {"update_id": 1, "my_chat_member": {"chat": chat(-1), "new_chat_member": {"status": "administrator"}}},
            {"update_id": 2, "message": {"chat": chat(5, "private"), "text": "/start"}},
            {"update_id": 3, "message": {"chat": chat(-2, "group"), "new_chat_members": []}},
            {"update_id": 4, "channel_post": {"chat": chat(-3)}},
            {"update_id": 5, "my_chat_member": {"chat": chat(-3), "new_chat_member": {"status": "kicked"}}}]})]
        self.assertEqual([-100, -1, -2], [one["id"] for one in telegram.places()["places"]])
        self.assertEqual([-100, -1, -2], [one["id"] for one in telegram.places()["places"]])  # Telegram may have forgotten them

    def test_a_link_says_the_place(self):
        self.ready()
        answer = lambda kind="channel": (200, {"ok": True, "result": {"id": -1001234567890, "type": kind, "title": "By link"}})
        for link, asked in (("https://t.me/c/1234567890/5", "-1001234567890"), ("t.me/c/1234567890/7/9", "-1001234567890"), (" @some_place ", "@some_place"), ("https://t.me/some_place/12", "@some_place"),
                            ("https://t.me/s/some_place", "@some_place"), ("-1001234567890", "-1001234567890")):
            self.calls.clear()
            self.answers["getChat"] = [answer()]
            self.assertEqual({"id": -1001234567890, "title": "By link"}, telegram.choose(link)["place"])
            self.assertEqual([("getChat", {"chat_id": asked})], [(call[0], call[2]) for call in self.calls])
        self.answers["getChat"] = [answer("private")]
        self.assertRaisesRegex(ValueError, "not a group", telegram.choose, "@some_place")
        self.calls.clear()
        self.assertRaisesRegex(ValueError, "invitation", telegram.choose, "https://t.me/+AbCdEfGh")
        for wrong in ("", None, "hello", "https://example.com/c", "https://example.com/some_place"):
            self.assertRaisesRegex(ValueError, "Paste the link", telegram.choose, wrong)
        self.assertEqual([], self.calls)

    def test_wrong_settings_are_refused(self):
        for wrong in ({"place": {"id": "x"}}, {"place": {"id": True}}, {"auto": 1}, {"way": "pigeon"}, {"flows": ["character"]}, None):
            self.assertRaises(ValueError, telegram.save, wrong)
        self.assertEqual({"auto": False, "flows": ["upscale"], "way": "file", "bot": "", "place": None}, telegram.settings())
        self.assertRaisesRegex(ValueError, "First choose", telegram.send, [self.drawn("red")])

    def test_a_file_goes_whole_but_without_its_notes(self):
        import io
        from PIL import Image

        name = self.drawn((200, 30, 40, 128), mode="RGBA")
        self.assertIn(b"secret", shelf.find(name).read_bytes())
        end, data = telegram.ready(shelf.find(name), "file")
        self.assertEqual(".png", end)
        self.assertNotIn(b"secret", data)
        with Image.open(io.BytesIO(data)) as sent, Image.open(shelf.find(name)) as own:
            self.assertEqual((own.mode, own.size, own.tobytes()), (sent.mode, sent.size, sent.tobytes()))
            self.assertFalse(sent.info)
        self.assertRaisesRegex(ValueError, "damaged", telegram.bare, shelf.find(name).read_bytes()[:-20])

    def test_a_photo_of_a_phone_says_nothing_of_where_it_was(self):
        import io
        from PIL import Image

        path = shelf.folder(shelf.INPUT) / "phone.jpg"
        photo = Image.new("RGB", (60, 20), "blue")
        exif = Image.Exif()
        exif[274], exif[271] = 6, "SecretCamera"
        photo.save(path, exif=exif, comment=b"SecretComment")
        for way in ("file", "photo"):
            end, data = telegram.ready(path, way)
            self.assertEqual(".jpg", end)
            self.assertNotIn(b"Secret", data)
            with Image.open(io.BytesIO(data)) as sent:
                self.assertEqual((20, 60), sent.size)

    def test_a_picture_without_losses_stays_so(self):
        import io
        from PIL import Image

        path, own = shelf.folder(shelf.INPUT) / "whole.webp", Image.effect_noise((40, 30), 90).convert("RGB")
        own.save(path, lossless=True)
        end, data = telegram.ready(path, "file")
        with Image.open(io.BytesIO(data)) as sent:
            self.assertEqual((".png", own.tobytes()), (end, sent.convert("RGB").tobytes()))

    def test_a_photo_is_small_and_has_no_holes(self):
        import io
        from PIL import Image

        end, data = telegram.ready(shelf.find(self.drawn((0, 0, 0, 0), size=(4000, 1000), mode="RGBA")), "photo")
        with Image.open(io.BytesIO(data)) as sent:
            self.assertEqual((".jpg", (2560, 640), "RGB"), (end, sent.size, sent.mode))
            self.assertGreater(min(sent.getpixel((5, 5))), 250)
        self.assertRaisesRegex(ValueError, "long and narrow", telegram.ready, shelf.find(self.drawn("red", size=(2100, 100))), "photo")

    def test_the_button_sends_one_or_an_album(self):
        self.ready()
        telegram.send([self.drawn("red", "One")])
        self.until(lambda: telegram.post.kind == "ok")
        [(method, token, form)] = self.calls
        self.assertEqual(("sendDocument", f"bot{self.TOKEN}", "-100"), (method, token, form["chat_id"]))
        self.assertEqual("picture-1.png", form["document"][0])
        self.assertEqual("1 picture sent to Synthetic", telegram.post.text)
        self.assertEqual("", telegram.connect(self.TOKEN)["text"])  # a new start says nothing of before
        self.calls.clear()
        telegram.save({"way": "photo"})
        telegram.send([self.drawn((shade, 0, 0), f"P{shade}") for shade in range(21)])
        self.until(lambda: telegram.post.text.startswith("21"))
        self.assertEqual(["sendMediaGroup", "sendMediaGroup", "sendPhoto"], [call[0] for call in self.calls])
        media = json.loads(self.calls[0][2]["media"])
        self.assertEqual([{"type": "photo", "media": f"attach://p{index}"} for index in range(10)], media)
        self.assertTrue(all(f"p{index}" in self.calls[0][2] for index in range(10)))

    def test_an_album_is_never_too_heavy(self):
        self.ready()
        self.swap(telegram, "HEAVIEST", 250)
        self.swap(telegram, "ready", lambda path, way: (".png", b"x" * 100))
        telegram.deliver([self.drawn((shade, 0, 0), f"P{shade}") for shade in range(5)], "file", -100)
        self.assertEqual(["sendMediaGroup", "sendMediaGroup", "sendDocument"], [call[0] for call in self.calls])
        self.swap(telegram, "HEAVIEST", 50)
        self.assertRaisesRegex(ValueError, "up to 50 MB", telegram.deliver, ["P1.png"], "file", -100)

    def test_one_picture_that_is_gone_does_not_stop_the_others(self):
        self.ready()
        names = [self.drawn((shade, 0, 0), f"P{shade}") for shade in range(4)]
        shelf.find(names[1]).unlink()
        shelf.find(names[2]).write_bytes(b"not a picture")
        self.assertRaisesRegex(ValueError, "^2 of 4 sent. The picture 'P1.png' is no longer", telegram.deliver, names, "file", -100)
        [(method, _, form)] = self.calls
        self.assertEqual(("sendMediaGroup", 2), (method, len(json.loads(form["media"]))))

    def test_only_what_a_job_makes_counts(self):
        end = lambda album: {"class_type": "MalaombraStudioResult", "inputs": {"request": json.dumps({"album": {"id": album, "of": 3}})}}
        graph, jobs = {"7": end("series-1"), "9": end("series-2")}, []
        queue = types.SimpleNamespace(get_current_queue_volatile=lambda: ([], jobs))
        server = types.ModuleType("server")
        server.PromptServer = types.SimpleNamespace(instance=types.SimpleNamespace(prompt_queue=queue))
        self.addCleanup(lambda old: sys.modules.update(server=old) if old else sys.modules.pop("server", None), sys.modules.get("server"))
        sys.modules["server"] = server
        coming = self.still_coming
        self.assertFalse(coming("series-1"))
        jobs.append((0, "x", graph, {}, ["7"], {}))
        self.assertEqual((True, False), (coming("series-1"), coming("series-2")))

    def test_telegram_asks_to_wait_or_the_group_has_another_number(self):
        self.ready()
        self.answers["sendDocument"] = [(429, {"ok": False, "description": "Too Many Requests", "parameters": {"retry_after": 7}}),
                                        (400, {"ok": False, "description": "group chat was upgraded", "parameters": {"migrate_to_chat_id": -1007}})]
        telegram.deliver([self.drawn("red")], "file", -100)
        self.assertEqual([8], self.said)
        self.assertEqual(["-100", "-100", "-1007"], [call[2]["chat_id"] for call in self.calls])
        self.assertEqual({"id": -1007, "title": "Synthetic"}, telegram.settings()["place"])

    def test_what_goes_wrong_is_said_and_the_next_one_goes(self):
        self.ready()
        first, second = self.drawn("red", "One"), self.drawn("blue", "Two")
        self.answers["sendDocument"] = [(403, {"ok": False, "description": "Forbidden: bot is not a member of the channel chat"})]
        with self.assertLogs(level="WARNING") as log:
            telegram.send([first])
            self.until(lambda: telegram.post.kind == "bad")
        self.assertIn("The bot cannot write there", telegram.post.text)
        self.assertNotIn("synthetic-token", " ".join(log.output))
        telegram.send([second])
        self.until(lambda: telegram.post.kind == "ok")

    def test_a_flow_sends_by_itself_only_when_it_is_asked(self):
        images = load_nodes("images")
        make = lambda shade, flow="upscale", **asked: images.StudioResult.execute(torch.full((1, 8, 12, 3), shade), flow, json.dumps({"flow": flow, **asked}))
        self.ready()
        make(0.1)
        telegram.save({"auto": True})
        make(0.2, "edit")
        make(0.3, draft=True)
        self.assertIsNone(telegram.post._thread)
        make(0.4)
        self.until(lambda: telegram.post.kind == "ok")
        self.assertEqual(["sendDocument"], [call[0] for call in self.calls])

    def test_a_series_arrives_together(self):
        self.ready(auto=True)
        self.jobs.append("series-1")
        for shade in range(2):
            telegram.made("upscale", self.drawn((shade, 0, 0), f"A{shade}"), False, {"id": "series-1", "of": 3})
        time_sleep(0.4)
        self.assertEqual([], self.calls)  # the third one is still on its way
        telegram.made("upscale", self.drawn("red", "A2"), False, {"id": "series-1", "of": 3})
        self.until(lambda: telegram.post.kind == "ok")
        self.assertEqual(["sendMediaGroup"], [call[0] for call in self.calls])
        self.assertEqual("3 pictures sent to Synthetic", telegram.post.text)

    def test_a_series_that_was_stopped_sends_what_it_has(self):
        self.ready(auto=True)
        self.jobs.append("series-2")
        for shade in range(2):
            telegram.made("upscale", self.drawn((shade, 0, 0), f"B{shade}"), False, {"id": "series-2", "of": 9})
        self.jobs.clear()
        self.until(lambda: telegram.post.text.startswith("2 pictures sent"))
        self.assertEqual({}, telegram.post._albums)
        telegram.made("upscale", self.drawn("red", "B9"), False, {"id": "series-3", "of": 2})
        telegram.save({"auto": False})  # switched off while the picture waits
        self.until(lambda: not telegram.post._albums)
        time_sleep(0.1)
        self.assertEqual(["sendMediaGroup"], [call[0] for call in self.calls])

    def test_nothing_stops_the_flow(self):
        self.swap(telegram, "settings", lambda: 1 / 0)
        with self.assertLogs(level="WARNING"):
            telegram.made("upscale", "x.png", False)


class People(Shelf):
    """The characters on the disk. The tests of the folder run again with them there: nothing of theirs is in the carousels."""

    def setUp(self):
        super().setUp()
        self.addCleanup(folder_paths.set_temp_directory, folder_paths.get_temp_directory())
        folder_paths.set_temp_directory(str(self.base / "temp"))
        self.bin = []
        self.addCleanup(setattr, gallery, "recycle", gallery.recycle)
        gallery.recycle = lambda path: (self.bin.append(path.name), __import__("shutil").rmtree(path) if path.is_dir() else path.unlink())
        for name in ("missing", "alike"):
            self.addCleanup(setattr, faces, name, getattr(faces, name))
        faces.missing = lambda: "not installed"

    def image(self, light):
        return torch.full((1, 8, 12, 3), float(light))

    def group(self, name, group):
        return [path.name for path in people.files(name, group)]

    def test_a_character_is_a_folder(self):
        people.create("Anna")
        for wrong in ("", " Anna", "a/b", "..", "nul", "x" * 61, None, "a\\b"):
            with self.assertRaisesRegex(ValueError, "name of up to"):
                people.create(wrong)
        with self.assertRaisesRegex(ValueError, "already"):
            people.create("Anna")
        people.create("bea")
        self.assertEqual(people.names(), ["Anna", "bea"])
        people.store_new(self.image(0.1), "Anna", {})
        people.rename("Anna", "Clara")
        self.assertEqual((people.names(), len(self.group("Clara", "new"))), (["bea", "Clara"], 1))
        with self.assertRaisesRegex(ValueError, "already"):
            people.rename("Clara", "bea")
        with self.assertRaises(FileNotFoundError):
            people.files("Anna", "face")
        for group, file in (("face", "../x.png"), ("other", "x.png"), ("face", "x.txt")):
            with self.assertRaises(ValueError):
                people.find("bea", group, file)
        people.delete("Clara")
        self.assertEqual((people.names(), self.bin, (self.base / "temp/malaombra-new/Clara").exists()), (["bea"], ["Clara"], False))

    def test_pictures_of_the_studio_go_in_a_group(self):
        first, second = (shelf.add(self.file((shade, 0, 0)), title).name for shade, title in ((1, "front"), (2, "portrait")))
        people.create("Anna")
        self.assertEqual(people.add("Anna", "face", [first, second, second]), {"added": 2})
        self.assertEqual(people.add("Anna", "face", [first]), {"added": 0})
        self.assertEqual(self.group("Anna", "face"), ["front (2).png", "portrait.png"])  # "front" is only for the view that EDIT makes
        self.assertEqual(len(shelf.files()), 2)
        people.add("Anna", "dataset", [first])
        said = people.listing()
        [anna] = said["characters"]
        self.assertEqual(([one["filename"] for one in anna["dataset"]], anna["face"][0]["width"], anna["body"]), (["front.png"], 12, []))
        self.assertEqual(people.listing(said["stamp"]), {"stamp": said["stamp"]})
        people.remove("Anna", "face", ["portrait.png"])
        self.assertEqual((self.bin, people.listing()["stamp"] == said["stamp"]), (["portrait.png"], False))
        with self.assertRaisesRegex(ValueError, "Select the pictures"):
            people.add("Anna", "face", [])
        with self.assertRaises(ValueError):
            people.empty("Anna", "dataset")
        people.store_view(self.image(0.5), {"character": "Anna", "group": "body", "view": "back", "run": "a"}, {}, [])
        copy = people.out("Anna", "body", "back.png")["filename"]
        people.add("Anna", "body", [second])
        people.add("Anna", "emotions", [copy])
        [anna] = people.listing()["characters"]
        views = lambda group: [(one["filename"], one["view"]) for one in anna[group]]
        self.assertEqual((views("body"), views("emotions")), ([("portrait.png", None), ("back.png", "back")], [("Anna body back.png", None)]))
        people.empty("Anna", "body")  # a new series takes the place of the views, not of what was added by hand
        self.assertEqual(self.group("Anna", "body"), ["portrait.png"])

    def test_the_best_try_of_a_view_stays(self):
        people.create("Anna")
        sheet, scores = {"character": "Anna", "group": "face", "view": "front", "run": "a"}, iter((40, 55, 50, 75))
        faces.alike = lambda picture, references: {"score": next(scores), "says": "same"}  # as the numbers were judged until December 2026
        kept = lambda **more: people.store_view(self.image(0.5), {**sheet, **more}, {"seed": 1}, [])
        self.assertEqual([kept()[1] for _ in range(3)], [True, True, False])
        self.assertEqual((people.note(people.find("Anna", "face", "front.png"))["score"], people.settled(sheet), self.bin), (55, False, []))
        self.assertEqual([one["says"] for one in people.listing()["characters"][0]["face"]], ["close"])
        about, stays = kept(run="b")  # another series takes its place, and the old one can be taken back
        self.assertEqual((stays, about["view"], self.bin, people.settled({**sheet, "run": "b"}), people.settled(sheet)), (True, "front", ["front.png"], True, False))
        body = {**sheet, "group": "body"}  # too small to say how much it looks like the person: one try
        self.assertEqual((people.settled(body), people.store_view(self.image(0.5), body, {}, [])[1], people.settled(body)), (False, True, True))

    def test_the_end_of_edit_puts_a_view_in_the_sheet(self):
        images = load_nodes("images")
        people.create("Anna")
        start = shelf.add(self.file((9, 9, 9)), "start").name
        sheet = {"character": "Anna", "group": "body", "view": "front", "run": "a"}
        asked = lambda **more: json.dumps({"flow": "edit", "pictures": [{"filename": start}], "sheet": {**sheet, **more}, "about": {"seed": 3}})
        end = images.StudioResult
        self.assertEqual((end.check_lazy_status(None, "edit", asked()), end.check_lazy_status(None, "edit", "")), (["image"], ["image"]))
        [said] = end.execute(self.image(0.2), "edit", asked()).ui["malaombra_picture"]
        self.assertEqual((said["kept"], said["sheet"]["view"], self.group("Anna", "body"), len(shelf.files())), (True, "front", ["front.png"], 1))
        self.assertEqual(end.check_lazy_status(None, "edit", asked()), [])  # another try of the same view would make nothing
        self.assertTrue(end.execute(None, "edit", asked()).ui["malaombra_picture"][0]["skipped"])
        # the next views follow the first one, that is read from the disk when their turn comes
        studio = lambda **more: images.ImageStudio.execute(request=asked(**more)).result[0]
        self.assertEqual([len(studio(view=view)) for view in ("front", "back")], [1, 2])
        self.assertEqual(studio(view="back").sheet["view"], "back")
        people.empty("Anna", "body")
        with self.assertRaisesRegex(ValueError, "make it first"):
            studio(view="back")

    def test_a_new_photo_is_a_preview_until_it_is_saved(self):
        images = load_nodes("images")
        people.create("Anna")
        ask = json.dumps({"flow": "character", "person": "Anna", "about": {"seed": 3}})
        [said] = images.StudioResult.execute(self.image(0.3), "character", ask).ui["malaombra_picture"]
        self.assertEqual((said["person"], self.group("Anna", "new"), self.group("Anna", "dataset"), shelf.files()), ("Anna", [said["filename"]], [], []))
        self.assertEqual(people.keep("Anna", [said["filename"]]), {"filenames": [said["filename"]]})
        self.assertEqual((self.group("Anna", "new"), self.group("Anna", "dataset")), ([], [said["filename"]]))
        self.assertEqual(shelf.find(people.out("Anna", "dataset", said["filename"])["filename"]).parent.name, "Input")
        images.StudioResult.execute(self.image(0.4), "character", ask)
        people.remove("Anna", "new", self.group("Anna", "new"))
        self.assertEqual((self.group("Anna", "new"), self.bin), ([], []))

    def test_the_sheet_node_gives_the_files_of_the_character(self):
        images = load_nodes("images")
        node, sheet = images.CharacterSheet, json.dumps({"current": "Anna"})
        self.assertEqual((node.execute().result[0], node.execute(sheet).result[0]), ({}, {}))  # Run of ComfyUI starts every flow: no character is no mistake
        people.create("Anna")
        before = node.fingerprint_inputs(sheet)
        people.add("Anna", "emotions", [shelf.add(self.file((5, 5, 5)), "x").name])
        self.assertNotEqual(node.fingerprint_inputs(sheet), before)
        self.assertEqual([path.name for path in node.execute(sheet).result[0]["emotions"]], ["x.png"])

    def test_a_character_of_an_old_workflow_comes_in_once(self):
        from PIL import Image

        for name, size in (("tall", (10, 20)), ("wide", (20, 10))):
            Image.new("RGB", size).save(shelf.folder("Input") / f"{name}.png")
        people.bring("Anna", ["tall.png", "gone.png", "wide.png"])
        people.bring("Anna", ["wide.png"])
        self.assertEqual((self.group("Anna", "body"), self.group("Anna", "face")), (["tall.png"], ["wide.png"]))


if __name__ == "__main__":
    unittest.main()
