"""Rules of the studio that need no model. Run with ComfyUI's Python and COMFYUI_PATH set."""
from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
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
library = importlib.import_module("malaombra_pack.malaombra.library")
routes = importlib.import_module("malaombra_pack.malaombra.routes")
takes = importlib.import_module("malaombra_pack.malaombra.takes")


def person(name, number, sheet=True, face=False, voice=None, width=200, height=100):
    return {"name": name, "number": number, "description": f"look of {name}",
            "sheet": torch.zeros(1, height, width, 3) if sheet else None,
            "face": torch.zeros(1, 64, 64, 3) if face else None, "voice": voice}


def place(name, image=True):
    return {"name": name, "description": "", "image": torch.zeros(1, 90, 160, 3) if image else None}


def project(people, places=(), **more):
    return {"characters": people, "places": list(places), "merge": cast.MERGE_NONE, "style": "", "sound": "", "shape": "16:9 landscape",
            "test_size": "normal (0.5 MP)", "output": "1080p", "final_steps": 8, "final_strength": 0.25,
            "board_colour": (0.8, 0.8, 0.8), "loras": [], "models": None, **more}


JOIN = lambda images, layout: (layout, len(images))


class Cast(unittest.TestCase):
    def setUp(self):
        self.people = [person("Anna", 1, face=True), person("Marco Rossi", 2, face=True)]
        self.places = [place("Workshop"), place("Beach")]

    def test_everyone_in_the_first_place_without_names(self):
        people, scenes = cast.chosen(project(self.people, self.places), "They talk")
        self.assertEqual(([p["name"] for p in people], [s["name"] for s in scenes]), (["Anna", "Marco Rossi"], ["Workshop"]))

    def test_names_choose_people_and_places(self):
        people, scenes = cast.chosen(project(self.people, self.places), "@marco_rossi walks on the @beach")
        self.assertEqual(([p["name"] for p in people], [s["name"] for s in scenes]), (["Marco Rossi"], ["Beach"]))
        self.assertEqual(cast.chosen(project(self.people, self.places), "The empty @beach")[0], [])
        with self.assertRaisesRegex(ValueError, "@luca"):
            cast.chosen(project(self.people), "@luca enters")

    def test_picture_order_and_prompt_agree(self):
        data = project(self.people, self.places)
        found, where, extra = cast.arrange(data, self.people, self.places[:1], None, JOIN)
        self.assertEqual(len(found), 5)
        text = cast.reference_prompt(data, "@anna greets @2 in the @workshop", self.people, self.places[:1], where, extra)
        self.assertIn("<Subject 1> is Anna, the person in <Picture 1> and the face close-up in <Picture 2>", text)
        self.assertIn("<Subject 2> is Marco Rossi, the person in <Picture 3>", text)
        self.assertIn("<Subject 3> is the place Workshop, shown in <Picture 5>", text)
        self.assertIn("<Subject 1> greets <Subject 2> in the <Subject 3>.", text)

    def test_merged_sheets_take_one_picture(self):
        for merge, count, words in ((cast.MERGE_PAIRS, 4, "at the bottom in <Picture 1>"), (cast.MERGE_SHEETS, 4, "at the bottom in <Picture 1>"),
                                    (cast.MERGE_ALL, 2, "in <Picture 1>")):
            data = project(self.people, self.places, merge=merge)
            found, where, extra = cast.arrange(data, self.people, self.places[:1], None, JOIN)
            self.assertEqual(len(found), count, merge)
            self.assertIn(words, cast.reference_prompt(data, "hi", self.people, self.places[:1], where, extra))

    def test_nine_pictures_and_three_sounds(self):
        people = [person(name, n, face=True) for n, name in enumerate("ABCD", 1)]
        self.assertEqual(len(cast.arrange(project(people, self.places), people, self.places[:1], None, JOIN)[0]), 9)
        with self.assertRaisesRegex(ValueError, "10 reference pictures"):
            cast.arrange(project(people, self.places), people, self.places[:1], torch.zeros(1, 9, 9, 3), JOIN)
        with self.assertRaisesRegex(ValueError, "4 reference sounds"):
            cast.voices([person(n, 1, voice={}) for n in "ABCD"])

    def test_no_more_than_four_people_in_a_shot(self):
        people = [person(name, n) for n, name in enumerate("ABCDE", 1)]
        with self.assertRaisesRegex(ValueError, "up to 4 people"):
            cast.chosen(project(people), "They walk")
        self.assertEqual(len(cast.chosen(project(people), "@a meets @e")[0]), 2)

    def test_complete_prompts_are_kept(self):
        text = "subject_definitions:\n@anna is here"
        data = project(self.people)
        _, where, extra = cast.arrange(data, self.people, [], None, JOIN)
        self.assertEqual(cast.reference_prompt(data, text, self.people, [], where, extra), "subject_definitions:\n<Subject 1> is here")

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

        data = data or project([person("Anna", 1)])
        data["models"] = Store()
        return h3.Shot(data, {"mode": h3.MODE_REFERENCE, "start": h3.START_NEW, "quality": h3.TEST, "seconds": 5, "prompt": "hi", "seed": 1,
                              "source_start": 0.0, **settings}, media or {}, previous, print)

    def test_final_settings_do_not_change_the_test_take(self):
        one = self.shot()
        other = self.shot(project([person("Anna", 1)], final_steps=20, output="4K"), quality=h3.FINAL)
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
        with self.assertRaisesRegex(ValueError, "needs a character"):
            self.shot(project([]))

    def test_swap_clips_follow_the_source(self):
        shot = self.shot(mode=h3.MODE_SWAP, seconds=30, source_start=2.0, media={"source_video": object()})
        self.assertEqual(shot._source_start(0), 2.0)
        self.assertAlmostEqual(shot._source_start(1), 2 + (shot.lengths[0] - 39) / 24)


class Library(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(folder_paths.set_input_directory, folder_paths.get_input_directory())
        folder_paths.set_input_directory(self.temp.name)

    def test_the_cast_comes_back_from_its_files(self):
        sheet, face = torch.rand(1, 40, 60, 3), torch.rand(1, 32, 32, 3)
        voice = {"waveform": torch.rand(1, 2, 800) * 0.5, "sample_rate": 16000}
        names = [library.keep_picture(sheet), library.keep_picture(face), library.keep_sound(voice)]
        self.assertEqual(names[0], library.keep_picture(sheet.clone()))
        self.assertTrue(all(name.startswith("malaombra/") and (Path(self.temp.name) / name).is_file() for name in names))
        data = library.read(json.dumps({"cast": [{"name": "Anna B", "description": "red hair", "sheet": names[0], "face": names[1], "voice": names[2]}],
                                        "places": [{"name": "Beach", "image": names[0]}], "title": "T", "merge": "?", "final_steps": 6}))
        result = library.project(data, "models")
        anna = result["characters"][0]
        self.assertEqual((anna["number"], anna["sheet"].shape, anna["face"].shape, anna["voice"]["sample_rate"]), (1, (1, 40, 60, 3), (1, 32, 32, 3), 16000))
        self.assertLess((anna["sheet"] - sheet).abs().max(), 1 / 255)
        self.assertEqual((result["merge"], result["final_steps"], result["places"][0]["image"].shape), (cast.MERGE_NONE, 6, (1, 40, 60, 3)))
        self.assertEqual(library.find(data, "@anna_b", "face close-up").shape, (1, 32, 32, 3))
        self.assertEqual(library.find(data, "Beach", "place picture").shape, (1, 40, 60, 3))
        for name, kind, words in (("luca", "character sheet", "Available: @anna_b"), ("Beach", "character sheet", "No @beach")):
            with self.assertRaisesRegex(ValueError, words):
                library.find(data, name, kind)

    def test_only_the_input_folder_is_read(self):
        outside = Path(self.temp.name).parent / "outside-malaombra-test.png"
        for name in ("../outside-malaombra-test.png", str(outside), 7):
            with self.assertRaisesRegex(ValueError, "not a file of ComfyUI's input folder"):
                library.kept_file(name, "@anna")
        with self.assertRaisesRegex(ValueError, "make @anna again"):
            library.kept_file("malaombra/gone.png", "@anna")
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


if __name__ == "__main__":
    unittest.main()
