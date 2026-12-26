# Malaombra Custom Nodes

 ## Installation

1. Clone this repository into `ComfyUI/custom_nodes/`.
2. Restart ComfyUI.
3. Find the nodes in the node add menu.


## Included Nodes

### 1) Save 4 CivitAI
- Image save node with CivitAI-friendly metadata output.
- Supports `png`, `jpeg`, and `webp` output formats.
- Preserves useful text metadata (prompt, negative prompt, sampler, cfg, seed, size, model hash).

### 2) Seed Generator
- Simple utility node to generate/pass an `INT` seed in workflows.

### 3) get-model-name-from-model
- Node that tries to resolve the model name used in the workflow by traversing prompt/upstream node data.

### 4) Video Combine
- Video Helper Suite based video combine node that outputs a standard ComfyUI `VIDEO`.
- Includes `show_preview` to display a preview even when `save_output` is disabled.

### 5) ComicChat Workflow Integration
- `ComicChat · Workflow Input` is a reusable, schema-validated gateway for all values supplied by ComicChat.
- Typed getter nodes expose string, integer, float, boolean, and ComfyUI combo values to any workflow.
- `ComicChat · LoRA Stack` applies the ordered LoRA selections and strengths declared in the gateway payload.
- Workflow-specific behavior remains in graph connections; the Python nodes are shared by text-to-image, upscale, video, and other workflows.

### 6) MiniMax Studio
Nodes for making a video with MiniMax H3 from one workflow: people, places, scenes and the finished film.
They are in three folders: `nodes/studio`, `nodes/images` and `nodes/video`, over the shared code in `malaombra/`.

- **Studio Models** names every model file once. Each model is loaded only when a node needs it, and only one family (Krea 2, Qwen Image, MiniMax H3) stays in memory.
- **LoRA List** holds any number of LoRAs for one stage.
- **Text to Image (Krea 2)**, **Picture from Pictures (Qwen 2.1)** (character sheets, empty places, first frames, free edits), **Remove Background**, **Face Close-up**, **Join Pictures** (several pictures in one), **Enlarge Picture** and **Approved Picture** (shows a result; *Lock* keeps it so the nodes before it stop running).
- **Character** and **Place** put a person or a place in the Director. One group of nodes makes all of them, one at a time.
- **Shot** makes the scene chosen in the timeline: references to video, references + first frame, image to video, first and last frame, or character swap in an existing video. A scene can start from the last frame of the scene before it or continue it without a cut. Scenes longer than 15 seconds are made of clips joined without cuts.
- A scene is first a **test take** (small, turbo LoRA, 8 steps) and then a **final shot**: the same take enlarged and redrawn without the turbo LoRA, so the final keeps what the test showed.
- **Director** keeps the cast, the places and the timeline. Choosing a scene puts back in the nodes everything it was made with. It joins the scenes into the film.
- Videos are previews in ComfyUI's temporary folder. *Save* copies one to `output/MiniMax Studio`.
- MiniMax H3 takes up to 9 reference pictures and 3 sounds; the nodes keep up to 4 people in a scene.

Needs ComfyUI 0.49 or later with its MiniMax H3, Qwen Image 2.1, Krea 2 and background removal nodes. The masked turbo LoRA nodes of ComicChat and NVIDIA RTX Video Super Resolution are used when installed.

Tests: `COMFYUI_PATH=<ComfyUI folder> python tests/test_studio.py` with ComfyUI's Python.

## Credits and Origin

- **Save 4 CivitAI** and **Seed Generator** are inspired by `comfyui-image-saver`, with small optimizations for robustness and integration.
- **get-model-name-from-model** and its model-resolution logic are original development.
- **Video Combine** is based on `ComfyUI-VideoHelperSuite` and requires it to be installed.

