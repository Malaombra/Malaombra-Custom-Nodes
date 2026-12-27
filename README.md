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
They are in four folders: `nodes/studio`, `nodes/images`, `nodes/detailer` and `nodes/video`, over the shared code in `malaombra/`.

- **Main Models**, **Text Encoders**, **VAE** and **Turbo and Tools** name every model file once, one field for each model. They are chained, and each file is loaded only when a node needs it. The folder button of a row opens the folder of that file: put your own models there, and the lists read them when you come back to the page.
- **LoRA List** shows every installed LoRA that goes with the main model of its flow, switched off, and new files appear by themselves. The node keeps its height: a longer list scrolls, and a **search** field finds a LoRA by name, folder or trigger words. The strength is beside the name; a click on the name opens the LoRA, with its **active** switch and its **trigger words**. Each main model has a list of its own, that comes back with it. The turbo LoRAs are not in the list: they have their own place.
- **Trigger words** go before the prompt by themselves while their LoRA is on, in every flow and in the video; those that are already in the prompt are not repeated. They are kept in `Image Studio/loras.json` for the content of the file and not for its name, so they are the same in every workflow and stay when the file is renamed or moved.
- **Image Studio** is the bench of the pictures: the pictures of the `Input` folder on the left, the results on the right, one at a time, with the newest on the right, or as a grid that begins with the newest, with selection, right-click menu and keys; a numbered selection goes across both. Its buttons send pictures to the flows (generate, edit, character, detailer, join, enlarge, remove the background), and each button runs only its own flow: a click opens the flow, whose first node shows the pictures going in and whose last one starts it; Ctrl + click starts it at once. Every flow keeps its own pictures and is empty until its button is pressed: choosing or selecting a picture sends it nowhere, and a picture says which flows it goes into. The presets of EDIT write their text in the prompt, where it can be changed. **To the Image Studio** starts its flow, says the size that will come out and brings the result back; there is no wire for it, because ComfyUI refuses loops.
- In the workflow the flows are **subgraphs** made of core nodes and of the small nodes in *Images/Steps*, so every step can be opened, watched and changed. They have the name of their job, not of the model. Turbo is a switch of each flow, not a LoRA of the list. Turning it on writes its settings in **steps**, **cfg**, **sampler** and **scheduler**, where they can be changed; turning it off brings back the ones of before. In EDIT the scheduler *simple* stands for the schedule of the turbo LoRA, with any number of steps. A negative prompt is a switch too: its text appears only when it is on, and the flow then uses the normal steps, because turbo sampling cannot read it: turning on one of the two switches turns off the other.
- GENERATE works with Krea 2 or Qwen Image 2.1. Its text encoder, VAE, LoRA list, turbo LoRA and sampling settings follow the file chosen in the *Generate* field of **Main Models**. The creative method of ENLARGE uses the same model.
- EDIT works with Qwen Image 2.1 or MiniMax H3 Image: the file chosen in the *Edit* field of **Main Models** says which, and that field lists only these two and the models trained from them, known by their layers and not by their name. Its text encoder and VAE follow by themselves, and only the steps of that model run. The result has exactly the size of the picture; with several pictures **base picture** says which one is edited and gives the size, and the others are references. Presets that make a sheet or a new view, and a shape chosen by hand, have their own size. The three character sheets use the model of CHARACTER, whatever this field says. The list of LoRAs of EDIT is also that of CHARACTER: when the two work with different models it has one tab for each. The files are known by their names (`qwen_image_2.1`, `h3_image`). H3 Image is made for six steps, without turbo or negative prompt: those two are not shown with it, and **steps**, **cfg**, **sampler** and **scheduler** start from its own values; the names `<image1>`, `<image2>` of the prompt work with both. Without a preset the model is also told to keep all that the request does not change, or H3 Image may make a new picture.
- **batch** in GENERATE, EDIT and CHARACTER is how many pictures the button makes, one after the other, each with its own seed. A character sheet writes there how many pictures it has: lower it to make only the first ones. A preset also writes the shape, the size and the denoise that it needs. All of them can be changed, and yours come back after it.
- Beside the **preset** row of EDIT a pencil changes the chosen preset: its text, and the shape, size, batch and denoise that you change meanwhile. The same place then has **save** and **cancel**. A saved preset is the same in every workflow (`Image Studio/presets.json`); saving it with an empty text brings back the original. The **bin** next to the pencil removes the preset from every workflow, after a question; there is no button to have it back (only taking its entry out of that file). In a text `<pictures>` stands for all the pictures that are sent, and in a character sheet `<view>` for the view: keep both.
- The button in the corner of the **prompt** of GENERATE, EDIT and CHARACTER writes a template there, with the parts to change in square brackets, which can stay. Every model has its own, written the way that model reads best; a template that nobody changed follows the main model, a text of yours is never touched. In EDIT it follows the number of pictures and the base picture, and with a preset it writes the text of the preset. Ctrl+Z brings back what was written before.
- **DETAILER** is a second pass over a finished picture, with Krea 2: it starts from the picture and makes it again a little, so skin, hair and cloth get more detail. It works on the whole picture, only on the **faces**, each one from near, or inside a painted mask, and everything else stays as it was. **only the texture** takes from the new picture only what is as fine as pores and threads: shapes, colours and light stay. Three presets fill the fields. A low **denoise** matters: on a portrait the face score was 84 with 0.1, about 70 with 0.2 and 48 with two passes at 0.4. With the switch **detailer after it** GENERATE sends every new picture there by itself, and both pictures stay in the results. The faces need the same files as the face score.
- **denoise** in EDIT says how much of the base picture is made again. With 1 the model starts from nothing; with less it starts from the picture, with turbo or without, and stays closer to it: 0.95 is already much closer than 1. A new picture starts from the first one, cut to the new shape. In ENLARGE it is the strength of the *creative* method.
- The presets **head swap** and **body swap** put the person of one picture in the place of the person of the base picture. They write the sentence that the BFS swap LoRAs for Qwen Image 2.1 were trained with: switch on the LoRA of that swap in the list of EDIT. A sentence of your own, such as *Replace the woman of <image1> with the woman of <image2>*, works too. With MiniMax H3 Image they write the form that this model reads, and no LoRA is needed.
- **Face score**, a button of the Image Studio, says from 0 to 100 how much the people of a result still look like those of the pictures it was made from: green the same person (75 or more), yellow alike but not enough (50 or more), red another person. It works on the processor, also for results made before, and generates nothing. It needs the Python package `onnxruntime` and two files in `models/detection`: `scrfd_10g_bnkps.onnx` (finds the faces) and `LVFace-B_Glint360K.onnx` (tells people apart; see its license). The button says what is missing.
- **Characters.** Every character is a folder of `Image Studio/Characters` with its sheet, in three groups, and its dataset. Three presets of EDIT make a group from one good picture, or from several of the same person, always with MiniMax H3 Image: **face** (7 close-ups), **body** (8 sides) and **emotions** (8 close-ups). You choose the character, or make a new one, before the start, and the panel warns you when the new series takes the place of pictures that are there. You can make only the first picture, look at it, and then the missing ones. For faces and emotions every picture has some tries: the one with the best face score stays, and the tries that are not needed are not made.
- **Character Sheet** shows the chosen character: the three groups, the picture you click or the newest photo, and the dataset.
- **CHARACTER** makes new photos of that person with MiniMax H3 Image. Each picture of its INPUT gives one thing: a photo to do again with the character in it, a pose, an outfit or a place; without pictures the prompt describes the photo. It does several photos or poses, one after the other, and **batch** of each. The new photos are previews: they stay in the temporary folder of ComfyUI, and only **Save in the dataset** keeps one. With the clothes of the photo only the heads of the sheet go in, so the clothes of the sheet do not come along.
- An edit can stay inside a **mask**: the pencil on the picture in *Input of a Flow* opens it in a large window with a brush, an eraser and a zoom. The model gets the piece around the mask at its own working size, so small things have more detail, and only the painted area goes back: every other pixel stays as it was. The masks are strokes, saved in the workflow for the last eight pictures. Saving a mask sets the preset to *none* and the shape to *automatic*, the only way it counts.
- Picture sizes are pixels of the long side, and the shape gives the other one. **How Much to Enlarge** multiplies a picture (× 2, × 4, × 8) up to 2K or 4K, and leaves alone one that is already there.
- The pictures are in one folder, `Image Studio`, next to a portable ComfyUI or inside the ComfyUI folder: `Input` (loaded or pasted), `Output` (results) and `Drafts` (results made while the *Drafts* button is on, emptied when ComfyUI starts). Each picture is stored once: saving a draft moves it. *Open folder* shows it. Pictures that older versions kept in `input/malaombra` are moved to `Input` at the first start.
- A **LoRA List** takes `.safetensors` files dropped on it: they are copied in the folder of that list and switched on. The folder has a level for what the LoRAs are for and one for their model, such as `loras/image/Krea 2`, `loras/edit/MiniMax H3 Image` and `loras/video/MiniMax H3`; **Open folder** opens it. A file that was moved or renamed is found again. The model a LoRA was made for is read from its layers, and a file for another model is refused, before the copy and again when the workflow runs.
- *Remove background* puts the subject on a plain colour, or, with **transparent** on, makes a PNG without any background. The picture keeps its size, unless **crop** is on. JOIN shows its own background under a transparent picture; the other flows and the video see it on light grey.
- **Join Pictures** puts pictures one above the other, side by side or in a grid. With the **custom** layout the node shows a sheet with one numbered box for every selected picture: drag the boxes, change their size from the corner, choose the shape and the colour of the sheet, or open it in a large window. Every number of pictures keeps its own arrangement.
- **Enlarge 2K** and **Enlarge 4K** do it in one click, and the icon of the two halves on a result compares it with the picture it was made from. The command *Blur pictures* (in the menu under *Malaombra*, and a button above the board in ComicChat) hides them on the screen only.
- A picture copied on the PC that runs ComfyUI is offered for pasting (Windows); Ctrl+V works after a click on the left carousel.
- **Load SeedVR** offers only the files that are on the PC. Nothing is downloaded.
- **Scene References** holds the nine reference pictures of one scene, and its first and last frame. The Image Studio fills them; the prompt names them `@1` to `@9`, or by the name written under a picture.
- **Shot** makes the scene chosen in the timeline: references to video, references + first frame, image to video, first and last frame, or character swap in an existing video. A scene can start from the last frame of the scene before it or continue it without a cut. Scenes longer than 15 seconds are made of clips joined without cuts.
- A scene is first a **test take** (small, turbo LoRA, 8 steps) and then a **final shot**: the same take enlarged and redrawn without the turbo LoRA, so the final keeps what the test showed.
- **Director** keeps the look and the timeline. Choosing a scene puts back in the nodes everything it was made with, its references included. It joins the scenes into the film.
- Videos are previews in ComfyUI's temporary folder. *Save* copies one to `output/MiniMax Studio`.
- MiniMax H3 takes up to 9 reference pictures; the nodes keep up to 4 people in a scene.

Needs ComfyUI 0.49 or later with its MiniMax H3, MiniMax H3 Image, Qwen Image 2.1, Krea 2 and background removal nodes. The workflow also uses the SetNode and GetNode of KJNodes, ComfyUI-SeedVR2_VideoUpscaler, Conditioning-Rebalance and the turbo sampler of ComicChat. The masked turbo LoRA nodes of ComicChat and NVIDIA RTX Video Super Resolution are used when installed.

Tests: `COMFYUI_PATH=<ComfyUI folder> python tests/test_studio.py` with ComfyUI's Python, and `node --test tests/template.test.mjs tests/presets.test.mjs tests/loras.test.mjs`.

## Credits and Origin

- **Save 4 CivitAI** and **Seed Generator** are inspired by `comfyui-image-saver`, with small optimizations for robustness and integration.
- **get-model-name-from-model** and its model-resolution logic are original development.
- **Video Combine** is based on `ComfyUI-VideoHelperSuite` and requires it to be installed.

