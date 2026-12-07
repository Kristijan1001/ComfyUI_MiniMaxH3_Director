"""rv2v guide mode: the segment's source clip goes in as a guide latent.

Stock rv2v hands the source clip to ReferenceToVideo as <Video 1>, which the
model reads as a loose reference and redraws. The MiniMax H3 Character Swap
LoRA was trained on guide-latent input instead: the source frames anchored at
frame 0 of the target, exactly what the official MiniMaxH3AddGuide node does.

Guide mode is the Director's "Source as guide" switch (timeline output
``sourceAsGuide``), shown for rv2v only. When it is on, for rv2v segments:
  - the source clip is NOT sent as <Video 1> (no <Video 1> tag is added);
  - reference pictures stay as <Picture N>, prepared like the official
    workflow: BiRefNet cutout on a grey background, scaled to 0.5 MP;
  - the source clip is VAE-encoded and appended to minimax_keyframes at
    frame 0, cropped to the model's 17k+5 clip grid;
  - segment motion-context continuity is skipped for that segment, because
    the director's context anchors cannot share a layout with an unmarked
    multi-frame guide once reference pictures shift the target origin.
    Each segment follows its own stretch of the source instead.
"""

from __future__ import annotations

import json
import re
import logging

log = logging.getLogger("ComfyUI-MiniMaxH3-Director.director.rv2v_guide")

REF_BG_MODEL = "birefnet.safetensors"
REF_BG_RESOLUTION = 1024
REF_GREY = 128.0 / 255.0  # 0x808080, as in the official Character Swap workflow
REF_MEGAPIXELS = 0.5

_bg_model = None


def _load_bg_model():
    """BiRefNet from models/background_removal, loaded once per process. None if missing."""
    global _bg_model
    if _bg_model is not None:
        return _bg_model
    import folder_paths
    from comfy.bg_removal_model import load

    path = folder_paths.get_full_path("background_removal", REF_BG_MODEL)
    if not path:
        return None
    _bg_model = load(path)
    return _bg_model


def prepare_guide_ref(image, cutout: bool = True):
    """Official Character Swap reference prep: cut the subject out, put it on grey, scale to 0.5 MP.

    ``cutout`` False (head swap) leaves the picture as it is, like the Head Swap
    workflow, which sends the head photo unchanged. Returns (image, note). Without
    the BiRefNet file the picture is only scaled.
    """
    import comfy.utils
    import torch

    img = image[..., :3]
    if img.ndim == 3:
        img = img.unsqueeze(0)
    img = img[:1].float()
    if float(img.detach().max()) > 1.5:
        img = img / 255.0
    if not cutout:
        return img.clamp(0.0, 1.0), f"used as is (head swap), {int(img.shape[2])}x{int(img.shape[1])}"

    note = "cut out on grey"
    model = _load_bg_model()
    if model is None:
        note = f"not cut out ({REF_BG_MODEL} missing in models/background_removal)"
        log.warning("rv2v guide mode: %s; using the reference picture as is.", note)
    else:
        with torch.no_grad():
            mask = model.encode_image(img, image_size=REF_BG_RESOLUTION)  # [1,H,W]
        mask = mask.detach().to(img.device, img.dtype).clamp(0.0, 1.0).unsqueeze(-1)
        img = img * mask + REF_GREY * (1.0 - mask)

    h, w = int(img.shape[1]), int(img.shape[2])
    scale = (REF_MEGAPIXELS * 1024 * 1024 / float(w * h)) ** 0.5
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    if (nw, nh) != (w, h):
        img = comfy.utils.common_upscale(img.movedim(-1, 1), nw, nh, "lanczos", "disabled").movedim(1, -1)
    return img.clamp(0.0, 1.0), f"{note}, {nw}x{nh}"


# The prompt the Comfy "Character Swap" app hard-codes in its local MiniMax H3 graph
# (the text typed in the app is not used locally). Copied verbatim.
APP_SWAP_PROMPT = (
    "body_swap: subject_definitions: <Subject 1> is the character shown in <Picture 1>, whose identity, face, "
    "head, hair or fur, skin, body shape, proportions and clothing define the character in the target video. "
    "The guide video provides the scene and the performance: its background, environment, lighting, camera, "
    "framing, body pose, hand and arm movement, head rotation, gaze direction, lip movement and facial "
    "expression, frame by frame; only the main subject of the guide video is replaced: its face, hair, body "
    "and clothing become <Subject 1>.  summary: [video generation + reference] Replace the guide subject with "
    "<Subject 1>, keeping the scene, camera and the complete motion and performance of the guide video.  "
    "detailed_description: [Shot 1] <Subject 1> takes the exact place of the guide subject and moves with the "
    "same timing, body pose, gestures, head motion, gaze, speech and facial expressions, while keeping the "
    "complete identity from <Picture 1>: facial structure, hair or fur, skin, body shape and clothing stay "
    "stable in every frame. The background, lighting, colors and camera of the guide video are preserved. "
    "Prevent identity drift, clothing changes, texture crawling and flicker."
)


# "Change clothes" off: the swap LoRA copies the outfit of the picture it is given, so the
# Director adds a frame of the guide video's person (cut out on grey) as an extra reference,
# <Picture 2> after one character picture (renumbered when there are more), and this prompt
# dresses <Subject 1> in that outfit while taking identity only from <Picture 1>.
KEEP_CLOTHES_PROMPT = (
    "body_swap: subject_definitions: <Subject 1> is the character shown in <Picture 1>, whose identity, face, "
    "head, hair or fur, skin, body shape and proportions define the character in the target video. <Subject 1> "
    "wears exactly the clothing shown in <Picture 2>, which is the outfit of the person in the guide video; only "
    "the clothing is taken from <Picture 2>, never the face, hair or identity. The guide video provides the scene "
    "and the performance: its background, environment, lighting, camera, framing, body pose, hand and arm "
    "movement, head rotation, gaze direction, lip movement and facial expression, frame by frame; only the main "
    "subject of the guide video is replaced: its face, hair and body become <Subject 1>, dressed in the clothing "
    "from <Picture 2>.  summary: [video generation + reference] Replace the guide subject with <Subject 1> "
    "wearing the clothing from <Picture 2>, keeping the scene, camera and the complete motion and performance of "
    "the guide video.  detailed_description: [Shot 1] <Subject 1> takes the exact place of the guide subject and "
    "moves with the same timing, body pose, gestures, head motion, gaze, speech and facial expressions, while "
    "keeping the complete identity from <Picture 1>: facial structure, hair or fur, skin and body shape stay "
    "stable in every frame, and the clothing matches <Picture 2> in every frame. The background, lighting, colors "
    "and camera of the guide video are preserved. Prevent identity drift, clothing changes, texture crawling and "
    "flicker."
)
OUTFIT_PICTURE_TAG = "<Picture 2>"


# ── Keep the video's clothes: pre-edit the character picture with MiniMax H3 Image ──
# The Character Swap LoRA copies the whole look of the character picture, clothes
# included. So when "Change clothes" is off, the character picture is first re-dressed
# with the MiniMax H3 Image edit model, the same way as the "MiniMax H3 Image - Image Edit
# + PE" workflow: Picture 1 = the character, Picture 2 = the first frame of the selected
# segment, sent as it is,
# a Prompt Studio pass (prompt, LoRAs, optional prompt writer), Longest Side for the
# canvas, then KSampler (lcm, simple, 6 steps, CFG 1, negative = Conditioning Zero Out)
# and VAE Decode. Every setting is in the Director's "Outfit edit" dialog
# (output.outfitEdit). The result is cached on disk per character + outfit picture +
# settings, so it runs once, not every run.
IMAGE_EDIT_UNET_HINT = "minimax_h3_image_pruned"
IMAGE_EDIT_VAE_HINT = "minimax_h3_image_vae"
# Tested on the H3 Image edit model: naming every part of the outfit (top, bottom, legwear,
# footwear) and saying none of the old outfit remains is what makes it swap the whole outfit.
# Shorter wording kept the cut of Picture 1's top, or dropped the trousers.
OUTFIT_EDIT_PROMPT = (
    "Edit <Picture 1>: change only the clothes of the person in <Picture 1>. Keep that person exactly: "
    "face, hair, skin, body shape and proportions, and keep the pose, framing, lighting and background "
    "of <Picture 1>. Replace the complete outfit of <Picture 1> (top, bottom, legwear, footwear and "
    "accessories) with the complete outfit worn in <Picture 2>: the same top, the same bottom, the same legwear and the same footwear, each "
    "with the same type, cut, length, fit, colors, patterns and materials. Nothing of the old outfit of "
    "<Picture 1> remains. Take only the clothes from <Picture 2>, never their face, hair or body."
)
OUTFIT_EDIT_DEFAULTS = {
    "prompt": OUTFIT_EDIT_PROMPT,
    "loras": [],
    "trigger_mode": "append",
    "writer": {"on": False, "model": "", "clip_type": "stable_diffusion", "system": ""},
    "sampler": "lcm",
    "scheduler": "simple",
    "steps": 6,
    "cfg": 1.0,
    "longest_side": 3840,
}


def outfit_edit_settings(raw) -> dict:
    """output.outfitEdit from the timeline merged over the defaults."""
    out = json.loads(json.dumps(OUTFIT_EDIT_DEFAULTS))
    if isinstance(raw, dict):
        for k, v in raw.items():
            if k == "writer" and isinstance(v, dict):
                out["writer"].update(v)
            elif v is not None:
                out[k] = v
    if not str(out.get("prompt") or "").strip():
        out["prompt"] = OUTFIT_EDIT_PROMPT
    return out


def _find_model_file(folder: str, hint: str) -> str | None:
    import folder_paths

    try:
        names = folder_paths.get_filename_list(folder)
    except Exception:
        return None
    hits = [n for n in names if hint in n.replace("\\", "/").lower()]
    return sorted(hits, key=len)[0] if hits else None


def _image_key(settings: dict, *images) -> str:
    import hashlib

    h = hashlib.sha1()
    for img in images:
        small = img[:1, ::8, ::8, :3].detach().float().cpu().contiguous()
        h.update(str(tuple(img.shape)).encode())
        h.update(small.numpy().tobytes())
    h.update(json.dumps(settings, sort_keys=True).encode())
    return h.hexdigest()[:20]


def _picture_tags(text: str) -> str:
    """Prompt Studio style <image1> / <image 1> tags -> <Picture 1>."""
    return re.sub(r"<\s*image\s*(\d+)\s*>", r"<Picture \1>", text, flags=re.IGNORECASE)


def _prompt_studio(model, clip, settings, character, outfit):
    """Run the Prompt Studio node exactly as the edit workflow does: LoRAs onto model + clip,
    prompt (rewritten by the writer when it is on). Returns (model, clip, prompt, note)."""
    import nodes

    state = {
        "prompt": str(settings.get("prompt") or ""),
        "loras": list(settings.get("loras") or []),
        "trigger_mode": settings.get("trigger_mode") or "append",
        "writer": dict(settings.get("writer") or {}),
        "history": False,
    }
    # Free the writer right after it has written, so the edit and the video model get the memory.
    state["writer"]["release"] = True
    cls = nodes.NODE_CLASS_MAPPINGS.get("PromptStudio")
    if cls is not None:
        res = cls().run(model=model, clip=clip, PromptStudioState=json.dumps(state),
                        image_1=character, image_2=outfit)
        result = res["result"] if isinstance(res, dict) else res
        model, clip, prompt = result[0], result[1], str(result[2])
        ui = (res.get("ui") or {}).get("prompt_studio", [{}])[0] if isinstance(res, dict) else {}
        bits = []
        if ui.get("loras"):
            bits.append("LoRA " + ", ".join(ui["loras"]))
        bits.append("prompt written by " + str(state["writer"].get("model") or "the writer")
                    if ui.get("generated") else "prompt as typed")
        # Writer output or typed text: <image1> style tags become the <Picture 1> the model reads.
        prompt = _picture_tags(prompt)
        return model, clip, prompt, "; ".join(bits)
    # Prompt Studio not installed: LoRAs still apply, the writer can't run.
    import comfy.sd
    import comfy.utils
    import folder_paths

    applied = []
    for item in state["loras"]:
        if not item.get("active", item.get("on", True)):
            continue
        path = folder_paths.get_full_path("loras", item.get("name", ""))
        if not path:
            continue
        w = comfy.utils.load_torch_file(path, safe_load=True)
        s = float(item.get("strength", 1.0))
        model, clip = comfy.sd.load_lora_for_models(model, clip, w, s, float(item.get("clip", s)))
        applied.append(item["name"])
    note = ("LoRA " + ", ".join(applied) + "; " if applied else "") + "prompt as typed"
    if state["writer"].get("on"):
        note += " (Prompt Studio not installed, writer skipped)"
    return model, clip, _picture_tags(state["prompt"]), note


def _longest_side_size(image, longest_side: int):
    """Canvas size like the workflow's Longest Side node (ratio keep, step 32)."""
    import nodes

    state = {"size": int(longest_side), "ratio": "keep", "step": 32, "anchor": "center",
             "allow_upscale": True, "resample": "auto"}
    cls = nodes.NODE_CLASS_MAPPINGS.get("PixaromaLongestSide")
    if cls is not None:
        try:
            res = cls().run(image, LongestSideState=json.dumps(state))
            result = res["result"] if isinstance(res, dict) else res
            return int(result[1]), int(result[2])
        except Exception as exc:
            log.warning("rv2v guide mode: Longest Side node failed (%s); computing the size here.", exc)
    h, w = int(image.shape[1]), int(image.shape[2])
    scale = float(longest_side) / float(max(w, h))
    return max(32, int(round(w * scale / 32)) * 32), max(32, int(round(h * scale / 32)) * 32)


def outfit_edit_character(clip, character, outfit, settings=None, seed: int = 0):
    """Re-dress ``character`` [1,H,W,3] in the clothes shown in ``outfit`` [1,H,W,3] with the
    MiniMax H3 Image edit model and ``settings`` (output.outfitEdit). Returns (image, note, key);
    (None, note, None) if it can't run. ``key`` names the files in the outfit_edit cache folder."""
    import os

    import comfy.model_management
    import folder_paths
    import nodes
    import numpy as np
    import torch
    from PIL import Image

    from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageConditioning

    settings = outfit_edit_settings(settings)
    if outfit is None:
        return None, "H3 Image edit skipped (no outfit picture)", None
    character = character[:1, :, :, :3]
    outfit = outfit[:1, :, :, :3]
    cache_dir = os.path.join(folder_paths.get_output_directory(), "minimax_seg_cache", "outfit_edit")
    key = _image_key(settings, character, outfit)
    cache_path = os.path.join(cache_dir, f"{key}.png")
    if os.path.isfile(cache_path):
        arr = np.asarray(Image.open(cache_path).convert("RGB")).astype(np.float32) / 255.0
        return torch.from_numpy(arr)[None], f"re-dressed with H3 Image edit (cached {key})", key

    unet_name = _find_model_file("diffusion_models", IMAGE_EDIT_UNET_HINT)
    vae_name = _find_model_file("vae", IMAGE_EDIT_VAE_HINT)
    if not unet_name or not vae_name:
        return None, "H3 Image edit skipped (minimax_h3_image model or VAE not found)", None
    if clip is None:
        return None, "H3 Image edit skipped (no text encoder)", None

    model = nodes.UNETLoader().load_unet(unet_name, "default")[0]
    vae = nodes.VAELoader().load_vae(vae_name)[0]
    try:
        model, edit_clip, prompt, studio_note = _prompt_studio(model, clip, settings, character, outfit)
        log.info("rv2v guide mode: outfit edit prompt: %s", prompt)
        width, height = _longest_side_size(character, int(settings.get("longest_side") or 0) or 3840)
        out = MiniMaxH3ImageConditioning.execute(
            clip=edit_clip, prompt=prompt, width=width, height=height, vae=vae,
            images={"image_1": character, "image_2": outfit},
        )
        args = out.args if hasattr(out, "args") else out
        positive, latent = args[0], args[1]
        negative = nodes.ConditioningZeroOut().zero_out(positive)[0]
        samples = nodes.common_ksampler(
            model, int(seed) & 0xFFFFFFFFFFFFFFFF, int(settings.get("steps") or 6),
            float(settings.get("cfg") or 1.0), str(settings.get("sampler") or "lcm"),
            str(settings.get("scheduler") or "simple"), positive, negative, latent, denoise=1.0,
        )[0]
        image = nodes.VAEDecode().decode(vae, samples)[0][:1].float().clamp(0.0, 1.0).cpu()
    finally:
        model = edit_clip = vae = None
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()

    os.makedirs(cache_dir, exist_ok=True)
    Image.fromarray((image[0].numpy() * 255.0).round().astype(np.uint8)).save(cache_path)
    Image.fromarray((outfit[0].float().clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)).save(
        os.path.join(cache_dir, f"{key}_picture2.png"))
    with open(os.path.join(cache_dir, f"{key}_prompt.txt"), "w", encoding="utf-8") as fh:
        fh.write(prompt)
    log.info("rv2v guide mode: character re-dressed with H3 Image edit -> %s", cache_path)
    return image, (f"re-dressed with H3 Image edit ({int(image.shape[2])}x{int(image.shape[1])}, "
                   f"{settings.get('sampler')} {settings.get('steps')} steps, {studio_note}, saved {key})"), key


OUTFIT_EDIT_SUBFOLDER = "minimax_seg_cache/outfit_edit"


def outfit_edit_info(key: str | None = None) -> dict | None:
    """The files of one outfit edit (``key``), or of the newest one when ``key`` is empty:
    view-able image refs plus the prompt that went to the model. None if there is none."""
    import os

    import folder_paths

    folder = os.path.join(folder_paths.get_output_directory(), *OUTFIT_EDIT_SUBFOLDER.split("/"))
    if key:
        key = re.sub(r"[^0-9a-f]", "", str(key).lower())[:40]
        if not key or not os.path.isfile(os.path.join(folder, f"{key}.png")):
            return None
    else:
        try:
            pngs = [f for f in os.listdir(folder) if re.fullmatch(r"[0-9a-f]{20}\.png", f)]
        except OSError:
            return None
        if not pngs:
            return None
        key = max(pngs, key=lambda f: os.path.getmtime(os.path.join(folder, f)))[:-4]
    ref = lambda name: {"filename": name, "subfolder": OUTFIT_EDIT_SUBFOLDER, "type": "output"}
    info = {"key": key, "image": ref(f"{key}.png"), "picture2": None, "prompt": "",
            "time": os.path.getmtime(os.path.join(folder, f"{key}.png"))}
    if os.path.isfile(os.path.join(folder, f"{key}_picture2.png")):
        info["picture2"] = ref(f"{key}_picture2.png")
    try:
        with open(os.path.join(folder, f"{key}_prompt.txt"), encoding="utf-8") as fh:
            info["prompt"] = fh.read()
    except OSError:
        pass
    return info


def _announce_outfit_edit(node_id, key: str) -> None:
    """Tell the Director UI that an outfit edit is ready (thumbnail + dialog show it)."""
    try:
        from server import PromptServer

        info = outfit_edit_info(key)
        srv = PromptServer.instance
        if srv and info:
            info["node_id"] = str(node_id) if node_id is not None else ""
            srv.send_sync("minimax_director_outfit_edit", info, srv.client_id)
    except Exception as exc:
        log.debug("outfit edit announce skipped: %s", exc)


def outfit_edit_for_plan(plan, clip, character, fallback_frames=None, node_id=None):
    """The re-dressed character for this run, built once and cached on the plan."""
    cached = getattr(plan, "_outfit_edit", None)
    if cached is not None:
        return cached
    outfit, outfit_note = outfit_reference_for_plan(plan, fallback_frames=fallback_frames)
    if outfit is None:
        result = (None, f"H3 Image edit skipped ({outfit_note})")
    else:
        try:
            img, note, key = outfit_edit_character(
                clip, character, outfit, settings=getattr(plan, "outfit_edit", None),
                seed=getattr(plan, "sample_seed", 0) or 0,
            )
            result = (img, f"{note}; {outfit_note}")
            if key:
                _announce_outfit_edit(node_id, key)
                info = outfit_edit_info(key) or {}
                if info.get("prompt"):
                    result = (img, f"{result[1]}\n    edit prompt: {info['prompt']}")
        except Exception as exc:
            log.exception("rv2v guide mode: H3 Image edit failed")
            result = (None, f"H3 Image edit failed ({exc.__class__.__name__}: {exc})")
    try:
        plan._outfit_edit = result
    except Exception:
        pass
    return result


def outfit_reference_for_plan(plan, fallback_frames=None):
    """Picture 2 for the whole run: the first frame of the selected segment (the first one
    in the run selection, or segment 1 when everything runs), like the single video frame
    in the Image Edit workflow. Built once per run and cached on the plan. Falls back to
    the first frame of ``fallback_frames`` (this segment's clip) if it can't be read.
    Returns (image or None, note)."""
    cached = getattr(plan, "_outfit_reference", None)
    if cached is not None:
        return cached
    frame = None
    where = ""
    try:
        from ..lib.video_io import load_timeline_segment

        segs = sorted(getattr(plan, "segments", None) or [], key=lambda s: int(s.start_frame))
        run = getattr(plan, "run_indices", None)
        picked = [s for s in segs if run is None or s.index in run] or segs
        if picked:
            seg = picked[0]
            start = int(seg.start_frame)
            fr = load_timeline_segment(plan.raw, start, start + 1)
            if fr is not None and int(getattr(fr, "shape", [0])[0]) > 0:
                frame = fr[:1]
                where = f"first frame of segment {int(seg.index) + 1} (timeline frame {start + 1})"
    except Exception as exc:  # unreadable source: use this segment's own clip
        log.warning("rv2v guide mode: could not read the selected segment for the outfit picture (%s).", exc)
        frame = None
    if frame is None and fallback_frames is not None and int(fallback_frames.shape[0]) > 0:
        frame = fallback_frames[:1]
        where = "first frame of this segment"
    img, note = outfit_reference_from_frame(frame)
    if img is not None:
        note = f"Picture 2 = {where}: {note}"
    result = (img, note)
    try:
        plan._outfit_reference = result
    except Exception:
        pass
    return result


def outfit_reference_from_frame(frame):
    """The frame as it is, like the workflow's video frame. Returns (image [1,H,W,3] or None, note)."""
    if frame is None:
        return None, "no source frame for the outfit picture"
    img = frame[:1, :, :, :3].float()
    if float(img.detach().max()) > 1.5:
        img = img / 255.0
    return img.clamp(0.0, 1.0), f"{int(img.shape[2])}x{int(img.shape[1])}, as is"

# ── Head swap: fill "Facial details of <Subject 1>:" like the official Head Swap workflow ──
# That workflow describes the head picture with Qwen3-VL-4B (TextGenerate, instruction below)
# and puts the description on the empty line under "Facial details of <Subject 1>:". When the
# line is empty in the Director's head-swap prompt, the Director does the same; text already
# written there is kept. The description is cached per picture on disk.
FACE_DETAILS_MODEL_HINT = "qwen3-vl-4b"
FACE_DETAILS_CLIP_TYPE = "ltxv"  # as in the official workflow's CLIPLoader
FACE_DETAILS_INSTRUCTION = (
    'Describe this face in a short comma-separated attribute list, in exactly this style: '
    '"Male, oval face shape, average-sized head with strong jawline, light brown skin, dark eyes, '
    'black tousled hair, silver hoop earring." Cover, in order: gender, head/face shape and proportions '
    '(e.g. oval/round/square/heart-shaped, narrow/wide, jaw structure, whether the head reads as '
    'small/average/large relative to the shoulders), skin tone, eye color, hair color and style, and any '
    'distinctive features (facial hair, jewelry, makeup, glasses, etc.). Only output the description, '
    'nothing else.'
)
_FACE_SLOT_RE = re.compile(r"(Facial details of <Subject 1>:[ \t]*\n)(\s*)(?=<Subject 2>)")


def head_swap_face_slot_empty(prompt: str | None) -> bool:
    m = _FACE_SLOT_RE.search(prompt or "")
    return bool(m) and not m.group(2).strip()


def fill_head_swap_face_details(prompt: str, details: str) -> str:
    """Put ``details`` on the face-details line, laid out like the official workflow."""
    details = " ".join(str(details or "").split())
    if not details:
        return prompt
    return _FACE_SLOT_RE.sub(lambda m: m.group(1) + details + "\n\n", prompt, count=1)


def describe_head_picture(picture) -> tuple[str | None, str]:
    """Qwen3-VL-4B description of ``picture`` [1,H,W,3]. Returns (text or None, note)."""
    import os

    import comfy.model_management
    import folder_paths
    import nodes

    cache_dir = os.path.join(folder_paths.get_output_directory(), "minimax_seg_cache", "face_details")
    key = _image_key({"instruction": FACE_DETAILS_INSTRUCTION}, picture[:1, :, :, :3])
    cache_path = os.path.join(cache_dir, f"{key}.txt")
    if os.path.isfile(cache_path):
        with open(cache_path, encoding="utf-8") as fh:
            text = fh.read().strip()
        if text:
            return text, f"face details (cached {key})"
    clip_name = _find_model_file("text_encoders", FACE_DETAILS_MODEL_HINT)
    if not clip_name:
        return None, "face details skipped (Qwen3-VL-4B not found in models/text_encoders)"
    from comfy_extras.nodes_textgen import TextGenerate

    clip = nodes.CLIPLoader().load_clip(clip_name, FACE_DETAILS_CLIP_TYPE)[0]
    try:
        out = TextGenerate.execute(
            clip=clip, prompt=FACE_DETAILS_INSTRUCTION, max_length=512,
            sampling_mode={"sampling_mode": "on", "temperature": 0.7, "top_k": 64, "top_p": 0.95,
                           "min_p": 0.05, "repetition_penalty": 1.05, "seed": 0, "presence_penalty": 0.0},
            image=picture[:1, :, :, :3], thinking=True, use_default_template=True,
        )
        args = out.args if hasattr(out, "args") else out
        text = " ".join(str(args[0] or "").split())
    finally:
        clip = None
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()
    if not text:
        return None, "face details skipped (Qwen3-VL-4B returned nothing)"
    os.makedirs(cache_dir, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as fh:
        fh.write(text)
    log.info("head swap: face details from %s: %s", clip_name, text)
    return text, f"face details by {os.path.basename(clip_name)}"


def face_details_for_plan(plan, picture) -> tuple[str | None, str]:
    """Face details for this run's head picture, made once per run."""
    cached = getattr(plan, "_face_details", None)
    if cached is not None:
        return cached
    try:
        result = describe_head_picture(picture)
    except Exception as exc:
        log.exception("head swap: face details failed")
        result = (None, f"face details failed ({exc.__class__.__name__}: {exc})")
    try:
        plan._face_details = result
    except Exception:
        pass
    return result


# Official MiniMax H3 Head Swap LoRA prompt (minimax_h3_head_swap_v1.0_r32), copied from the
# author's workflow. It keeps the literal <Video 1> text: unlike body_swap, this LoRA was trained
# with that wording while the source still goes in as a guide latent. The empty line after
# "Facial details of <Subject 1>:" is where a short face description goes.
HEAD_SWAP_PROMPT = "head_swap:\n\nsubject_definitions:\n\n<Subject 1> is the reference head identity from <Picture 1>, including the complete head, facial identity, facial structure, head shape, hairstyle, hairline, skin appearance, proportions, and all distinctive visual features.\n\nFacial details of <Subject 1>:\n\n\n<Subject 2> is the original person in <Video 1>, whose body, neck, clothing, pose, physical proportions below the head, actions, motion, timing, and interaction with the environment must remain unchanged.\n\n<Video 1> is the source video for the target video edit, providing the original body performance, motion, camera movement, framing, timing, lighting, environment, scene composition, and temporal structure.\n\nsummary:\n\n[video editing + reference generation]\n\nThe target video is an edited version of <Video 1>. Replace only the entire head of <Subject 2> with the reference head identity defined by <Subject 1> from <Picture 1>. Preserve the source video's body, clothing, performance, motion, camera behavior, environment, lighting, timing, and composition.\n\nretention_analysis:\n\n<Subject 1> (appears throughout the target video): attribute_transfer - the complete head identity from <Picture 1>, including facial identity, facial structure, hairstyle, head shape, proportions, skin appearance, and distinctive features, is transferred consistently onto the body of <Subject 2>.\n\n<Subject 2> (appears throughout the target video): partially_preserved - the original body, neck position, clothing, pose, motion, gestures, actions, and physical performance are preserved, while only the original head is replaced.\n\n<Video 1> (entire target timeline): partially_preserved - the original video timing, body motion, camera movement, framing, lighting, background, environment, scene composition, and temporal structure are preserved; only the subject's head appearance is modified.\n\ndetailed_description:\n\nPreserve <Video 1> as the complete temporal and compositional foundation of the target video. <Subject 2> retains the exact original body, clothing, pose, body proportions, movement, gestures, actions, speed, timing, and interaction with the environment.\n\nReplace only the entire original head of <Subject 2> with <Subject 1>, the reference head identity from <Picture 1>. Preserve the complete recognizable identity of <Subject 1>, including facial structure, skull and head shape, hairstyle, hairline, skin appearance, facial proportions, eyes, eyebrows, nose, mouth, jawline, ears, and distinctive identifying features.\n\nThe transferred head follows the original head motion and performance of <Subject 2> throughout <Video 1>, including head rotation, tilt, pitch, yaw, natural translation, facial orientation, gaze direction, and perspective changes. Maintain anatomically correct head scale and a seamless connection between the transferred head and the original neck.\n\nPreserve the lighting conditions of <Video 1> on the transferred head. The head naturally responds to changes in illumination, shadows, highlights, color temperature, exposure, depth of field, motion blur, occlusion, camera angle, and perspective while continuously maintaining the identity established by <Picture 1>.\n\nMaintain strong temporal consistency across every frame. The identity, facial geometry, hairstyle, head size, skin appearance, and distinguishing features of <Subject 1> remain stable during motion and viewpoint changes. Prevent identity drift, facial morphing, hairstyle changes, head-size fluctuations, geometry instability, texture crawling, temporal flickering, frame-to-frame inconsistency, or sudden changes in facial appearance.\n\nDo not alter the body, clothing, hands, pose, gestures, action, background, objects, environment, camera trajectory, framing, lens behavior, scene timing, or composition inherited from <Video 1>. The final result should appear as though <Subject 1>'s head naturally belonged to <Subject 2>'s body during the original recorded performance.\n\noverall_soundscape:\n\nPreserve the original audiovisual timing and visible action structure of <Video 1>. No visual modifications are made outside the head replacement.\n\nnon_diegetic_music:\nN/A"


# The app's untouched default text; the app sends only APP_SWAP_PROMPT for it.
APP_DEFAULT_TEXT = (
    "Replace the person in @video1 with the character in @image1. Keep the reference character's face, "
    "hair and clothing. Follow the source performance's pose, gaze, expression and movement. Preserve the "
    "scene, the camera and the background."
)


# The default sentence the node shows while "Change clothes" is off (kept in sync by the UI).
KEEP_CLOTHES_DEFAULT_TEXT = (
    "Replace the person in <Video 1> with the character in <Picture 1>. Keep the reference character's face "
    "and hair, and keep the clothing from <Video 1>. Follow the source performance's pose, gaze, expression "
    "and movement. Preserve the scene, the camera and the background."
)


def _app_tags(text: str) -> str:
    """The app's tag rewrite: @videoN / <Video N> -> "the guide video", @imageN -> <Picture N>."""
    import re

    text = re.sub(r"@video\d+|<\s*video\s*\d+\s*>", "the guide video", text, flags=re.IGNORECASE)
    return re.sub(r"@image(\d+)", r"<Picture \1>", text, flags=re.IGNORECASE)


def resolve_guide_prompt(prompt: str | None, change_clothes: bool = True) -> tuple[str, str]:
    """No hidden prompt: the prompt box is sent as written. Only the tags are rewritten,
    because in guide mode there is no <Video 1> input: @videoN / <Video N> become
    "the guide video" and @imageN becomes <Picture N>. The node fills the box with the
    full swap prompt (APP_SWAP_PROMPT / KEEP_CLOTHES_PROMPT) when Source as guide is
    ticked, and "Change clothes" switches that visible text. ``change_clothes`` is kept
    for the call signature only."""
    del change_clothes
    text = (prompt or "").strip()
    if is_head_swap_prompt(text):
        # Head Swap LoRA: trained with the literal <Video 1> wording; send untouched.
        return text, "prompt: head_swap, as written in the prompt box"
    return _app_tags(text), "prompt: as written in the prompt box (tags converted for guide mode)"


def is_head_swap_prompt(prompt: str | None) -> bool:
    return (prompt or "").lstrip().lower().startswith("head_swap:")


def is_rv2v_guide_segment(plan, seg) -> bool:
    return getattr(seg, "task_key", "") == "rv2v" and bool(getattr(plan, "source_as_guide", False))


def _guide_clip_length(n: int) -> int:
    """Largest valid H3 guide clip length (17k+5) that fits in n frames; 1 below 5."""
    n = int(n)
    if n < 5:
        return 1
    while n % 17 != 5:
        n -= 1
    return n


def _latent_frame_count(latent: dict) -> tuple[int, int, int]:
    from comfy.ldm.minimax.model import FRAME_PER_TOKEN

    samples = latent["samples"]
    if not getattr(samples, "is_nested", False) or len(samples.tensors) != 2:
        raise ValueError("rv2v guide mode expects a MiniMax H3 AV latent.")
    video = samples.tensors[0]
    frame_count = sum(FRAME_PER_TOKEN[k % 5] for k in range(video.shape[2]))
    return frame_count, int(video.shape[3]) * 16, int(video.shape[4]) * 16


def apply_source_guide(positive, latent: dict, vae, frames):
    """Anchor ``frames`` [N,H,W,C] at frame 0 of ``latent``. Returns (positive, guide_frames)."""
    import comfy.utils
    import node_helpers

    if frames is None or int(frames.shape[0]) <= 0:
        raise ValueError("rv2v guide mode: this segment has no source frames.")
    import torch

    frame_count, height, width = _latent_frame_count(latent)
    # Cover the whole sampled length: the segment's source clip can be shorter than the
    # model's 17k+5 frame grid, so pad with the last frame instead of leaving the tail
    # (including the last exported frames) without a guide.
    if int(frames.shape[0]) < frame_count:
        pad = frames[-1:].repeat(frame_count - int(frames.shape[0]), 1, 1, 1)
        frames = torch.cat([frames, pad], dim=0)
    n = _guide_clip_length(min(int(frames.shape[0]), frame_count))
    clip = frames[:n, :, :, :3]
    if float(clip.detach().max()) > 1.5:
        clip = clip / 255.0
    if int(clip.shape[1]) != height or int(clip.shape[2]) != width:
        samples = clip.movedim(-1, 1)
        samples = comfy.utils.common_upscale(samples, width, height, "lanczos", "center")
        clip = samples.movedim(1, -1)
    guide_latent = vae.encode(clip)

    keyframes = list(positive[0][1].get("minimax_keyframes", []) or [])
    # Marked so a later pass (Refine upscale) can swap it for a guide at its own size.
    keyframes.append({"resolved_frame_index": 0, "latent": guide_latent, "director_source_guide": True})
    positive = node_helpers.conditioning_set_values(positive, {"minimax_keyframes": keyframes})
    log.info(
        "rv2v guide mode: source clip anchored as guide latent (%d of %d frames, %dx%d).",
        n, frame_count, width, height,
    )
    return positive, n


def reanchor_source_guide(positive, latent: dict, vae, frames):
    """Replace the guide-mode source keyframe with one encoded at ``latent``'s size.

    Refine upscale only stretches the first-pass guide latent to the new canvas; the
    Head Swap workflow re-adds the source video as a guide at the upscaled size
    instead. Returns (positive, frames anchored); 0 when ``positive`` had no
    guide-mode keyframe (nothing to do)."""
    import node_helpers

    if frames is None or not positive:
        return positive, 0
    kfs = list(positive[0][1].get("minimax_keyframes", []) or [])
    kept = [kf for kf in kfs if not (isinstance(kf, dict) and kf.get("director_source_guide"))]
    if len(kept) == len(kfs):
        return positive, 0
    positive = node_helpers.conditioning_set_values(positive, {"minimax_keyframes": kept})
    return apply_source_guide(positive, latent, vae, frames)
