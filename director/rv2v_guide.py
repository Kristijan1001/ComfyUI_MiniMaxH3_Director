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


def prepare_guide_ref(image):
    """Official Character Swap reference prep: cut the subject out, put it on grey, scale to 0.5 MP.

    Returns (image, note). Without the BiRefNet file the picture is only scaled.
    """
    import comfy.utils
    import torch

    img = image[..., :3]
    if img.ndim == 3:
        img = img.unsqueeze(0)
    img = img[:1].float()
    if float(img.detach().max()) > 1.5:
        img = img / 255.0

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


# "Change clothes" off: the same prompt with every clothing-from-<Picture 1> phrase turned
# into clothing-from-the-guide-video, so the swap keeps the source video's outfit.
KEEP_CLOTHES_PROMPT = (
    "body_swap: subject_definitions: <Subject 1> is the character shown in <Picture 1>, whose identity, face, "
    "head, hair or fur, skin, body shape and proportions define the character in the target video. "
    "The guide video provides the scene and the performance: its background, environment, lighting, camera, "
    "framing, clothing, body pose, hand and arm movement, head rotation, gaze direction, lip movement and facial "
    "expression, frame by frame; only the main subject of the guide video is replaced: its face, hair and body "
    "become <Subject 1>, and the clothing stays exactly as in the guide video.  summary: [video generation + "
    "reference] Replace the guide subject with <Subject 1>, keeping the scene, camera, clothing and the complete "
    "motion and performance of the guide video.  detailed_description: [Shot 1] <Subject 1> takes the exact place "
    "of the guide subject and moves with the same timing, body pose, gestures, head motion, gaze, speech and "
    "facial expressions, while keeping the complete identity from <Picture 1>: facial structure, hair or fur, skin "
    "and body shape stay stable in every frame. The clothing, background, lighting, colors and camera of the guide "
    "video are preserved. Prevent identity drift, texture crawling and flicker."
)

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
    """Same as the Character Swap app: built-in prompt, then your own text appended with
    the tags rewritten. The untouched default text and an empty prompt add nothing.
    ``change_clothes`` False swaps in the keep-the-video's-clothes version of the built-in prompt.
    A prompt that starts with "body_swap:" is used exactly as written."""
    text = (prompt or "").strip()
    if text.lower().startswith("body_swap:"):
        return text, "prompt: your body_swap prompt, as written"
    base = APP_SWAP_PROMPT if change_clothes else KEEP_CLOTHES_PROMPT
    clothes = "clothes from the picture" if change_clothes else "clothes kept from the video"
    # The default sentence (either clothing version, @ or <> tags) counts as default.
    norm = _app_tags(" ".join(text.split()))
    if not text or norm in (_app_tags(APP_DEFAULT_TEXT), _app_tags(KEEP_CLOTHES_DEFAULT_TEXT)):
        return base, f"prompt: built-in Character Swap prompt ({clothes})"
    return f"{base} {_app_tags(text)}", f"prompt: built-in Character Swap prompt ({clothes}) + your text"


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
    frame_count, height, width = _latent_frame_count(latent)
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
    keyframes.append({"resolved_frame_index": 0, "latent": guide_latent})
    positive = node_helpers.conditioning_set_values(positive, {"minimax_keyframes": keyframes})
    log.info(
        "rv2v guide mode: source clip anchored as guide latent (%d of %d frames, %dx%d).",
        n, frame_count, width, height,
    )
    return positive, n
