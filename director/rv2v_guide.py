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


FACE_DETECTOR = "face_yolov8m.pt"  # same detector FaceRefine uses (models/ultralytics/bbox)


def _blank_faces(img):
    """Grey out every detected face (plus hair above and chin below) in [1,H,W,3], so the
    outfit picture carries clothing only and no identity. Returns (image, note)."""
    try:
        from .face_refine.track import _to_bgr_u8, load_detector

        detector = load_detector(FACE_DETECTOR)
    except Exception as exc:  # missing ultralytics or model file
        log.warning("rv2v guide mode: face detector unavailable (%s); outfit picture keeps the face.", exc)
        return img, "face NOT removed (face detector unavailable)"
    res = detector.predict(_to_bgr_u8(img[0]), conf=0.3, verbose=False)[0]
    boxes = res.boxes.xyxy.tolist() if len(res.boxes) else []
    if not boxes:
        return img, "no face found to remove"
    out = img.clone()
    h, w = int(img.shape[1]), int(img.shape[2])
    for x0, y0, x1, y1 in boxes:
        bw, bh = x1 - x0, y1 - y0
        xa, xb = max(0, int(x0 - 0.3 * bw)), min(w, int(x1 + 0.3 * bw))
        ya, yb = max(0, int(y0 - 0.7 * bh)), min(h, int(y1 + 0.2 * bh))
        out[:, ya:yb, xa:xb, :] = REF_GREY
    return out, f"face removed ({len(boxes)})"


# ── Keep the video's clothes: pre-edit the character picture with MiniMax H3 Image ──
# The Character Swap LoRA copies the whole look of the character picture, clothes
# included. So when "Change clothes" is off, the character picture is first re-dressed
# with the MiniMax H3 Image edit model (Picture 1 = character, Pictures 2-4 = three frames
# of the video's first segment, cut out with the face greyed out, so a frame that only
# shows part of the outfit is covered by the others), and that edited picture becomes the character
# reference for the video swap. Settings follow the H3 Image edit workflow: 6 steps,
# euler + simple, CFG 1, negative = Conditioning Zero Out. The result is cached on disk
# per character + outfit picture, so it runs once, not every run.
IMAGE_EDIT_UNET_HINT = "minimax_h3_image_pruned"
IMAGE_EDIT_VAE_HINT = "minimax_h3_image_vae"
IMAGE_EDIT_STEPS = 6
OUTFIT_FRAMES = 3  # outfit pictures taken from segment 1, at 1/6, 1/2 and 5/6 of it
# Tested on the H3 Image edit model: naming every part of the outfit (top, bottom, legwear,
# footwear) and saying none of the old outfit remains is what makes it swap the whole outfit.
# Shorter wording kept the cut of Picture 1's top, or dropped the trousers.
OUTFIT_EDIT_PROMPT = (
    "Edit <Picture 1>: change only the clothes of the person in <Picture 1>. Keep that person exactly: "
    "face, hair, skin, body shape and proportions, and keep the pose, framing, lighting and background "
    "of <Picture 1>. Replace the complete outfit of <Picture 1> (top, bottom, legwear, footwear and "
    "accessories) with the complete outfit worn in {refs}{views}: the same top, the same bottom, the "
    "same legwear and the same footwear, each with the same type, cut, length, fit, colors, patterns "
    "and materials. Nothing of the old outfit of <Picture 1> remains. Take only the clothes from "
    "{refs}, never their face, hair or body."
)


def outfit_edit_prompt(outfit_count: int) -> str:
    """The edit prompt for Picture 1 plus ``outfit_count`` outfit pictures (Picture 2, 3, ...)."""
    n = max(1, int(outfit_count))
    tags = [f"<Picture {i}>" for i in range(2, n + 2)]
    if n == 1:
        refs, views = tags[0], ""
    else:
        refs = ", ".join(tags[:-1]) + " and " + tags[-1]
        views = " (the same outfit seen in different frames of one video)"
    return OUTFIT_EDIT_PROMPT.format(refs=refs, views=views)


def _find_model_file(folder: str, hint: str) -> str | None:
    import folder_paths

    try:
        names = folder_paths.get_filename_list(folder)
    except Exception:
        return None
    hits = [n for n in names if hint in n.replace("\\", "/").lower()]
    return sorted(hits, key=len)[0] if hits else None


def _image_key(prompt: str, *images) -> str:
    import hashlib

    h = hashlib.sha1()
    for img in images:
        small = img[:1, ::8, ::8, :3].detach().float().cpu().contiguous()
        h.update(str(tuple(img.shape)).encode())
        h.update(small.numpy().tobytes())
    h.update(prompt.encode())
    return h.hexdigest()[:20]


def outfit_edit_character(clip, character, outfits, seed: int = 0):
    """Re-dress ``character`` [1,H,W,3] in the clothes shown in ``outfits`` (one [1,H,W,3]
    picture or a list of them, the same outfit in several frames) with the MiniMax H3 Image
    edit model. Returns (image, note); (None, note) if it can't run."""
    import os

    import comfy.model_management
    import folder_paths
    import nodes
    import numpy as np
    import torch
    from PIL import Image

    from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageConditioning

    if not isinstance(outfits, (list, tuple)):
        outfits = [outfits]
    outfits = [o for o in outfits if o is not None]
    if not outfits:
        return None, "H3 Image edit skipped (no outfit picture)"
    prompt = outfit_edit_prompt(len(outfits))
    cache_dir = os.path.join(folder_paths.get_output_directory(), "minimax_seg_cache", "outfit_edit")
    key = _image_key(prompt, character, *outfits)
    cache_path = os.path.join(cache_dir, f"{key}.png")
    if os.path.isfile(cache_path):
        arr = np.asarray(Image.open(cache_path).convert("RGB")).astype(np.float32) / 255.0
        return torch.from_numpy(arr)[None], f"re-dressed with H3 Image edit (cached {key})"

    unet_name = _find_model_file("diffusion_models", IMAGE_EDIT_UNET_HINT)
    vae_name = _find_model_file("vae", IMAGE_EDIT_VAE_HINT)
    if not unet_name or not vae_name:
        return None, "H3 Image edit skipped (minimax_h3_image model or VAE not found)"
    if clip is None:
        return None, "H3 Image edit skipped (no text encoder)"

    model = nodes.UNETLoader().load_unet(unet_name, "default")[0]
    vae = nodes.VAELoader().load_vae(vae_name)[0]
    try:
        out = MiniMaxH3ImageConditioning.execute(
            clip=clip, prompt=prompt, width=0, height=0, vae=vae,
            images={"image_1": character[:1, :, :, :3],
                    **{f"image_{i}": o[:1, :, :, :3] for i, o in enumerate(outfits, 2)}},
        )
        args = out.args if hasattr(out, "args") else out
        positive, latent = args[0], args[1]
        negative = nodes.ConditioningZeroOut().zero_out(positive)[0]
        samples = nodes.common_ksampler(
            model, int(seed) & 0xFFFFFFFFFFFFFFFF, IMAGE_EDIT_STEPS, 1.0, "euler", "simple",
            positive, negative, latent, denoise=1.0,
        )[0]
        image = nodes.VAEDecode().decode(vae, samples)[0][:1].float().clamp(0.0, 1.0).cpu()
    finally:
        del model, vae
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()

    os.makedirs(cache_dir, exist_ok=True)
    Image.fromarray((image[0].numpy() * 255.0).round().astype(np.uint8)).save(cache_path)
    log.info("rv2v guide mode: character re-dressed with H3 Image edit -> %s", cache_path)
    return image, f"re-dressed with H3 Image edit ({int(image.shape[2])}x{int(image.shape[1])}, saved {key})"


def outfit_edit_for_plan(plan, clip, character, fallback_frames=None):
    """The re-dressed character for this run, built once and cached on the plan."""
    cached = getattr(plan, "_outfit_edit", None)
    if cached is not None:
        return cached
    outfits, outfit_note = outfit_reference_for_plan(plan, fallback_frames=fallback_frames)
    if not outfits:
        result = (None, f"H3 Image edit skipped ({outfit_note})")
    else:
        try:
            img, note = outfit_edit_character(clip, character, outfits, seed=getattr(plan, "sample_seed", 0) or 0)
            result = (img, f"{note}; {outfit_note}")
        except Exception as exc:
            log.exception("rv2v guide mode: H3 Image edit failed")
            result = (None, f"H3 Image edit failed ({exc.__class__.__name__}: {exc})")
    try:
        plan._outfit_edit = result
    except Exception:
        pass
    return result


def _outfit_frame_positions(count: int) -> list[int]:
    """OUTFIT_FRAMES indices spread over ``count`` frames: at 1/6, 1/2 and 5/6 for three."""
    if count <= 0:
        return []
    n = max(1, OUTFIT_FRAMES)
    picks = [min(count - 1, int(count * (2 * i + 1) / (2 * n))) for i in range(n)]
    return sorted(set(picks))


def outfit_reference_for_plan(plan, fallback_frames=None):
    """The outfit pictures for the whole run: OUTFIT_FRAMES frames spread over the first
    timeline segment (even when only later segments run), so every segment gets the same
    outfit, and a frame that shows only part of it (close-up, odd angle) is covered by the
    others. Built once per run and cached on the plan. Falls back to ``fallback_frames``
    (this segment's clip) if segment 1 can't be read. Returns (list of images or None, note)."""
    cached = getattr(plan, "_outfit_reference", None)
    if cached is not None:
        return cached
    frames = []
    where = []
    try:
        from ..lib.video_io import load_timeline_segment

        segs = sorted(getattr(plan, "segments", None) or [], key=lambda s: int(s.start_frame))
        if segs:
            first = segs[0]
            start = int(first.start_frame)
            for off in _outfit_frame_positions(max(1, int(first.end_frame) - start)):
                fr = load_timeline_segment(plan.raw, start + off, start + off + 1)
                if fr is not None and int(getattr(fr, "shape", [0])[0]) > 0:
                    frames.append(fr[:1])
                    where.append(str(start + off))
    except Exception as exc:  # unreadable source: use this segment's own clip
        log.warning("rv2v guide mode: could not read segment 1 for the outfit pictures (%s).", exc)
        frames, where = [], []
    if frames:
        note_where = f"timeline frames {', '.join(where)} (segment 1)"
    else:
        note_where = "this segment (segment 1 unreadable)"
        if fallback_frames is not None and int(fallback_frames.shape[0]) > 0:
            frames = [fallback_frames[i:i + 1] for i in _outfit_frame_positions(int(fallback_frames.shape[0]))]
    imgs, note = outfit_reference_from_frames(frames)
    if imgs:
        note = f"{len(imgs)} outfit pictures from {note_where}: {note}"
    result = (imgs or None, note)
    try:
        plan._outfit_reference = result
    except Exception:
        pass
    return result


def outfit_reference_from_frames(frames):
    """Each frame cut out on grey (like the character picture) with the face greyed out,
    used as the outfit pictures when Change clothes is off. Returns (list of images, note)."""
    if not frames:
        return [], "no source frame for the outfit picture"
    imgs, notes = [], []
    for fr in frames:
        img, note = prepare_guide_ref(fr[:1], cutout=True)
        img, face_note = _blank_faces(img)
        imgs.append(img)
        notes.append(face_note)
    return imgs, f"{note.split(',')[0]}, " + "; ".join(notes)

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
    keyframes.append({"resolved_frame_index": 0, "latent": guide_latent})
    positive = node_helpers.conditioning_set_values(positive, {"minimax_keyframes": keyframes})
    log.info(
        "rv2v guide mode: source clip anchored as guide latent (%d of %d frames, %dx%d).",
        n, frame_count, width, height,
    )
    return positive, n
