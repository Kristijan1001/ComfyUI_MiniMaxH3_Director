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


def crop_to_head(img):
    """Keep-clothes mode: crop a character picture [1,H,W,3] to head and shoulders, so its own
    outfit is not in any reference and the swap LoRA takes the clothing from the outfit
    picture instead. Uses the largest detected face. Returns (image, note)."""
    try:
        from .face_refine.track import _to_bgr_u8, load_detector

        detector = load_detector(FACE_DETECTOR)
    except Exception as exc:
        log.warning("rv2v guide mode: face detector unavailable (%s); character picture not cropped.", exc)
        return img, "not cropped (face detector unavailable)"
    res = detector.predict(_to_bgr_u8(img[0]), conf=0.3, verbose=False)[0]
    boxes = res.boxes.xyxy.tolist() if len(res.boxes) else []
    if not boxes:
        return img, "not cropped (no face found)"
    x0, y0, x1, y1 = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    bw, bh = x1 - x0, y1 - y0
    h, w = int(img.shape[1]), int(img.shape[2])
    xa, xb = max(0, int(x0 - 0.9 * bw)), min(w, int(x1 + 0.9 * bw))
    ya, yb = max(0, int(y0 - 0.8 * bh)), min(h, int(y1 + 0.45 * bh))  # stop at the neck: no clothing
    if xb - xa < 32 or yb - ya < 32:
        return img, "not cropped (face too small)"
    return img[:, ya:yb, xa:xb, :].contiguous(), f"cropped to head and shoulders {xb - xa}x{yb - ya}"


def outfit_reference_for_plan(plan, fallback_frames=None):
    """One outfit picture for the whole run: the middle frame of the first timeline segment
    (even when only later segments run), so every segment gets the same outfit. Built once
    per run and cached on the plan. Falls back to ``fallback_frames`` if that frame can't be read."""
    cached = getattr(plan, "_outfit_reference", None)
    if cached is not None:
        return cached
    frames = None
    note_where = ""
    try:
        from ..lib.video_io import load_timeline_segment

        segs = sorted(getattr(plan, "segments", None) or [], key=lambda s: int(s.start_frame))
        if segs:
            first = segs[0]
            mid = int(first.start_frame) + max(0, (int(first.end_frame) - int(first.start_frame)) // 2)
            frames = load_timeline_segment(plan.raw, mid, mid + 1)
            note_where = f"timeline frame {mid} (middle of segment 1)"
    except Exception as exc:  # unreadable source: use this segment's own clip
        log.warning("rv2v guide mode: could not read segment 1 for the outfit picture (%s).", exc)
        frames = None
    if frames is None or int(getattr(frames, "shape", [0])[0]) <= 0:
        frames = fallback_frames
        note_where = "this segment (segment 1 unreadable)"
    img, note = outfit_reference_from_clip(frames)
    if img is not None and note_where:
        note = note.split(": ", 1)[-1]
        note = f"outfit picture from {note_where}: {note}"
    result = (img, note)
    try:
        plan._outfit_reference = result
    except Exception:
        pass
    return result


def outfit_reference_from_clip(frames):
    """Middle frame of the segment's source clip, person cut out on grey (like the character
    picture) and the face greyed out, used as the outfit reference when Change clothes is
    off. Returns (image, note)."""
    if frames is None or int(frames.shape[0]) <= 0:
        return None, "no source frame for the outfit picture"
    mid = int(frames.shape[0]) // 2
    img, note = prepare_guide_ref(frames[mid:mid + 1], cutout=True)
    img, face_note = _blank_faces(img)
    return img, f"outfit picture from source frame {mid}: {note}, {face_note}"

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
