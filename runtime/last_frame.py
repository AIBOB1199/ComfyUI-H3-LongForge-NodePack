"""One decoded base-video image; audio retains its native hidden prefix.

The image is placed at the last hidden frame, immediately before new visible
video. Earlier hidden video is generated from noise and never exported.
"""
from __future__ import annotations
import hashlib
import re
import torch

HANDOVER_KEY = "longforge_video_handover"
METHOD = "LAST FRAME"


def decode_source(reference, video_vae, context_frames, cached=None):
    from .. import storage
    from ..export.media_io import _decode_video
    reusable = bool(cached and cached.get('source_sha256') == reference.get('sha256'))
    tensors, meta, verified_ref = storage.read_take(reference, streams=() if reusable else ("video",))
    timeline = meta["timeline"]
    count = int(timeline["end_frame"]) - int(timeline["start_frame"])
    if reusable:
        frame = cached['image']
    else:
        # One temporal latent token is not one RGB frame. Decode the sequence.
        video = storage.read_decode_video(reference,base=True) if (meta.get('provenance') or {}).get('continuation_cut') else tensors['video']
        # ALL PENDING with Preview off also crosses sampler → VAE inside one
        # node. A reused RGB handover skips this cleanup and decoding entirely.
        from .memory import dynamic_vram_enabled, prepare_decode, decode_with_oom_retry
        if dynamic_vram_enabled():
            prepare_decode()
        images = decode_with_oom_retry(lambda: _decode_video(video_vae, video, count, timeline["continuation_depth"] + 1))
        frame = images[-1:, ..., :3].to(dtype=torch.float32).clamp(0, 1).contiguous().clone()
    handover = {
        "schema": 1, "method": METHOD, "source_kind": "base video",
        "source_sha256": verified_ref["sha256"],
        "source_frame": int(timeline["end_frame"]) - 1,
        "guide_frame": int(context_frames) - 1,
        "width": int(frame.shape[2]), "height": int(frame.shape[1]),
        "frame_sha256": hashlib.sha256(frame.numpy().tobytes()).hexdigest(),
    }
    return frame, handover


def validate_handover(value, timeline, context, parent):
    if not isinstance(value, dict) or type(value.get("schema")) is not int or value.get("schema") != 1 or value.get("method") != METHOD:
        raise ValueError("Invalid LAST FRAME handover metadata")
    if not parent or value.get("source_sha256") != parent.get("sha256"):
        raise ValueError("LAST FRAME source does not match its saved parent")
    if value.get("source_kind") != "base video":
        raise ValueError("LAST FRAME requires a base-video source")
    expected = {"guide_frame": int(context) - 1,
                "source_frame": int(timeline["start_frame"]) + int(context) - 1}
    for key, expected_value in expected.items():
        if type(value.get(key)) is not int or value[key] != expected_value:
            raise ValueError(f"LAST FRAME {key} disagrees with its timeline")
    for key in ("width", "height"):
        if type(value.get(key)) is not int or value[key] < 32 or value[key] % 32:
            raise ValueError(f"Invalid LAST FRAME {key}")
    if not re.fullmatch(r"[0-9a-f]{64}", str(value.get("frame_sha256", ""))):
        raise ValueError("Invalid LAST FRAME image checksum")
    if int(context) < 5 or (int(context) - 5) % 17:
        raise ValueError("LAST FRAME hidden audio context must follow the H3 grid")
    return value


def is_last_frame(meta):
    value = meta.get("video_handover")
    requested = ((meta.get("provenance") or {}).get("video") or {}).get("continuation_method")
    if value is None:
        if requested == METHOD and meta.get("parent"):
            raise ValueError("Saved LAST FRAME scene is missing its handover metadata")
        return False
    if requested is not None and requested != METHOD:
        raise ValueError("Saved video method disagrees with LAST FRAME handover")
    validate_handover(value, meta["timeline"], meta.get("context_frames", 0), meta.get("parent"))
    return True
