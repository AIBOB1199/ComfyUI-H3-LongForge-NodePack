"""Audio continuation settings and the saved soft-prefix contract.

Coordinates are absolute 40 Hz audio latent boundaries, never sampler steps.
No decoded PCM or source take is modified by this module.
"""
from __future__ import annotations

import math
from .timeline import audio_latent_boundary

TRANSITION_KEY = "longforge_audio_transition"
MODES = ("OFF", "HARD", "SOFT")
SOFT_STEPS = (4, 8)
VIDEO_FIELDS = ["pipeline", "width", "height", "frames", "overlap_frames", "continuity_mode",
                "audio_continuity", "audio_history_frames", "reference_policy", "ref_image_size",
                "last_frame_usage", "audio_soft_steps", "duration_mode", "new_seconds", "continuation_method",
                "geiru_drop", "sound_release"]
V80_VIDEO_FIELDS = VIDEO_FIELDS[:15]
V51_VIDEO_FIELDS = VIDEO_FIELDS[:12]
V37_VIDEO_FIELDS = VIDEO_FIELDS[:6] + ["preserve_audio"] + VIDEO_FIELDS[7:11]
LEGACY_VIDEO_FIELDS = [k for k in V37_VIDEO_FIELDS if k != "continuity_mode"]


def normalize_settings(settings):
    out = dict(settings)
    mode = out.get("audio_continuity")
    if mode is None:
        legacy = out.get("preserve_audio", True)
        if type(legacy) is not bool:
            raise ValueError("Legacy preserve_audio must be true/false")
        mode = "HARD" if legacy else "OFF"
    if mode not in MODES:
        raise ValueError("Audio continuity must be OFF, HARD or SOFT")
    steps = out.get("audio_soft_steps", 4)
    if type(steps) is not int or steps not in SOFT_STEPS:
        raise ValueError("Soft audio transition must be 4 or 8 latent tokens (100/200 ms)")
    out.update(audio_continuity=mode, audio_soft_steps=steps, preserve_audio=mode != "OFF")
    out.setdefault("continuity_mode", "MANUAL")
    for key in ("geiru_drop", "sound_release"):
        if type(out.get(key, False)) is not bool:
            raise ValueError(f"{key} must be true/false")
    return out


def saved_video_settings(values, named=None):
    """Restore positional legacy/current settings without shifting other widgets."""
    fields = (VIDEO_FIELDS if len(values) >= len(V80_VIDEO_FIELDS) else
              V51_VIDEO_FIELDS if len(values) >= len(V51_VIDEO_FIELDS) else
              V37_VIDEO_FIELDS if len(values) >= len(V37_VIDEO_FIELDS) else LEGACY_VIDEO_FIELDS)
    saved = dict(zip(fields, values))
    saved.update(named or {})
    for key in ("geiru_drop", "sound_release"):
        saved.setdefault(key, False)
    return normalize_settings(saved)


def make_transition(start_frame, overlap_frames, soft_steps):
    first = audio_latent_boundary(start_frame)
    end = audio_latent_boundary(start_frame + overlap_frames)
    overlap = end - first
    if type(soft_steps) is not int or soft_steps not in SOFT_STEPS or soft_steps >= overlap:
        raise ValueError("Soft audio tail must leave a nonempty hard protected prefix; use a longer overlap")
    return {"schema": 1, "mode": "SOFT", "curve": "cosine_256",
            "hard_prefix_steps": overlap - soft_steps, "soft_steps": soft_steps,
            "soft_start_audio_step": end - soft_steps, "soft_end_audio_step": end}


def validate_transition(value, start_frame, overlap_frames, preserve_audio=True):
    if value is None:
        return None  # Legacy and HARD/OFF takes have no soft region.
    if not preserve_audio or not isinstance(value, dict):
        raise ValueError("Invalid saved audio transition")
    expected = make_transition(start_frame, overlap_frames, value.get("soft_steps"))
    # Reject unknown schemas, missing/extra coordinates and bools used as integers.
    if value != expected or any(type(value.get(k)) is not int for k in
                               ("schema", "hard_prefix_steps", "soft_steps",
                                "soft_start_audio_step", "soft_end_audio_step")):
        raise ValueError("Saved audio transition disagrees with the protected overlap/timeline")
    return dict(expected)


def ramp_values(steps):
    if steps not in SOFT_STEPS:
        raise ValueError("Unsupported soft audio width")
    # Endpoint 0 belongs to the hard core; endpoint 1 belongs to new audio.
    # Native H3 quantizes masks upward to the same 1/256 token grid.
    return [math.ceil((0.5 - 0.5 * math.cos(math.pi * i / (steps + 1))) * 256) / 256
            for i in range(1, steps + 1)]
