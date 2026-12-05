"""Optional adaptive selection of the protected MiniMax H3 AV prefix.

Manual overlap remains authoritative. AUTO modes inspect only the already
generated tail of the preceding native AV latent and select another valid
``5 + 17*k`` context length. They never resample, blend or rewrite the saved
latent and therefore preserve LongForge's absolute 24 fps / 40 Hz timeline.
"""
from __future__ import annotations

import math
from typing import Any

import torch

from .runtime.direct_core import (
    MIN_CONTEXT_FRAMES,
    _extract_h3_av_streams,
    pixel_frames_for_video_steps,
    video_steps_for_pixel_frames,
)
from .core.timeline import audio_latent_boundary, latent_timeline


MANUAL = "MANUAL"
AUTO_BALANCED = "AUTO BALANCED"
AUTO_SAFE = "AUTO SAFE"
MODES = (MANUAL, AUTO_BALANCED, AUTO_SAFE)
_POOLS = {
    AUTO_BALANCED: (5, 22, 39),
    AUTO_SAFE: (22, 39, 56),
}
_EPS = 1.0e-6
_MAX_FEATURES = 2048


def _valid_grid_values(limit: int) -> list[int]:
    """All valid context values strictly below ``limit``."""
    limit = int(limit)
    if limit <= MIN_CONTEXT_FRAMES:
        return []
    return list(range(MIN_CONTEXT_FRAMES, limit, 17))


def candidates(mode: str, available_frames: int, target_frames: int) -> list[int]:
    """Return the requested AUTO pool clipped to source and target limits."""
    mode = str(mode or MANUAL).upper()
    if mode not in _POOLS:
        raise ValueError(f"Unknown continuity mode: {mode}")
    limit = min(int(available_frames) + 1, int(target_frames))
    grid = _valid_grid_values(limit)
    if not grid:
        raise ValueError(
            "AUTO continuity needs at least 5 source frames and a target longer than 5 frames"
        )
    selected = [value for value in _POOLS[mode] if value in grid]
    if not selected:
        selected = [grid[-1]]
    while len(selected) < min(3, len(grid)):
        lower = [value for value in grid if value < selected[0]]
        if not lower:
            break
        selected.insert(0, lower[-1])
    return selected


def probe_frames(mode: str, available_frames: int, target_frames: int, manual_frames: int) -> int:
    """Frames that must be loaded before a continuity decision is made."""
    mode = str(mode or MANUAL).upper()
    if mode == MANUAL:
        return int(manual_frames)
    return max(candidates(mode, available_frames, target_frames))


def _bounded_time_features(value: torch.Tensor, time_axis: int) -> torch.Tensor:
    """Return a small CPU [time, features] view without copying a full latent."""
    moved = value.detach().movedim(time_axis, 0)
    matrix = moved.reshape(moved.shape[0], -1)
    stride = max(1, math.ceil(matrix.shape[1] / _MAX_FEATURES))
    return matrix[:, ::stride].to(device="cpu", dtype=torch.float32)


def _activity(value: torch.Tensor, time_axis: int) -> dict[str, float | int]:
    features = _bounded_time_features(value, time_axis)
    if features.shape[0] < 3:
        return {"steps": int(features.shape[0]), "baseline": 0.0, "tail": 0.0,
                "tail_ratio": 1.0, "spike_ratio": 1.0}
    previous = features[:-1]
    current = features[1:]
    denominator = previous.abs().mean(dim=1).clamp_min(_EPS)
    delta = (current - previous).abs().mean(dim=1) / denominator
    finite = delta[torch.isfinite(delta)]
    if finite.numel() == 0:
        return {"steps": int(features.shape[0]), "baseline": 0.0, "tail": 0.0,
                "tail_ratio": 1.0, "spike_ratio": 1.0}
    baseline = float(torch.median(finite))
    tail_count = min(max(2, int(math.ceil(finite.numel() * 0.25))), int(finite.numel()))
    tail_values = finite[-tail_count:]
    tail = float(torch.median(tail_values))
    spike = float(torch.max(tail_values))
    scale = max(baseline, _EPS)
    return {
        "steps": int(features.shape[0]),
        "baseline": round(baseline, 6),
        "tail": round(tail, 6),
        "tail_ratio": round(tail / scale, 4),
        "spike_ratio": round(spike / scale, 4),
    }


def _risk(video: dict[str, Any], audio: dict[str, Any] | None) -> tuple[str, float]:
    ratios = [float(video["tail_ratio"])]
    spikes = [float(video["spike_ratio"])]
    if audio is not None:
        ratios.append(float(audio["tail_ratio"]))
        spikes.append(float(audio["spike_ratio"]))
    ratio, spike = max(ratios), max(spikes)
    score = max(ratio, 0.65 * spike)
    enough = int(video["steps"]) >= 5 and (audio is None or int(audio["steps"]) >= 5)
    if not enough:
        return "MEDIUM", round(score, 4)
    if ratio >= 1.35 or spike >= 2.20:
        return "HIGH", round(score, 4)
    if ratio <= 0.82 and spike <= 1.45:
        return "LOW", round(score, 4)
    return "MEDIUM", round(score, 4)


def choose_overlap(
    source_latent: dict[str, Any],
    target_frames: int,
    mode: str,
    preserve_audio: bool,
    max_context_frames: int | None = None,
    audio_soft_steps: int | None = None,
) -> dict[str, Any]:
    """Choose and explain an AUTO overlap from an already loaded source tail."""
    mode = str(mode or MANUAL).upper()
    if mode not in _POOLS:
        raise ValueError(f"Unknown continuity mode: {mode}")
    video, audio = _extract_h3_av_streams(source_latent, "continuity source")
    source_frames = pixel_frames_for_video_steps(video.shape[2])
    available = source_frames
    if max_context_frames is not None:
        available = min(available, int(max_context_frames))
    pool = candidates(mode, available, int(target_frames))
    if audio_soft_steps is not None:
        timeline = latent_timeline(source_latent, source_frames)
        pool = [frames for frames in pool if audio_latent_boundary(timeline.end_frame) -
                audio_latent_boundary(timeline.end_frame-frames) > audio_soft_steps]
        if not pool:
            raise ValueError('AUTO continuity has no overlap with a hard core for this SOFT width. '
                             'Use a longer scene/source overlap or SOFT 100 ms.')
    if available < source_frames:
        video = video[:, :, -video_steps_for_pixel_frames(available):]
        timeline = latent_timeline(source_latent, source_frames)
        audio_steps = (
            audio_latent_boundary(timeline.end_frame)
            - audio_latent_boundary(timeline.end_frame - available)
        )
        audio = audio[..., -audio_steps:]
    video_metrics = _activity(video, 2)
    audio_metrics = _activity(audio, -1) if bool(preserve_audio) else None
    risk, score = _risk(video_metrics, audio_metrics)
    position = {"LOW": 0, "MEDIUM": len(pool) // 2, "HIGH": len(pool) - 1}[risk]
    selected = int(pool[min(position, len(pool) - 1)])
    return {
        "mode": mode,
        "selected_frames": selected,
        "candidates": list(pool),
        "risk": risk,
        "risk_score": score,
        "video": video_metrics,
        "audio": audio_metrics,
        "preserve_audio": bool(preserve_audio),
        "reason": (
            f"{risk.lower()} tail-change risk; selected {selected}F from "
            f"{', '.join(f'{value}F' for value in pool)}"
        ),
    }


def manual_report(frames: int, preserve_audio: bool) -> dict[str, Any]:
    return {
        "mode": MANUAL,
        "selected_frames": int(frames),
        "candidates": [int(frames)],
        "risk": "MANUAL",
        "risk_score": None,
        "video": None,
        "audio": None,
        "preserve_audio": bool(preserve_audio),
        "reason": f"manual protected context {int(frames)}F",
    }
