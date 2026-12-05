"""Bounded decoded-video seam selection for streaming export."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

VIDEO_AUTO_V2 = "AUTO V2 • conservative continuity guard (recommended)"
VIDEO_NATIVE = "NATIVE CUT • keep native overlap boundary"
VIDEO_HARD = "HARD CUT • explicit edit / no continuity repair"
VIDEO_SEAM_OPTIONS = (VIDEO_AUTO_V2, VIDEO_NATIVE, VIDEO_HARD)
MAX_REWIND = 3
TAIL_KEEP = MAX_REWIND + 2


def _small(frame: torch.Tensor) -> torch.Tensor:
    x = frame[..., :3].detach().to(device="cpu", dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
    if tuple(x.shape[-2:]) != (64, 64):
        x = F.interpolate(x, size=(64, 64), mode="bilinear", align_corners=False)
    return x.squeeze(0).permute(1, 2, 0)


def _score(previous: torch.Tensor, current: torch.Tensor, cut: int) -> float:
    if previous.shape[0] < 2 or cut < 0 or cut + 1 >= current.shape[0]:
        return float("inf")
    p0, p1, c0, c1 = _small(previous[-2]), _small(previous[-1]), _small(current[cut]), _small(current[cut+1])
    boundary = float(torch.mean(torch.abs(p1-c0)).item())
    pmotion = float(torch.mean(torch.abs(p1-p0)).item())
    cmotion = float(torch.mean(torch.abs(c1-c0)).item())
    return boundary + 0.20*abs(pmotion-cmotion)


def choose_stream_cut(previous_tail: torch.Tensor, current: torch.Tensor, context_frames: int, mode: str) -> tuple[int, int, dict[str, Any]]:
    """Return (trim_previous, cut_current, report) without changing duration.

    Rewind r means drop r frames from the buffered previous tail and expose the
    same r protected frames from the beginning of the current chunk. Thus the
    absolute frame count is invariant.
    """
    native = int(context_frames)
    if native < 0 or native >= int(current.shape[0]):
        raise ValueError("invalid LongForge Native video context cut")
    if mode not in VIDEO_SEAM_OPTIONS:
        raise ValueError(f"unknown LongForge Native video seam mode: {mode!r}")
    baseline = _score(previous_tail, current, native)
    if mode in {VIDEO_NATIVE, VIDEO_HARD}:
        return 0, native, {"mode": mode, "decision": "native", "native_score": baseline, "selected_score": baseline, "rewind": 0}
    best_r, best_score = 0, baseline
    for rewind in range(1, MAX_REWIND+1):
        cut = native-rewind
        if cut < 0 or int(previous_tail.shape[0]) <= rewind+1:
            continue
        score = _score(previous_tail[:-rewind], current, cut)
        if score < best_score:
            best_r, best_score = rewind, score
    improvement = baseline-best_score
    relative = improvement/max(baseline, 1e-9)
    if best_r and improvement >= 0.002 and relative >= 0.10:
        return best_r, native-best_r, {"mode": mode, "decision": "rewind", "native_score": baseline, "selected_score": best_score, "rewind": best_r}
    return 0, native, {"mode": mode, "decision": "native", "native_score": baseline, "selected_score": baseline, "rewind": 0}
