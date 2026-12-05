from __future__ import annotations

from typing import Any

import torch

from ..core.timeline import LATENT_TIMELINE_KEY
from ..core.audio_transition import TRANSITION_KEY


def _streams(value: dict[str, Any], label: str):
    samples = value.get("samples") if isinstance(value, dict) else None
    if not getattr(samples, "is_nested", False) or not callable(getattr(samples, "unbind", None)):
        raise ValueError(f"{label} must contain an H3 NestedTensor")
    streams = list(samples.unbind())
    if len(streams) != 2:
        raise ValueError(f"{label} must contain video + audio streams")
    return streams


def restore_protected_prefix(target_latent: dict[str, Any], sampled_latent: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Restore every mask==0 value after sampling and verify it exactly.

    H3 Direct AV uses zero in noise_mask for protected video/audio prefix. This
    guard makes that contract independent of sampler implementation details.
    """
    if not isinstance(target_latent, dict) or "noise_mask" not in target_latent:
        out = dict(sampled_latent)
        if LATENT_TIMELINE_KEY in target_latent:
            out[LATENT_TIMELINE_KEY] = target_latent[LATENT_TIMELINE_KEY]
        return out, "prefix guard: initial/unmasked scene; timeline propagated"

    masks = target_latent["noise_mask"]
    if not getattr(masks, "is_nested", False) or not callable(getattr(masks, "unbind", None)):
        raise ValueError("LongForge Native target noise_mask must be an H3 NestedTensor")
    mask_streams = list(masks.unbind())
    target_streams = _streams(target_latent, "target_latent")
    sampled_streams = _streams(sampled_latent, "sampled_latent")
    if len(mask_streams) != 2:
        raise ValueError("LongForge Native H3 noise mask must contain video + audio masks")

    restored = []
    protected_values = 0
    max_before = 0.0
    for target, sampled, mask in zip(target_streams, sampled_streams, mask_streams, strict=True):
        if tuple(target.shape) != tuple(sampled.shape):
            raise ValueError("LongForge Native sampler changed protected latent shape")
        m = mask.to(device=sampled.device)
        # Expand only when Core represents a broadcast mask with fewer channels.
        while m.ndim < sampled.ndim:
            m = m.unsqueeze(1)
        protected = m <= 0.0
        if protected.shape != sampled.shape:
            protected = protected.expand_as(sampled)
        target_work = target.to(device=sampled.device, dtype=sampled.dtype)
        if protected.any():
            diff = torch.abs(sampled[protected].float() - target_work[protected].float())
            if diff.numel():
                max_before = max(max_before, float(diff.max().item()))
            protected_values += int(protected.sum().item())
        result = torch.where(protected, target_work, sampled)
        if protected.any() and not torch.equal(result[protected], target_work[protected]):
            raise RuntimeError("LongForge Native protected prefix verification failed after restore")
        restored.append(result)

    import comfy.nested_tensor
    out = dict(sampled_latent)
    out["samples"] = comfy.nested_tensor.NestedTensor(tuple(restored))
    # The target is authoritative for both mask and absolute timeline.
    out["noise_mask"] = target_latent["noise_mask"]
    if LATENT_TIMELINE_KEY in target_latent:
        out[LATENT_TIMELINE_KEY] = target_latent[LATENT_TIMELINE_KEY]
    out.pop(TRANSITION_KEY, None)
    if TRANSITION_KEY in target_latent:
        out[TRANSITION_KEY] = dict(target_latent[TRANSITION_KEY])
    return out, f"prefix guard: restored+verified {protected_values:,} values; sampler max drift before restore={max_before:.3e}"
