"""Optional learned latent upscale and video-only H3 refinement.

The 3D upscaler architecture and normalization constants are adapted from
LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler (MIT, 2026). LongForge wraps
that video-only network without ever sending the H3 audio latent through it.
The base AV take remains authoritative for continuation; the returned tensor
is a delivery-only video latent used by previews and export.
"""
from __future__ import annotations

import gc
import math
import os
import re
import threading
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import folder_paths


MODEL_FOLDER = "latent_upscale_models"
MODEL_PLACEHOLDER = "SELECT A 3D UPSCALER MODEL"
VAE_DOWNSAMPLE = 16
MODEL_CACHE = {}
_MODEL_CACHE_LOCK = threading.RLock()

if (hasattr(folder_paths, "folder_names_and_paths")
        and MODEL_FOLDER not in folder_paths.folder_names_and_paths):
    folder_paths.add_model_folder_path(
        MODEL_FOLDER, os.path.join(folder_paths.models_dir, MODEL_FOLDER)
    )


LATENTS_MEAN = [
    0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
    -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
    -0.5376840829849243, -0.0464097298681736, 0.6657370328903198, 0.19690127670764923,
    -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
    -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
    -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264,
]
LATENTS_STD = [
    1.2223774194717407, 1.2767263650894165, 1.6831774711608887, 1.7549455165863037,
    1.5636216402053833, 2.194143533706665, 0.9653137922286987, 1.0569885969161987,
    0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
    0.7996809482574463, 0.44988900423049927, 0.7197399735450745, 0.6936293244361877,
    2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180145264,
    3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811523,
]


def model_choices():
    names = [name for name in folder_paths.get_filename_list(MODEL_FOLDER)
             if Path(name).suffix.lower() in (".safetensors", ".pth")]
    return [MODEL_PLACEHOLDER] + sorted(names)


def _norm(channels):
    if channels % 32:
        raise ValueError(f"Upscaler channels must be divisible by 32, got {channels}")
    return nn.GroupNorm(32, channels)


class ResBlockEmb3D(nn.Module):
    def __init__(self, channels, emb_channels=64, dropout=.1):
        super().__init__()
        self.in_layers = nn.Sequential(_norm(channels), nn.SiLU(), nn.Conv3d(channels, channels, 3, padding=1))
        self.emb_layers = nn.Sequential(nn.SiLU(), nn.Linear(emb_channels, 2 * channels))
        self.out_norm = _norm(channels)
        self.out_layers = nn.Sequential(nn.SiLU(), nn.Dropout(dropout), nn.Conv3d(channels, channels, 3, padding=1))

    def forward(self, value, embedding):
        hidden = self.in_layers(value)
        scale, shift = torch.chunk(self.emb_layers(embedding).to(hidden.dtype), 2, dim=1)
        while scale.ndim < hidden.ndim:
            scale, shift = scale[..., None], shift[..., None]
        hidden = self.out_norm(hidden) * (1 + scale) + shift
        return value + self.out_layers(hidden)


class TemporalConv(nn.Module):
    def __init__(self, channels, kernel=5):
        super().__init__()
        self.norm = _norm(channels)
        self.dwconv = nn.Conv3d(channels, channels, (kernel, 1, 1), padding=(kernel // 2, 0, 0), groups=channels)
        self.pwconv = nn.Conv3d(channels, channels, 1)

    def forward(self, value):
        return value + self.pwconv(self.dwconv(F.silu(self.norm(value))))


class LatentResizer3D(nn.Module):
    def __init__(self, in_channels=24, in_blocks=12, out_blocks=12, channels=512,
                 dropout=.1, temporal_every=2, temporal_kernel=5):
        super().__init__()
        self.conv_in = nn.Conv3d(in_channels, channels, 3, padding=1)
        self.embed = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64))
        self.in_blocks = self._blocks(in_blocks, channels, dropout, temporal_every, temporal_kernel)
        self.out_blocks = self._blocks(out_blocks, channels, dropout, temporal_every, temporal_kernel)
        self.norm_out = _norm(channels)
        self.conv_out = nn.Conv3d(channels, in_channels, 3, padding=1)

    @staticmethod
    def _blocks(count, channels, dropout, temporal_every, temporal_kernel):
        blocks = nn.ModuleList()
        for index in range(count):
            blocks.append(ResBlockEmb3D(channels, dropout=dropout))
            if temporal_every > 0 and index % temporal_every == 0:
                blocks.append(TemporalConv(channels, temporal_kernel))
        return blocks

    def _segment(self, value, scale, size):
        embedding = self.embed(torch.tensor([[scale - 1]], device=value.device, dtype=value.dtype))
        value = self.conv_in(value)
        for block in self.in_blocks:
            value = block(value, embedding.expand(value.shape[0], -1)) if isinstance(block, ResBlockEmb3D) else block(value)
        value = F.interpolate(value, size=size, mode="trilinear", align_corners=False)
        for block in self.out_blocks:
            value = block(value, embedding.expand(value.shape[0], -1)) if isinstance(block, ResBlockEmb3D) else block(value)
        return self.conv_out(F.silu(self.norm_out(value)))

    def forward(self, value, scale, height, width, temporal_chunking=True):
        temporal = int(value.shape[2])
        size = (temporal, int(height), int(width))
        if not temporal_chunking or temporal <= 32:
            return self._segment(value, scale, size)
        return self._slabbed(value, scale, size)

    @torch.no_grad()
    def _slabbed(self, value, scale, size):
        """Low-VRAM path with the same result as ``_segment``.

        Only the residual stream of the current stage is kept for the whole
        clip. Convolutions run on short temporal slabs with exact halos, and
        every GroupNorm uses statistics of the whole clip, so slab borders
        are invisible. A ResBlock's hidden activation is recomputed for its
        second convolution instead of being stored for the whole clip.
        """
        temporal = int(value.shape[2])
        embedding = self.embed(torch.tensor([[scale - 1]], device=value.device, dtype=value.dtype))
        embedding = embedding.expand(value.shape[0], -1)
        stream = torch.empty((value.shape[0], self.conv_in.out_channels) + tuple(value.shape[2:]),
                             device=value.device, dtype=value.dtype)
        for start, stop in _slab_ranges(temporal):
            stream[:, :, start:stop] = _run_range(self.conv_in, value, start, stop, 1)
        stream = self._slabbed_blocks(self.in_blocks, stream, embedding)
        resized = torch.empty(stream.shape[:2] + tuple(size), device=stream.device, dtype=stream.dtype)
        for start, stop in _slab_ranges(temporal):
            # The temporal size is unchanged, so trilinear interpolation never mixes time steps.
            resized[:, :, start:stop] = F.interpolate(stream[:, :, start:stop], size=(stop - start,) + tuple(size[1:]),
                                                      mode="trilinear", align_corners=False)
        del stream
        resized = self._slabbed_blocks(self.out_blocks, resized, embedding)
        statistics = _group_statistics(resized, self.norm_out)
        output = torch.empty((resized.shape[0], self.conv_out.out_channels) + tuple(resized.shape[2:]),
                             device=resized.device, dtype=resized.dtype)
        final = lambda part: self.conv_out(F.silu(_apply_group_norm(part, self.norm_out, statistics)))
        for start, stop in _slab_ranges(temporal):
            output[:, :, start:stop] = _run_range(final, resized, start, stop, 1)
        return output

    def _slabbed_blocks(self, blocks, stream, embedding):
        for block in blocks:
            if isinstance(block, ResBlockEmb3D):
                _slabbed_resblock(block, stream, embedding)
            else:
                _slabbed_temporal(block, stream)
        return stream


SLAB = 16  # latent steps computed at once by the low-VRAM upscaler path


def _slab_ranges(length):
    for start in range(0, length, SLAB):
        yield start, min(start + SLAB, length)


def _run_range(function, source, start, stop, halo):
    """``function`` applied to the whole clip, evaluated only for steps [start, stop).

    ``halo`` is the temporal reach of ``function`` on each side. Zero padding
    at the real clip ends is done by the convolutions themselves; interior
    slab ends are given real neighbours and their outputs are discarded.
    """
    low, high = max(start - halo, 0), min(stop + halo, int(source.shape[2]))
    return function(source[:, :, low:high])[:, :, start - low:stop - low]


def _statistics(parts, norm):
    """GroupNorm mean and inverse deviation over all ``parts`` (temporal slabs) together.

    Slabs are combined with Chan's parallel update in float32, which stays
    stable without a float64 device (MPS) and without a full-size copy.
    """
    count = 0
    mean = m2 = None
    for part in parts:
        part = part.float().reshape(int(part.shape[0]), norm.num_groups, -1)
        size = int(part.shape[-1])
        part_mean = part.mean(dim=-1)
        part_m2 = (part - part_mean.unsqueeze(-1)).square().sum(dim=-1)
        if mean is None:
            count, mean, m2 = size, part_mean, part_m2
            continue
        total = count + size
        delta = part_mean - mean
        mean = mean + delta * (size / total)
        m2 = m2 + part_m2 + delta.square() * (count * size / total)
        count = total
    return mean, torch.rsqrt(m2 / count + norm.eps)


def _group_statistics(value, norm):
    """Whole-clip GroupNorm statistics of ``value``, read slab by slab."""
    return _statistics((value[:, :, start:stop] for start, stop in _slab_ranges(int(value.shape[2]))), norm)


def _apply_group_norm(value, norm, statistics):
    mean, inverse = statistics
    batch, channels = int(value.shape[0]), int(value.shape[1])
    groups = norm.num_groups
    view = (batch, groups) + (1,) * (value.ndim - 1)
    hidden = value.float().reshape((batch, groups, channels // groups) + tuple(value.shape[2:]))
    hidden = ((hidden - mean.view(view)) * inverse.view(view)).reshape(value.shape)
    if norm.affine:
        shape = (1, channels) + (1,) * (value.ndim - 2)
        hidden = hidden * norm.weight.float().view(shape) + norm.bias.float().view(shape)
    return hidden.to(value.dtype)


def _commit(stream, pending):
    if pending is not None:
        start, stop, update = pending
        stream[:, :, start:stop] += update


def _slabbed_resblock(block, stream, embedding):
    """In-place ``stream = block(stream, embedding)`` on temporal slabs."""
    temporal = int(stream.shape[2])
    in_norm, in_activation, in_conv = block.in_layers
    in_statistics = _group_statistics(stream, in_norm)
    first = lambda part: in_conv(in_activation(_apply_group_norm(part, in_norm, in_statistics)))
    scale, shift = torch.chunk(block.emb_layers(embedding).to(stream.dtype), 2, dim=1)
    while scale.ndim < stream.ndim:
        scale, shift = scale[..., None], shift[..., None]
    # Pass 1: statistics of the hidden activation for the whole clip.
    hidden_statistics = _statistics((_run_range(first, stream, start, stop, 1)
                                     for start, stop in _slab_ranges(temporal)), block.out_norm)
    # Pass 2: recompute the hidden slab (with a one-step halo) and add the residual.
    # An update is committed only after the next slab has read the original values.
    pending = None
    for start, stop in _slab_ranges(temporal):
        hidden_start, hidden_stop = max(start - 1, 0), min(stop + 1, temporal)
        hidden = _run_range(first, stream, hidden_start, hidden_stop, 1)
        hidden = _apply_group_norm(hidden, block.out_norm, hidden_statistics) * (1 + scale) + shift
        update = block.out_layers(hidden)[:, :, start - hidden_start:stop - hidden_start]
        _commit(stream, pending)
        pending = (start, stop, update)
    _commit(stream, pending)


def _slabbed_temporal(block, stream):
    """In-place ``stream = block(stream)`` for a TemporalConv on temporal slabs."""
    statistics = _group_statistics(stream, block.norm)
    reach = int(block.dwconv.weight.shape[2]) // 2
    if reach >= SLAB // 2:
        raise ValueError(f"Upscaler temporal kernel {2 * reach + 1} is too long for {SLAB}-step slabs")
    branch = lambda part: block.pwconv(block.dwconv(F.silu(_apply_group_norm(part, block.norm, statistics))))
    pending = None
    for start, stop in _slab_ranges(int(stream.shape[2])):
        update = _run_range(branch, stream, start, stop, reach)
        _commit(stream, pending)
        pending = (start, stop, update)
    _commit(stream, pending)


def _load_state(path):
    if path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file
        state = load_file(str(path), device="cpu")
    else:
        try:
            state = torch.load(str(path), map_location="cpu", weights_only=True)
        except TypeError as exc:
            raise RuntimeError("Safe .pth loading needs a current PyTorch build. Use a compatible .safetensors checkpoint.") from exc
    if isinstance(state, dict) and isinstance(state.get("model"), dict):
        state = state["model"]
    if not isinstance(state, dict) or not state or not all(isinstance(k, str) and torch.is_tensor(v) for k, v in state.items()):
        raise ValueError("Upscaler checkpoint is not a tensor state_dict")
    if any(key.startswith("upscaler.") for key in state):
        state = {key.removeprefix("upscaler."): value for key, value in state.items() if key.startswith("upscaler.")}
    fp8 = getattr(torch, "float8_e4m3fn", None)
    return {key: (value.to(torch.float16) if fp8 is not None and value.dtype == fp8 else value)
            for key, value in state.items()}


def _architecture(state):
    weight = state.get("conv_in.weight")
    if weight is None or weight.ndim != 5:
        raise ValueError("Select a compatible 3D-conv H3 upscaler checkpoint, not the 2D checkpoint")
    if int(weight.shape[1]) != 24:
        raise ValueError(f"H3 upscaler must accept 24 channels, got {weight.shape[1]}")
    if any(".q.weight" in key or ".k.weight" in key or ".v.weight" in key for key in state):
        raise ValueError("Attention-based upscaler checkpoints are not supported by the stable LongForge HQ path")
    res_in = {int(match.group(1)) for key in state if (match := re.match(r"in_blocks\.(\d+)\.in_layers\.", key))}
    res_out = {int(match.group(1)) for key in state if (match := re.match(r"out_blocks\.(\d+)\.in_layers\.", key))}
    temporal = [value for key, value in state.items() if key.endswith("dwconv.weight")]
    return {
        "in_channels": int(weight.shape[1]), "channels": int(weight.shape[0]),
        "in_blocks": len(res_in), "out_blocks": len(res_out),
        "temporal_every": 2 if temporal else 0,
        "temporal_kernel": int(temporal[0].shape[2]) if temporal else 5,
    }


def _resolve_model(name, device, precision, memory_required=0):
    if not name or name == MODEL_PLACEHOLDER:
        raise ValueError("HQ Finish is enabled but no 3D latent upscaler model is selected")
    path = Path(folder_paths.get_full_path_or_raise(MODEL_FOLDER, name))
    stat = path.stat()
    identity = (str(path.resolve()).casefold(), stat.st_mtime_ns, stat.st_size, precision)
    with _MODEL_CACHE_LOCK:
        model = MODEL_CACHE.get(identity)
        if model is None:
            state = _load_state(path)
            model = LatentResizer3D(**_architecture(state))
            missing, unexpected = model.load_state_dict(state, strict=False)
            if missing or unexpected:
                raise ValueError(f"Upscaler checkpoint does not match its detected 3D architecture; missing={missing[:3]}, unexpected={unexpected[:3]}")
            model.eval().requires_grad_(False)
            MODEL_CACHE.clear()
            MODEL_CACHE[identity] = model
        dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[precision]
        if torch.device(device).type != 'cpu':
            import comfy.model_management as mm
            weights = sum(parameter.numel() for parameter in model.parameters()) * torch.empty((), dtype=dtype).element_size()
            mm.free_memory(weights + max(int(memory_required), mm.minimum_inference_memory()), device)
        try:
            return model.to(device=device, dtype=dtype, non_blocking=True), dtype
        except BaseException:
            model.to('cpu')
            raise


def target_geometry(settings, source_width, source_height):
    """Return (width, height, effective_scale, requested_scale).

    ``requested_scale`` is the widget value; ``effective_scale`` is the mean
    ratio of the 32-pixel-rounded delivery size. Saved HQ settings keep the
    requested value in ``scale`` so normalizing them again yields the same
    geometry (6.5 stored the effective value, which re-rounded to another size).
    """
    from .refmod_controls import integer
    for key in ('target_width', 'target_height'):
        integer(settings.get(key, 0), key, 0, 16384)
    custom_width, custom_height = int(settings.get("target_width", 0)), int(settings.get("target_height", 0))
    if bool(custom_width) != bool(custom_height):
        raise ValueError("HQ target width and height must both be 0 (use scale) or both be set")
    megapixels = settings.get("target_megapixels", 0.0)
    if type(megapixels) not in (int, float) or not math.isfinite(megapixels) or not 0 <= megapixels <= 16:
        raise ValueError("HQ target megapixels must be finite, from 0 (off) to 16")
    if custom_width:
        if custom_width % 32 or custom_height % 32:
            raise ValueError("HQ target width and height must be multiples of 32")
        width, height = custom_width, custom_height
        scale_x, scale_y = width / source_width, height / source_height
        if abs(scale_x - scale_y) > .03:
            raise ValueError("HQ target dimensions must preserve the source aspect ratio")
        scale = (scale_x + scale_y) / 2
        requested = scale
    elif megapixels:
        # Same sizing as MinimaxH3LatentUpscaler3D in 'megapixels' mode, align 32:
        # 1 MP = 1024*1024 px, aspect of the source, round to 32 then to 16.
        aspect = source_width / source_height
        h_target = (megapixels * 1024 * 1024 / aspect) ** 0.5
        w_target = h_target * aspect
        scale = requested = (w_target / source_width + h_target / source_height) / 2.0
        width = max(32, round(round(w_target / 32) * 32 / VAE_DOWNSAMPLE) * VAE_DOWNSAMPLE)
        height = max(32, round(round(h_target / 32) * 32 / VAE_DOWNSAMPLE) * VAE_DOWNSAMPLE)
    else:
        scale = settings.get('scale', 2.0)
        if type(scale) not in (int,float) or not math.isfinite(scale) or not 1 <= scale <= 4:
            raise ValueError('HQ scale must be finite and between 1 and 4')
        requested = scale = float(scale)
        width = max(32, round(source_width * scale / 32) * 32)
        height = max(32, round(source_height * scale / 32) * 32)
        scale = _effective_scale(width, height, source_width, source_height)
    if width < source_width or height < source_height:
        raise ValueError(
            f"HQ target dimensions cannot be smaller than the base video on either axis: "
            f"target {width}x{height}, base {source_width}x{source_height}. "
            "Increase the HQ target or set HQ Finish to OFF to generate without HQ."
        )
    if not 1.0 <= scale <= 4.0:
        raise ValueError(f"H3 upscaler supports effective scale 1.0–4.0, got {scale:.3f}")
    return int(width), int(height), float(scale), float(requested)


def _effective_scale(width, height, source_width, source_height):
    """The one formula for the scale a delivery size represents (6.5 stored it as ``scale``)."""
    return ((width / source_width) + (height / source_height)) / 2


def _saved_geometry(saved):
    """Delivery size a saved scene really used: (width, height) or None."""
    if str((saved or {}).get('mode', 'OFF')).upper() == 'OFF' or (saved or {}).get('target_width') or (saved or {}).get('target_megapixels'):
        return None
    width, height = saved.get('width'), saved.get('height')
    return (width, height) if type(width) is int and type(height) is int else None


SCALE_STEP = 0.05     # the HQ Finish Scale widget step


def requested_scale_for(geometry, source_width, source_height, hint):
    """A requested Scale whose normalization gives exactly ``geometry``.

    Prefers the widget grid (step 0.05) nearest to ``hint``; otherwise the
    middle of the interval of values that round to that size. None when no
    value in 1–4 gives it. Used for 6.5 records, which stored the effective
    scale: normalizing that value again can round to another size.
    """
    width, height = geometry
    source_width, source_height = int(source_width), int(source_height)

    def gives(value):
        try:
            return target_geometry({'scale': value}, source_width, source_height)[:2] == (width, height)
        except ValueError:
            return False

    steps = int(round(3 / SCALE_STEP))
    grid = sorted((round(1 + SCALE_STEP * i, 2) for i in range(steps + 1)), key=lambda v: (abs(v - hint), v))
    for candidate in grid:
        if gives(candidate):
            return candidate
    # round(x / 32) gives k for x / 32 in [k - 0.5, k + 0.5]: intersect both axes.
    low = max((width / 32 - .5) * 32 / source_width, (height / 32 - .5) * 32 / source_height, 1.0)
    high = min((width / 32 + .5) * 32 / source_width, (height / 32 + .5) * 32 / source_height, 4.0)
    for candidate in (round((low + high) / 2, 6), (low + high) / 2):
        if low <= candidate <= high and gives(candidate):
            return candidate
    return None


def restorable(saved, source_width, source_height):
    """HQ settings to put back into the widgets when a project is reopened.

    6.5 saved the effective scale (e.g. 1.508361… for ×1.5 at 736×416), which a
    widget then re-rounds to another size. Map such a record to the widget value
    on the Scale grid that reproduces the saved size, nearest to the saved value;
    records that already keep the requested scale are returned unchanged.
    """
    saved = dict(saved or {})
    geometry = _saved_geometry(saved)
    if geometry is None or 'effective_scale' in saved or type(saved.get('scale')) not in (int, float):
        return saved
    requested = requested_scale_for(geometry, source_width, source_height, saved['scale'])
    return saved if requested is None else dict(saved, scale=requested)


def refine_trajectory_steps(passes, strength):
    """Mirror ComfyUI BasicScheduler denoise semantics.

    ``passes`` is the number of samples actually executed.  A partial denoise
    uses the final tail of a longer native trajectory.
    """
    passes, strength = int(passes), float(strength)
    if passes < 1 or not 0 < strength <= 1:
        raise ValueError("HQ refine passes must be positive and strength must be in (0, 1]")
    return passes if strength >= .9999 else max(passes, int(passes / strength))


def normalized(settings, source_width, source_height):
    settings = dict(settings or {})
    mode = str(settings.get("mode", "OFF")).upper()
    if mode == "OFF":
        return {"mode": "OFF"}
    if mode not in ("UPSCALE", "UPSCALE + REFINE"):
        raise ValueError(f"Unknown HQ mode: {mode}")
    if type(settings.get('temporal_chunking', True)) is not bool:
        raise ValueError('HQ temporal chunking must be enabled or disabled')
    width, height, scale, requested = target_geometry(settings, int(source_width), int(source_height))
    result = {
        "mode": mode, "model_name": str(settings.get("model_name", "")),
        "width": width, "height": height, "scale": requested, "effective_scale": scale,
        "target_width": int(settings.get("target_width", 0)),
        "target_height": int(settings.get("target_height", 0)),
        "target_megapixels": float(settings.get("target_megapixels", 0.0)),
        "precision": str(settings.get("precision", "fp16")),
        "temporal_chunking": bool(settings.get("temporal_chunking", True)),
    }
    if result["precision"] not in ("fp16", "bf16", "fp32"):
        raise ValueError("HQ precision must be fp16, bf16 or fp32")
    if mode == "UPSCALE + REFINE":
        from .refmod_controls import integer
        integer(settings.get('refine_steps', 5), 'Refine steps', 1, 10000)
        cfg = settings.get('refine_cfg', 1.0)
        if type(cfg) not in (int,float) or not math.isfinite(cfg) or not 0 <= cfg <= 100:
            raise ValueError('Refine CFG must be finite and between 0 and 100')
        result.update({
            "refine_steps": int(settings.get("refine_steps", 5)),
            "refine_denoise": float(settings.get("refine_denoise", .25)),
            "refine_sampler": str(settings.get("refine_sampler", "euler")),
            "refine_scheduler": str(settings.get("refine_scheduler", "simple")),
            "refine_cfg": float(settings.get("refine_cfg", 1.0)),
            "refine_audio": str(settings.get("refine_audio", "FROZEN")),
        })
        if result["refine_audio"] not in ("FROZEN", "JOINT"):
            raise ValueError("HQ refine audio must be FROZEN or JOINT")
        if result["refine_steps"] < 1 or not 0 < result["refine_denoise"] <= 1:
            raise ValueError("HQ refine steps must be positive and denoise must be in (0, 1]")
    if mode == 'UPSCALE + REFINE':
        result.update(refine_memory=str(settings.get('refine_memory', 'FULL')),
                      tile_size=int(settings.get('tile_size', 768)),
                      refine_chunk_tokens=int(settings.get('refine_chunk_tokens', 22)),
                      memory_budget_mb=int(settings.get('memory_budget_mb', 0)),
                      reencode_endpoints=bool(settings.get('reencode_endpoints', False)))
        if result['refine_memory'] not in ('FULL', 'AUTO', 'TILED') or not 512 <= result['tile_size'] <= 4096 or result['tile_size'] % 32:
            raise ValueError('HQ tiling: use FULL/AUTO/TILED and 512–4096px tiles divisible by 32')
        if not 12 <= result['refine_chunk_tokens'] <= 202 or result['refine_chunk_tokens'] % 5 != 2:
            raise ValueError('HQ temporal chunk tokens must follow 5*k+2, from 12 to 202')
        if not 0 <= result['memory_budget_mb'] <= 1000000 or type(settings.get('reencode_endpoints', False)) is not bool:
            raise ValueError('Invalid HQ memory budget or endpoint setting')
    return result


def validate_chain(settings, source_width, source_height, previous_meta=None):
    current = normalized(settings, source_width, source_height)
    if current["mode"] != "OFF":
        name = current["model_name"]
        if not name or name == MODEL_PLACEHOLDER:
            raise ValueError("HQ Finish is enabled but no 3D latent upscaler model is selected")
        folder_paths.get_full_path_or_raise(MODEL_FOLDER, name)
    saved = (((previous_meta or {}).get("provenance") or {}).get("hq") or {"mode": "OFF"})
    previous = normalized(saved, source_width, source_height)
    geometry = _saved_geometry(saved)
    if previous["mode"] != "OFF" and geometry:
        # The saved delivery size is authoritative. 6.5 takes stored the
        # effective scale, which can round to another size when normalized again.
        previous = dict(previous, width=geometry[0], height=geometry[1],
                        effective_scale=_effective_scale(*geometry, source_width, source_height))
        if (current["mode"] != "OFF" and not current["target_width"]
                and current["scale"] == previous["effective_scale"]
                and (current["width"], current["height"]) != geometry):
            # The Scale widget holds this film's own saved effective scale
            # (restored from a 6.5 take): it means the film's size, not a new one.
            # Any other value is compared as typed, so a real change is refused.
            # The result carries a requested Scale that reproduces that size, so
            # every later normalization (finish_video, upscale_video) agrees (r12).
            requested = requested_scale_for(geometry, source_width, source_height, current["scale"])
            if requested is not None:
                current = normalized(dict(settings, scale=requested), source_width, source_height)
    if previous_meta and _chain_identity(previous) != _chain_identity(current):
        raise ValueError("HQ Finish settings changed inside this film. Regenerate from Scene 1 or restore the saved HQ settings.")
    return current


def _chain_identity(settings):
    """Settings that must stay fixed inside one film. The delivery size, not the
    scale spelling (requested or effective), identifies the upscale."""
    return {key: value for key, value in settings.items() if key not in ("scale", "effective_scale")}


def upscale_video(video, settings):
    if video.ndim != 5 or tuple(video.shape[:2]) != (1, 24):
        raise ValueError(f"HQ upscaler expects H3 video [1,24,T,H,W], got {tuple(video.shape)}")
    source_height, source_width = int(video.shape[-2]) * VAE_DOWNSAMPLE, int(video.shape[-1]) * VAE_DOWNSAMPLE
    settings = normalized(settings, source_width, source_height)
    if settings["mode"] == "OFF":
        return video.detach().cpu().contiguous().clone()
    try:
        import comfy.model_management as mm
        device = torch.device(mm.get_torch_device())
    except Exception:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and settings["precision"] != "fp32":
        settings = dict(settings, precision="fp32")
    element_size = 4 if settings['precision'] == 'fp32' else 2
    output_elements = int(video.shape[0] * video.shape[1] * video.shape[2]) * (settings['height']//16) * (settings['width']//16)
    working_memory = (video.numel() + output_elements) * element_size * 4
    model, dtype = _resolve_model(settings["model_name"], device, settings["precision"], working_memory)
    source_dtype = video.dtype
    value = mean = std = None
    try:
        value = video.to(device=device, dtype=dtype, copy=True)
        mean = torch.tensor(LATENTS_MEAN, device=device, dtype=dtype).view(1, 24, 1, 1, 1)
        std = torch.tensor(LATENTS_STD, device=device, dtype=dtype).view(1, 24, 1, 1, 1)
        with torch.inference_mode():
            output = model((value - mean) / std, settings["effective_scale"],
                           settings["height"] // VAE_DOWNSAMPLE,
                           settings["width"] // VAE_DOWNSAMPLE,
                           settings["temporal_chunking"])
            output = (output * std + mean).to(device="cpu", dtype=source_dtype).contiguous()
    finally:
        model.to("cpu", non_blocking=True)
        del value, mean, std
        try:
            import comfy.model_management as mm
            mm.soft_empty_cache()
        except Exception:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        gc.collect()
    if output.shape[2] != video.shape[2]:
        raise RuntimeError("HQ upscaler changed the H3 temporal length")
    if not bool(torch.isfinite(output).all()):
        raise RuntimeError("HQ upscaler produced NaN or infinity")
    return output


def resize_conditioning(conditioning, latent_height, latent_width):
    """Normalize image keyframes to H3's BCTHW layout and resize their space.

    REF2VA references and audio guides keep their own geometry and values.
    """
    output = []
    for embedding, metadata in conditioning:
        copied = dict(metadata)
        keyframes = []
        for keyframe in metadata.get("minimax_keyframes") or []:
            item = dict(keyframe)
            latent = item.get("latent")
            if torch.is_tensor(latent):
                if latent.ndim not in (4, 5) or tuple(latent.shape[:2]) != (1, 24) or min(latent.shape[2:]) < 1:
                    raise ValueError("HQ keyframe latent must be [1,24,H,W] or [1,24,T,H,W].")
                # Native H3 reads dimension 2 as time even for one still.
                # Keep this axis after resizing, including unchanged-size inputs.
                if latent.ndim == 4:
                    latent = latent.unsqueeze(2)
                if tuple(latent.shape[-2:]) != (latent_height, latent_width):
                    b, c, t, h, w = latent.shape
                    flat = latent.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w).float()
                    flat = F.interpolate(flat, size=(latent_height, latent_width), mode="bilinear", align_corners=False)
                    latent = flat.reshape(b, t, c, latent_height, latent_width).permute(0, 2, 1, 3, 4).to(latent.dtype)
                item["latent"] = latent
            keyframes.append(item)
        if "minimax_keyframes" in metadata:
            copied["minimax_keyframes"] = keyframes
        output.append([embedding, copied])
    return output


def _protect_prefix(video, previous_ref, context_frames, drop_frames=0):
    if not previous_ref or not int(context_frames):
        return video, 0
    from . import storage
    from .runtime.direct_core import video_steps_for_pixel_frames
    steps = video_steps_for_pixel_frames(int(context_frames))
    prefix = storage.load_output_video_tail(previous_ref, context_frames, drop_frames=drop_frames)
    if tuple(prefix.shape[:2]) != tuple(video.shape[:2]) or tuple(prefix.shape[-2:]) != tuple(video.shape[-2:]):
        raise ValueError("Previous and current HQ delivery geometry differs. Regenerate from Scene 1 with fixed HQ settings.")
    if prefix.shape[2] != steps or video.shape[2] <= steps:
        raise ValueError("HQ protected prefix is incompatible with this scene")
    output = video.clone()
    output[:, :, :steps] = prefix.to(device=output.device, dtype=output.dtype)
    return output, steps


def finish_video(base_latent, conditioning, settings, sampling, seed, runner, refiner_model,
                 previous_ref=None, context_frames=0, video_vae=None, scene_video=None, media=None,
                 pinned_tail=None, previous_drop_frames=0):
    """Create the delivery video while preserving base AV continuation state."""
    import comfy.nested_tensor
    from .core.timeline import LATENT_TIMELINE_KEY
    from .runtime.direct_core import _extract_h3_av_streams
    from .runtime.prefix_guard import restore_protected_prefix

    base_video, base_audio = _extract_h3_av_streams(base_latent, "HQ base latent")
    source_width, source_height = int(base_video.shape[-1]) * 16, int(base_video.shape[-2]) * 16
    settings = normalized(settings, source_width, source_height)
    if settings["mode"] == "OFF":
        return None, "HQ off"

    from .runtime.memory import cleanup_dynamic_vram
    cleanup_dynamic_vram()
    delivery = upscale_video(base_video, settings)
    from .runtime.last_frame import HANDOVER_KEY
    if HANDOVER_KEY in base_latent:
        protected_steps = 0
    else:
        delivery, protected_steps = _protect_prefix(delivery, previous_ref, context_frames, previous_drop_frames)
    tail_steps = 0
    if pinned_tail is not None:
        if (pinned_tail.ndim != delivery.ndim or pinned_tail.shape[:2] != delivery.shape[:2]
                or pinned_tail.shape[-2:] != delivery.shape[-2:]):
            raise ValueError('The pinned ending needs matching saved HQ delivery geometry.')
        tail_steps = int(pinned_tail.shape[2])
        if tail_steps < 1 or protected_steps + tail_steps >= delivery.shape[2]:
            raise ValueError('The pinned HQ ending leaves no room for refinement.')
        delivery = delivery.clone()
        delivery[:, :, -tail_steps:] = pinned_tail.to(device=delivery.device, dtype=delivery.dtype)
    if settings["mode"] == "UPSCALE":
        return delivery, f"learned 3D upscale to {settings['width']}x{settings['height']}; protected {protected_steps} video steps"
    if refiner_model is None:
        raise ValueError("UPSCALE + REFINE needs the clean refiner model input: 06 Sage → optional 13a Refiner LoRA → "
                         "13b Refiner VEDA → Render & Export → refiner_model, separate from the generation LoRAs and cache")

    video_mask = torch.ones((1, 1, delivery.shape[2], delivery.shape[3], delivery.shape[4]), dtype=torch.float32)
    if protected_steps:
        video_mask[:, :, :protected_steps] = 0
    if tail_steps:
        video_mask[:, :, -tail_steps:] = 0
    # JOINT = workflow style: audio goes through the sampler unmasked (re-noised
    # with the video) and its result is discarded; the base audio is kept.
    joint_audio = settings.get("refine_audio") == "JOINT"
    audio_mask = (torch.ones if joint_audio else torch.zeros)(
        (1, 1, base_audio.shape[2], base_audio.shape[3]), dtype=torch.float32)
    target = {
        "samples": comfy.nested_tensor.NestedTensor((delivery, base_audio.detach().cpu().contiguous().clone())),
        "noise_mask": comfy.nested_tensor.NestedTensor((video_mask, audio_mask)),
    }
    if LATENT_TIMELINE_KEY in base_latent:
        target[LATENT_TIMELINE_KEY] = base_latent[LATENT_TIMELINE_KEY]
    refined_conditioning = resize_conditioning(conditioning, delivery.shape[-2], delivery.shape[-1])
    if settings.get('reencode_endpoints'):
        refined_conditioning = reencode_endpoints(refined_conditioning, video_vae, scene_video or {}, media or {}, settings)
    refine_sampling = dict(sampling,
        steps=settings["refine_steps"], denoise=settings["refine_denoise"],
        sampler=settings["refine_sampler"], scheduler=settings["refine_scheduler"],
        cfg=settings["refine_cfg"])
    from .hq_windows import refine
    # Endpoint encoding may have loaded the VAE since the upscale boundary.
    cleanup_dynamic_vram()
    restored, window_plan = refine(runner, refiner_model, refined_conditioning, target, refine_sampling, int(seed), settings)
    restored, guard = restore_protected_prefix(target, restored)
    refined_video, refined_audio = _extract_h3_av_streams(restored, "HQ refined latent")
    expected_audio = base_audio.to(device=refined_audio.device, dtype=refined_audio.dtype)
    if not joint_audio and not torch.equal(refined_audio, expected_audio):
        raise RuntimeError("HQ refinement modified protected audio")
    return refined_video.detach().cpu().contiguous(), (
        f"learned 3D upscale + video-only refine to {settings['width']}x{settings['height']}; "
        f"native refine {settings['refine_steps']}/{refine_trajectory_steps(settings['refine_steps'], settings['refine_denoise'])}; "
        f"{'audio re-noised jointly, base audio kept' if joint_audio else 'audio frozen'}; {window_plan}; {guard}"
    )


def reencode_endpoints(conditioning, vae, video, media, settings):
    """Re-encode original still pixels once, at delivery size; never the preview."""
    if video.get('pipeline') != 'FL2VA': return conditioning
    if vae is None: raise ValueError('Endpoint re-encoding requires the connected H3 video VAE')
    from comfy_extras.nodes_minimax_h3 import _resize
    sources = {}
    if media.get('_continuation_frame') is not None:
        sources[int(video['_effective_overlap_frames']) - 1] = (media['_continuation_frame'], 'disabled')
    if not video.get('_has_source') and media.get('first_frame') is not None:
        sources[0] = (media['first_frame'], 'disabled')
    if (video.get('last_frame_usage') == 'EVERY SCENE' or video.get('_is_last_scene', True)) and media.get('last_frame') is not None:
        sources[int(video['frames']) - 1] = (media['last_frame'], 'center')
    encoded = {position: vae.encode(_resize(image[:1], settings['width'], settings['height'], crop))
               for position, (image, crop) in sources.items()}
    out = []
    for embedding, metadata in conditioning:
        md = dict(metadata); keys = []
        for key in md.get('minimax_keyframes', []):
            item = dict(key); position = item.get('resolved_frame_index')
            if position in encoded: item['latent'] = encoded[position]
            keys.append(item)
        if 'minimax_keyframes' in md: md['minimax_keyframes'] = keys
        out.append([embedding, md])
    return out
