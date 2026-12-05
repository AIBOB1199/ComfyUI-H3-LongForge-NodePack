"""Export-only correction of slow brightness / colour drift along a film.

Long chains of continued scenes can slowly change exposure, contrast or tint.
This module measures every exported frame once (on small copies), smooths the
measurements over several seconds and pulls the smoothed values towards a
reference scene. The correction is a per-frame affine change of each channel:

    out = (x - mean(t)) * gain(t) + mean(t) + shift(t)

``mean(t)`` and the correction change smoothly over time, so scene joins never
receive a step. Gain and shift are bounded and scaled by ``strength``. Takes,
previews, Seam Lab and continuation are never changed: only exported frames.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

MODES = ('OFF', 'BRIGHTNESS', 'COLOR')
FPS = 24
SIGMA_SECONDS = 4.0      # Gaussian smoothing of the measurements: removes per-shot content, keeps drift
MAX_GAIN = 1.2           # contrast correction never exceeds ×1.2 or ÷1.2
MAX_SHIFT = 0.08         # brightness / channel offset never exceeds 8% of full scale
PROBE_WIDTH = 64         # measurement copy width; height follows the aspect ratio
BLOCK = 16              # bound measurement/correction float copies independently of scene length
LUMA = (0.2126, 0.7152, 0.0722)


def enabled(profile):
    return (profile or {}).get('color_drift', 'OFF') != 'OFF'


def scene_ranges(takes, trim_plan=None, leading=0):
    """Exported frame range [start, stop) of every scene (1-based order of ``takes``)."""
    if trim_plan:
        return [(int(item['output_start']), int(item['output_end'])) for item in trim_plan['ranges']]
    ranges = []
    for _, meta in takes:
        timeline = meta['timeline']
        # A continued take starts with its hidden context (the previous scene's tail);
        # its own frames begin after it. Join rewinds move this by at most a few frames.
        visible = int(timeline['start_frame']) + int(meta.get('context_frames', 0))
        start = max(visible - int(leading), 0)
        stop = max(int(timeline['end_frame']) - int(leading), 0)
        ranges.append((start, stop))
    return ranges


def check_reference(profile, scene_count):
    reference = int(profile['color_reference_scene'])
    if not 1 <= reference <= int(scene_count):
        raise ValueError(f'Color reference scene {reference} is not in this film '
                         f'(scenes 1–{int(scene_count)}). Change it in 19 · Export Settings.')
    return reference


def _frame_statistics(images):
    """Per-frame mean and spatial deviation of R, G, B and luma: [N, 8] float64."""
    x = images[..., :3].detach().float().clamp(0.0, 1.0).permute(0, 3, 1, 2)
    height, width = int(x.shape[-2]), int(x.shape[-1])
    if width > PROBE_WIDTH:
        size = (max(1, round(height * PROBE_WIDTH / width)), PROBE_WIDTH)
        x = F.interpolate(x, size=size, mode='area')
    luma = (x * torch.tensor(LUMA, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)).sum(dim=1, keepdim=True)
    x = torch.cat((x, luma), dim=1).flatten(2)
    mean = x.mean(dim=-1)
    deviation = x.std(dim=-1, correction=0)
    return torch.cat((mean, deviation), dim=1).double().cpu().numpy()


class Measurement:
    """Collects frame statistics from a chunk stream while passing it through."""

    def __init__(self, frames):
        self.frames = int(frames)
        self.values = np.zeros((self.frames, 8), dtype=np.float64)
        self.seen = 0

    def tap(self, source):
        for start, images in source:
            if start != self.seen:
                raise ValueError('Color drift measurement chunks are not consecutive')
            count = len(images)
            if self.seen + count > self.frames:
                raise ValueError('Color drift measurement exceeds the export frame count')
            for first in range(0, count, BLOCK):
                last = min(first + BLOCK, count)
                self.values[start + first:start + last] = _frame_statistics(images[first:last])
            self.seen += count
            yield start, images

    def consume(self, source):
        for _ in self.tap(source):
            pass
        return self.finish()

    def finish(self):
        if self.seen != self.frames:
            raise ValueError(f'Color drift measured {self.seen} frames instead of {self.frames}')
        return self.values


def _smooth(values, sigma):
    """Gaussian smoothing along time with edge replication (no darkening at film ends)."""
    radius = max(1, int(math.ceil(3 * sigma)))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.concatenate((np.repeat(values[:1], radius, axis=0), values,
                             np.repeat(values[-1:], radius, axis=0)), axis=0)
    out = np.empty_like(values)
    for column in range(values.shape[1]):
        out[:, column] = np.convolve(padded[:, column], kernel, mode='valid')
    return out


def plan(profile, statistics, ranges):
    """Per-frame correction parameters, or None when the correction is off."""
    if not enabled(profile):
        return None
    mode, strength = profile['color_drift'], float(profile['color_strength'])
    if mode not in MODES:
        raise ValueError('Unknown color drift mode')
    statistics = np.asarray(statistics, dtype=np.float64)
    frames = int(statistics.shape[0])
    reference = check_reference(profile, len(ranges))
    start, stop = ranges[reference - 1]
    start, stop = max(0, min(start, frames)), max(0, min(stop, frames))
    if stop <= start:
        raise ValueError(f'Color reference scene {reference} has no exported frames (it is trimmed out). '
                         'Choose another reference scene in 19 · Export Settings.')
    columns = [3] if mode == 'BRIGHTNESS' else [0, 1, 2]
    means, deviations = statistics[:, columns], statistics[:, [c + 4 for c in columns]]
    target_mean = means[start:stop].mean(axis=0)
    target_deviation = deviations[start:stop].mean(axis=0)
    sigma = SIGMA_SECONDS * FPS
    local_mean, local_deviation = _smooth(means, sigma), _smooth(deviations, sigma)
    ratio = np.divide(target_deviation, local_deviation, out=np.ones_like(local_deviation),
                      where=local_deviation > 1e-4)
    gain = np.clip(1.0 + strength * (ratio - 1.0), 1.0 / MAX_GAIN, MAX_GAIN)
    shift = np.clip(strength * (target_mean - local_mean), -MAX_SHIFT, MAX_SHIFT)
    if mode == 'BRIGHTNESS':
        local_mean, gain, shift = (np.repeat(v, 3, axis=1) for v in (local_mean, gain, shift))
    return {
        'mode': mode, 'strength': strength, 'reference_scene': reference,
        'frames': frames, 'sigma_seconds': SIGMA_SECONDS,
        'center': local_mean.astype(np.float32), 'gain': gain.astype(np.float32), 'shift': shift.astype(np.float32),
    }


def summary(recipe):
    """JSON-safe description for the export report and recovery metadata."""
    if recipe is None:
        return None
    return {'mode': recipe['mode'], 'strength': round(recipe['strength'], 4),
            'reference_scene': recipe['reference_scene'], 'frames': recipe['frames'],
            'sigma_seconds': recipe['sigma_seconds'], 'max_gain': MAX_GAIN, 'max_shift': MAX_SHIFT,
            'applied_gain_range': [round(float(recipe['gain'].min()), 4), round(float(recipe['gain'].max()), 4)],
            'applied_shift_range': [round(float(recipe['shift'].min()), 4), round(float(recipe['shift'].max()), 4)]}


def _parameters(recipe, start, count, device):
    stop = start + count
    if start < 0 or stop > recipe['frames']:
        raise ValueError('Color drift correction frame is outside the measured film')
    view = lambda name: torch.from_numpy(recipe[name][start:stop]).to(device=device).view(count, 1, 1, 3)
    return view('center'), view('gain'), view('shift')


def apply_frames(images, recipe, start):
    """Correct ``images`` ([N, H, W, C>=3], 0–1) at export frames start…start+N in place.

    Export chunks are single-use views of freshly decoded frames (the next join's
    comparison tail is a separate clone), so the correction overwrites them in
    small blocks instead of holding another copy of a whole scene in RAM.
    """
    count = len(images)
    if not count:
        return images
    center, gain, shift = _parameters(recipe, start, count, images.device)
    with torch.inference_mode():
        for first in range(0, count, BLOCK):
            last = min(first + BLOCK, count)
            block = images[first:last, ..., :3]
            corrected = (block.float() - center[first:last]) * gain[first:last] + center[first:last] + shift[first:last]
            block.copy_(corrected.clamp_(0.0, 1.0))
    return images


def apply_chunks(source, recipe):
    """Stream wrapper: the same chunk positions, corrected pixels."""
    expected = 0
    for start, images in source:
        if start != expected:
            raise ValueError('Color drift input chunks are not consecutive')
        expected += len(images)
        yield start, apply_frames(images, recipe, start)
    if expected != recipe['frames']:
        raise ValueError(f'Color drift corrected {expected} frames instead of {recipe["frames"]}')


def apply_thumbnails(thumbnails, recipe):
    """The same correction for BEST MATCH thumbnails ([N, h, w, 3] numpy, one per frame)."""
    if recipe is None:
        return thumbnails
    if len(thumbnails) != recipe['frames']:
        raise ValueError('Loop thumbnails do not match the color drift measurement')
    center = recipe['center'][:, None, None, :]
    gain = recipe['gain'][:, None, None, :]
    shift = recipe['shift'][:, None, None, :]
    return np.clip((thumbnails - center) * gain + center + shift, 0.0, 1.0).astype(np.float32, copy=False)
