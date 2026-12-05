"""Export-only loops (EXPERIMENTAL). Source takes and continuation stay untouched.

CROSSFADE   The cycle starts after the source's opening transition window. Its
            ending blends the source tail into that opening, so the wrap
            continues with the next source frame. Only the opening window is
            spooled, on disk rather than in RAM.
BEST MATCH  Same crossfade between the two moments of the film that look most
            alike: the loop may start later and end earlier, but always keeps
            at least half of the film. The film is decoded once more for that
            search (small thumbnails only); frames outside the loop are not
            exported. Limited to clips up to two minutes.
PING-PONG   The film plays forward, then backward (no repeated turn frames).
            The wrap is seamless by construction; motion visibly reverses. The
            reversed half is spooled to disk, so it is limited to short clips.
"""
import math
import shutil
import numpy as np
import torch
from ..core.timeline import pcm_boundary

MODES = ('OFF', 'CROSSFADE', 'BEST MATCH', 'PING-PONG')
PING_PONG_MAX_FRAMES = 60 * 24
BEST_MATCH_MAX_FRAMES = 120 * 24
THUMBNAIL = 32


def window_frames(settings):
    """Transition length in whole 24 FPS frames (at least two)."""
    return max(2, int(round(float(settings['loop_seconds']) * 24)))


def too_short_message(window):
    return (f'Loop crossfade needs a film longer than twice its transition '
            f'({window / 24:.3f}s). Shorten Loop transition or export a longer film.')


def _crossfade(mode, window, seconds, audio_mode, source_frames, used, cut_frames, first=0):
    """Crossfade loop of source frames [first, used)."""
    length = used - first
    if 2 * window >= length:
        raise ValueError(too_short_message(window))
    # Frames outside [first, used) are not exported, nor are their cuts.
    cuts = sorted(set(int(c) - first for c in cut_frames if first < int(c) < used))
    if window in cuts:
        raise ValueError('The loop wraps exactly at an edited cut. Change Loop transition or the export trims.')
    mapped = set()
    for cut in cuts:
        if 0 < cut < window:
            mapped.add(length - 2 * window + cut)
        elif window < cut < length:
            mapped.add(cut - window)
    return dict(mode=mode, source_frames=int(source_frames), loop_start=int(first), loop_frames=int(used),
                overlap_frames=window, requested_seconds=float(seconds), transition_seconds=window / 24,
                output_frames=int(length - window), start_offset_frames=int(first + window),
                audio=audio_mode, cut_frames=sorted(mapped))


def _ping_pong(audio_mode, frames, cut_frames):
    if frames < 3:
        raise ValueError('PING-PONG loop needs a film of at least 3 frames.')
    if frames > PING_PONG_MAX_FRAMES:
        raise ValueError(f'PING-PONG loop is for short clips: this film is {frames / 24:.2f}s, the limit is '
                         f'{PING_PONG_MAX_FRAMES // 24}s. Use CROSSFADE or BEST MATCH, or trim the film for export.')
    cuts = sorted(set(int(c) for c in cut_frames if 0 < int(c) < frames))
    if 1 in cuts:
        raise ValueError('The ping-pong wrap falls on an edited cut. Change the export trims.')
    # Output n-1 is the last source frame; source k (1..n-2) returns at 2n-2-k.
    mapped = set(cuts) | {2 * frames - 1 - cut for cut in cuts if cut > 1}
    return dict(mode='PING-PONG', source_frames=int(frames), loop_frames=int(frames), overlap_frames=0,
                transition_seconds=0.0, output_frames=int(2 * frames - 2), start_offset_frames=0,
                audio=audio_mode, cut_frames=sorted(mapped))


def plan(settings, frames, cut_frames=()):
    mode = settings.get('loop_mode', 'OFF')
    if mode == 'OFF':
        return None
    if mode == 'PING-PONG':
        return _ping_pong(settings['loop_audio'], int(frames), cut_frames)
    window = window_frames(settings)
    if mode == 'CROSSFADE':
        return _crossfade('CROSSFADE', window, settings['loop_seconds'], settings['loop_audio'],
                          frames, frames, cut_frames)
    if frames > BEST_MATCH_MAX_FRAMES:
        raise ValueError(f'BEST MATCH loop is for clips up to {BEST_MATCH_MAX_FRAMES // 24}s; this film is '
                         f'{frames / 24:.2f}s. Use CROSSFADE, or trim the film for export.')
    # Length check only: an edited cut excludes some loop starts, which the
    # search in choose_best_match() avoids. The loop is chosen after one search pass.
    recipe = _crossfade('BEST MATCH', window, settings['loop_seconds'], settings['loop_audio'], frames, frames, ())
    return dict(recipe, search=dict(cut_frames=sorted(set(int(c) for c in cut_frames))))


def thumbnails(source):
    """Small RGB copies of every frame for the BEST MATCH search."""
    import torch.nn.functional as F
    parts, expected = [], 0
    for start, images in source:
        if start != expected:
            raise ValueError('Loop search chunks are not consecutive')
        expected += len(images)
        if not len(images):
            continue
        x = images.detach().float().cpu().permute(0, 3, 1, 2)
        x = F.interpolate(x, size=(THUMBNAIL, THUMBNAIL), mode='area')
        parts.append(x.permute(0, 2, 3, 1).numpy().astype(np.float32, copy=False))
    if not parts:
        raise ValueError('Loop search found no frames')
    return np.concatenate(parts)


def _visibility(window):
    position = np.linspace(0, 1, window)
    alpha = 0.5 - 0.5 * np.cos(position * math.pi)
    # Ghosting is strongest mid-transition; a small floor keeps the edges counted.
    weights = alpha * (1 - alpha) + 0.05
    return weights / weights.sum()


def match_scores(thumbs, window, minimum):
    """Ghosting score for every loop [s, e) that keeps at least ``minimum`` output frames.

    Returns (scores[s, e - first_end], first_end); invalid pairs are +inf. The
    score is the transition-weighted difference between the tail [e-W, e) and
    the opening [s, s+W) that are blended together.
    """
    n = len(thumbs)
    first_end = minimum + window           # shortest loop starting at frame 0
    last_start = n - window - minimum
    rows = thumbs[first_end - window:]      # every frame that can be in a tail
    cols = thumbs[:last_start + window]     # every frame that can be in an opening
    flat_cols = cols.reshape(len(cols), -1)
    distance = np.empty((len(rows), len(cols)), dtype=np.float32)
    for r, frame in enumerate(rows.reshape(len(rows), -1)):
        distance[r] = np.abs(flat_cols - frame).mean(axis=1)
    starts, ends = last_start + 1, n - first_end + 1
    scores = np.zeros((starts, ends), dtype=np.float64)
    for j, weight in enumerate(_visibility(window)):
        scores += weight * distance[j:j + ends, j:j + starts].T
    # e - s must keep `minimum` frames after the transition: end index >= start index.
    scores[np.tril_indices(starts, -1, ends)] = np.inf
    return scores, first_end


def choose_best_match(recipe, thumbs):
    search = recipe.get('search')
    if recipe.get('mode') != 'BEST MATCH' or search is None:
        raise ValueError('This loop plan does not need a search')
    n, window = recipe['source_frames'], recipe['overlap_frames']
    if len(thumbs) != n:
        raise ValueError('Loop search did not see the whole film')
    minimum = -(-n // 2)
    scores, first_end = match_scores(thumbs, window, minimum)
    # Keep the visual baseline before excluding invalid edited-cut candidates.
    plain_score = float(scores[0, n - first_end])
    for cut in search['cut_frames']:          # a wrap exactly at an edited cut
        if 0 <= cut - window < scores.shape[0]:
            scores[cut - window] = np.inf
    best = float(scores.min())
    if not math.isfinite(best):
        raise ValueError('BEST MATCH found no loop that avoids the edited cuts. Use CROSSFADE or change the trims.')
    # Among near-equal matches keep the longest loop, then the earliest start.
    starts, ends = np.nonzero(scores <= best * 1.05 + 1e-6)
    length = ends + first_end - starts
    pick = np.lexsort((starts, -length))[0]
    first, end = int(starts[pick]), int(ends[pick] + first_end)
    final = _crossfade('BEST MATCH', window, recipe['requested_seconds'], recipe['audio'], n, end,
                       search['cut_frames'], first)
    final['match'] = dict(start_frame=first, end_frame=end, removed_head_frames=first,
                          removed_tail_frames=int(n - end), minimum_loop_frames=int(minimum),
                          ghost_score=round(float(scores[first, end - first_end]), 6),
                          plain_crossfade_score=round(plain_score, 6))
    return final


def audio(waveform, sample_rate, recipe, details=None):
    """An exact output clock, including rates that do not divide 24 evenly.

    The tail-to-opening transition keeps the raised-cosine shape used for
    video, then compensates loudness by the measured correlation of the two
    windows: correlated material keeps equal gain (no bump), unrelated
    material approaches constant power (no ~3 dB dip). The compensation is
    reduced whenever it would raise the film's existing peak.
    """
    source = pcm_boundary(recipe['source_frames'], sample_rate)
    target = pcm_boundary(recipe['output_frames'], sample_rate)
    if waveform.shape[-1] != source:
        raise ValueError('Loop audio does not match its source timeline')
    if recipe.get('search') is not None:
        raise ValueError('BEST MATCH loop end was not chosen before export')
    if recipe['audio'] == 'MUTE':
        return torch.zeros(*waveform.shape[:-1], target, dtype=waveform.dtype, device=waveform.device)
    if recipe['mode'] == 'PING-PONG':
        return _mirror_audio(waveform, sample_rate, recipe, details)
    first = pcm_boundary(recipe.get('loop_start', 0), sample_rate)
    used = pcm_boundary(recipe.get('loop_frames', recipe['source_frames']) - recipe.get('loop_start', 0), sample_rate)
    # The output keeps an exact clock of its own; a one-sample shift of the
    # start is inaudible and keeps the segment inside the film.
    first = min(first, source - used)
    waveform, source = waveform[..., first:first + used], used
    overlap = source - target
    if overlap < 2 or target <= overlap:
        raise ValueError('Loop audio transition is too long for this film')
    wave = waveform.to(dtype=torch.float32)
    position = torch.linspace(0, 1, overlap, device=wave.device, dtype=wave.dtype)
    weight = (0.5 - 0.5 * torch.cos(position * math.pi))
    tail, opening = wave[..., target:], wave[..., :overlap]
    equal = torch.lerp(tail, opening, weight)
    a, b = tail.double(), opening.double()
    energy = float(a.square().sum()) * float(b.square().sum())
    correlation = float((a * b).sum()) / math.sqrt(energy) if energy > 0 else 1.0
    correlation = min(1.0, max(0.0, correlation)) if math.isfinite(correlation) else 1.0
    w = weight.double()
    gain = (1.0 / torch.sqrt((1 - w).square() + w.square() + 2 * correlation * (1 - w) * w)).to(wave.dtype)
    bound = float(wave.abs().max()) if wave.numel() else 0.0
    blended, applied = equal, 0.0
    for amount in (1.0, 0.75, 0.5, 0.25):
        candidate = equal * (1 + amount * (gain - 1))
        if float(candidate.abs().max()) <= bound:
            blended, applied = candidate, amount
            break
    if details is not None:
        details.update(curve='raised_cosine', correlation=round(correlation, 6),
                       power_compensation=applied,
                       peak_gain=round(float(1 + applied * (float(gain.max()) - 1)), 6))
    return torch.cat((wave[..., overlap:target], blended), dim=-1)


def _mirror_audio(waveform, sample_rate, recipe, details=None):
    """Mirror the sound of exactly the interior video frames, with local de-clicking.

    Video returns as N-2 .. 1, so reverse only PCM belonging to [1, N-1).
    Absolute PCM clocks can differ by one sample; fit that rounding remainder
    without shifting the reverse half by a whole video frame.
    """
    source = pcm_boundary(recipe['source_frames'], sample_rate)
    target = pcm_boundary(recipe['output_frames'], sample_rate)
    reverse = target - source
    first = pcm_boundary(1, sample_rate)
    stop = pcm_boundary(recipe['source_frames'] - 1, sample_rate)
    if not 0 < reverse < source or stop <= first:
        raise ValueError('Ping-pong audio does not fit its timeline')
    wave = waveform.to(dtype=torch.float32)
    back = torch.flip(wave[..., first:stop], dims=(-1,))
    correction = reverse - back.shape[-1]
    if abs(correction) > 1:
        raise ValueError('Ping-pong reverse audio does not fit its frame clock')
    if correction:
        import torch.nn.functional as F
        shape = back.shape
        back = F.interpolate(back.reshape(-1, 1, shape[-1]), size=reverse,
                             mode='linear', align_corners=True).reshape(*shape[:-1], reverse)
    # Smooth only 5 ms at each turn. Convex mixing keeps the original peak bound.
    blend = max(2, min(int(round(sample_rate * .005)), reverse // 2))
    weight = 0.5 - 0.5 * torch.cos(torch.linspace(0, 1, blend, device=wave.device, dtype=wave.dtype) * math.pi)
    back[..., :blend] = torch.lerp(wave[..., -1:].expand_as(back[..., :blend]), back[..., :blend], weight)
    back[..., -blend:] = torch.lerp(back[..., -blend:], wave[..., :1].expand_as(back[..., -blend:]), weight)
    if details is not None:
        details.update(curve='mirror', wrap_blend_samples=int(blend), turn_blend_samples=int(blend),
                       reverse_source_start_sample=int(first), reverse_source_end_sample=int(stop),
                       reverse_sample_correction=int(correction))
    return torch.cat((wave, back), dim=-1)


def video_chunks(source, recipe, directory):
    """Transform the stream with a disk-backed head and two-frame blend batches."""
    if recipe['mode'] == 'PING-PONG':
        yield from _ping_pong_chunks(source, recipe, directory)
        return
    if recipe.get('search') is not None:
        raise ValueError('BEST MATCH loop end was not chosen before export')
    from pathlib import Path
    window, count = recipe['overlap_frames'], recipe['source_frames']
    first, used = recipe.get('loop_start', 0), recipe.get('loop_frames', count)
    expected = emitted = captured = 0
    head = None
    try:
        for start, images in source:
            if start != expected:
                raise ValueError('Loop input chunks are not consecutive')
            expected += len(images)
            if expected > count:
                raise ValueError('Loop input exceeds the source frame count')
            if not len(images):
                continue
            if head is None:
                head = np.memmap(Path(directory) / 'loop-head.f32', mode='w+', dtype=np.float32,
                                 shape=(window, *images.shape[1:]))
            if tuple(images.shape[1:]) != tuple(head.shape[1:]):
                raise ValueError('Loop input changed frame geometry')
            a, b = max(first, start), min(first + window, expected)
            if b > a:
                head[a - first:b - first] = images[a - start:b - start].detach().float().cpu().numpy()
                captured += b - a
            a, b = max(first + window, start), min(used - window, expected)
            if b > a:
                yield emitted, images[a - start:b - start]
                emitted += b - a
            a, b = max(used - window, start), min(used, expected)
            if b > a:
                if captured != window:
                    raise ValueError('Loop opening frames were not captured')
                for offset in range(a, b, 2):
                    end = min(offset + 2, b)
                    j = offset - (used - window)
                    # Copy: tensors yielded to interpolation must not alias a
                    # mapping that closes on cancellation (notably Windows).
                    opening = torch.from_numpy(np.array(head[j:j + end - offset], copy=True))
                    tail = images[offset - start:end - start].detach().float().cpu()
                    positions = torch.arange(j, j + len(tail), dtype=torch.float32) / (window - 1)
                    weight = (0.5 - 0.5 * torch.cos(positions * math.pi)).reshape(-1, 1, 1, 1)
                    yield emitted, torch.lerp(tail, opening, weight)
                    emitted += len(tail)
        if expected != count or emitted != recipe['output_frames']:
            raise ValueError('Loop input ended before its planned frame count')
    finally:
        if head is not None:
            head._mmap.close()


def _ping_pong_chunks(source, recipe, directory):
    """Forward frames as they arrive; the reversed half from a float16 disk spool."""
    from pathlib import Path
    count = recipe['source_frames']
    expected = emitted = 0
    spool = None
    try:
        for start, images in source:
            if start != expected:
                raise ValueError('Loop input chunks are not consecutive')
            expected += len(images)
            if expected > count:
                raise ValueError('Loop input exceeds the source frame count')
            if not len(images):
                continue
            if spool is None:
                shape = (count - 2, *images.shape[1:])
                need = int(np.prod(shape)) * 2
                free = shutil.disk_usage(directory).free
                if need + (256 << 20) > free:
                    raise ValueError(f'PING-PONG loop needs about {need / 2**30:.1f} GB free in the export folder '
                                     f'for its reversed half ({free / 2**30:.1f} GB free).')
                spool = np.memmap(Path(directory) / 'loop-reverse.f16', mode='w+', dtype=np.float16, shape=shape)
            if tuple(images.shape[1:]) != tuple(spool.shape[1:]):
                raise ValueError('Loop input changed frame geometry')
            a, b = max(1, start), min(count - 1, expected)
            if b > a:
                spool[a - 1:b - 1] = images[a - start:b - start].detach().float().cpu().numpy()
            yield emitted, images
            emitted += len(images)
        if expected != count:
            raise ValueError('Loop input ended before its planned frame count')
        for high in range(count - 2, 0, -4):
            low = max(1, high - 3)
            # Copy: yielded tensors must not alias a mapping that closes later.
            frames = np.array(spool[low - 1:high][::-1], dtype=np.float32, copy=True)
            yield emitted, torch.from_numpy(frames)
            emitted += len(frames)
        if emitted != recipe['output_frames']:
            raise ValueError('Ping-pong loop emitted an unexpected frame count')
    finally:
        if spool is not None:
            spool._mmap.close()
