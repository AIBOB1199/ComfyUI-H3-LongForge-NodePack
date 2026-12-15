"""Continuous decode and local, channel-independent seam de-clicking.

Only isolated derivative outliers near a known latent join are candidates for
repair. Broad transients are left alone. Patches preserve sample positions.
"""
from __future__ import annotations
import torch
from ..core.timeline import pcm_boundary, audio_latent_boundary, round_ratio, AUDIO_LATENT_FPS

AUDIO_AUTO = "AUTO • local seam de-click"
AUDIO_AUTO_V2 = "AUTO V2 • candidate search + rollback (recommended)"
AUDIO_LATENT_ONLY = "LATENT ONLY • single decode, no repair"
AUDIO_FUSION_OPTIONS = (AUDIO_AUTO, AUDIO_AUTO_V2, AUDIO_LATENT_ONLY)


def _groups(indices, gap):
    if not indices:
        return []
    result = []
    first = last = indices[0]
    for index in indices[1:]:
        if index - last > gap:
            result.append((first, last))
            first = index
        last = index
    result.append((first, last))
    return result


def _broad_reset_channels(short, long, distant):
    """Require a reset to persist away from the seam in each affected channel."""
    return [index for index, (near, whole, far) in enumerate(zip(short, long, distant))
            if abs(near) >= 12.0 and abs(whole) >= 6.0 and abs(far) >= 6.0
            and near * whole > 0 and near * far > 0]


def _level_change(local, center, sample_rate):
    """Measure a sustained level reset without mistaking it for one bad sample."""
    result = {}
    for milliseconds in (25, 100):
        length = max(2, round(sample_rate * milliseconds / 1000))
        if center < length or local.shape[-1] - center < length:
            continue
        before = local[..., center-length:center].square().mean(dim=-1).sqrt()
        after = local[..., center:center+length].square().mean(dim=-1).sqrt()
        change = 20 * torch.log10((after + 1.0e-8) / (before + 1.0e-8))
        result[milliseconds] = [round(float(value), 3) for value in change.reshape(-1)]
    # A loud four-millisecond impact can also raise the 100 ms RMS by >6 dB.
    # Compare equal-length windows 75–100 ms away to require persistence.
    distant_start = max(2, round(sample_rate * .075))
    distant_end = max(distant_start + 2, round(sample_rate * .100))
    if center >= distant_end and local.shape[-1] - center >= distant_end:
        before = local[..., center-distant_end:center-distant_start].square().mean(dim=-1).sqrt()
        after = local[..., center+distant_start:center+distant_end].square().mean(dim=-1).sqrt()
        change = 20 * torch.log10((after + 1.0e-8) / (before + 1.0e-8))
        result['distant_25'] = [round(float(value), 3) for value in change.reshape(-1)]
    return result, _broad_reset_channels(result.get(25, []), result.get(100, []), result.get('distant_25', []))


def _join_level_change(local, center, video_center, sample_rate):
    """Measure both possible scene boundaries without combining stereo channels."""
    level_change, broad_channels = _level_change(local, center, sample_rate)
    video_level_change = None
    if video_center is not None and video_center != center and 0 < video_center < local.shape[-1]:
        video_level_change, video_channels = _level_change(local, video_center, sample_rate)
        broad_channels = sorted(set(broad_channels + video_channels))
    return level_change, video_level_change, broad_channels


def _repair_local(waveform, seam_sample, sample_rate, *, enabled=True, video_seam_sample=None):
    """Return a bounded local patch, never a clone of the full film."""
    search = max(2, round(sample_rate * .025))
    # 25 ms of context is useful for estimating local noise, but changing a
    # transient that far from the actual cut can erase an ordinary sound from
    # the next scene. Only repair within 3 ms of a physical AV boundary.
    cut_tolerance = max(2, round(sample_rate * .003))
    # The native 40 Hz boundary may be 8.33 ms from the 24 fps cut. Keep a
    # full 100 ms on both sides of either center for the persistence check.
    radius = max(search * 3, round(sample_rate * .125))
    left = max(0, seam_sample - radius)
    right = min(waveform.shape[-1], seam_sample + radius)
    local = waveform[..., left:right].clone()
    center = seam_sample - left
    video_center = int(video_seam_sample) - left if video_seam_sample is not None else None
    centers = (center,) if video_center is None else (center, video_center)
    level_change, video_level_change, broad_channels = _join_level_change(
        local, center, video_center, sample_rate)
    broad_level_jump = bool(broad_channels)
    report = {'seam_sample': int(seam_sample), 'decision': 'NATIVE' if enabled else 'LATENT_ONLY',
              'repairs': [], 'candidates': 0, 'search_ms': 25, 'candidate_window_ms': 3,
              'level_change_db': level_change, 'broad_level_jump': broad_level_jump,
              'broad_reset_channels': broad_channels}
    if video_level_change is not None:
        report['video_boundary_level_change_db'] = video_level_change
    if center < search + 2 or local.shape[-1] - center < search + 2:
        report['reason'] = 'not enough boundary context'
        return left, local, report
    for channel, value in enumerate(local.reshape(-1, local.shape[-1])):
        repaired_ranges = []
        diff = value.diff().abs()
        background = torch.cat((diff[:center-search], diff[center+search:]))
        # Averaging stereo hides opposite-polarity clicks and single-channel faults.
        typical = float(torch.quantile(background, .90))
        threshold = max(6 * float(background.median()), 3 * typical, 2e-4)
        lo, hi = center - search, center + search
        edges = (torch.nonzero(diff[lo:hi] > threshold).flatten() + lo).tolist()
        groups = [(first, last) for first, last in _groups(edges, max(2, round(sample_rate * .00025)))
                  if min(abs((first + last) / 2 - position) for position in centers) <= cut_tolerance]
        if len(groups) > 8:
            continue
        for first, last in groups:
            if last - first > max(2, round(sample_rate * .0015)):
                continue
            report['candidates'] += 1
            if not enabled:
                continue
            for half_ms in (.125, .25, .5, 1., 2.):
                half = max(2, round(sample_rate * half_ms / 1000))
                a, b = first - half, last + 1 + half
                if a < 2 or b + 2 >= value.numel():
                    continue
                if any(a <= old_b and old_a <= b for old_a, old_b in repaired_ranges):
                    # Candidate edges are measured on the original signal.
                    # Do not smooth overlapping regions repeatedly in place.
                    break
                before = value[a-1:b+2]
                peak_before = float(before.diff().abs().max())
                u = torch.linspace(0, 1, b-a+1, dtype=value.dtype, device=value.device)
                mix = u.square() * (3 - 2*u)
                bridge = value[a] + (value[b] - value[a]) * mix
                candidate = torch.cat((value[a-1:a], bridge, value[b+1:b+2]))
                peak_after = float(candidate.diff().abs().max())
                limit = min(peak_before * .25, max(1.5 * typical, peak_before * .02, 2e-4))
                if peak_after > limit:
                    continue
                if float(candidate.diff(n=2).abs().max()) > float(before.diff(n=2).abs().max()):
                    continue
                value[a:b+1] = bridge
                repaired_ranges.append((a, b))
                report['repairs'].append({'channel': channel, 'start_sample': left+a,
                    'end_sample': left+b+1, 'peak_delta_before': peak_before,
                    'peak_delta_after': peak_after})
                break
    if report['repairs']:
        report['decision'] = 'DECLICK'
    elif enabled:
        report['reason'] = (
            'broad generated-audio level reset; preserved because export cannot reconstruct missing sound'
            if broad_level_jump else 'no isolated click passed the repair checks'
        )
    return left, local, report


def fuse_one_seam(waveform, seam_sample, sample_rate):
    left, local, report = _repair_local(waveform, int(seam_sample), int(sample_rate))
    if not report['repairs']:
        return waveform, report
    output = waveform.clone()
    output[..., left:left+local.shape[-1]] = local
    return output, report


def apply_audio_fusion(waveform, sample_rate, seam_frames, mode, *, seam_samples=None):
    if mode not in AUDIO_FUSION_OPTIONS:
        raise ValueError(f'unknown LongForge audio repair mode: {mode!r}')
    if waveform.ndim != 3 or int(sample_rate) <= 0:
        raise ValueError('Audio repair needs [B,C,S] and a positive sample rate')
    output = waveform.detach().to(device='cpu', dtype=torch.float32).contiguous()
    if not bool(torch.isfinite(output).all()):
        raise ValueError('decoded LongForge audio contains NaN/Inf')
    reports, copied = [], False
    if seam_samples is not None and len(seam_samples) != len(seam_frames):
        raise ValueError('Explicit audio seam positions disagree with scene joins')
    for index, frame in enumerate(seam_frames):
        import comfy.model_management as mm
        mm.throw_exception_if_processing_interrupted()
        # Export edits can supply the physical PCM splice or the translated
        # native join. Ordinary exports retain their 40 Hz latent clock.
        video_seam = pcm_boundary(frame, sample_rate)
        seam = int(seam_samples[index]) if seam_samples is not None else round_ratio(
            audio_latent_boundary(frame) * int(sample_rate), AUDIO_LATENT_FPS)
        if not 0 < seam < output.shape[-1]:
            raise ValueError('Audio seam is outside the film')
        left, local, report = _repair_local(output, seam, int(sample_rate),
                                            enabled=mode != AUDIO_LATENT_ONLY,
                                            video_seam_sample=video_seam)
        if report['repairs']:
            if not copied:
                output = output.clone()
                copied = True
            output[..., left:left+local.shape[-1]] = local
        report.update(frame=int(frame), video_seam_sample=video_seam)
        reports.append(report)
    return output, reports


def _fade_edges(waveform, sample_rate, *, fade_end=True):
    """3 ms edge ramps avoid a hard onset/cut when playing a standalone clip."""
    length = min(round(sample_rate * .003), waveform.shape[-1] // 2)
    if length < 2:
        return waveform
    waveform = waveform.clone()
    ramp = torch.linspace(0, 1, length, dtype=waveform.dtype, device=waveform.device)
    ramp = ramp.square() * (3 - 2*ramp)
    waveform[..., :length] *= ramp
    if fade_end:
        waveform[..., -length:] *= ramp.flip(0)
    return waveform


def decode_continuous_audio(audio_vae, audio_latent, total_frames, *, start_frame=0, trim_start_frames=0, fade_edges=False):
    """Crop on the absolute PCM grid, including a preview's 40 Hz origin offset."""
    if start_frame < 0 or not 0 <= trim_start_frames < total_frames:
        raise ValueError('Invalid audio decode window')
    audio = audio_vae.decode(audio_latent).movedim(-1, 1)
    std = torch.std(audio, dim=[1, 2], unbiased=False, keepdim=True) * 5.0
    audio = (audio/std.clamp_min(1.0)).detach().to(device='cpu', dtype=torch.float32).contiguous()
    if audio.ndim != 3 or not bool(torch.isfinite(audio).all()):
        raise ValueError('decoded continuous LongForge audio is invalid')
    sr = int(getattr(audio_vae, 'audio_sample_rate_output', getattr(audio_vae, 'audio_sample_rate', 32000)))
    expected_decoded = round_ratio(audio_latent.shape[-1] * sr, AUDIO_LATENT_FPS)
    if abs(expected_decoded - audio.shape[-1]) > round(sr * .050):
        raise ValueError('continuous audio VAE output differs from its latent timeline by more than 50ms')
    origin = round_ratio(audio_latent_boundary(start_frame) * sr, AUDIO_LATENT_FPS)
    first = pcm_boundary(start_frame + trim_start_frames, sr) - origin
    stop = pcm_boundary(start_frame + total_frames, sr) - origin
    output = torch.zeros((*audio.shape[:-1], stop-first), dtype=audio.dtype)
    a, b = max(0, first), min(stop, audio.shape[-1])
    if b > a:
        fragment = audio[..., a:b]
        if fade_edges:
            fragment = _fade_edges(fragment, sr)
        output[..., a-first:b-first] = fragment
    return {'waveform': output, 'sample_rate': sr}
