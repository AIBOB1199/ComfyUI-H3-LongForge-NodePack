"""Phase-aligned continuation from an earlier point in a saved take."""
from __future__ import annotations

import math

from . import storage
from .core.audio_transition import TRANSITION_KEY
from .core.timeline import H3Timeline, LATENT_TIMELINE_KEY, audio_latent_boundary

METHOD = 'GEIRU DROP'
DROP_FRAMES = 17
RELEASE_TOKENS = 12


def enabled(video):
    return bool(video.get('geiru_drop') and video.get('continuation_method', 'PROTECTED') == 'PROTECTED')


def cut_info(meta):
    cut = (meta.get('provenance') or {}).get('continuation_cut')
    return cut if cut and cut.get('method') == METHOD else None


def source_cut(reference, meta, *, validate_edits=True):
    """Return the end shift and the full take that owns the discarded audio."""
    existing = cut_info(meta)
    if existing:
        storage.decode_source_reference(reference)
        return 0, existing['source_take']
    if (meta.get('provenance') or {}).get('continuation_cut'):
        raise ValueError('Geiru Drop needs an uncut take. Restore the original from Saved chains first.')
    from .export import trim
    first, end = trim.visible_window(meta)
    if end - DROP_FRAMES <= first:
        raise ValueError('Geiru Drop needs more than 17 visible frames in the preceding scene.')
    if validate_edits:
        from .retake import state
        if state(reference)['edits']:
            raise ValueError('Undo the preceding scene’s retakes before using Geiru Drop.')
        selection = trim.scene_settings(storage.resolve_file(reference['file']).parent.parent, reference, meta)
        if selection['in_frame'] >= end - first - DROP_FRAMES:
            raise ValueError('The preceding scene’s export trim keeps only frames removed by Geiru Drop. Adjust its Trim In.')
    return DROP_FRAMES, reference


def apply_sound_release(target, reference, join_frame):
    """Condition new audio from the discarded tail, leaving the old overlap exact."""
    import torch
    from comfy.nested_tensor import NestedTensor
    from .before import read_audio_window

    source_meta = storage.read_take_header(reference)
    dropped = read_audio_window(reference, source_meta, join_frame, join_frame + DROP_FRAMES)
    time = target[LATENT_TIMELINE_KEY]
    join = audio_latent_boundary(join_frame) - audio_latent_boundary(time['start_frame'])
    video, audio = target['samples'].unbind()
    video_mask, audio_mask = target['noise_mask'].unbind()
    # Keep at least one fully open audio token, even on the shortest valid scene.
    held = min(dropped.shape[-1], audio.shape[-1] - join - 1)
    if held < 1:
        raise ValueError('The new scene is too short for Sound Release.')
    release = min(held, RELEASE_TOKENS)
    stop = join + held
    audio[..., join:stop] = dropped[..., :held].to(audio)
    audio_mask[..., join:stop] = 0
    ramp = [(1 - math.cos(math.pi * i / (release + 1))) / 2 for i in range(1, release + 1)]
    audio_mask[..., stop-release:stop] = torch.tensor(ramp, device=audio_mask.device, dtype=audio_mask.dtype)
    target['samples'] = NestedTensor((video, audio))
    target['noise_mask'] = NestedTensor((video_mask, audio_mask))
    return {'held_tokens': held, 'release_tokens': release, 'join_frame': join_frame}


def save_shortened(name, reference):
    """Save a new parent while retaining the full source window for VAE decoding."""
    from comfy.nested_tensor import NestedTensor
    from .runtime.direct_core import video_steps_for_pixel_frames
    from .runtime.last_frame import HANDOVER_KEY

    meta = storage.read_take_header(reference)
    drop, _ = source_cut(reference, meta)
    if drop != DROP_FRAMES:
        raise ValueError('The preceding take is already shortened.')
    streams = ('video', 'audio', 'delivery_video') if (meta.get('delivery') or {}).get('enabled') else ('video', 'audio')
    tensors, meta, verified = storage.read_take(reference, streams=streams)
    full = H3Timeline.from_dict(meta['timeline'])
    cut = H3Timeline(full.start_frame, full.end_frame-drop, full.continuation_depth)
    steps = video_steps_for_pixel_frames(cut.frames)
    tokens = audio_latent_boundary(cut.end_frame) - audio_latent_boundary(cut.start_frame)
    latent = {
        'samples': NestedTensor((tensors['video'][:, :, :steps], tensors['audio'][..., :tokens])),
        LATENT_TIMELINE_KEY: cut.as_dict(),
        storage.CONTEXT_KEY: meta['context_frames'],
        storage.PRESERVE_KEY: meta.get('preserve_audio', True),
    }
    for saved, key in (('parent', storage.PARENT_KEY), ('audio_transition', TRANSITION_KEY),
                       ('video_handover', HANDOVER_KEY)):
        if meta.get(saved):
            latent[key] = meta[saved]
    if 'delivery_video' in tensors:
        latent[storage.DELIVERY_VIDEO_KEY] = tensors['delivery_video'][:, :, :steps]
    storage.copy_locked_pcm(verified, meta, latent)
    from .recovery import shortened_provenance
    provenance = shortened_provenance(verified, meta)
    provenance['continuation_cut'] = {'method': METHOD, 'source_take': verified}
    short, short_meta = storage.save_take(latent, name, meta['label'], provenance)
    return short, short_meta, meta
