"""Insert a two-ended latent bridge into an immutable saved film."""
from __future__ import annotations

import copy
import hashlib
import json
import uuid

from . import project, storage
from .core.duration import duration_plan
from .core.timeline import LATENT_TIMELINE_KEY, audio_latent_boundary

ACTION = 'BRIDGE'


def make_job(name, head, story, selected_scene, data, before_scene=0):
    if not head or int(head['cursor']) < 2:
        raise ValueError('Bridge needs at least two saved numbered scenes.')
    if before_scene:
        raise ValueError('Select a numbered left scene for Bridge.')
    try:
        spec = json.loads(data) if isinstance(data, str) else data
    except (TypeError, ValueError):
        raise ValueError('Invalid Bridge settings. Choose its scenes again.') from None
    if not isinstance(spec, dict) or spec.get('revision') != head['revision']:
        raise ValueError('The saved film changed. Choose the Bridge scenes again.')
    left, right = selected_scene, spec.get('right_scene')
    if (type(left) is not int or type(right) is not int
            or not 1 <= left < right <= head['cursor']):
        raise ValueError('Bridge needs a saved left scene and a later saved right scene.')
    prompt = spec.get('prompt')
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError('Write the Bridge prompt before running.')
    if len(story) < head['cursor']:
        raise ValueError('Open project to restore the saved scene list before using Bridge.')
    item = {'name': f'Bridge {left} to {right}', 'prompt': prompt.strip()}
    merged = copy.deepcopy(story[:left] + [item] + story[right - 1:])
    return {'name': name, 'action': ACTION, 'head': head, 'indices': [left], 'story': merged,
            'run_mode': 'ONE SCENE', 'export_when_done': False, 'start_cursor': left,
            'selected_scene': left, 'vary_nonce': 0,
            'before': {'story': [], 'indices': [], 'scene': 0, 'saved': 0},
            'bridge': {'left': left, 'right': right},
            'story_hash': hashlib.sha256(json.dumps(merged, ensure_ascii=False, sort_keys=True).encode()).hexdigest()}


def prepare(job, requested):
    """Resolve the two anchors and an audio-phase-preserving frame window."""
    from .runtime.direct_core import video_steps_for_pixel_frames
    from .runtime.last_frame import is_last_frame
    from .export.trim import read_settings, scene_settings
    left, right = job['bridge']['left'], job['bridge']['right']
    takes = storage.chain(job['head']['take'])
    if len(takes) != job['head']['cursor']:
        raise ValueError('The saved scene cursor differs from its chain. Recover the project first.')
    storage.verify_decode_sources(takes)
    left_ref, left_meta = takes[left - 1]
    right_ref, right_meta = takes[right - 1]
    suffix = takes[right - 1:]
    if (left_meta.get('provenance') or {}).get('continuation_cut') or any(
            (meta.get('provenance') or {}).get('continuation_cut') for _, meta in suffix):
        raise ValueError('Bridge cannot use a shortened take here. Restore its full version in Saved chains.')
    if is_last_frame(right_meta):
        raise ValueError('The right Bridge scene needs a PROTECTED or GUIDE overlap. Choose another right scene.')
    trims = read_settings(project.project_dir(job['name']))
    a = scene_settings(project.project_dir(job['name']), left_ref, left_meta, trims)
    b = scene_settings(project.project_dir(job['name']), right_ref, right_meta, trims)
    if a['out_frame'] != a['visible_frames'] or b['in_frame'] != 0:
        raise ValueError('Reset Trim Out of the left Bridge scene and Trim In of the right scene first. '
                         'Bridge uses their saved latent edges.')
    context = requested['overlap_frames']
    if type(context) is not int or context < 5 or (context - 5) % 17:
        raise ValueError('Bridge overlap must follow the H3 grid 5 + 17*k.')
    left_time, right_time = left_meta['timeline'], right_meta['timeline']
    if context > left_time['end_frame'] - left_time['start_frame']:
        raise ValueError('The left Bridge scene is shorter than the selected overlap.')
    tail = int(right_meta['context_frames'])
    start = left_time['end_frame'] - context
    frames = duration_plan(requested, context)['frames']
    head_steps = video_steps_for_pixel_frames(context)
    tail_steps = video_steps_for_pixel_frames(tail)
    if video_steps_for_pixel_frames(frames) - head_steps - tail_steps < 5:
        raise ValueError('The two Bridge overlaps leave too little room. Increase the scene duration.')
    # A shift by three frames is an integer number of 40 Hz audio tokens.
    # Pick the nearest H3 window with that phase, retaining every successor's
    # exact audio payload and its soft-transition coordinates.
    candidates = [frames + 17 * step for step in range(-2, 3)]
    candidates = [count for count in candidates if count >= 5
                  and video_steps_for_pixel_frames(count) - head_steps - tail_steps >= 5
                  and (start + count - tail - right_time['start_frame']) % 3 == 0]
    if not candidates:
        raise ValueError('Increase the Bridge duration to fit both protected ends and the audio grid.')
    actual = min(candidates, key=lambda count: (abs(count - frames), -count))
    shift = start + actual - tail - right_time['start_frame']
    video = dict(requested, frames=actual, duration_mode='WINDOW FRAMES', continuity_mode='MANUAL',
                 continuation_method='PROTECTED', audio_history_frames=0)
    for meta in (left_meta, right_meta):
        shape = (meta.get('provenance') or {}).get('video') or {}
        if shape.get('width') and (shape['width'], shape['height']) != (video['width'], video['height']):
            raise ValueError('Bridge resolution must match both saved scenes.')
    info = dict(job['bridge'], left_ref=left_ref, left_meta=left_meta, right_ref=right_ref,
                right_meta=right_meta, suffix=suffix, context=tail, shift=shift,
                requested_frames=frames, frames=actual, trim_revision=trims['revision'])
    return video, info


def pin(conditioning, target, info):
    """Protect the new ending with the right scene's original hidden head."""
    import comfy.nested_tensor
    from .runtime.direct_core import _extract_h3_av_streams, _mask_streams, video_steps_for_pixel_frames
    video, audio = _extract_h3_av_streams(target, 'Bridge target')
    anchor_v, anchor_a, _ = storage.read_head_slices(info['right_ref'], 0, info['context'])
    steps = video_steps_for_pixel_frames(info['context'])
    if video.shape[:2] != anchor_v.shape[:2] or video.shape[3:] != anchor_v.shape[3:]:
        raise ValueError('Bridge base-video geometry differs from its right scene.')
    mask_v, mask_a = _mask_streams(target, video, audio)
    held = int((mask_v[0, 0, :, 0, 0] == 0).sum().item())
    if video.shape[2] - held - steps < 5:
        raise ValueError('The two Bridge overlaps leave too little room to generate.')
    video = video.clone()
    video[:, :, -steps:] = anchor_v.to(device=video.device, dtype=video.dtype)
    mask_v[:, :, -steps:] = 0.0
    if info['right_meta'].get('preserve_audio', True):
        end = target[LATENT_TIMELINE_KEY]['end_frame']
        tokens = audio_latent_boundary(end) - audio_latent_boundary(end - info['context'])
        if tokens != anchor_a.shape[-1] or tokens >= audio.shape[-1]:
            raise ValueError('Bridge audio phase disagrees with the right scene.')
        audio = audio.clone()
        audio[..., -tokens:] = anchor_a.to(device=audio.device, dtype=audio.dtype)
        mask_a[..., -tokens:] = 0.0
    out = dict(target, samples=comfy.nested_tensor.NestedTensor((video, audio)),
               noise_mask=comfy.nested_tensor.NestedTensor((mask_v, mask_a)))
    cut = info['frames'] - info['context']
    cleaned = []
    for embedding, metadata in conditioning:
        md = dict(metadata)
        if 'minimax_keyframes' in md:
            md['minimax_keyframes'] = [key for key in md['minimax_keyframes'] or []
                if float(key.get('resolved_frame_index', key.get('frame_index', 0))) < cut]
        cleaned.append([embedding, md])
    return cleaned, out


def delivery_tail(info):
    if not (info['right_meta'].get('delivery') or {}).get('enabled'):
        return None
    return storage.read_head_slices(info['right_ref'], 0, info['context'], delivery=True)[0]


def commit(job, latent, label, provenance, info):
    """Publish the new chain only after validating all preserved successors."""
    from . import replace_scene
    from .before import carry
    from .export.streaming import assemble_audio
    from .export.trim import read_settings, relink_ranges
    name = job['name']
    with project.commit_lock(name):
        current = project.read_head(name)
        if not project.same_head(current, job['head']):
            raise RuntimeError('The project changed during Bridge generation. Open it again before retrying.')
        root = project.project_dir(name)
        if read_settings(root)['revision'] != info['trim_revision']:
            raise ValueError('Export trims changed during Bridge generation. Run again from the current trims.')
        provenance = dict(provenance, bridge={
            'source_film': job['head']['take'],
            'left': info['left_ref'], 'right': info['right_ref'], 'left_scene': info['left'],
            'right_scene': info['right'], 'right_context_frames': info['context'],
            'timeline_shift_frames': info['shift'], 'requested_frames': info['requested_frames']})
        new_ref, new_meta = storage.save_take(latent, name, label, provenance)
        parent, last_meta, relinked = new_ref, new_meta, []
        for position, (source, meta) in enumerate(info['suffix'], info['left'] + 2):
            timeline = dict(meta['timeline'], start_frame=meta['timeline']['start_frame'] + info['shift'],
                            end_frame=meta['timeline']['end_frame'] + info['shift'],
                            continuation_depth=position - 1)
            parent, last_meta = replace_scene._relink(name, source, meta, parent, info['left'] + 1,
                                                      timeline=timeline, story=job['story'])
            relinked.append((source, parent, meta, last_meta))
        expected_count = info['left'] + 1 + len(info['suffix'])
        with storage.fresh_digests():
            takes = storage.chain(parent)
            if len(takes) != expected_count:
                raise ValueError('The Bridge chain has an invalid scene count. Restore the saved film.')
            audio, _ = assemble_audio(takes)
            del audio
            storage.verify_video_handover(takes)
            storage.verify_decode_sources(takes)
        relink_ranges(root, relinked)
        replace_scene._copy_thumbnails(relinked)
        story = copy.deepcopy(job['story'])
        head = {'schema': 1, 'revision': uuid.uuid4().hex, 'take': parent, 'cursor': expected_count,
                'end_frame': last_meta['timeline']['end_frame'], 'label': current.get('label', ''),
                'preview': None, 'story': story, 'story_hash': job['story_hash'],
                'source_padding_frames': int(project.source_padding(name, current)),
                'bridge': {'source_revision': job['head']['revision'], 'scene': info['left'] + 1,
                           'left_scene': info['left'], 'right_scene': info['right']}}
        carry(current, head, changed=False)
        project.write_head(name, head, 'bridge scenes')
        try:
            project.atomic_json(root / 'story.json', story)
        except OSError:
            pass
        return head, new_ref
