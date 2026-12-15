"""REPLACE SELECTED: remake one saved scene and keep the scenes after it.

Every LongForge scene stores an exact copy of its parent's tail (video latent
steps and, with audio continuity, audio tokens). To keep the scenes after the
replaced one valid, the new scene is generated with its last N frames pinned to
the old scene's ending (N = the protected overlap of the following scene).
The following takes are then re-published with a new ``parent`` pointer: only
their safetensors metadata header is rewritten, tensor bytes are copied
unchanged. Old takes stay on disk and remain available through Saved chains.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import struct
import tempfile
import time
import uuid
from pathlib import Path

import comfy.nested_tensor

from . import storage
from .core.timeline import LATENT_TIMELINE_KEY, audio_latent_boundary
from .runtime.direct_core import (
    _extract_h3_av_streams, _mask_streams, _require_h3_av_mask_support,
    video_steps_for_pixel_frames,
)
from .runtime.h3_mask_compat import ensure_h3_denoise_mask_velocity_compat

ACTION = 'REPLACE SELECTED'
MIN_FREE_STEPS = 5


def _check_replacement_take(meta):
    provenance = (meta or {}).get('provenance') or {}
    if provenance.get('continuation_cut'):
        raise ValueError('REPLACE SELECTED cannot rewrite a shortened take. Restore its full version in Saved chains.')
    if provenance.get('source_import'):
        raise ValueError('REPLACE SELECTED does not support an imported source in the replaced scene or its suffix.')


def plan(name, head, scene):
    """Collect the old scene tail and the takes that follow it (headers only for the latter)."""
    from . import project
    scene, cursor = int(scene), int(head['cursor'])
    old_ref, old_meta = project.scene_take(name, head, scene)
    _check_replacement_take(old_meta)
    later = [project.scene_take(name, head, i) for i in range(scene + 1, cursor + 1)]
    for _, meta in later:
        _check_replacement_take(meta)
    following = later[0][1]
    context = int(following.get('context_frames', 0))
    steps = video_steps_for_pixel_frames(context)
    tensors, _, old_ref = storage.read_take(old_ref, streams=('video', 'audio'))
    delivery_tail = (storage.load_output_video_tail(old_ref, context)
                     if (old_meta.get('delivery') or {}).get('enabled') else None)
    if tensors['video'].shape[2] < steps + MIN_FREE_STEPS:
        raise ValueError('The scene is too short to pin the overlap of the next scene.')
    return {'scene': scene, 'cursor': cursor, 'old_ref': old_ref, 'old_meta': old_meta, 'later': later,
            'old_video': tensors['video'], 'old_audio': tensors['audio'],
            'old_delivery': delivery_tail, 'context': context,
            'pin_audio': bool(following.get('preserve_audio', True))}


def _pin_latent(latent, info):
    video, audio = _extract_h3_av_streams(latent, 'REPLACE target')
    old_video, old_audio = info['old_video'], info['old_audio']
    if tuple(video.shape) != tuple(old_video.shape) or tuple(audio.shape) != tuple(old_audio.shape):
        raise ValueError(
            'The new scene has a different length than the saved one '
            f'(video {tuple(video.shape[2:3])} vs {tuple(old_video.shape[2:3])} steps, '
            f'audio {audio.shape[-1]} vs {old_audio.shape[-1]} tokens). REPLACE SELECTED keeps the later scenes, '
            'so the scene length and overlap must stay the same. Use the original duration/overlap settings.')
    steps = video_steps_for_pixel_frames(info['context'])
    video_mask, audio_mask = _mask_streams(latent, video, audio)
    head_steps = int((video_mask[0, 0, :, 0, 0] == 0).sum().item())
    if video.shape[2] - head_steps - steps < MIN_FREE_STEPS:
        raise ValueError('The start overlap and the pinned ending leave no room to generate this scene.')
    out_video = video.clone()
    out_video[:, :, -steps:] = old_video[:, :, -steps:].to(device=video.device, dtype=video.dtype)
    video_mask[:, :, -steps:] = 0.0
    out_audio = audio
    if info['pin_audio']:
        end = int(info['old_meta']['timeline']['end_frame'])
        a_steps = audio_latent_boundary(end) - audio_latent_boundary(end - info['context'])
        if a_steps >= audio.shape[-1]:
            raise ValueError('Pinned audio ending does not fit into the scene.')
        out_audio = audio.clone()
        out_audio[..., -a_steps:] = old_audio[..., -a_steps:].to(device=audio.device, dtype=audio.dtype)
        audio_mask[..., -a_steps:] = 0.0
    out = dict(latent)
    out['samples'] = comfy.nested_tensor.NestedTensor((out_video, out_audio))
    out['noise_mask'] = comfy.nested_tensor.NestedTensor((video_mask, audio_mask))
    return out


def apply_pin(conditioning, target, guide_protected, info):
    """Pin the ending of the target (and of the GUIDE-mode protected copy) to the old scene."""
    _require_h3_av_mask_support()
    ensure_h3_denoise_mask_velocity_compat()
    old = info['old_meta']['timeline']
    timeline = target.get(LATENT_TIMELINE_KEY)
    if timeline is not None and (int(timeline['start_frame']), int(timeline['end_frame'])) != (
            int(old['start_frame']), int(old['end_frame'])):
        raise ValueError(
            f"The new scene would cover frames [{timeline['start_frame']},{timeline['end_frame']}) instead of "
            f"[{old['start_frame']},{old['end_frame']}). REPLACE SELECTED needs the same length and overlap as the "
            'saved scene (AUTO continuity may pick another overlap: use MANUAL).')
    target = _pin_latent(target, info)
    if guide_protected is not None:
        guide_protected = _pin_latent(guide_protected, info)
    frames = int(old['end_frame']) - int(old['start_frame'])
    cut = frames - info['context']
    out = []
    for embedding, metadata in conditioning:
        md = dict(metadata)
        if 'minimax_keyframes' in md:
            md['minimax_keyframes'] = [
                k for k in (md['minimax_keyframes'] or [])
                if not float(k.get('resolved_frame_index', k.get('frame_index', 0))) >= cut]
        out.append([embedding, md])
    return out, target, guide_protected


def _write_with_metadata(source, destination, meta):
    """Copy a safetensors file, replacing only its ``longforge`` metadata string."""
    with open(source, 'rb') as src:
        size = struct.unpack('<Q', src.read(8))[0]
        header = json.loads(src.read(size))
        data_start = 8 + size
        header['__metadata__'] = dict(header.get('__metadata__') or {}, longforge=storage._json(meta))
        raw = json.dumps(header, separators=(',', ':')).encode('utf-8')
        raw += b' ' * ((-len(raw)) % 8)
        with open(destination, 'wb') as out:
            out.write(struct.pack('<Q', len(raw)))
            out.write(raw)
            src.seek(data_start)
            for block in iter(lambda: src.read(8 * 1024 * 1024), b''):
                out.write(block)
            out.flush()
            os.fsync(out.fileno())


def _relink(name, source_ref, source_meta, parent_ref, scene, *, timeline=None, story=None):
    from . import project
    meta = copy.deepcopy(source_meta)
    label = re.sub(r'[^\w-]+', '_', str(meta.get('label', '')), flags=re.UNICODE).strip('_')[:40] or 'take'
    take_id = time.strftime('%Y%m%d_%H%M%S') + '__' + label + '__' + uuid.uuid4().hex[:16]
    meta['take_id'] = take_id
    meta['created_at'] = time.time()
    meta['parent'] = {'file': parent_ref['file'], 'sha256': parent_ref['sha256']}
    if timeline is not None:
        shift = int(timeline['start_frame']) - int(meta['timeline']['start_frame'])
        if shift % 3:
            raise ValueError('Re-linked audio must retain its 40 Hz phase.')
        meta['timeline'] = dict(timeline)
        if meta.get('audio_transition'):
            for key in ('soft_start_audio_step', 'soft_end_audio_step'):
                meta['audio_transition'][key] += shift * 40 // 24
        if meta.get('video_handover'):
            meta['video_handover']['source_frame'] += shift
    saved = meta.get('provenance') or {}
    if story and saved.get('recovery'):
        from .recovery import relink_snapshot
        saved['recovery'] = relink_snapshot(saved['recovery'], story,
                                            meta['timeline']['continuation_depth'] + 1)
    if meta.get('video_handover'):
        # Tensor payload and the pinned source ending are retained; the immutable
        # parent file now has a different metadata header and therefore a new SHA.
        meta['video_handover']['source_sha256'] = parent_ref['sha256']
    meta['spliced'] = {'replaced_scene': int(scene), 'previous_take': {'file': source_ref['file'], 'sha256': source_ref.get('sha256')},
                       'previous_parent': source_meta.get('parent')}
    if timeline is not None:
        meta['spliced'].update(operation='BRIDGE', previous_timeline=source_meta['timeline'])
    take_dir = project.project_dir(name) / 'takes'
    fd, temp = tempfile.mkstemp(prefix='.pending-', dir=take_dir)
    os.close(fd)
    final = take_dir / f'{take_id}.safetensors'
    try:
        _write_with_metadata(storage.resolve_file(source_ref), temp, meta)
        sha = storage.digest(temp)
        storage.publish_once(temp, final)
    finally:
        Path(temp).unlink(missing_ok=True)
    ref = {'file': final.relative_to(storage.output_root()).as_posix(), 'sha256': sha}
    storage.read_take_header(ref)  # validates the rewritten header
    from .retake import inherit
    inherit(source_ref, ref)
    return ref, meta


def commit(name, expected, latent, label, scene, job_story, provenance, info):
    """Save the new scene, re-parent the later takes, verify the chain, then move the head."""
    from . import project
    from .export.streaming import assemble_audio
    scene = int(scene)
    with project.commit_lock(name):
        current = project.read_head(name)
        if not project.same_head(current, expected):
            raise RuntimeError('The project changed during generation. Current history was preserved; run again from its new head.')
        new_ref, new_meta = storage.save_take(latent, name, label, provenance)
        old_t, new_t = info['old_meta']['timeline'], new_meta['timeline']
        if (old_t['start_frame'], old_t['end_frame'], old_t['continuation_depth']) != (
                new_t['start_frame'], new_t['end_frame'], new_t['continuation_depth']):
            raise ValueError('The replaced scene does not cover the same frames. The film was not changed; '
                             'the new take stays available in Saved chains.')
        parent, last_meta = new_ref, new_meta
        relinked = []
        base = current.get('story') or []
        story = []
        for i in range(max(len(job_story), len(base))):
            keep_saved = i < info['cursor'] and i != scene - 1 and i < len(base)
            item = job_story[i] if i < len(job_story) else base[i]
            story.append(copy.deepcopy(base[i]) if keep_saved else copy.deepcopy(item))
        for source_ref, source_meta in info['later']:
            parent, last_meta = _relink(name, source_ref, source_meta, parent, scene, story=story)
            relinked.append((source_ref, parent, source_meta, last_meta))
        with storage.fresh_digests():
            takes = storage.chain(parent)
            if len(takes) != info['cursor']:
                raise ValueError('Re-linked chain has the wrong length. The film was not changed.')
            audio, _ = assemble_audio(takes)
            del audio
            storage.verify_video_handover(takes)
        # Publish the extra range entries first. Old entries remain valid for
        # Saved chains; if head publication fails, the new ones are simply unused.
        from .export.trim import relink_ranges
        relink_ranges(project.project_dir(name), relinked)
        _copy_thumbnails(relinked)
        story_hash = hashlib.sha256(json.dumps(story, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        head = {'schema': 1, 'revision': uuid.uuid4().hex, 'take': parent, 'cursor': int(info['cursor']),
                'end_frame': last_meta['timeline']['end_frame'], 'label': current.get('label', ''), 'preview': None,
                'story_hash': story_hash, 'story': story,
                'source_padding_frames': int(project.source_padding(name, current))}
        from .before import carry
        carry(current, head, changed=scene == 1)
        project.write_head(name, head, 'replace scene')
        root = project.project_dir(name)
        try:
            project.atomic_json(root / 'story.json', story)
        except OSError:
            pass
        try:
            project.write_run_settings(name, (provenance or {}).get('video'), (provenance or {}).get('sampling'),
                                       (provenance or {}).get('hq'), (provenance or {}).get('refmod_settings'))
        except OSError:
            pass
        return head, new_ref


def _copy_thumbnails(relinked):
    """Reuse stills, without copying recovery videos containing the old graph."""
    import shutil
    import logging
    from .preview import available_preview_paths, cached_preview_paths
    for source, target, _, _ in relinked:
        old = available_preview_paths(source)
        for mode in (None, 'NONE', 'RECOVERY'):
            new = cached_preview_paths(target, mode)
            for key in ('thumbnail', 'poster'):
                if old[key].is_file():
                    try:
                        shutil.copyfile(old[key], new[key])
                    except OSError:
                        logging.getLogger('LongForge').warning('Scene replaced; a thumbnail could not be copied')
