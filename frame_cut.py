"""Immutable, phase-safe scene shortening for decoded-image LAST FRAME continuation."""
from __future__ import annotations

import copy
import hashlib
import json
import logging

from . import project, storage
from .core.timeline import H3Timeline, LATENT_TIMELINE_KEY
from .runtime.direct_core import video_steps_for_pixel_frames, audio_steps_for_window
from .version import VERSION

LOG = logging.getLogger('LongForge')


def _selection(body: dict):
    if body.get('continuation_method') != 'LAST FRAME':
        raise ValueError('Continue here is available only for LAST FRAME.')
    name, revision, scene, frame = body.get('name'), body.get('revision'), body.get('scene'), body.get('frame')
    if not isinstance(revision, str) or not revision:
        raise ValueError('Open the saved project before choosing a continuation point.')
    if type(scene) is not int or scene < 1 or type(frame) is not int or frame < 0:
        raise ValueError('Select a saved scene and a non-negative frame.')
    head = project.read_head(name)
    if not head or head['revision'] != revision:
        raise ValueError('The saved film changed. Refresh the project and choose the frame again.')
    ref, meta = project.scene_take(name, head, scene)
    from .retake import state as retake_state
    if retake_state(ref)['edits']:
        raise ValueError('Continue here uses base latents. Undo active retakes on this take first.')
    expected = body.get('take')
    if not isinstance(expected, dict) or expected != ref:
        raise ValueError('The saved scene changed. Reload its preview and choose the frame again.')
    timeline = meta['timeline']
    frames = timeline['end_frame']-timeline['start_frame']
    context = int(meta.get('context_frames',0))
    padding = int(((meta.get('provenance') or {}).get('source_import') or {}).get('leading_pad_frames',0))
    hidden = context+padding
    visible = frames-hidden
    if frame >= visible:
        raise ValueError('The chosen frame is outside this scene preview.')
    keep = 5+17*((hidden+frame+1-5)//17)
    required = body.get('required_source_frames', 5)
    if type(required) is not int or not 5 <= required <= 1000000:
        raise ValueError('Invalid required continuation context.')
    minimum = max(5+17*max(0, (hidden-5)//17+1), 5+17*max(0, (required-5+16)//17))
    if keep < minimum:
        raise ValueError(f'Choose a later frame: the first valid continuation point is frame {minimum-hidden-1} (0-based).')
    next_audio=body.get('next_audio')
    if next_audio is not None:
        if not isinstance(next_audio,dict) or next_audio.get('mode') not in ('HARD','SOFT','OFF'):
            raise ValueError('Invalid next-scene audio settings.')
        if next_audio.get('mode')=='SOFT' and next_audio.get('continuity_mode','MANUAL')=='MANUAL':
            overlap=next_audio.get('context_frames')
            soft=next_audio.get('soft_steps')
            if type(overlap) is not int or overlap<5 or (overlap-5)%17 or overlap>keep or type(soft) is not int or soft not in (4,8):
                raise ValueError('Invalid next-scene audio settings.')
            from .core.audio_transition import make_transition
            make_transition(timeline['start_frame']+keep-overlap,overlap,soft)
    result = {'scene':scene, 'requested_frame':frame, 'frame':keep-hidden-1,
              'time_seconds':(keep-hidden-1)/24, 'visible_frames':keep-hidden,
              'keep_frames':keep, 'source_end_frame':timeline['end_frame'],
              'end_frame':timeline['start_frame']+keep, 'later_scenes':head['cursor']-scene,
              'unchanged':keep==frames and scene==head['cursor'], 'revision':revision, 'take':ref,
              'required_source_frames':required}
    from .export.trim import scene_settings
    trim = scene_settings(project.project_dir(name), ref, meta)
    if keep - hidden <= trim['in_frame']:
        raise ValueError('Continue here would remove the entire kept range. Choose a later frame or reset Trim In.')
    result['trim_revision'] = trim['revision']
    if next_audio is not None:result['next_audio']=next_audio
    # The confirm token binds the displayed snap, scene, immutable source and head.
    result['token'] = hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()
    return head, ref, meta, result


def propose(body: dict) -> dict:
    """Read only; no shortening until the displayed proposal is confirmed."""
    return _selection(body)[-1]


def apply(body: dict) -> dict:
    name = body.get('name')
    with project.operation_lock(name):
        head, ref, meta, choice = _selection(body)
        if body.get('confirm') != choice['token']:
            raise ValueError('The continuation point changed. Review and confirm it again.')
        if choice['unchanged']:
            return dict(project.status(name), cut=choice, unchanged=True)
        from .export.streaming import assemble_audio
        with storage.fresh_digests():
            chain = storage.chain(ref)
            if len(chain) != choice['scene']:
                raise ValueError('The scene chain is inconsistent. Use Recover project or Saved chains.')
            audio, _ = assemble_audio(chain)
            del audio
            storage.verify_video_handover(chain)
            storage.verify_decode_sources(chain)
        streams=('video','audio','delivery_video') if (meta.get('delivery') or {}).get('enabled') else ('video','audio')
        tensors, meta, verified = storage.read_take(ref,streams=streams)
        if verified != ref:
            raise ValueError('The source scene checksum changed. Nothing was saved.')
        time = meta['timeline']
        timeline = H3Timeline(time['start_frame'],choice['end_frame'],time['continuation_depth'])
        steps = video_steps_for_pixel_frames(choice['keep_frames'])
        audio_steps = audio_steps_for_window(timeline.start_frame,timeline.end_frame)
        from comfy.nested_tensor import NestedTensor
        latent = {'samples':NestedTensor((tensors['video'][:,:,:steps].contiguous().clone(),
                                         tensors['audio'][...,:audio_steps].contiguous().clone())),
                  LATENT_TIMELINE_KEY:timeline.as_dict(),
                  storage.CONTEXT_KEY:int(meta.get('context_frames',0)),
                  storage.PRESERVE_KEY:bool(meta.get('preserve_audio',True))}
        if meta.get('parent'):
            latent[storage.PARENT_KEY] = meta['parent']
        if meta.get('audio_transition'):
            from .core.audio_transition import TRANSITION_KEY
            latent[TRANSITION_KEY] = copy.deepcopy(meta['audio_transition'])
        if meta.get('video_handover'):
            from .runtime.last_frame import HANDOVER_KEY
            latent[HANDOVER_KEY] = copy.deepcopy(meta['video_handover'])
        if 'delivery_video' in tensors:
            latent[storage.DELIVERY_VIDEO_KEY] = tensors['delivery_video'][:,:,:steps].contiguous().clone()
        storage.copy_locked_pcm(verified, meta, latent)
        from .recovery import shortened_provenance
        provenance = shortened_provenance(ref, meta)
        provenance['longforge_version']=VERSION
        provenance['continuation_cut'] = dict(choice, source_take=ref,
            decode_source_take=storage.decode_source_reference(ref), method='LAST FRAME')
        # The saved format and global generation settings remain unchanged.
        story = copy.deepcopy(head.get('story') or [])
        label = f"Scene {choice['scene']} · frame {choice['frame']+1}"
        new_head = project.commit(name, head, latent, label, choice['scene'], story, provenance,
                                  hashlib.sha256(json.dumps(story,ensure_ascii=False,sort_keys=True).encode()).hexdigest(),
                                  trim_source=(ref, meta))
        if choice['scene'] == 1:
            # The beginning of Scene 1 is unchanged: its saved Before scenes stay in the film.
            from .before import keep_after_scene_one_cut
            keep_after_scene_one_cut(name, head, new_head)
        LOG.info('LAST FRAME cut: scene %s, visible frame %s -> %s; end %s -> %s; video %s steps, audio %s steps; original take kept',
                 choice['scene'],choice['requested_frame'],choice['frame'],time['end_frame'],timeline.end_frame,steps,audio_steps)
        return dict(project.status(name), cut=choice, unchanged=False, previous_revision=head['revision'])
