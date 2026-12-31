from __future__ import annotations
import hashlib
import json
import logging
import time
import inspect
from functools import wraps
from . import storage, project, recovery, hq, cache, continuity, replace_scene, saved_hq, seam_continuation
from . import before as before_scenes
from .native import NativeRunner
from .runtime.direct_core import apply_direct_latent_head, apply_locked_audio
from .runtime.memory import cleanup_dynamic_vram
from .runtime.prefix_guard import restore_protected_prefix
from .preview import preview_scene
from .export.streaming import export_chain
from .version import VERSION
from .core.audio_transition import TRANSITION_KEY, normalize_settings, make_transition
from .runtime.last_frame import HANDOVER_KEY, METHOD as LAST_FRAME

LOG = logging.getLogger('LongForge')
GENERATE_ACTIONS = {'GENERATE NEXT', 'REGENERATE LAST', 'REGENERATE SELECTED', 'VARY SELECTED', 'REPLACE SELECTED',
                    'GENERATE BEFORE'}
# Actions that address the selected card; with a Before card selected they act on it.
BEFORE_SELECTABLE = ('REGENERATE SELECTED', 'VARY SELECTED', 'REPLACE SELECTED', 'HQ SELECTED', 'PREVIEW SELECTED')


def targets_before(job):
    """True when this job generates or reads a Before scene instead of a numbered one."""
    return job['action'] == before_scenes.ACTION or bool(job.get('before_target'))


def _has_active_audio_reference(media, use_references):
    """Whether this REF2VA call will actually present audio reference rows."""
    if not use_references or not isinstance(media, dict):
        return False
    if media.get('use_reference_audio', True) is False:
        return False
    return any(
        value is not None
        for group in ('ref_audios', 'ref_video_audios')
        for value in (media.get(group) or {}).values()
    )


def _will_present_audio_reference(media, include_static):
    """Resolve bundles before loading continuation history.

    Static audio obeys the reference policy. Follow-scenes audio is presented
    on every scene, even when ordinary references are limited to scene one.
    """
    if not isinstance(media, dict) or media.get('use_reference_audio', True) is False:
        return False
    from .references import prepare_media
    from .audio_timeline import is_track
    resolved = prepare_media(media, validate_audio=False)
    if include_static and _has_active_audio_reference(resolved, True):
        return True
    if any(is_track(value) for value in resolved.get('ref_audios', {}).values()):
        return True
    # A Follow scenes video brings its paired soundtrack to every scene (until the source ends).
    from .video_timeline import is_track as is_video_track
    paired = resolved.get('ref_video_audios', {})
    return any(is_video_track(value) and paired.get('ref_video_audio_' + key.rsplit('_', 1)[-1]) is not None
               for key, value in resolved.get('ref_videos', {}).items())


def _meta_seed(meta):
    sampling = ((meta or {}).get('provenance') or {}).get('sampling') or {}
    value = sampling.get('actual_seed', sampling.get('seed'))
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _saved_actual_seed(name, head, scene_index):
    """Seed stored with that scene when it was last saved."""
    try:
        _, meta = project.scene_take(name, head, scene_index)
    except (TypeError, ValueError, OSError):
        return None
    return _meta_seed(meta)


def _next_seed(job, settings, name, index, previous_meta):
    widget = int(settings['seed']) % (2**64)
    if job['action'] == 'BRIDGE':
        return widget
    first = job.get('seed_start_cursor', job['start_cursor'])
    if not settings.get('increment_seed'):
        if job['action'] in ('VARY SELECTED', 'REPLACE SELECTED') and index == first:
            saved = _saved_actual_seed(name, job['head'], index + 1)
            return ((saved if saved is not None else widget) + 1) % (2**64)
        if job['action'] in ('REGENERATE LAST', 'REGENERATE SELECTED') and index == first:
            saved = _saved_actual_seed(name, job['head'], index + 1)
            return saved % (2**64) if saved is not None else widget
        return widget
    if job['action'] in ('REGENERATE LAST', 'REGENERATE SELECTED', 'VARY SELECTED', 'REPLACE SELECTED') and index == first:
        saved = _saved_actual_seed(name, job['head'], index + 1)
        if saved is not None:
            return (saved + (1 if job['action'] in ('VARY SELECTED', 'REPLACE SELECTED') else 0)) % (2**64)
    prev = _meta_seed(previous_meta)
    if prev is not None:
        return (prev + 1) % (2**64)
    return (widget + index) % (2**64)


def make_job(name, action, run_mode, story, selected_scene=1, export_when_done=False, before_story=None, before_scene=0,
             bridge_data=None, retake_data=None):
    if type(export_when_done) is not bool:
        raise ValueError('Export when done must be enabled or disabled')
    if type(before_scene) is not int or before_scene < 0:
        raise ValueError('Invalid selected Before scene')
    project.project_dir(name)
    head = project.read_head(name)
    if action == before_scenes.ACTION or (before_scene and action in BEFORE_SELECTABLE):
        plan = before_scenes.make_job(name, action, run_mode, story, before_story, before_scene, head)
        LOG.info('LongForge %s · %s · %s', VERSION, action,
                 [before_scenes.label(i + 1) for i in plan['indices']] or before_scenes.label(plan['scene']) if plan['scene'] or plan['indices'] else 'nothing')
        return {'name': name, 'action': action, 'head': head, 'indices': list(plan['indices']), 'story': story,
                'run_mode': run_mode, 'export_when_done': export_when_done and action == before_scenes.ACTION and bool(plan['story']),
                'start_cursor': plan['saved'] if action == before_scenes.ACTION else int((head or {}).get('cursor', 0)),
                'selected_scene': int(selected_scene), 'vary_nonce': 0, 'before': plan, 'before_target': True,
                'story_hash': hashlib.sha256(json.dumps(story, ensure_ascii=False, sort_keys=True).encode()).hexdigest()}
    before_plan = {'story': before_scenes.parse_story(before_story), 'indices': [], 'scene': 0,
                   'saved': before_scenes.head_state(head)['cursor']}
    if action == 'BRIDGE':
        from . import bridge
        result = bridge.make_job(name, head, story, selected_scene, bridge_data, before_scene)
        result['before'] = before_plan
        return result
    if action == 'RETAKE MOMENT':
        from . import retake
        if before_scene:
            raise ValueError('Select a saved numbered scene for Retake moment.')
        spec = json.loads(retake_data or '{}')
        ref, meta, saved = retake.resolve_request(name, head, selected_scene, spec)
        retake.preflight(ref, meta, saved, spec)
        return dict(name=name, action=action, head=head, story=story, selected_scene=selected_scene,
                    indices=[], start_cursor=head['cursor'], before=before_plan,
                    run_mode='ONE SCENE', export_when_done=False, retake=spec)
    if action in saved_hq.ACTIONS:
        if not head:
            raise ValueError('Generate or open a saved film before HQ processing.')
        if action == 'HQ SELECTED' and not 1 <= int(selected_scene) <= head['cursor']:
            raise ValueError('Select an already saved scene for HQ.')
        return {'name':name,'action':action,'head':head,'indices':[],
                'story':head.get('story') or story,
                'run_mode':'ONE SCENE','export_when_done':False,'start_cursor':head['cursor'],
                'selected_scene':int(selected_scene),'vary_nonce':0,'before':before_plan,
                'story_hash':head.get('story_hash','')}
    if action == 'IMPORT VIDEO' and head:
        raise ValueError('Import needs an empty project. Choose a new project name.')
    if head is None and project.has_saved_takes(name) and action not in ('GENERATE NEXT', 'IMPORT VIDEO'):
        raise ValueError('This project has saved takes without an active head. Click Recover project, or GENERATE NEXT to start a new film under the same name.')
    cursor = (head or {}).get('cursor', 0)
    if action == 'REGENERATE LAST':
        if not head:
            raise ValueError('No saved scene to regenerate')
        cursor -= 1
    if action in ('REGENERATE SELECTED', 'VARY SELECTED', 'REPLACE SELECTED'):
        if not head or not 1 <= int(selected_scene) <= head['cursor']:
            raise ValueError('Select an already saved scene to regenerate')
        cursor = int(selected_scene) - 1
    reading = action in ('EXPORT FILM', 'PREVIEW SELECTED', 'SEAM LAB', 'IMPORT VIDEO')
    if action == 'SEAM LAB' and (not head or (head['cursor'] < 2 and not before_plan['saved'])):
        # One numbered scene with a saved Before scene has a join too (Before 1 → Scene 1).
        raise ValueError('Generate at least two scenes, or Scene 1 and a Before scene, before using Seam Lab.')
    if not reading and cursor > len(story):
        raise ValueError('The editor has fewer scenes than the saved film. Click “Open project” to load its scene list.')
    if action == 'EXPORT FILM' and not head:
        raise ValueError('Generate at least one scene before exporting')
    if action == 'PREVIEW SELECTED' and (not head or not 1 <= int(selected_scene) <= head['cursor']):
        raise ValueError('Select a saved scene to preview')
    if reading:
        indices = []
    elif run_mode == 'ONE SCENE' or action == 'REPLACE SELECTED':
        indices = list(range(cursor, min(cursor+1, len(story))))
    else:
        indices = list(range(cursor, len(story)))
    # GENERATE NEXT never remakes saved scenes. A completed film is a no-op;
    # remakes are explicit (REGENERATE / VARY) and earlier chains stay restorable.
    saved_story = (head or {}).get('story') or [{}]
    if indices and indices[0] == 0 and isinstance(saved_story[0], dict) and saved_story[0].get('imported'):
        raise ValueError('Scene 1 is an imported source. Regenerate a continuation from Scene 2, or import a replacement into a new project.')
    for index in indices:
        # An imported card carries a service note, not a prompt. Without its
        # saved source take (film reset or cleared, old workflow, API) it must
        # never be sampled as text.
        if isinstance(story[index], dict) and story[index].get('imported'):
            raise ValueError(f'Scene {index+1} is an imported-source card without its saved video. Click New film to turn '
                             'it into an editable scene, or use IMPORT VIDEO in an empty project. Nothing was generated.')
    for index in indices:
        if not story[index]['prompt'].strip():
            raise ValueError(f'Scene {index+1} is empty. Write its prompt before running.')
    LOG.info('LongForge %s · %s · scenes %s', VERSION, action, [i+1 for i in indices])
    return {'name': name, 'action': action, 'head': head, 'indices': indices, 'story': story,
            'run_mode': 'ONE SCENE' if action == 'REPLACE SELECTED' else run_mode, 'export_when_done': export_when_done,
            'start_cursor': cursor, 'selected_scene': int(selected_scene),
            'vary_nonce': 0, 'before': before_plan,
            'story_hash': hashlib.sha256(json.dumps(story, ensure_ascii=False, sort_keys=True).encode()).hexdigest()}


def required_models(job, metadata_mode='RECOVERY'):
    if job['action'] == 'RETAKE MOMENT':
        return ['video_settings', 'sampling', 'model', 'clip', 'video_vae', 'audio_vae']
    if targets_before(job) and job['action'] != 'HQ SELECTED':
        return before_scenes.required_models(job, metadata_mode)
    if job['action'] in saved_hq.ACTIONS:
        return ['hq_settings']
    if job['action'] == 'IMPORT VIDEO':
        return ['video_settings', 'source_video', 'video_vae', 'audio_vae']
    if job['action'] == 'PREVIEW SELECTED':
        from .preview import valid_preview, available_preview_paths
        ref, meta = project.scene_take(job['name'], job['head'], job['selected_scene'])
        return [] if valid_preview(available_preview_paths(ref, metadata_mode)['preview'], meta, ref) else ['video_vae', 'audio_vae']
    if job['action'] in ('EXPORT FILM', 'SEAM LAB'):
        return ['video_vae', 'audio_vae']
    if job.get('export_when_done') and job.get('head') and not job['indices']:
        return ['video_vae', 'audio_vae']
    return ['model', 'clip', 'video_vae', 'audio_vae'] if job['indices'] else []


def _preflight_soft_queue(job, video):
    """Check every deterministic MANUAL boundary before any scene is generated."""
    if (video.get('duration_mode', 'WINDOW FRAMES') == 'NEW SECONDS' or video.get('audio_continuity') != 'SOFT' or
            str(video.get('continuity_mode', continuity.MANUAL)).upper() != continuity.MANUAL):
        return
    from .runtime.direct_core import resolve_context_frames
    from .core.timeline import audio_latent_boundary
    previous = (job.get('head') or {}).get('take')
    if job['action'].startswith('REGENERATE') or job['action'] in ('VARY SELECTED', 'REPLACE SELECTED', 'BRIDGE'):
        previous = project.scene_take(job['name'], job['head'], job['start_cursor'])[0] if job['start_cursor'] else None
    if previous:
        timeline = storage.read_take_header(previous)['timeline']
        end, available = timeline['end_frame'], timeline['end_frame'] - timeline['start_frame']
    else:
        end, available = None, 0
    for index in job['indices']:
        frames = int(video['frames'])
        if end is None:
            end = frames
        else:
            overlap = resolve_context_frames(video['overlap_frames'], available, frames)
            try:
                make_transition(end-overlap, overlap, video['audio_soft_steps'])
            except ValueError as exc:
                count = audio_latent_boundary(end) - audio_latent_boundary(end-overlap)
                raise ValueError(f"Scene {index+1}: SOFT {video['audio_soft_steps']*25} ms needs a hard protected core, "
                    f"but {overlap}F overlap has only {count} audio tokens at this film position. "
                    "Use 22F overlap or SOFT 100 ms. No scene was generated by this run.") from exc
            end += frames - overlap
        available = frames


def preflight(job, video, settings, model=None, media=None):
    warnings = []
    if settings:
        if float(settings.get('cfg', 1)) != 1.0:
            warnings.append('H3 normally uses CFG 1. Other values can change audio/video timing.')
        if float(settings.get('denoise', 1)) != 1.0:
            warnings.append('Denoise below 1 can desync audio from video on continuation.')
    manual_continuity = bool(
        video and str(video.get('continuity_mode', continuity.MANUAL)).upper() == continuity.MANUAL
    )
    if manual_continuity and not any('duration_seconds' in job['story'][i] for i in job['indices']) and video.get('duration_mode', 'WINDOW FRAMES') == 'WINDOW FRAMES' and int(video.get('overlap_frames', 0)) >= int(video.get('frames', 1)):
        raise ValueError('Overlap must be shorter than the scene length.')
    if manual_continuity and int(video.get('overlap_frames', 0)) < 22:
        warnings.append(
            '5F overlap is the phase-safe minimum, but it can let motion or generated audio reset at a join. '
            'Use 22F for normal continuity.'
        )
    if video and not seam_continuation.enabled(video):
        if any('duration_seconds' in job['story'][i] for i in job['indices']):
            _preflight_planned_queue(job,video)
        else:
            _preflight_soft_queue(job, video)
    if media and video and video.get('pipeline') != 'REF2VA':
        from .audio_timeline import is_track
        from .video_timeline import is_track as is_video_track
        from .references import prepare_media
        resolved = prepare_media(media, validate_audio=False)
        if any(is_track(value) for value in resolved['ref_audios'].values()):
            raise ValueError('Follow scenes audio needs REF2VA.')
        if any(is_video_track(value) for value in resolved['ref_videos'].values()):
            raise ValueError('Follow scenes video needs REF2VA. Select REF2VA, or set this video to Reference clip.')
    return warnings


def _preflight_planned_queue(job, video):
    """Check the entire opt-in variable-duration queue before saving any scene."""
    from .film_planner import scene_settings
    from .core.duration import duration_plan
    from .runtime.direct_core import resolve_context_frames
    previous=(job.get('head') or {}).get('take')
    if job['action'].startswith('REGENERATE') or job['action'] in ('VARY SELECTED', 'REPLACE SELECTED', 'BRIDGE'):
        previous=project.scene_take(job['name'],job['head'],job['start_cursor'])[0] if job['start_cursor'] else None
    if previous:
        time=storage.read_take_header(previous)['timeline']
        end,available=time['end_frame'],time['end_frame']-time['start_frame']
    else:
        end,available=None,0
    manual=str(video.get('continuity_mode',continuity.MANUAL)).upper()==continuity.MANUAL
    for index in job['indices']:
        settings=scene_settings(video,job['story'][index])
        if not manual:
            # AUTO resolves its overlap from sampled source features at runtime.
            duration_plan(settings,int(video['overlap_frames']) if end is not None else 0)
            continue
        context=int(video['overlap_frames']) if end is not None else 0
        plan=duration_plan(settings,context)
        if end is not None:
            resolve_context_frames(context,available,plan['frames'])
            if video.get('audio_continuity')=='SOFT':make_transition(end-context,context,video['audio_soft_steps'])
        end=(end or 0)+plan['visible_frames']
        available=plan['frames']


def _history_suppressed(video, media, refs, refmod_plan, has_previous):
    """Same rule as run(): REF2VA audio references disable the optional audio history."""
    return bool(has_previous and video['pipeline'] == 'REF2VA' and video['preserve_audio']
                and int(video['audio_history_frames']) > 0
                and (_will_present_audio_reference(media, refs)
                     or any(e['kind'] == 'audio' for e in (refmod_plan or {}).get('entries', []))))


def _preflight_queue(job, video, media=None, refmod_plans=None):
    """Simulate every queued scene boundary before the first sample.

    Uses only saved headers and the scene settings (no tensors), mirroring
    scene_context() and apply_direct_latent_head(). MANUAL boundaries are
    checked exactly. AUTO choices depend on the generated tail, so later AUTO
    boundaries are checked optimistically (largest valid candidate): this can
    miss a failure that the real choice causes, but it never refuses a queue
    that could run.
    """
    from .film_planner import scene_settings
    from .core.duration import duration_plan
    from .core.timeline import audio_latent_boundary
    from .runtime.direct_core import resolve_context_frames, MAX_AUDIO_CONTEXT_FRAMES
    previous = (job.get('head') or {}).get('take')
    if job['action'].startswith('REGENERATE') or job['action'] in ('VARY SELECTED', 'REPLACE SELECTED', 'BRIDGE'):
        previous = project.scene_take(job['name'], job['head'], job['start_cursor'])[0] if job['start_cursor'] else None
    end = available = None
    previous_meta, previous_context = None, 0
    exact_end = True
    if previous:
        previous_meta = storage.read_take_header(previous)
        timeline = previous_meta['timeline']
        end, available = timeline['end_frame'], timeline['end_frame'] - timeline['start_frame']
    for index in job['indices']:
        scene = normalize_settings(scene_settings(video, job['story'][index]))
        try:
            if end is None:
                end = available = duration_plan(scene, 0)['frames']
                continue
            if seam_continuation.enabled(scene):
                if previous_meta:
                    drop, _ = seam_continuation.source_cut(previous, previous_meta)
                    if drop and index == 1:
                        befores = before_scenes.active_chain(job['name'], job.get('head'))
                        if befores:
                            anchor = befores[0][1]['before']
                            if anchor['anchor_frame'] + anchor['overlap_frames'] > end - drop:
                                raise ValueError('Geiru Drop would remove part of the overlap used by Before 1.')
                else:
                    drop = seam_continuation.DROP_FRAMES
                    if available - previous_context <= drop:
                        raise ValueError('Geiru Drop needs more than 17 visible frames in the preceding scene.')
                end, available = end - drop, available - drop
            previous_meta = None
            mode = str(scene.get('continuity_mode', continuity.MANUAL)).upper()
            preserve = bool(scene['preserve_audio'])
            refs = scene['reference_policy'] == 'EVERY SCENE'
            history = int(scene['audio_history_frames'])
            if _history_suppressed(scene, media, refs, (refmod_plans or {}).get(index), True):
                history = 0
            if not preserve:
                history = 0
            if history and (history < 3 or history > MAX_AUDIO_CONTEXT_FRAMES or history % 3):
                raise ValueError(f'Extra audio history must be 0 or a multiple of 3 frames (got {history}).')
            overlap = int(scene['overlap_frames'])
            plan_context = overlap if scene.get('duration_mode') == 'NEW SECONDS' else 0
            preliminary = duration_plan(scene, plan_context)['frames']
            soft = scene['audio_continuity'] == 'SOFT'
            if mode == continuity.MANUAL:
                context = resolve_context_frames(overlap, available, preliminary)
                if context + history > available:
                    raise ValueError(f'the previous scene covers {available} frames; it cannot carry a {context}-frame '
                                     f'protected overlap plus {history} frames of extra audio history')
                if soft:
                    make_transition(end - context, context, scene['audio_soft_steps'])
            else:
                pool = continuity.candidates(mode, available - history, preliminary)
                if soft:
                    def tokens(frames):
                        if exact_end:
                            return audio_latent_boundary(end) - audio_latent_boundary(end - frames)
                        return -(-frames * 40 // 24)   # the largest token count any position can give
                    pool = [frames for frames in pool if tokens(frames) > scene['audio_soft_steps']]
                    if not pool:
                        raise ValueError('AUTO continuity has no overlap with a hard core for this SOFT width. '
                                         'Use a longer scene/source overlap or SOFT 100 ms.')
                context = max(pool)
                # One candidate is a deterministic choice; otherwise the content decides.
                if len(pool) > 1 and scene.get('duration_mode') != 'NEW SECONDS':
                    exact_end = False
            frames = duration_plan(scene, context)['frames']
            end, available = end - context + frames, frames
            # For future AUTO scenes, a shorter overlap may leave more visible frames.
            previous_context = context if mode == continuity.MANUAL else min(pool)
        except ValueError as exc:
            raise ValueError(f'Scene {index+1} cannot continue the scene before it: {exc} '
                             'No scene was generated by this run; change the settings or durations first.') from exc


def scene_context(scene_requested_video, previous_ref=None, effective_audio_history=0, load_source=True, require_cut_method=True):
    from .core.duration import duration_plan
    video = dict(scene_requested_video)
    plan_context = int(video['overlap_frames']) if previous_ref and video.get('duration_mode') == 'NEW SECONDS' else 0
    video['frames'] = duration_plan(video, plan_context)['frames']
    source = None
    drop = 0
    release_source = None
    window_start = 0
    context = 0
    requested_continuity = str(video.get('continuity_mode', continuity.MANUAL)).upper()
    continuity_report = {
        'mode': requested_continuity,
        'selected_frames': 0,
        'candidates': [],
        'risk': 'FIRST SCENE',
        'risk_score': None,
        'video': None,
        'audio': None,
        'preserve_audio': bool(video['preserve_audio']),
        'reason': 'first scene has no preceding latent context',
    }
    if previous_ref:
        source_meta = storage.read_take_header(previous_ref)
        if (require_cut_method and (source_meta.get('provenance') or {}).get('continuation_cut')
                and not seam_continuation.cut_info(source_meta)
                and video.get('continuation_method', 'PROTECTED') != LAST_FRAME):
            # A shortened scene keeps a sliced latent whose tail does not match the
            # displayed decode of the original window; only LAST FRAME is defined.
            raise ValueError('The previous scene was shortened with Continue here. Continue it with '
                             'Continuation method = LAST FRAME, or restore the original film with Saved chains.')
        saved_video = ((source_meta.get('provenance') or {}).get('video') or {})
        if saved_video.get('width') and saved_video.get('height'):
            if int(video['width']) != int(saved_video['width']) or int(video['height']) != int(saved_video['height']):
                raise ValueError(
                    f"Resolution changed after reload: project is {saved_video['width']}×{saved_video['height']}, "
                    f"node is {video['width']}×{video['height']}. Open project (settings restore) or set the same size."
                )
        source_time = source_meta['timeline']
        if seam_continuation.enabled(video):
            drop, full_reference = seam_continuation.source_cut(previous_ref, source_meta, validate_edits=load_source)
            if video.get('sound_release') and video['audio_continuity'] == 'HARD':
                release_source = full_reference
        join_frame = source_time['end_frame'] - drop
        available = join_frame - source_time['start_frame']
        from .runtime.direct_core import resolve_context_frames
        continuity_mode = str(video.get('continuity_mode', continuity.MANUAL)).upper()
        if continuity_mode == continuity.MANUAL:
            context = resolve_context_frames(video['overlap_frames'], available, video['frames'])
            probe = context
        else:
            # Optional audio history occupies the span immediately before
            # the protected AV prefix, so reserve it before choosing the
            # largest AUTO candidate that can be loaded safely.
            context_available = available - (effective_audio_history if video['preserve_audio'] else 0)
            probe = continuity.probe_frames(
                continuity_mode, context_available, video['frames'], video['overlap_frames']
            )
        # Extra audio history belongs immediately before the protected AV
        # prefix.  Keep both spans so the history does not overlap or
        # duplicate the prefix presented in the target latent.
        audio_keep = probe + effective_audio_history if video['preserve_audio'] else 0
        if load_source or continuity_mode != continuity.MANUAL:
            source, source_meta, previous_ref = storage.load_latent_tail(previous_ref, probe, audio_keep, drop_frames=drop)
        if continuity_mode == continuity.MANUAL:
            continuity_report = continuity.manual_report(context, bool(video['preserve_audio']))
        else:
            continuity_report = continuity.choose_overlap(
                source, video['frames'], continuity_mode, video['preserve_audio'],
                max_context_frames=probe,
                audio_soft_steps=video['audio_soft_steps'] if video['audio_continuity'] == 'SOFT' else None,
            )
            context = resolve_context_frames(
                continuity_report['selected_frames'], available, video['frames']
            )
        window_start = join_frame - context
    else:
        source_meta = None
    duration = duration_plan(scene_requested_video, context)
    video['frames'] = duration['frames']
    return dict(video=video, source=source, source_meta=source_meta, previous_ref=previous_ref,
                context=context, window_start=window_start, continuity_report=continuity_report, duration=duration,
                geiru_drop_frames=drop, release_source=release_source)


def draft_timing(data):
    """Use render timing for a saved predecessor; bound future AUTO windows."""
    from .film_planner import scene_settings
    from .core.duration import duration_plan
    from .core.audio_transition import VIDEO_FIELDS
    from .nodes import VideoSettings
    from .runtime.direct_core import resolve_context_frames
    if not isinstance(data, dict):
        raise ValueError('Invalid draft timing request')
    name, index, story = data.get('project'), data.get('index'), data.get('story')
    if type(index) is not int or not isinstance(story, list) or not 0 <= index < len(story):
        raise ValueError('Invalid scene index or duration list')
    head = project.read_head(name)
    if (head or {}).get('revision') != data.get('head_revision'):
        raise ValueError('The saved film changed. Generate a new draft.')
    settings = VideoSettings.execute(**{k: v for k, v in data.get('video', {}).items() if k in VIDEO_FIELDS}).args[0]
    selected = scene_settings(settings, story[index])
    if data.get('before') is True:
        anchor = before_scenes.draft_anchor(name, head, index)
        mode = selected['continuity_mode']
        context = int(selected['overlap_frames'])
        preliminary = duration_plan(selected, context if selected.get('duration_mode') == 'NEW SECONDS' else 0)['frames']
        available = anchor['available'] if anchor else preliminary
        if mode == continuity.MANUAL:
            context = resolve_context_frames(context, available, preliminary)
        else:
            context = min(continuity.candidates(mode, available, preliminary))
        _, duration = before_scenes.window(selected, context)
        if not project.same_head(project.read_head(name), head):
            raise ValueError('The saved film changed while checking duration. Generate a new draft.')
        return dict(duration, estimated=anchor is None or mode != continuity.MANUAL,
                    next_window=[anchor['offset'], anchor['available']] if anchor else None,
                    next_prompt=(anchor['meta'].get('provenance') or {}).get('prompt') if anchor else None)
    cursor = int((head or {}).get('cursor', 0))
    history = int(settings.get('audio_history_frames', 0))
    if settings['pipeline'] == 'REF2VA' and settings['preserve_audio'] and data.get('has_audio_reference'):
        history = 0
    if index <= cursor:
        previous = project.scene_take(name, head, index)[0] if index else None
        details = scene_context(selected, previous, history, load_source=False, require_cut_method=False)
        result = dict(details['duration'], estimated=False)
        window_start = details['window_start']
        if details['geiru_drop_frames']:
            result['geiru_drop_frames'] = details['geiru_drop_frames']
        del details
    else:
        previous = (head or {}).get('take')
        timeline = storage.read_take_header(previous)['timeline'] if previous else None
        available = timeline['end_frame'] - timeline['start_frame'] if timeline else 0
        film_end = timeline['end_frame'] if timeline else 0
        for scene_index in range(cursor, index+1):
            selected = scene_settings(settings, story[scene_index])
            mode = selected.get('continuity_mode', continuity.MANUAL)
            context = 0
            if scene_index:
                if seam_continuation.enabled(selected):
                    drop = (seam_continuation.source_cut(previous, storage.read_take_header(previous), validate_edits=False)[0]
                            if previous and scene_index == cursor else seam_continuation.DROP_FRAMES)
                    available, film_end = available - drop, film_end - drop
                preliminary = duration_plan(selected, int(selected['overlap_frames']) if selected.get('duration_mode') == 'NEW SECONDS' else 0)
                if mode == continuity.MANUAL:
                    context = resolve_context_frames(selected['overlap_frames'], available, preliminary['frames'])
                else:
                    usable = available - (history if selected['preserve_audio'] else 0)
                    context = min(continuity.candidates(mode, usable, preliminary['frames']))
            result = duration_plan(selected, context)
            window_start = film_end - context
            film_end = window_start + result['frames']
            available = result['frames']
        result = dict(result, estimated=True)
    if data.get('include_window') is True:
        result.update(window_start_frame=window_start, window_end_frame=window_start + result['frames'],
                      protected_audio_frames=result['context_frames'] if settings['preserve_audio'] else 0)
    if not project.same_head(project.read_head(name), head):
        raise ValueError('The saved film changed while checking duration. Generate a new draft.')
    return result


def _run(job, video, settings, model=None, clip=None, video_vae=None, audio_vae=None, media=None,
        preview=True, crf=18, repair_audio=True, repair_video=False, fade_edges=True,
        encoding_speed='medium', runner=None, provenance=None, notify=None, status=None,
        graph_snapshot=None, metadata_mode='RECOVERY', hq_settings=None, refiner_model=None,
        api_prompt=None, render_node_id=None, diagnostic_wavs=False, seam_request='{}', refmods=None,
        api_workflow=None, source_video=None, export_settings=None, interpolation_model=None, _report=None, film_plan=None):
    runner = runner or NativeRunner()
    head, name, timings = job['head'], job['name'], []
    if job['action'] == 'RETAKE MOMENT':
        from . import retake
        return retake.run(job, video, settings, runner, model, clip, video_vae, audio_vae, status)
    # 7.7 Before N: GENERATE BEFORE and SELECTED actions on a Before card.
    before_job = job['action'] == 'GENERATE BEFORE' or bool(job.get('before_target'))
    if before_job and job['action'] == 'PREVIEW SELECTED':
        from . import before as before_scenes
        return before_scenes.preview(job, video_vae, audio_vae, crf, metadata_mode, status)
    if before_job and job['action'] not in saved_hq.ACTIONS:
        from . import before as before_scenes
        return before_scenes.run(job, video, settings, model=model, clip=clip, video_vae=video_vae, audio_vae=audio_vae,
                                 media=media, preview=preview, crf=crf, runner=runner, notify=notify, status=status,
                                 graph_snapshot=graph_snapshot, metadata_mode=metadata_mode, hq_settings=hq_settings,
                                 refiner_model=refiner_model, api_prompt=api_prompt, render_node_id=render_node_id,
                                 refmods=refmods, api_workflow=api_workflow, _report=_report)
    if job['action'] in saved_hq.ACTIONS:
        result = saved_hq.run(job,hq_settings,runner=runner,clip=clip,refiner_model=refiner_model,
                              video_vae=video_vae,audio_vae=audio_vae,media=media,preview=preview,
                              crf=crf,metadata_mode=metadata_mode,graph_snapshot=graph_snapshot,
                              status=status,notify=notify)
        return dict(result,version=VERSION)
    warnings = []
    # One RGB image, scoped to this run and its connected VAE.
    frame_cache = {}

    def phase(label, scene=None):
        if _report:
            _report.phase(label, scene)
        if status:
            status(label, scene)

    try:
        from .audio_timeline import cleanup_pcm_cache
        cleanup_pcm_cache()
    except Exception:
        pass

    if job['action'] == 'IMPORT VIDEO':
        from .video_source import import_project
        phase('Encoding source video')
        head, info = import_project(job, video, source_video, video_vae, audio_vae, hq_settings, api_prompt, render_node_id)
        if notify: notify(head, {'scene': 1, 'source_import': info}, None)
        return {'project': name, 'head': head, 'preview': None, 'timings': [], 'kind': 'import', 'version': VERSION,
                'summary': f"Imported {info['decoded_frames']/24:.2f}s. Add a prompt to Scene 2, then GENERATE NEXT."}

    if job['action'] == 'SEAM LAB':
        from .seam_lab import build
        manifest = build(name, head, seam_request, video_vae, audio_vae, repair_audio,
                         repair_video, fade_edges, crf, encoding_speed, status)
        return {'project': name, 'head': head, 'preview': None, 'timings': [],
                'kind': 'seam_lab', 'version': VERSION, 'seam_lab': manifest,
                'summary': f"Seam Lab: {len(manifest['joins'])} join preview(s) ready"}
    if job['action'] == 'PREVIEW SELECTED':
        from .preview import valid_preview, available_preview_paths
        index = job['selected_scene']
        phase('Preparing scene preview', index)
        ref, meta = project.scene_take(name, head, index)
        path = available_preview_paths(ref, metadata_mode)['preview']
        snapshot = (meta.get('provenance') or {}).get('recovery')
        legacy_splice = (meta.get('spliced') and snapshot and not snapshot.get('relinked')
                         and recovery.enabled(metadata_mode))
        if not valid_preview(path, meta, ref):
            latent, meta, ref = storage.load_output_latent(ref)
            if legacy_splice:
                cards = head.get('story') or []
                if len(cards) < head['cursor']:
                    cards = project._story_for_chain(storage.chain(head['take']), None)
                fixed = recovery.relink_snapshot(snapshot, cards, index)
                meta = dict(meta, provenance=dict(meta['provenance'], recovery=fixed))
            path = preview_scene(latent, video_vae, audio_vae, ref, meta.get('context_frames', 0), crf, meta, metadata_mode)
        return {'project': name, 'head': head, 'preview': str(path), 'timings': [],
                'kind': 'preview', 'scene': index, 'version': VERSION,
                'summary': f"Preview scene {index} · {meta.get('label', '')}"}
    if job['action'] == 'EXPORT FILM':
        started = time.perf_counter()
        phase('Exporting film')
        # Automatic export shares this node with the final scene's sampler.
        cleanup_dynamic_vram()
        befores = []
        if ((head or {}).get('before') or {}).get('cursor'):
            from . import before as before_scenes
            befores = before_scenes.active_chain(name, head)
        path, qa = export_chain(head['take'], video_vae, audio_vae, repair_audio, repair_video, crf, befores=befores,
                                encoding_speed=encoding_speed, fade_edges=fade_edges, status=status,
                                metadata_mode=metadata_mode, diagnostic_wavs=diagnostic_wavs, export_settings=export_settings, interpolation_model=interpolation_model)
        broad_audio_joins = sum(bool(item.get('broad_level_jump')) for item in qa.get('audio_seams', []))
        summary = f"Export: {qa['total_frames']/24:.2f}s · {len(qa['takes'])} scenes"
        if qa.get('before'):
            summary += f" + {qa['before']['scenes']} Before"
            if not qa['before']['continuous']:
                summary += (' · warning: Scene 1 trim start changed after Before 1 was made, so “Before 1 → Scene 1” '
                            'is exported as a cut. Regenerate Before 1 for a continuous join')
        if 'rtx' in qa:
            summary += f" · RTX: {', '.join(qa['rtx']['stages'])} · {qa['fps']} FPS"
            if qa['rtx']['transfer']:
                summary += f" · 10-bit HDR {qa['profile']['codec']}"
        if qa.get('export_trim'):
            summary += (f" · {qa['export_trim']['trimmed_scenes']} trimmed scene(s), "
                        f"{qa['export_trim']['removed_frames']/24:.2f}s removed for export")
        if qa.get('loop'):
            loop = qa['loop']
            if loop['mode'] == 'PING-PONG':
                summary += ' · loop ping-pong (experimental)' + (' · audio muted' if loop['audio'] == 'MUTE' else ' · mirrored audio')
            else:
                summary += f" · loop {loop['mode'].lower()} {loop['transition_seconds']:.2f}s (experimental)"
                if loop.get('match'):
                    summary += (f" · uses {loop['loop_start'] / 24:.2f}–{loop['loop_frames'] / 24:.2f}s"
                                f" of {loop['source_frames'] / 24:.2f}s")
                summary += ' · audio muted' if loop['audio'] == 'MUTE' else ' · cyclic audio'
        if qa.get('audio_master'):
            am = qa['audio_master']
            br = qa['profile'].get('audio_bitrate', '192k')
            summary += f" · audio {am['mode']} ({am['sample_rate']//1000} kHz, {br})"
        elif qa.get('audio_mastering'):
            br = qa['profile'].get('audio_bitrate', '192k')
            summary += f" · audio {br} · master {qa['audio_mastering']}"
        elif qa.get('profile', {}).get('audio_bitrate', '192k') != '192k':
            summary += f" · audio {qa['profile']['audio_bitrate']}"
        if diagnostic_wavs:
            summary += ' · two diagnostic WAVs before FFmpeg filters and background mix'
        if broad_audio_joins and not qa.get('export_trim'):
            summary += (
                f" · warning: {broad_audio_joins} generated-audio level reset(s) remain; "
                'regenerate those joins with 22F overlap'
            )
        elif broad_audio_joins:
            summary += f' · review audio at {broad_audio_joins} join(s)'
        recommendations = qa.get('recommendations') or []
        scenes = sorted({int(item['join_to_scene']) for item in recommendations
                         if item.get('join_to_scene') is not None})
        if scenes:
            summary += ' · seam review: before scene(s) ' + ', '.join(map(str, scenes))
        exported = {'project': name, 'head': head, 'preview': str(qa.get('browser_preview') or path), 'timings': [{'export_seconds': time.perf_counter()-started}],
                'kind': 'export', 'export_file': str(path), 'version': VERSION,
                'summary': summary, 'qa': qa}
        if film_plan:
            from .film_upscale import finish
            try:
                exported = finish(film_plan, exported, video_vae, audio_vae, phase)
            except Exception as error:
                raise RuntimeError(f"H3 film upscale failed. Original saved at {path}. "
                                   f"Retry with EXPORT FILM. {error}") from error
            exported['timings'][0]['export_seconds'] = time.perf_counter()-started
        return exported
    if not job['indices']:
        saved = int((head or {}).get('cursor', 0))
        summary = (f'All {saved} scene(s) are saved; nothing was generated. Add a scene (+) to continue, '
                   'choose REGENERATE SELECTED or VARY SELECTED to remake one, or EXPORT FILM.'
                   if head else 'There is no scene to generate. Add a scene prompt first.')
        return {'project': name, 'head': head, 'preview': storage.media_path((head or {}).get('preview')),
                'timings': [], 'version': VERSION, 'kind': 'idle', 'summary': summary}

    hq_mode = str((hq_settings or {}).get('mode', 'OFF')).upper()
    if hq_mode == 'UPSCALE + REFINE' and refiner_model is None:
        raise ValueError(
            'UPSCALE + REFINE needs the clean refiner model input. Connect the refiner branch '
            '(06 Sage → optional 13a Refiner LoRA → 13b Refiner VEDA) to Render & Export → refiner_model.'
        )
    video = normalize_settings(video)
    bundle = (media or {}).get('reference_bundle') or {}
    locked_track = (media or {}).get('_locked_audio') or bundle.get('locked_audio')
    bgm_track = (media or {}).get('_bgm_audio') or bundle.get('bgm_audio')
    if locked_track is not None or bgm_track is not None:
        if locked_track is not None and bgm_track is not None:
            raise ValueError('Choose one soundtrack per scene.')
        if video['pipeline'] != 'REF2VA' or job['action'] in ('BRIDGE', 'REPLACE SELECTED'):
            raise ValueError('Lock and Background mix require REF2VA and ordinary scene generation. Disable the track for this action.')
    if locked_track is not None:
        if video['audio_continuity'] != 'HARD' or (video.get('sound_release') and video.get('geiru_drop')):
            raise ValueError('Lock track requires HARD audio continuity and Sound Release off.')
        if callable(getattr(model, 'get_wrappers', None)):
            from comfy.patcher_extension import WrappersMP
            if model.get_wrappers(WrappersMP.DIFFUSION_MODEL, 'minimax_h3_hourglass'):
                raise ValueError('Lock track needs native H3 AV masks. Bypass 09a Hourglass (Ctrl+B).')
    if job['action'] in ('BRIDGE', 'REPLACE SELECTED'):
        video = {key: value for key, value in video.items() if key not in ('geiru_drop', 'sound_release')}
    bridge_plan = None
    if job['action'] == 'BRIDGE':
        from . import bridge
        video, bridge_plan = bridge.prepare(job, video)
    warnings.extend(preflight(job, video, settings, model, media))
    from . import refmods as refmod_support
    refmod_config = refmod_support.settings(**{k:v for k,v in (refmods or {}).items() if k in refmod_support.FIELDS})
    # Validate ALL queued selections before the first scene is generated.
    refmod_plans = {i:refmod_support.plan(refmod_config, job['story'][i], i, video['pipeline'],
                        (media or {}).get('use_reference_audio', True)) for i in job['indices']}
    refmod_session = refmod_support.Session()
    refmod_session.validate(refmod_plans.values())
    # Every queued boundary is checked before the first sample. MANUAL boundaries
    # are exact; AUTO ones depend on generated content and are checked with the
    # largest valid overlap, so a rare AUTO queue can still stop part-way.
    _preflight_queue(job, video, media, refmod_plans)
    if (hq_mode == 'UPSCALE + REFINE' and refiner_model is model
            and getattr(refiner_model, 'patches', None)):
        warnings.append(
            'The refiner uses the same patched model object as generation. Connect the separate refiner '
            'branch (06 Sage → 13a Refiner LoRA → 13b Refiner VEDA) so HQ uses only the LoRA/VEDA you choose for it.'
        )
    requested_video = dict(video)
    from .film_planner import scene_settings
    for i in job['indices']:
        scene_settings(requested_video, job['story'][i])
    previous_ref = (head or {}).get('take')
    if job['action'].startswith('REGENERATE') or job['action'] in ('VARY SELECTED', 'REPLACE SELECTED', 'BRIDGE'):
        previous_ref = project.scene_take(name, head, job['start_cursor'])[0] if job['start_cursor'] else None
    if previous_ref:
        # Check ancestor files before any scene conditioning/sampling. A healthy
        # leaf alone cannot certify a saved film whose earlier take was damaged.
        previous_chain = storage.chain(previous_ref)
        if len(previous_chain) != job['start_cursor']:
            raise ValueError('The saved scene cursor differs from its chain. Use Recover project or Saved chains.')
    replace_plan = None
    if job['action'] == 'REPLACE SELECTED' and int(head['cursor']) > job['start_cursor'] + 1:
        replace_plan = replace_scene.plan(name, head, job['start_cursor'] + 1)
        warnings.append(f"REPLACE SELECTED: scene {job['start_cursor'] + 1} is remade with its last "
                        f"{replace_plan['context']}F pinned to the old ending; scenes after it are kept.")
    if _report:
        _report.note_warnings(warnings)
    for queue_position, index in enumerate(job['indices']):
        import comfy.model_management as mm
        scene_warnings_from = len(warnings)
        if _report:
            _report.phase('Starting scene', index + 1)
        mm.throw_exception_if_processing_interrupted()
        if not project.same_head(project.read_head(name), head):
            raise RuntimeError("The project changed before this scene started. Open the project again and run from its current scene. No sampling was started.")
        started = time.perf_counter()
        if queue_position:
            # The previous scene may have ended in the sampler or the VAE.
            cleanup_dynamic_vram()
        phase('Reading saved context', index+1)
        scene_requested_video = scene_settings(requested_video, job['story'][index])
        video = dict(scene_requested_video)
        refs = not previous_ref or video['reference_policy'] == 'EVERY SCENE'
        refmod_plan = refmod_plans[index]
        refmod_audio = any(e['kind']=='audio' for e in refmod_plan['entries'])
        effective_audio_history = int(video['audio_history_frames'])
        if locked_track is not None and effective_audio_history > 0:
            effective_audio_history = 0
        elif (previous_ref and video['pipeline'] == 'REF2VA' and video['preserve_audio']
                and effective_audio_history > 0
                and (_will_present_audio_reference(media, refs) or refmod_audio)):
            # Native H3 currently cannot safely pack an audio-history keyframe
            # together with REF2VA audio-reference rows. Keep the exact
            # protected overlap, but omit only the optional older history so a
            # known upstream row-count mismatch cannot reach the sampler.
            effective_audio_history = 0
            warnings.append(
                f'Scene {index+1}: Extra audio history was automatically disabled because '
                'native H3 cannot safely combine it with active REF2VA audio references. '
                'Protected audio overlap remains enabled.'
            )
            LOG.warning(warnings[-1])
        context_data = scene_context(scene_requested_video, previous_ref, effective_audio_history)
        video, source, source_meta, previous_ref, context, window_start, continuity_report, duration = (
            context_data[k] for k in ('video', 'source', 'source_meta', 'previous_ref', 'context',
                                      'window_start', 'continuity_report', 'duration'))
        drop = context_data['geiru_drop_frames']
        release_source = context_data['release_source']
        release = None
        frame_handover = None
        continuation_frame = None
        del context_data
        scene_hq = hq.validate_chain(hq_settings, video['width'], video['height'], source_meta)
        if replace_plan is not None:
            # Scene 1 has no preceding take to enforce this invariant for us.
            hq.validate_chain(hq_settings, video['width'], video['height'], replace_plan['old_meta'])
        if previous_ref and video.get('continuation_method') == LAST_FRAME:
            from .runtime.last_frame import decode_source
            phase('Decoding last base-video frame', index+1)
            continuation_frame, frame_handover = decode_source(previous_ref, video_vae, context, frame_cache)
            frame_cache.clear()
            LOG.info('LAST FRAME: one RGB image from scene %s, source frame %s; guide at %s, hidden context %sF; audio %s',
                     index, frame_handover['source_frame'], frame_handover['guide_frame'], context, video['audio_continuity'])
        if source is not None and video['audio_continuity'] == 'SOFT':
            # This check belongs before prompt/reference conditioning, including AUTO.
            make_transition(window_start, context, video['audio_soft_steps'])
        t_read = time.perf_counter()
        seed = _next_seed(job, settings, name, index, source_meta if previous_ref else None)
        item = job['story'][index]
        snapshot = recovery.scene_snapshot(graph_snapshot, job, index, video, settings, seed, scene_hq) if recovery.enabled(metadata_mode) else None
        scene_video = dict(
            video,
            _has_source=bool(previous_ref),
            _is_last_scene=index == len(job['story'])-1,
            _effective_overlap_frames=context,
        )
        phase('Preparing prompt and references', index+1)
        LOG.info('[LongForge %s] scene %s · preparing prompt and references', VERSION, index+1)
        from .references import scene_audio_references
        scene_media, scene_refs, audio_windows = scene_audio_references(media, refs, video['pipeline'], window_start, window_start + video['frames'],
            protected_audio_frames=context if video['preserve_audio'] else 0, protected_video_frames=context)
        video_windows = list((scene_media or {}).get('_video_windows') or [])
        if any(w.get('padded_samples') for w in audio_windows):
            warnings.append(f'Scene {index+1}: follow-scenes audio ended early and was padded with silence.')
        for w in video_windows:
            if w['state'] == 'ended':
                warnings.append(f'Scene {index+1}: follow-scenes video {w["source"]} has ended; this scene has no video reference from it.')
            elif w['state'] == 'shortened':
                warnings.append(f'Scene {index+1}: follow-scenes video {w["source"]} ends inside this scene; only {w["frames"]} frame(s) were used.')
        if refmod_plan['entries'] or refmod_support.PROMPT_ALIAS.search(item['prompt']):
            scene_media = dict(scene_media or {}, _refmods=refmod_plan, _refmod_session=refmod_session)
        if continuation_frame is not None:
            scene_media = dict(scene_media or {}, _continuation_frame=continuation_frame)
        conditioning, target = runner.condition(clip, video_vae, audio_vae, item['prompt'], scene_video, scene_media, scene_refs)
        overlap = 0
        guide_protected = None
        if source is not None:
            if video.get('continuation_method', 'PROTECTED') == 'GUIDE':
                from .runtime.tail_guide import prepare as prepare_guide
                conditioning, target, guide_protected, overlap, _ = prepare_guide(
                    conditioning, target, source, context, video['preserve_audio'], effective_audio_history,
                    audio_continuity=video['audio_continuity'], audio_soft_steps=video['audio_soft_steps'])
            else:
                conditioning, target, overlap, _ = apply_direct_latent_head(
                    conditioning, target, source, context,
                    video['preserve_audio'], effective_audio_history,
                    audio_continuity=video['audio_continuity'], audio_soft_steps=video['audio_soft_steps'],
                    copy_video=video.get('continuation_method') != LAST_FRAME)
            if release_source:
                release = seam_continuation.apply_sound_release(target, release_source, window_start + context)
            target[storage.PARENT_KEY] = previous_ref
            target[storage.CONTEXT_KEY] = overlap
            target[storage.PRESERVE_KEY] = video['preserve_audio']
            if frame_handover is not None:
                target[HANDOVER_KEY] = frame_handover
        del source
        source_pcm = None
        if locked_track is not None or bgm_track is not None:
            from .audio_timeline import encode_locked_window
            phase('Preparing scene soundtrack', index+1)
            track_latent, track_window, source_pcm = encode_locked_window(
                locked_track or bgm_track, audio_vae, window_start, window_start + video['frames'],
                window_start + context, bgm=bgm_track is not None)
            if track_latent is not None:
                target = apply_locked_audio(target, track_latent, window_start)
                if guide_protected is not None:
                    guide_protected = apply_locked_audio(guide_protected, track_latent, window_start)
            audio_windows.append(track_window)
            if track_window['padded_samples']:
                warnings.append(f'Scene {index+1}: source audio range padded with silence.')
            del track_latent
        if replace_plan is not None:
            conditioning, target, guide_protected = replace_scene.apply_pin(conditioning, target, guide_protected, replace_plan)
        if bridge_plan is not None:
            from . import bridge
            hq.validate_chain(hq_settings, video['width'], video['height'], bridge_plan['right_meta'])
            conditioning, target = bridge.pin(conditioning, target, bridge_plan)
        # Render calls conditioning and sampling inside one ComfyUI node.
        cleanup_dynamic_vram()
        t_cond = time.perf_counter()
        phase('Generating scene', index+1)
        scene_model = refmod_support.prepare_model(model, refmod_plan)
        dynamic_refs = bool(refmod_plan['entries'] and refmod_plan.get('controls', {}).get('step_enabled'))
        cache_token = f"{name}:{index+1}:{seed}:{time.monotonic_ns()}"
        cache_preflight = cache.prepare_run(scene_model, cache_token, settings,
                                            prompt=api_prompt, render_node_id=render_node_id,
                                            workflow=api_workflow,
                                            block_reason='RefMod Step Curve changes conditioning during sampling.' if dynamic_refs else None)
        cache_report = None
        veda_observation = None
        try:
            LOG.info('[LongForge %s] scene %s · starting sampler (%s configured steps); waiting for the first step',
                     VERSION, index+1, settings.get('steps', '?'))
            if _report:
                from .runtime.acceleration_report import VedaObservation
                veda_observation = VedaObservation(scene_model)
                with veda_observation:
                    sampled = runner.sample(scene_model, conditioning, target, settings, seed)
            else:
                sampled = runner.sample(scene_model, conditioning, target, settings, seed)
        except BaseException as exc:
            failed_cache = cache.finish_run(scene_model, aborted=True)
            if _report:
                _report.data['failed_acceleration'] = {'scene': index + 1, 'native_cache': failed_cache,
                    'veda': veda_observation.result if veda_observation else None}
            # Keep the original exception type: ComfyUI recognizes OOM and
            # interruption by type (is_oom, InterruptProcessingException).
            if (isinstance(exc, Exception) and not mm.is_oom(exc)
                    and any(word in str(exc).lower() for word in ('size', 'shape', 'tensor', 'dimension'))):
                audio_enabled = (media or {}).get('use_reference_audio', True)
                note = (f"LongForge scene {index+1} ({video['pipeline']}). "
                        f"Reference audio: {'on' if audio_enabled else 'off'}; audio history: {video['audio_history_frames']} frames. "
                        "Please include the full traceback and workflow when reporting this shape error.")
                LOG.error(note)
                if hasattr(exc, 'add_note'):
                    exc.add_note(note)
            raise
        cache_report = cache.finish_run(scene_model)
        inactive_cache = cache_report if cache_report and not cache_report.get('active') else (
            cache_preflight if cache_preflight and not cache_preflight.get('active') else None
        )
        if inactive_cache:
            warning = f"Native Cache bypassed: {inactive_cache.get('reason')}"
            if warning not in warnings:
                warnings.append(warning)
        t_sample = time.perf_counter()
        result, guard = restore_protected_prefix(guide_protected if guide_protected is not None else target, sampled)
        for key in (storage.PARENT_KEY, storage.CONTEXT_KEY, storage.PRESERVE_KEY, TRANSITION_KEY, HANDOVER_KEY):
            if key in target:
                result[key] = target[key]
        if scene_hq['mode'] == 'OFF':
            phase('Keeping native delivery', index+1)
        elif scene_hq['mode'] == 'UPSCALE':
            phase('Upscaling scene', index+1)
        else:
            phase('Upscaling and refining scene', index+1)
        hq_extra = {}
        if drop:
            hq_extra['previous_drop_frames'] = drop
        if replace_plan is not None and replace_plan.get('old_delivery') is not None:
            from .runtime.direct_core import video_steps_for_pixel_frames
            steps = video_steps_for_pixel_frames(replace_plan['context'])
            hq_extra['pinned_tail'] = replace_plan['old_delivery'][:, :, -steps:]
        if bridge_plan is not None:
            from . import bridge
            pinned_tail = bridge.delivery_tail(bridge_plan)
            if pinned_tail is not None:
                hq_extra['pinned_tail'] = pinned_tail
        hq_veda = None
        if _report and scene_hq['mode'] == 'UPSCALE + REFINE' and refiner_model is not None:
            # Read-only: reports whether 13b Refiner VEDA ran during the refine.
            from .runtime.acceleration_report import VedaObservation
            hq_veda = VedaObservation(refiner_model)
        from contextlib import nullcontext
        with hq_veda if hq_veda is not None else nullcontext():
            delivery, hq_report = hq.finish_video(result, conditioning, scene_hq, settings, seed, runner, refiner_model,
                                                  previous_ref=previous_ref, context_frames=overlap, video_vae=video_vae, scene_video=scene_video, media=scene_media, **hq_extra)
        if delivery is not None:
            result[storage.DELIVERY_VIDEO_KEY] = delivery
        t_hq = time.perf_counter()
        phase('Saving scene', index+1)
        diagnostics = {
            'scene': index + 1,
            'duration': duration,
            'continuation_method': video.get('continuation_method', 'PROTECTED'),
            'video_handover': frame_handover,
            'actual_seed': seed,
            'continuity': continuity_report,
            'effective_overlap_frames': overlap,
            'configured_overlap_frames': int(video['overlap_frames']),
            'effective_audio_history_frames': effective_audio_history,
            'audio_history_suppressed': effective_audio_history != int(video['audio_history_frames']),
            'audio_continuity': video['audio_continuity'] if overlap else 'FIRST SCENE',
            'audio_transition': result.get(TRANSITION_KEY),
            'prefix_guard': guard,
            'hq': hq_report,
            'refmods': refmod_plan,
        }
        if cache_report:
            diagnostics['native_cache'] = cache_report
        if drop or release:
            diagnostics['geiru_drop_frames'] = drop
            diagnostics['sound_release'] = release
            LOG.info('Scene %s: Geiru Drop %sF · Sound Release %s', index+1, drop, release or 'off')
        record = {'prompt': item['prompt'], 'video': requested_video, 'sampling': dict(settings, actual_seed=seed),
                  'hq': scene_hq, 'hq_report': hq_report,
                  'prefix_guard': guard, 'effective_audio_history_frames': effective_audio_history,
                  'diagnostics': diagnostics,
                  'longforge_version': VERSION}
        record['refmod_settings'] = refmod_config
        # Source hashes identify exact saved content. Avoid copying each
        # member's full metadata/description into the take for every copy.
        record['refmods'] = dict(refmod_plan, entries=[{k:v for k,v in e.items() if k != 'metadata'}
                                                   for e in refmod_plan['entries']])
        record['scene_refmods'] = item.get('refmods', {'mode':'INHERIT'})
        from .semantic_bridge import describe as describe_semantic_bridge
        semantic = describe_semantic_bridge(clip)
        if semantic:
            # Recorded only when 02a is active, so bypassed takes stay byte-identical to 8.0 Seams.
            record['semantic_bridge'] = semantic
        if 'duration_seconds' in item:
            record['scene_duration_seconds'] = float(item['duration_seconds'])
        if cache_report:
            record['native_cache'] = cache_report
        if snapshot:
            record['recovery'] = snapshot
        if source_pcm is not None:
            result['locked_pcm'] = source_pcm
            result['source_sound'] = 'bgm' if bgm_track is not None else 'lock'
        if audio_windows:
            record['audio_reference_windows'] = audio_windows
        if video_windows:
            record['video_reference_windows'] = video_windows
        if _report:
            committed_row = dict(scene=index + 1, seed=seed, source_read_seconds=t_read - started,
                                 conditioning_seconds=t_cond - t_read, sampling_seconds=t_sample - t_cond,
                                 hq_seconds=t_hq - t_sample, total_seconds=time.perf_counter() - started,
                                 veda=veda_observation.result if veda_observation else None,
                                 hq_veda=hq_veda.result if hq_veda else None,
                                 warnings=list(warnings[scene_warnings_from:]))
            if cache_report:
                committed_row['native_cache'] = cache_report
            record['night_run'] = _report.take_metadata(committed_row)
        if bridge_plan is not None:
            from . import bridge
            head, scene_ref = bridge.commit(job, result, item['name'], record, bridge_plan)
        elif replace_plan is not None:
            head, scene_ref = replace_scene.commit(name, head, result, item['name'], index+1, job['story'], record, replace_plan)
        else:
            extra = {'shorten_parent': previous_ref} if drop else {}
            head = project.commit(name, head, result, item['name'], index+1, job['story'], record, job['story_hash'], **extra)
            scene_ref = head['take']
        t_save = time.perf_counter()
        if _report:
            _report.scene_saved(head, dict(committed_row, save_seconds=t_save - t_hq,
                                          total_seconds=t_save - started))
        # Only the committed output is needed by preview. Do not keep sampler
        # conditioning/model clones and duplicate latents alive while decoding.
        del conditioning, target, sampled, scene_model, guide_protected, delivery
        preview_path, preview_error = None, None
        decode_cleanup_seconds = 0.0
        if preview:
            phase('Preparing scene preview', index+1)
            try:
                from .runtime.memory import prepare_decode, decode_with_oom_retry
                cleanup_started = time.perf_counter()
                prepare_decode()
                decode_cleanup_seconds = time.perf_counter() - cleanup_started
                def capture_base_frame(image):
                    frame_cache.clear()
                    frame_cache.update(source_sha256=scene_ref['sha256'], image=image)
                extra = {'capture_base_frame': capture_base_frame} if video.get('continuation_method') == LAST_FRAME else {}
                path = decode_with_oom_retry(lambda: preview_scene(result, video_vae, audio_vae, scene_ref, overlap,
                                                                   metadata_mode=metadata_mode, **extra))
                preview_path = str(path)
                if scene_ref == head['take']:
                    head = project.attach_preview(name, head, storage.media_reference(path))
            except mm.InterruptProcessingException:
                # The take is committed, but cancellation must still stop this
                # queue rather than being reported as an ordinary preview error.
                raise
            except Exception as exc:
                preview_error = f'{type(exc).__name__}: {exc}'
                LOG.warning('Scene saved; preview failed: %s', preview_error)
        end = time.perf_counter()
        row = {'scene': index+1, 'seed': seed, 'source_read_seconds': t_read-started, 'conditioning_seconds': t_cond-t_read,
               'sampling_seconds': t_sample-t_cond, 'hq_seconds': t_hq-t_sample,
               'save_seconds': t_save-t_hq, 'preview_seconds': end-t_save,
               'decode_cleanup_seconds': decode_cleanup_seconds,
               'hq_report': hq_report,
               'continuity': continuity_report,
               'diagnostics': diagnostics,
               'effective_audio_history_frames': effective_audio_history,
               'audio_history_suppressed': effective_audio_history != int(video['audio_history_frames'])}
        if cache_report:
            row['native_cache'] = cache_report
        if audio_windows:
            row['audio_reference_windows'] = audio_windows
        if video_windows:
            row['video_reference_windows'] = video_windows
        if preview_error:
            row['preview_error'] = preview_error
        if _report:
            row.update(veda=veda_observation.result if veda_observation else None,
                       hq_veda=hq_veda.result if hq_veda else None, total_seconds=end - started,
                       warnings=list(warnings[scene_warnings_from:]))
            _report.scene_saved(head, row)
        timings.append(row)
        LOG.info('[LongForge %s] scene %s · source %.2fs · conditioning %.2fs · sampler %.2fs · HQ %.2fs · save %.2fs · preview %.2fs',
                 VERSION, index+1, *[row[k] for k in ['source_read_seconds', 'conditioning_seconds', 'sampling_seconds', 'hq_seconds', 'save_seconds', 'preview_seconds']])
        if notify:
            notify(head, row, preview_path)
        previous_ref = head['take']
        del result
    # Imported films carry a hidden leading context; the visible film starts after it.
    visible = int(head['end_frame']) - int(head.get('source_padding_frames') or 0)
    summary = f"Saved scene {head['cursor']}/{len(job['story'])} · film {visible/24:.2f}s"
    if bridge_plan is not None:
        summary = (f"Bridge {bridge_plan['left']} → {bridge_plan['right']} saved as scene {bridge_plan['left']+1}"
                   f" · film {visible/24:.2f}s · {bridge_plan['frames']}F window"
                   f" · protected edges {video['overlap_frames']}F/{bridge_plan['context']}F · use EXPORT FILM")
    if job['action'] == 'VARY SELECTED':
        summary += f" · seed {timings[-1]['seed']} (previous + 1)"
    elif job['action'] == 'REPLACE SELECTED':
        summary += (f" · scene {job['start_cursor'] + 1} replaced, seed {timings[-1]['seed']} (previous + 1)"
                    + (' · later scenes kept, ending pinned' if replace_plan is not None else ''))
    elif job['action'].startswith('REGENERATE'):
        summary += f" · seed {timings[-1]['seed']} (same)"
    if timings[-1].get('hq_report') and scene_hq['mode'] != 'OFF':
        summary += f" · {timings[-1]['hq_report']}"
    last_cache = timings[-1].get('native_cache')
    if last_cache and last_cache.get('active'):
        profile_label = last_cache['profile'].lower()
        if last_cache.get('profile') == 'AUTO':
            profile_label += '→' + str(last_cache.get('effective_profile', 'unknown')).lower()
        summary += (
            f" · cache {profile_label} reused "
            f"{last_cache['reused']}/{last_cache['calls']} calls ({last_cache['reuse_percent']:.1f}%)"
        )
        saved = last_cache.get('time_saved_seconds') or 0
        if saved:
            summary += f" · ~{saved:.0f}s potential forward time avoided (estimate)"
    windows = timings[-1].get('audio_reference_windows', [])
    if any(w.get('locked') for w in windows):
        summary += ' · Lock track saved'
    elif any(w.get('bgm') for w in windows):
        summary += ' · Background mix saved for export'
    if any(w.get('padded_samples') for w in windows):
        summary += ' · audio reference tail padded with silence'
    if any(w['state'] != 'active' for w in timings[-1].get('video_reference_windows', [])):
        summary += ' · follow-scenes video ended or shortened'
    if timings[-1].get('audio_history_suppressed'):
        summary += ' · Extra audio history disabled for REF2VA audio compatibility'
    if timings[-1].get('preview_error'):
        summary += ' · preview failed; scene is saved'
    selected_continuity = timings[-1].get('continuity') or {}
    if selected_continuity.get('mode'):
        summary += (
            f" · continuity {str(selected_continuity['mode']).lower()} "
            f"{int(selected_continuity.get('selected_frames', 0))}F"
        )
    if ((job['head'] or {}).get('before') or {}).get('cursor'):
        from . import before as before_scenes
        pending = before_scenes.pending_reason(job['head'], head)
        if pending:
            warnings.append(pending)
    if warnings:
        summary += ' · ' + warnings[-1]
    response = {'project': name, 'head': head, 'preview': storage.media_path(head.get('preview')),
                'timings': timings, 'summary': summary, 'warnings': warnings, 'version': VERSION}
    if bridge_plan is not None:
        response.update(kind='bridge', scene=bridge_plan['left']+1, preview=preview_path,
                        bridge={'left_scene': bridge_plan['left'], 'right_scene': bridge_plan['right'],
                                'frames': bridge_plan['frames'], 'timeline_shift_frames': bridge_plan['shift']})
    return response


_RUN_SIGNATURE = inspect.signature(_run)


def _film_frames_upper_bound(job, video):
    """Largest film this job can leave, in 24 FPS frames, or None if unknown.

    Saved prefix end plus every queued scene at its largest possible visible
    length (a continuation adds frames minus its overlap; NEW SECONDS adds a
    fixed count). Export trims and import padding only shorten the film, so
    a loop that does not fit this bound cannot fit the real film either.
    """
    if job['action'] == before_scenes.ACTION:
        from .film_planner import scene_settings
        from .core.duration import duration_plan
        if job['start_cursor'] + len(job['indices']) < len(job['before']['story']):
            return None  # An intermediate ONE SCENE run will not export yet.
        head = job['head']
        chain = before_scenes.continued_chain(job['name'], head)
        end = int(head['end_frame']) + before_scenes.film_frames(chain)
        if not isinstance(video, dict) and job['indices']:
            return None
        for index in job['indices']:
            scene = scene_settings(video, job['before']['story'][index])
            end += max(duration_plan(scene, 0)['visible_frames'], duration_plan(scene, 5)['visible_frames'])
        return end
    extra = 0
    if job.get('head') and before_scenes.head_state(job['head'])['cursor']:
        try:
            # Saved Before scenes stay in the film unless this job remakes Scene 1.
            if job['start_cursor'] > 0 or job['action'] == 'GENERATE NEXT':
                extra = before_scenes.film_frames(before_scenes.active_chain(job['name'], job['head']))
        except (OSError, ValueError, KeyError, TypeError):
            extra = 0
    if job['action'] == 'REPLACE SELECTED' and job.get('head'):
        return int(job['head']['end_frame']) + extra
    from .film_planner import scene_settings
    from .core.duration import duration_plan
    end = 0
    if job['start_cursor'] and job.get('head'):
        ref = project.scene_take(job['name'], job['head'], job['start_cursor'])[0]
        end = int(storage.read_take_header(ref)['timeline']['end_frame'])
    if not job['indices']:
        return end + extra
    if not isinstance(video, dict):
        return None
    requested = normalize_settings(video)
    for index in job['indices']:
        scene = normalize_settings(scene_settings(requested, job['story'][index]))
        added = duration_plan(scene, 0)['frames']
        if scene.get('duration_mode') == 'NEW SECONDS':
            added = max(added, duration_plan(scene, 5)['frames'] - 5)
        end += int(added)
    return end + extra


@project.exclusive_operation
@wraps(_run)
def run(job, *args, **kwargs):
    if not job.get('export_when_done') or job['action'] not in GENERATE_ACTIONS:
        return _run(job, *args, **kwargs)
    from .run_report import RunReport
    import comfy.model_management as mm
    bound = _RUN_SIGNATURE.bind(job, *args, **kwargs)
    bound.apply_defaults()
    arguments = dict(bound.arguments)
    arguments.pop('job')
    arguments.pop('_report', None)
    if not project.same_head(project.read_head(job['name']), job['head']):
        raise ValueError('The saved film changed before this run started. Open the project again.')
    report = RunReport(job, arguments)
    try:
        # Reject missing export dependencies before an overnight GPU batch,
        # rather than after its final scene has already been generated.
        from .export.profiles import normalize, select_encoder
        from .export.ffmpeg import resolve_ffmpeg
        from .export.rtx import prepare as prepare_rtx
        profile, _ = prepare_rtx(normalize(arguments.get('export_settings')))
        if profile['interpolation_factor'] > 1 and arguments.get('interpolation_model') is None:
            raise ValueError('Connect a native interpolation model or set Frame interpolation to 1 before this batch.')
        select_encoder(resolve_ffmpeg(), profile, arguments['encoding_speed'], arguments['crf'])
        if profile['color_drift'] != 'OFF':
            from .export.color import check_reference
            try:
                numbered = job['head']['cursor'] if job['action'] == before_scenes.ACTION else len(report.job['story'])
                check_reference(profile, numbered)
            except ValueError as error:
                raise ValueError(f'{error} Nothing was generated.') from None
        if profile['loop_mode'] in ('CROSSFADE', 'BEST MATCH'):
            from .export import loop as export_loop
            window = export_loop.window_frames(profile)
            bound = _film_frames_upper_bound(report.job, arguments.get('video'))
            if bound is not None and 2 * window >= bound:
                raise ValueError(export_loop.too_short_message(window) + f' This batch can produce at most '
                                 f'{bound / 24:.2f}s. Nothing was generated.')
        result = _run(report.job, **arguments, _report=report)
        head = result.get('head')
        complete = (before_scenes.head_state(head)['cursor'] == len(job['before']['story'])
                    if job['action'] == before_scenes.ACTION else bool(head and head['cursor'] == len(job['story'])))
        if head and complete:
            mm.throw_exception_if_processing_interrupted()
            if not project.same_head(project.read_head(job['name']), head):
                raise ValueError('The saved film changed before automatic export. No export was started.')
            report.data['export_started'] = True
            report.phase('Exporting film', None)
            started = time.perf_counter()
            export_job = dict(report.job, action='EXPORT FILM', indices=[], head=head,
                              export_when_done=False, before_target=False)
            exported = _run(export_job, **arguments, _report=report)
            exported['timings'] = list(report.data['scenes']) + exported['timings']
            exported['warnings'] = result.get('warnings', [])
            exported['automatic_export'] = True
            exported['summary'] = 'Queue complete · ' + exported['summary']
            report.complete(exported, time.perf_counter() - started)
            return exported
        report.complete(result)
        return result
    except BaseException as error:
        try:
            report.failure(error)
        except Exception:
            LOG.exception('Could not finish the run report; the original render error follows')
        if hasattr(error, 'add_note'):
            error.add_note(f'LongForge run report: {report.text_file}')
        raise
