"""HQ from immutable saved base latents; never repeat the original generation."""
from __future__ import annotations

import copy
import logging
from datetime import datetime, timezone
import time
import uuid

from . import hq, project, recovery, storage
from .core.audio_transition import TRANSITION_KEY, normalize_settings
from .runtime.last_frame import HANDOVER_KEY

ACTIONS = {'HQ SELECTED', 'HQ SAVED FILM'}


def _video(meta, tensors):
    value = copy.deepcopy((meta.get('provenance') or {}).get('video') or {})
    if not value:
        raise ValueError('This take has no saved video settings. Restore a complete LongForge take first.')
    hidden = int((meta.get('before') or {}).get('overlap_frames') or meta.get('context_frames', 0))
    value.update(width=int(tensors.shape[-1]) * 16, height=int(tensors.shape[-2]) * 16,
                 frames=int(meta['timeline']['end_frame']) - int(meta['timeline']['start_frame']),
                 duration_mode='WINDOW FRAMES', continuity_mode='MANUAL',
                 overlap_frames=max(5, hidden))
    if meta.get('before'):
        value.update(continuation_method=meta['before']['method'], audio_continuity=meta['before']['audio_continuity'])
        if meta['before']['audio_continuity'] == 'SOFT':
            value['audio_soft_steps'] = int(meta['before']['soft_steps'])
    return normalize_settings(value)


def _snapshot_video(meta, video):
    """Requested scene settings with the effective window, as engine._run snapshots them."""
    value = copy.deepcopy((meta.get('provenance') or {}).get('video') or {})
    value.update(width=video['width'], height=video['height'], frames=video['frames'])
    return normalize_settings(value)


def _conditioning(runner, meta, video, clip, video_vae, audio_vae, media, session, count, anchor=None):
    """Rebuild only conditioning, using saved prose/clock and connected references."""
    from .references import scene_audio_references
    from .runtime.direct_core import apply_direct_latent_head
    record = meta.get('provenance') or {}
    prompt = record.get('prompt')
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError('HQ refine needs the original prompt saved in this take.')
    parent = meta.get('parent')
    context = int(meta.get('context_frames', 0))
    timeline = meta['timeline']
    index = int(timeline['continuation_depth'])
    before_info = meta.get('before')
    if before_info:
        from . import before as before_scenes
        context = int(before_info['overlap_frames'])
        refs = video.get('reference_policy') == 'EVERY SCENE'
        scene_video = dict(video, last_frame_usage='LAST SCENE', _has_source=True, _is_last_scene=False,
                           _effective_overlap_frames=context)
        scene_media, scene_refs, _ = (before_scenes._strip_follow_audio(media, refs) if video['pipeline'] == 'REF2VA'
                                      else (media, refs, False))
    else:
        refs = not parent or video.get('reference_policy') == 'EVERY SCENE'
        scene_video = dict(video, _has_source=bool(parent), _is_last_scene=index == count - 1,
                           _effective_overlap_frames=context)
        scene_media, scene_refs, _ = scene_audio_references(
            media, refs, video['pipeline'], int(timeline['start_frame']), int(timeline['end_frame']),
            protected_audio_frames=context if meta.get('preserve_audio', True) else 0, protected_video_frames=context)
    prepared = copy.deepcopy(record.get('refmods') or {})
    from .refmods import PROMPT_ALIAS
    if prepared.get('entries'):
        # Older records omit bulky descriptions. Read them again only after SHA verification.
        for entry in prepared['entries']:
            info = session.verify(entry['file'])
            if info['sha256'] != entry['sha256']:
                raise ValueError('A saved RefMod changed. Restore its original file before HQ refine.')
            member = next((m for m in info['members'] if m['tensor'] == entry['tensor']), None)
            if member is None:
                raise ValueError('A saved RefMod member is missing.')
            entry['metadata'] = member.get('metadata', {})
        session.validate([prepared])
    if prepared and (prepared.get('entries') or PROMPT_ALIAS.search(prompt)):
        # Like generation: inactive aliases become plain words instead of literal {refmod:x}.
        scene_media = dict(scene_media or {}, _refmods=prepared, _refmod_session=session)
    if before_info:
        conditioning, target = runner.condition(clip, video_vae, audio_vae, prompt, scene_video, scene_media, scene_refs)
        anchor_ref, anchor_meta = anchor
        window = {'ref': anchor_ref, 'meta': anchor_meta, 'frame': int(before_info['anchor_frame']),
                  'offset': int(before_info['anchor_frame']) - int(anchor_meta['timeline']['start_frame'])}
        head_video, head_audio, image, _ = before_scenes.anchor_head(window, context, video_vae, before_info['method'],
                                                                     before_info['audio_continuity'])
        conditioning, _, _ = before_scenes.build_target(
            conditioning, target, frames=int(timeline['end_frame']) - int(timeline['start_frame']), context=context,
            start=int(timeline['start_frame']), head_video=head_video, head_audio=head_audio, method=before_info['method'],
            audio_mode=before_info['audio_continuity'], soft_steps=int(before_info['soft_steps']) or 4, image=image,
            video_vae=video_vae)
        return conditioning, scene_video, scene_media, prepared
    if parent and video.get('continuation_method') == 'LAST FRAME':
        from .runtime.last_frame import decode_source
        image, _ = decode_source(parent, video_vae, context)
        scene_media = dict(scene_media or {}, _continuation_frame=image)
    conditioning, target = runner.condition(clip, video_vae, audio_vae, prompt, scene_video, scene_media, scene_refs)
    if parent:
        history = int(record.get('effective_audio_history_frames', 0))
        source, _, _ = storage.load_latent_tail(parent, context, context + history if meta.get('preserve_audio', True) else 0)
        if video.get('continuation_method') == 'GUIDE':
            from .runtime.tail_guide import prepare
            conditioning, _, _, _, _ = prepare(
                conditioning, target, source, context, meta.get('preserve_audio', True), history,
                audio_continuity=video['audio_continuity'], audio_soft_steps=video['audio_soft_steps'])
        else:
            conditioning, _, _, _ = apply_direct_latent_head(
                conditioning, target, source, context, meta.get('preserve_audio', True), history,
                audio_continuity=video['audio_continuity'], audio_soft_steps=video['audio_soft_steps'],
                copy_video=video.get('continuation_method') != 'LAST FRAME')
    return conditioning, scene_video, scene_media, prepared


def _keep_miniatures(relinked):
    """Scenes without a new HQ preview keep their card stills (same shot, same first frame)."""
    try:
        from .preview import available_preview_paths
        from .replace_scene import _copy_thumbnails
        _copy_thumbnails([row for row in relinked if not available_preview_paths(row[1])['thumbnail'].is_file()])
    except Exception as error:   # optional miniatures never block publication
        logging.getLogger('LongForge').warning('HQ film saved; scene miniatures were not copied: %s', error)


def _latent_contract(latent, meta, parent):
    latent[storage.PARENT_KEY] = parent
    latent[storage.CONTEXT_KEY] = int(meta.get('context_frames', 0))
    latent[storage.PRESERVE_KEY] = bool(meta.get('preserve_audio', True))
    if meta.get('audio_transition') is not None:
        latent[TRANSITION_KEY] = copy.deepcopy(meta['audio_transition'])
    if meta.get('video_handover') is not None:
        handover = copy.deepcopy(meta['video_handover'])
        handover['source_sha256'] = parent['sha256']
        latent[HANDOVER_KEY] = handover


def run(job, settings, *, runner, clip=None, refiner_model=None, video_vae=None, audio_vae=None,
        media=None, preview=True, crf=18, metadata_mode='RECOVERY', graph_snapshot=None, status=None, notify=None):
    import comfy.model_management as mm
    from . import refmods
    from .preview import preview_scene

    name, original = job['name'], job['head']
    whole = job['action'] == 'HQ SAVED FILM'
    if not original or not project.same_head(project.read_head(name), original):
        raise ValueError('The saved film changed. Open the project again before HQ processing.')
    mode = str((settings or {}).get('mode', 'OFF')).upper()
    if mode not in ('UPSCALE', 'UPSCALE + REFINE'):
        raise ValueError('Choose UPSCALE or UPSCALE + REFINE in HQ Finish first.')
    refining = mode == 'UPSCALE + REFINE'
    if refining and (clip is None or refiner_model is None):
        raise ValueError('HQ refine needs CLIP and the clean refiner_model input (06 Sage → 13a Refiner LoRA → 13b Refiner VEDA). The generation model is not used.')
    takes = storage.chain(original['take'])
    if len(takes) != int(original['cursor']):
        raise ValueError('Saved chain length differs from the film. Recover the project first.')
    from . import before as before_scenes
    befores = before_scenes.active_chain(name, original) if (whole or job.get('before_target')) else []
    if befores:
        before_scenes.verify_contents(befores, takes[0])
    selected = int(job['selected_scene'])
    if job.get('before_target'):
        selected = int(job['before']['scene'])
        if not 1 <= selected <= len(befores):
            raise ValueError('Select a saved Before scene for HQ.')
        items = [('before', selected - 1)]
    else:
        items = ([('scene', i) for i in range(len(takes))] + [('before', i) for i in range(len(befores))]
                 if whole else [('scene', selected - 1)])
    if not whole and not job.get('before_target') and not 1 <= selected <= len(takes):
        raise ValueError('Select an already saved scene for HQ.')
    def item_take(item):
        return takes[item[1]] if item[0] == 'scene' else befores[item[1]]
    def item_label(item):
        return f'Scene {item[1] + 1}' if item[0] == 'scene' else before_scenes.label(item[1] + 1)
    # Validate the entire request before publishing any new take.
    plans = {}
    for item in items:
        ref, meta = item_take(item)
        from .retake import state as retake_state
        if retake_state(ref)['edits']:
            raise ValueError('This take has active pixel retakes. Export it first or undo the retakes before HQ.')
        record = meta.get('provenance') or {}
        if record.get('continuation_cut'):
            raise ValueError('HQ saved processing needs original-length takes. For Geiru Drop or Continue here cuts, use the full version in Saved chains.')
        if refining and record.get('source_import'):
            raise ValueError('An imported source has no generation prompt for HQ refine. Choose UPSCALE instead.')
        saved_video = record.get('video') or {}
        source_width, source_height = saved_video.get('width'), saved_video.get('height')
        if not source_width or not source_height:
            raise ValueError(f'{item_label(item)} has no saved base resolution.')
        plans[item] = hq.normalized(settings, int(source_width), int(source_height))
        if refining and (not isinstance(record.get('prompt'), str) or not record['prompt'].strip()):
            raise ValueError(f'{item_label(item)} has no saved prompt for refine.')
    if whole and len({(p['width'],p['height']) for p in plans.values()}) != 1:
        raise ValueError('HQ film requires one output resolution. Set an exact width and height.')

    root = project.project_dir(name)
    reports = storage.project_subdir(root, 'hq_reports')
    reports.mkdir(exist_ok=True)
    report_path = reports / (time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8] + '.json')
    report = dict(schema=1, action=job['action'], source_head=copy.deepcopy(original),
                  settings=copy.deepcopy(settings), status='running', scenes=[])
    session = refmods.Session()
    relinked, timings, parent, preview_path = [], [], None, None
    new_befores, before_anchor = [], None
    standalone_ref = None
    started = time.perf_counter()
    try:
        for item in items:
            kind, index = item
            is_before = kind == 'before'
            mm.throw_exception_if_processing_interrupted()
            if not project.same_head(project.read_head(name), original):
                raise RuntimeError('The film changed during HQ processing. The active film was preserved.')
            scene_started = time.perf_counter()
            tag = before_scenes.label(index + 1) if is_before else index + 1
            if status: status('HQ saved: reading base scene', tag)
            source_ref, old_meta = item_take(item)
            latent, meta, source_ref = storage.load_latent(source_ref)
            base_video = latent['samples'].unbind()[0]
            video = _video(meta, base_video)
            scene_hq = hq.normalized(settings, video['width'], video['height'])
            if scene_hq != plans[item]:
                raise ValueError('Saved base geometry does not match its metadata. The film was preserved.')
            if is_before:
                # The anchor is the (new, in a whole-film pass) scene this Before scene leads into.
                if whole:
                    anchor = before_anchor if index else (relinked[0][1], relinked[0][3])
                else:
                    anchor = takes[0] if index == 0 else befores[index - 1]
                before_anchor = None
            record = copy.deepcopy(meta.get('provenance') or {})
            sampling = dict(record.get('sampling') or {})
            seed = int(sampling.get('actual_seed', sampling.get('seed', 0)))
            conditioning, scene_media, prepared = [], media, {}
            scene_video = dict(video)
            if refining:
                if status: status('HQ saved: rebuilding conditioning', tag)
                conditioning, scene_video, scene_media, prepared = _conditioning(
                    runner, meta, video, clip, video_vae, audio_vae, media, session,
                    len(original.get('story') or job['story']) or len(takes),
                    anchor=anchor if is_before else None)
            output_parent = None if is_before else (parent if whole else meta.get('parent'))
            _latent_contract(latent, meta, output_parent)
            pinned_tail = None
            if is_before and whole and meta['before']['source'] == 'latent' and meta['before']['method'] != 'LAST FRAME':
                anchor_ref, anchor_meta = anchor
                pinned_tail, _, _ = storage.read_head_slices(
                    anchor_ref, int(meta['before']['anchor_frame']) - int(anchor_meta['timeline']['start_frame']),
                    int(meta['before']['overlap_frames']), delivery=True)
            if status: status('Refining saved scene' if refining else 'Upscaling saved scene', tag)
            # Standalone clips have no HQ predecessor; their hidden prefix is removed at decode.
            # A whole-film pass uses the newly processed predecessor to protect each HQ join.
            refine_veda = None
            if refining:
                # Read-only: reports whether 13b Refiner VEDA ran in this refine.
                from .runtime.acceleration_report import VedaObservation
                refine_veda = VedaObservation(refiner_model)
            from contextlib import nullcontext
            with refine_veda if refine_veda is not None else nullcontext():
                delivery, detail = hq.finish_video(
                    latent, conditioning, scene_hq, sampling, seed, runner,
                    refiner_model if refining else None,
                    previous_ref=parent if whole and not is_before else None,
                    context_frames=int(meta.get('context_frames', 0)) if whole and not is_before else 0,
                    video_vae=video_vae, scene_video=scene_video, media=scene_media, pinned_tail=pinned_tail)
            mm.throw_exception_if_processing_interrupted()
            storage.copy_locked_pcm(source_ref, meta, latent)
            latent[storage.DELIVERY_VIDEO_KEY] = delivery
            record.update(hq=scene_hq, hq_report=detail,
                          hq_source={'file':source_ref['file'],'sha256':source_ref['sha256']})
            record.pop('night_run', None)
            if not whole: record['hq_standalone'] = True
            extra = {'project_values': {'action': before_scenes.ACTION, 'before_scene': index + 1}} if is_before else {}
            snapshot = recovery.scene_snapshot(graph_snapshot, dict(job,story=original.get('story') or job['story']),
                                               0 if is_before else index, _snapshot_video(meta, video), sampling, seed, scene_hq,
                                               **extra) if recovery.enabled(metadata_mode) else None
            record.pop('recovery', None)
            if snapshot: record['recovery'] = snapshot
            before_info = None
            if is_before:
                before_info = copy.deepcopy(meta['before'])
                if whole:
                    before_info['anchor'] = {'file': anchor[0]['file'], 'sha256': anchor[0]['sha256']}
            with project.commit_lock(name):
                if not project.same_head(project.read_head(name), original):
                    raise RuntimeError('The film changed during HQ processing. The active film was preserved.')
                new_ref, new_meta = storage.save_take(latent, name, meta.get('label', item_label(item)), record,
                                                      before=before_info)
            if not whole: standalone_ref = new_ref
            if is_before:
                new_befores.append((new_ref, new_meta))
                before_anchor = (new_ref, new_meta)
                _keep_miniatures([(source_ref, new_ref, meta, new_meta)]) if whole else None
            else:
                relinked.append((source_ref,new_ref,meta,new_meta))
                parent = new_ref
            row = dict(scene=None if is_before else index + 1, hq_seconds=time.perf_counter()-scene_started, hq_report=detail,
                       source=source_ref, take=new_ref)
            if is_before:
                row['before'] = index + 1
            if refine_veda is not None:
                row['hq_veda'] = refine_veda.result
            timings.append(row)
            report['scenes'].append(row)
            project.atomic_json(report_path, report)
            # Release conditioning and duplicate delivery before optional VAE decode.
            del conditioning, delivery, base_video
            preview_path = None
            if preview or not whole:
                from .runtime.memory import prepare_decode, decode_with_oom_retry
                if status: status('Preparing HQ scene preview', tag)
                prepare_decode()
                try:
                    path = decode_with_oom_retry(lambda: preview_scene(
                        latent,video_vae,audio_vae,new_ref,int(meta.get('context_frames',0)),crf,new_meta,metadata_mode,
                        tail=int(meta['before']['overlap_frames']) if is_before else 0))
                    preview_path = str(path)
                    if not whole:
                        exports = storage.project_subdir(root,'exports')
                        exports.mkdir(exist_ok=True)
                        filename = (f"before_{index + 1}_hq_" if is_before else f"scene_{index + 1}_hq_") + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:12] + '.mp4'
                        final = exports / filename
                        storage.publish_once(path,final)
                        preview_path = str(final)
                        row.pop('take',None)
                        row['clip'] = storage.media_reference(final)
                except mm.InterruptProcessingException:
                    raise
                except Exception as error:
                    if not whole: raise
                    row['preview_error'] = f'{type(error).__name__}: {error}'
                    logging.getLogger('LongForge').warning('HQ scene saved; preview failed: %s', error)
            del latent
            if notify: notify(original,row,preview_path)
        head = original
        mm.throw_exception_if_processing_interrupted()
        if whole:
            from .export.streaming import assemble_audio
            from .export.trim import relink_ranges
            checked = storage.chain(parent)
            if len(checked) != len(takes): raise ValueError('HQ chain length changed; the active film was preserved.')
            audio, _ = assemble_audio(checked)
            del audio
            storage.verify_video_handover(checked)
            if new_befores:
                if len(new_befores) != len(befores):
                    raise ValueError('HQ Before chain length changed; the active film was preserved.')
                before_scenes.verify_contents(new_befores, checked[0])
            with project.commit_lock(name):
                if not project.same_head(project.read_head(name), original):
                    raise RuntimeError('The film changed before HQ publication. The active film was preserved.')
                relink_ranges(root,relinked)
                _keep_miniatures(relinked)
                head = copy.deepcopy(original)
                head.update(revision=uuid.uuid4().hex,take=parent,preview=None)
                if new_befores:
                    state = before_scenes.head_state(original)
                    state.update(take=new_befores[-1][0], anchor=checked[0][0])
                    head['before'] = state
                if preview_path: head['preview'] = storage.media_reference(preview_path)
                project.write_head(name,head,'HQ saved film')
                last = relinked[-1][3]['provenance']
                try:
                    project.write_run_settings(name,last.get('video'),last.get('sampling'),last.get('hq'),last.get('refmod_settings'))
                except OSError:
                    logging.getLogger('LongForge').warning('HQ film saved; run_settings.json could not be updated')
        report.update(status='complete',seconds=time.perf_counter()-started,result_head=head)
        try:
            project.atomic_json(report_path,report)
        except OSError:
            logging.getLogger('LongForge').warning('HQ completed; the final HQ report could not be updated')
        target_label = before_scenes.label(selected) if job.get('before_target') else f'scene {selected}'
        if notify: notify(head,dict(scene=len(takes) if whole else (None if job.get('before_target') else selected),
                                   hq_complete=True, **({'before': selected} if job.get('before_target') else {})),preview_path)
        summary = (f'HQ saved film: {len(takes)} scenes' + (f' + {len(befores)} Before' if befores else '') +
                   ' processed; base video/audio and trims kept. Use EXPORT FILM.' if whole else
                   f'HQ {target_label}: standalone clip ready; active film unchanged. {preview_path}')
        return dict(project=name,head=head,preview=preview_path,timings=timings,kind='hq_film' if whole else 'hq_scene',
                    export_file=None if whole else preview_path,summary=summary,hq_report=str(report_path))
    except BaseException as error:
        report.update(status='failed',error=f'{type(error).__name__}: {error}',seconds=time.perf_counter()-started)
        try:
            project.atomic_json(report_path,report)
        except OSError:
            logging.getLogger('LongForge').warning('Could not save HQ failure report; original error follows')
        raise
    finally:
        if standalone_ref is not None:
            # A standalone clip is an export, never a restorable mixed-resolution chain.
            # The marker also protects history/recovery if the process is killed before cleanup.
            from .preview import cached_preview_paths
            try:
                for file in cached_preview_paths(standalone_ref,metadata_mode).values():
                    file.unlink(missing_ok=True)
                storage.resolve_file(standalone_ref).unlink(missing_ok=True)
            except OSError:
                logging.getLogger('LongForge').warning('A temporary standalone HQ take could not be removed')
