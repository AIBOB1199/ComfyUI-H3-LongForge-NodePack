"""Read-only seam previews from the exact film export timeline."""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import uuid
import weakref

import torch
from . import project, storage
from .core.timeline import FPS, pcm_boundary
from .export.streaming import iter_video_chunks, prepare_audio, _seam_recommendations, SkippedFrames
from .export.media_io import _write_rgb24, _write_audio_f32, _ffmpeg_command
from .export.ffmpeg import resolve_ffmpeg

_VAE_IDS = weakref.WeakKeyDictionary()


def _vae_id(vae):
    try:
        if vae not in _VAE_IDS:
            _VAE_IDS[vae] = uuid.uuid4().hex
        return _VAE_IDS[vae]
    except TypeError:
        # Unhashable/non-weakrefable adapters must never reuse another decoder's cache.
        return uuid.uuid4().hex


def _file(ref):
    return ref.get('file') if isinstance(ref, dict) else ref


def catalogue(name, revision):
    head = project.read_head(name)
    if not head or head['revision'] != revision:
        raise ValueError('The saved film changed. Reopen Seam Lab.')
    # Request-local index. Keep project revisions independent.
    metas, _ = project._scan_takes(name)
    active = []
    ref = head['take']
    seen = set()
    for _ in range(head['cursor']):
        file = _file(ref)
        if file in seen or file not in metas:
            raise ValueError('Incomplete or damaged active chain. Check project or use Saved chains.')
        seen.add(file)
        meta = metas[file][0]
        if (meta.get('provenance') or {}).get('continuation_cut'):
            storage.decode_source_reference(ref)
        active.append((ref, meta))
        ref = meta.get('parent')
    active.reverse()
    padding = int(head.get('source_padding_frames', project._padding_of(active[0][1])))
    joins = []
    groups = {}
    for file, (meta, _) in sorted(metas.items(), key=lambda it: it[1][1], reverse=True):
        if (meta.get('provenance') or {}).get('hq_standalone'):
            continue
        key = (_file(meta.get('parent')), int(meta['timeline'].get('continuation_depth', 0)))
        groups.setdefault(key, []).append(({'file': file}, meta))
    for scene in range(2, len(active) + 1):
        parent, _ = active[scene - 2]
        ref, meta = active[scene - 1]
        candidates = []
        for candidate, m in groups.get((_file(parent), scene - 1), ()):
            if _file(candidate) != _file(ref):
                candidates.append({'take': candidate, 'take_id': m['take_id'],
                    'label': m.get('label', ''), 'seed': (m.get('provenance') or {}).get('sampling', {}).get('actual_seed',
                        (m.get('provenance') or {}).get('sampling', {}).get('seed')),
                    'audio_continuity': 'SOFT' if (m.get('audio_transition') or {}).get('soft_steps') else
                                        'HARD' if m.get('preserve_audio', True) else 'OFF'})
                if len(candidates) == 20:
                    break
        joins.append({'scene': scene, 'boundary_frame': active[scene - 2][1]['timeline']['end_frame'] - padding,
                      'take': ref, 'take_id': meta['take_id'], 'candidates': candidates})
    from . import before as before_scenes
    # Before joins are listed first (film order) with negative numbers: -k = Before k → next.
    joins = list(reversed(before_scenes.seam_joins(name, head))) + joins
    return {'revision': revision, 'joins': joins}


def compatible_take(name, head, scene, candidate):
    if scene < 0:
        raise ValueError('Alternative takes are not offered for Before joins. Use REGENERATE SELECTED or VARY SELECTED on the Before card.')
    if not 2 <= scene <= int(head['cursor']):
        raise ValueError('Select a saved join (scene 2 or later).')
    path = storage.resolve_file(_file(candidate))
    if path.parent != project.project_dir(name) / 'takes':
        raise ValueError('The selected take belongs to another project.')
    from . import integrity
    normalized = path.relative_to(storage.output_root()).as_posix()
    candidate = dict(candidate, file=normalized) if isinstance(candidate, dict) else normalized
    _, meta, ref = storage.read_take(integrity.reference(candidate, integrity.checksums(name, head=head)), streams=())
    if (meta.get('provenance') or {}).get('hq_standalone'):
        raise ValueError('This is a temporary standalone HQ clip, not a film take. Use HQ SAVED FILM.')
    parent, parent_meta = project.scene_take(name, head, scene - 1)
    if (_file(meta.get('parent')) != _file(parent) or
            int(meta['timeline']['continuation_depth']) != scene - 1):
        raise ValueError('This take has a different predecessor. It cannot replace this scene.')
    return ref, meta, parent_meta


def _waveform_bins(waveform, count=384):
    channels = waveform[0].float()
    samples = channels.shape[-1]
    edges = torch.linspace(0, samples, min(count, samples) + 1).long()
    return [[float(channels[:, a:b].min()), float(channels[:, a:b].max())]
            for a, b in zip(edges[:-1], edges[1:]) if b > a]


def _level_check(waveform, sr, boundary, clip_start):
    position = pcm_boundary(boundary, sr) - pcm_boundary(clip_start, sr)
    width = max(1, int(sr * .2))
    before, after = waveform[..., max(0, position-width):position], waveform[..., position:position+width]
    def rms(x):
        return float(x.float().square().mean().sqrt()) if x.numel() else 0.0
    left, right = rms(before), rms(after)
    # Silence transitions are useful review targets too; clamp only the log floor.
    delta = 20 * math.log10(max(right, 1e-8) / max(left, 1e-8))
    return {'rms_before': left, 'rms_after': right, 'delta_db': round(delta, 2),
            'review': abs(delta) >= 6 and max(left, right) > 1e-4,
            'window_ms': 200, 'note': 'A level change can be an intentional sound event.'}


def _manifest_digest(manifest):
    body = {key: value for key, value in manifest.items() if key != 'cache_digest'}
    # Key order is the written order; JSON keeps it on reload (keys may mix types).
    return hashlib.sha256(json.dumps(body, ensure_ascii=False, allow_nan=False).encode('utf-8')).hexdigest()


def _cached_manifest(path):
    """A published Seam Lab cache, or None when it must be rebuilt.

    The manifest is optional derived data. Anything other than the exact file
    this module wrote (truncated or edited JSON, wrong types, a missing clip,
    a 7.0 cache without a digest) is a cache miss, never an error.
    """
    try:
        if not path.is_file():
            return None
        cached = json.loads(path.read_text(encoding='utf-8'))
        if (not isinstance(cached, dict) or cached.get('cache_digest') != _manifest_digest(cached)
                or not isinstance(cached.get('joins'), list) or not cached['joins']):
            return None
        for join in cached['joins']:
            preview = join.get('preview') if isinstance(join, dict) else None
            if (not isinstance(preview, dict) or not isinstance(preview.get('file'), str)
                    or not storage.media_path(preview)):
                return None
        return cached
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return None


def _needed_takes(takes, windows):
    """Scenes whose frames can reach a requested clip, plus each one's predecessor.

    The predecessor supplies the tail that decides the join cut. A margin covers
    the largest seam rewind and the buffered tail. 6.5 decoded every scene of
    the film to compare one join.
    """
    from .export.video_seam import MAX_REWIND, TAIL_KEEP
    margin = MAX_REWIND + TAIL_KEEP + 1
    needed = set()
    for index, (_, meta) in enumerate(takes):
        t = meta['timeline']
        first = int(t['start_frame']) + (int(meta.get('context_frames', 0)) if index else 0)
        last = int(t['end_frame'])
        if any(first - margin < w['end_frame'] and w['start_frame'] < last + margin for w in windows):
            needed.add(index)
    return needed | {index - 1 for index in needed if index}


def build(name, head, raw_request, video_vae, audio_vae, repair_audio=True,
          repair_video=False, fade_edges=True, crf=18, encoding_speed='medium', status=None):
    try:
        request = json.loads(raw_request)
    except (TypeError, ValueError) as exc:
        raise ValueError('Invalid Seam Lab request. Open the panel again.') from exc
    if isinstance(request, dict) and not request:
        request = {'revision': head['revision']}
    if not isinstance(request, dict) or request.get('revision') != head['revision']:
        raise ValueError('Seam Lab request is stale. Reopen the panel.')
    if not project.same_head(project.read_head(name), head):
        raise ValueError('The saved film changed before preview. Reopen Seam Lab.')
    if encoding_speed not in {'ultrafast','veryfast','fast','medium','slow'} or not 0 <= int(crf) <= 40:
        raise ValueError('Unsupported encoder settings')
    scene = request.get('scene')
    from . import before as before_scenes
    before_count = before_scenes.head_state(head)['cursor']
    if scene is not None and (type(scene) is not int or not (2 <= scene <= head['cursor'] or -before_count <= scene <= -1)):
        raise ValueError('Select a saved join (scene 2 or later, or a Before join).')
    candidate = request.get('take')
    if candidate:
        if scene is None:
            raise ValueError('Choose a join before comparing a take.')
        ref, _, _ = compatible_take(name, head, scene, candidate)
        takes = storage.chain(ref)
    else:
        takes = storage.chain(head['take'])
    forward = scene is None or scene > 0
    befores_wanted = bool(before_count) and not candidate and (scene is None or scene < 0)
    if len(takes) < 2 and not befores_wanted:
        raise ValueError('Generate at least two scenes before using Seam Lab.')
    if len(takes) < 2:
        forward = False
    storage.verify_video_handover(takes)
    settings = {'repair_audio': bool(repair_audio), 'repair_video': bool(repair_video),
                'fade_edges': bool(fade_edges), 'crf': int(crf), 'encoding_speed': encoding_speed}
    before_refs = [r for r, _ in before_scenes.active_chain(name, head)] if befores_wanted else []
    project_dir = project.project_dir(name)
    cache_input = {'schema': 3, 'takes': [r for r, _ in takes], 'befores': before_refs,
                   'settings': settings, 'scene': scene, 'vaes': [_vae_id(video_vae), _vae_id(audio_vae)]}
    if befores_wanted:
        from .export.trim import scene_settings
        first_ref, first_meta = takes[0]
        trim = scene_settings(project_dir, first_ref, first_meta)
        cache_input['before_trim'] = [trim['in_frame'], trim['out_frame']]
    key = hashlib.sha256(json.dumps(cache_input, sort_keys=True).encode()).hexdigest()[:32]
    root = storage.project_subdir(project_dir, 'seam_lab')
    root.mkdir(exist_ok=True)
    final = root / key
    manifest_path = final / 'manifest.json'
    cached = _cached_manifest(manifest_path)
    if cached is not None:
        return dict(cached, revision=head['revision'], request_id=request.get('request_id'))
    ffmpeg = resolve_ffmpeg()
    if status:
        status('Decoding continuous film audio for Seam Lab', scene)
    total_frames = int(takes[-1][1]['timeline']['end_frame'])
    leading = int(((takes[0][1].get('provenance') or {}).get('source_import') or {}).get('leading_pad_frames', 0))
    windows, audio_seams = [], []
    if forward:
        waveform, sr, checks, audio_seams, raw_waveform = prepare_audio(takes, audio_vae, repair_audio, fade_edges)
        del raw_waveform
    from .seam_continuation import cut_info, DROP_FRAMES
    for i in (range(1, len(takes)) if forward else ()):
        if scene is not None and i + 1 != scene:
            continue
        boundary = int(takes[i-1][1]['timeline']['end_frame'])
        diagnostics = (takes[i][1].get('provenance') or {}).get('diagnostics') or {}
        windows.append({'scene': i + 1, 'boundary_frame': boundary,
                        'start_frame': max(leading, boundary - 2*FPS),
                        'end_frame': min(total_frames, boundary + 2*FPS),
                        'take': takes[i][0], 'audio_continuity': checks[i]['audio_continuity'],
                        'soft_steps': checks[i]['soft_overlap_steps'], 'written': 0})
        if cut_info(takes[i-1][1]):
            windows[-1]['geiru_drop_frames'] = DROP_FRAMES
        if diagnostics.get('sound_release'):
            windows[-1]['sound_release'] = dict(diagnostics['sound_release'], join_frame=boundary - leading)
    video_seams = []
    decode_takes = _needed_takes(takes, windows) if scene is not None else None
    with tempfile.TemporaryDirectory(prefix='.pending-seams-', dir=root) as temp_name:
        temp = Path(temp_name)
        handles = {}
        try:
            for start, images in (iter_video_chunks(takes, video_vae, repair_video, video_seams, status, decode_takes)
                                  if forward else ()):
                for window in windows:
                    left, right = max(start, window['start_frame']), min(start+len(images), window['end_frame'])
                    if left >= right:
                        continue
                    i = window['scene']
                    if isinstance(images, SkippedFrames):
                        raise RuntimeError('Seam Lab skipped a scene that its clip needs; no cache was published.')
                    if i not in handles:
                        handles[i] = open(temp / f'join_{i}.rgb', 'wb')
                    _write_rgb24(handles[i], images[left-start:right-start])
                    window['written'] += right-left
                    window['height'], window['width'] = map(int, images.shape[1:3])
                    if right == window['end_frame']:
                        handles.pop(i).close()
        finally:
            for handle in handles.values():
                handle.close()
        for window in windows:
            i, start, end = window['scene'], window['start_frame'], window['end_frame']
            if window.pop('written') != end-start:
                raise ValueError('Incomplete seam preview video; no cache was published.')
            audio_start, audio_end = pcm_boundary(start, sr), pcm_boundary(end, sr)
            clip_audio = waveform[..., audio_start:audio_end]
            channels, samples, peak = _write_audio_f32(temp / f'join_{i}.f32', clip_audio)
            output = temp / f'join_{i}.mp4'
            command = _ffmpeg_command(ffmpeg, window['width'], window['height'], end-start,
                sr, channels, temp / f'join_{i}.f32', output, encoding_speed, crf)
            command[command.index('pipe:0')] = str(temp / f'join_{i}.rgb')
            if status:
                status(f'Encoding join {i-1} → {i}', i)
            # Never inherit the console: an interactive ffmpeg reads keys and stops (SIGTTIN) in a background job.
            subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                           check=True, timeout=180)
            window.update(preview=storage.media_reference(final / output.name),
                          duration=(end-start)/FPS, boundary_seconds=(window['boundary_frame']-start)/FPS,
                          waveform=_waveform_bins(clip_audio), sample_rate=sr, samples=samples, peak=peak,
                          level=_level_check(clip_audio, sr, window['boundary_frame'], start),
                          audio_diagnostics=audio_seams[i-2],
                          video_diagnostics=next(item for item in video_seams if item['join_to_scene'] == i))
            # Published clocks match export, which removes the import-only head.
            for coordinate in ('start_frame', 'end_frame', 'boundary_frame'):
                window[coordinate] -= leading
            (temp / f'join_{i}.rgb').unlink()
            (temp / f'join_{i}.f32').unlink()
        recommendations = _seam_recommendations(audio_seams, video_seams)
        if befores_wanted:
            before_windows, before_recommendations = _before_clips(name, head, scene, video_vae, audio_vae, repair_audio,
                                                                   repair_video, fade_edges, crf, encoding_speed, status,
                                                                   ffmpeg, temp, final)
            windows = before_windows + windows
            recommendations = before_recommendations + recommendations
        manifest = {'schema': 1, 'revision': head['revision'], 'request_id': request.get('request_id'),
                    'settings': settings, 'candidate': bool(candidate), 'total_frames': total_frames - leading,
                    'source_padding_trimmed': leading,
                    'joins': windows, 'recommendations': recommendations}
        manifest['cache_digest'] = _manifest_digest(manifest)
        project.atomic_json(temp / 'manifest.json', manifest)
        # All clips and manifest become visible together after successful encoding.
        if final.exists():
            import shutil
            shutil.rmtree(final)
        os.replace(temp, final)
    # Match the cached JSON representation (including tuple-valued diagnostics).
    return json.loads(json.dumps(manifest, allow_nan=False))


def _before_clips(name, head, scene, video_vae, audio_vae, repair_audio, repair_video, fade_edges, crf,
                  encoding_speed, status, ffmpeg, temp, final):
    """Join clips for “Before k → …”, from the same assembly as export."""
    from . import before as before_scenes
    if status:
        status('Decoding Before scenes for Seam Lab', None)
    chunks, waveform, sr, joins, total, video_reports, plan = before_scenes.seam_film(
        name, head, video_vae, audio_vae, repair_audio, repair_video, fade_edges, status)
    if scene is not None:
        joins = [j for j in joins if j['scene'] == scene]
    windows = [{'scene': j['scene'], 'label': j['label'], 'boundary_frame': j['boundary'],
                'start_frame': max(0, j['boundary'] - 2 * FPS), 'end_frame': min(total, j['boundary'] + 2 * FPS),
                'take': j['take'], 'audio_continuity': j['audio_continuity'], 'soft_steps': 0, 'written': 0,
                '_join': j} for j in joins]
    handles = {}
    try:
        for start, images in chunks:
            for window in windows:
                left, right = max(start, window['start_frame']), min(start + len(images), window['end_frame'])
                if left >= right:
                    continue
                key = window['scene']
                if key not in handles:
                    handles[key] = open(temp / f'before_{-key}.rgb', 'wb')
                _write_rgb24(handles[key], images[left - start:right - start])
                window['written'] += right - left
                window['height'], window['width'] = map(int, images.shape[1:3])
                if right == window['end_frame']:
                    handles.pop(key).close()
    finally:
        for handle in handles.values():
            handle.close()
    for window in windows:
        join = window.pop('_join')
        k, start, end = -window['scene'], window['start_frame'], window['end_frame']
        if window.pop('written') != end - start:
            raise ValueError('Incomplete Before seam preview video; no cache was published.')
        clip_audio = waveform[..., pcm_boundary(start, sr):pcm_boundary(end, sr)]
        channels, samples, peak = _write_audio_f32(temp / f'before_{k}.f32', clip_audio)
        output = temp / f'before_{k}.mp4'
        command = _ffmpeg_command(ffmpeg, window['width'], window['height'], end - start,
                                  sr, channels, temp / f'before_{k}.f32', output, encoding_speed, crf)
        command[command.index('pipe:0')] = str(temp / f'before_{k}.rgb')
        if status:
            status(f"Encoding join {join['label']}", None)
        subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                       check=True, timeout=180)
        video = next((r for r in video_reports if r.get('join_from_before') == k), {})
        window.update(preview=storage.media_reference(final / output.name), duration=(end - start) / FPS,
                      boundary_seconds=(window['boundary_frame'] - start) / FPS,
                      waveform=_waveform_bins(clip_audio), sample_rate=sr, samples=samples, peak=peak,
                      level=_level_check(clip_audio, sr, window['boundary_frame'], start),
                      audio_diagnostics=join['audio'], video_diagnostics=video)
        # Published clocks are relative to Scene 1, like Before card times (negative before it).
        for coordinate in ('start_frame', 'end_frame', 'boundary_frame'):
            window[coordinate] -= plan['frames']
        (temp / f'before_{k}.rgb').unlink()
        (temp / f'before_{k}.f32').unlink()
    windows.sort(key=lambda w: w['boundary_frame'])
    return windows, before_scenes.recommendations([j['audio'] for j in joins],
                                                  [r for r in video_reports if r.get('join_from_before') in {-j['scene'] for j in joins}])
