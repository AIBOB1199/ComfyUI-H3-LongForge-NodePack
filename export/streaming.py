"""One audio decode; video streamed one take at a time. No project lease."""
from __future__ import annotations
from pathlib import Path
import subprocess
import tempfile
import uuid
import itertools
import json
from contextlib import ExitStack, closing
from datetime import datetime, timezone

import torch
from .. import storage, recovery
from ..core.timeline import audio_latent_boundary, pcm_boundary, FPS
from ..core.audio_transition import validate_transition
from .audio_fusion import decode_continuous_audio, apply_audio_fusion, AUDIO_AUTO_V2, AUDIO_LATENT_ONLY
from .video_seam import choose_stream_cut, TAIL_KEEP, VIDEO_AUTO_V2, VIDEO_NATIVE
from .media_io import _decode_video, _write_rgb24, _write_audio_f32, _write_lossless_wav
from .ffmpeg import resolve_ffmpeg


def _seam_recommendations(audio_seams, video_seams):
    """Turn measured join diagnostics into scene-specific review actions."""
    recommendations = []
    for item in audio_seams:
        scene = item.get("join_to_scene")
        if item.get("broad_level_jump"):
            recommendations.append({
                "kind": "audio", "severity": "HIGH", "join_to_scene": scene,
                "reason": "broad generated-audio level reset",
                "action": "Review the join before this scene; regenerate it with a longer protected overlap if audible.",
            })
        elif int(item.get("candidates", 0)) and not item.get("repairs"):
            recommendations.append({
                "kind": "audio", "severity": "REVIEW", "join_to_scene": scene,
                "reason": "transient candidate could not be repaired safely",
                "action": "Listen around this join; native audio was preserved to avoid destructive smoothing.",
            })
    for item in video_seams:
        score = float(item.get("selected_score", item.get("native_score", 0.0)) or 0.0)
        severity = "HIGH" if score >= 0.12 else "REVIEW" if score >= 0.06 else None
        if severity:
            recommendations.append({
                "kind": "video", "severity": severity,
                "join_to_scene": item.get("join_to_scene"),
                "reason": f"visual seam score {score:.4f}",
                "action": "Review the join before this scene; regenerate with a longer protected overlap if visible.",
            })
    return recommendations


def assemble_audio(takes):
    if not takes:
        raise ValueError("Cannot assemble an empty take chain")
    total = audio_latent_boundary(takes[-1][1]["timeline"]["end_frame"])
    buffer, cursor, reports, previous_audio = None, 0, [], None
    for ref, meta in takes:
        tensors, _, _ = storage.read_take(ref, streams=("audio",))
        audio = tensors["audio"]
        t = meta["timeline"]
        start, end = audio_latent_boundary(t["start_frame"]), audio_latent_boundary(t["end_frame"])
        if audio.ndim != 4 or tuple(audio.shape[:3]) != (1,32,2) or audio.shape[-1] != end - start:
            raise ValueError("Audio latent shape disagrees with saved timeline")
        if buffer is None:
            buffer = torch.empty((*audio.shape[:-1], total), dtype=audio.dtype)
        elif tuple(audio.shape[:-1]) != tuple(buffer.shape[:-1]):
            raise ValueError("Audio layout changed in take chain")
        if start > cursor or end <= cursor:
            raise ValueError("Audio timeline has a gap or adds no new samples")
        overlap = cursor - start
        context = int(meta.get("context_frames", 0))
        if overlap < 0 or overlap > audio.shape[-1] or (cursor and overlap !=
                audio_latent_boundary(t["start_frame"] + context) - start):
            raise ValueError("Audio overlap disagrees with saved context")
        transition = validate_transition(meta.get("audio_transition"), t["start_frame"], context,
                                         meta.get("preserve_audio", True))
        soft = transition["soft_steps"] if transition else 0
        if transition and (not overlap or transition["soft_end_audio_step"] != cursor):
            raise ValueError("Soft audio transition must end at the parent boundary")
        hard = overlap - soft if meta.get("preserve_audio", True) else 0
        if overlap and meta.get("preserve_audio", True):
            # Continue AV copies in target dtype. Compare against that same conversion.
            expected = previous_audio[..., -overlap:].to(audio.dtype)
            if not torch.equal(expected[..., :hard], audio[..., :hard]):
                raise ValueError("Saved protected audio prefix differs from parent")
        if soft:
            # This child owns only its reworked soft tail. The source take stays
            # immutable; decode the resulting whole timeline once below.
            buffer[..., cursor-soft:cursor] = audio[..., hard:overlap].to(buffer.dtype)
        buffer[..., cursor:end] = audio[..., overlap:].to(buffer.dtype)
        reports.append({"take_id": meta["take_id"], "protected_overlap_steps": hard,
                        "soft_overlap_steps": soft, "audio_continuity": "SOFT" if soft else
                        "HARD" if meta.get("preserve_audio", True) else "OFF"})
        cursor = end
        previous_audio = audio
    return buffer, reports


class SkippedFrames:
    """Frame count of a scene that a partial consumer (Seam Lab) does not need.

    Rewinds never change the number of emitted frames, so positions after a
    skipped scene stay exact. Any pixel access raises.
    """
    __slots__ = ('count',)

    def __init__(self, count):
        self.count = int(count)

    def __len__(self):
        return self.count

    def __getitem__(self, item):
        if not isinstance(item, slice):
            raise TypeError('Skipped scene frames have no pixels')
        return SkippedFrames(len(range(*item.indices(self.count))))

    def clone(self):
        return self


def iter_video_chunks(takes, video_vae, repair_video=False, reports=None, status=None, decode_takes=None, repair_joins=None, apply_retakes=False):
    """The exact export timeline, also used by Seam Lab; at most two scenes in RAM.

    ``decode_takes`` (a set of indexes, None = all) lets Seam Lab skip scenes far
    from the requested join. A join whose earlier scene was skipped uses the
    native cut; its 1-3 frame rewind can only move frames next to that join.
    """
    pending, emitted, dimensions = None, 0, None
    for index, (ref, meta) in enumerate(takes):
        import comfy.model_management
        comfy.model_management.throw_exception_if_processing_interrupted()
        t = meta['timeline']
        if decode_takes is not None and index not in decode_takes:
            images = SkippedFrames(t['end_frame'] - t['start_frame'])
        else:
            if status:
                status(f'Decoding scene {index+1}/{len(takes)}', index+1)
            images = _decode_video(video_vae, storage.read_decode_video(ref),
                                   t['end_frame'] - t['start_frame'], index + 1)
            if apply_retakes:
                from ..retake import compose
                images = compose(images, ref)
            if dimensions is None:
                dimensions = tuple(images.shape[1:3])
            elif tuple(images.shape[1:3]) != dimensions:
                raise ValueError('Cannot export different frame sizes in one film; resize explicitly first')
        if index and (isinstance(images, SkippedFrames) or isinstance(pending, SkippedFrames)):
            trim, cut = 0, int(meta['context_frames'])
        elif index:
            from ..runtime.last_frame import is_last_frame
            # Regenerated hidden video cannot replace the previous scene's tail.
            last_frame = is_last_frame(meta)
            trim, cut, report = choose_stream_cut(pending, images, meta['context_frames'],
                                                  VIDEO_AUTO_V2 if repair_video and not last_frame and
                                                  (repair_joins is None or index in repair_joins) else VIDEO_NATIVE)
            if last_frame:
                report['continuation_method'] = 'LAST FRAME'
            report.update(join_from_scene=index, join_to_scene=index + 1,
                          context_frames=int(meta['context_frames']))
            if reports is not None:
                reports.append(report)
        if index:
            chunk = pending[:-trim] if trim else pending
            yield emitted, chunk
            emitted += len(chunk)
            pending = None
            retained = images[cut:]
        else:
            retained = images
        if index == len(takes) - 1:
            chunk = retained
        else:
            keep = min(TAIL_KEEP, len(retained))
            chunk, pending = retained[:-keep], retained[-keep:].clone()
        yield emitted, chunk
        emitted += len(chunk)
        del images, retained, chunk
    expected = int(takes[-1][1]['timeline']['end_frame'])
    if emitted != expected:
        raise ValueError(f'Video assembly emitted {emitted} frames instead of {expected}')



def _saved_sound(takes, mode, total, base=None):
    # 2000 samples per frame at 48 kHz. Overlap belongs to the parent.
    wave = torch.zeros((1, 2, total * 2000)) if base is None else base
    start = 0
    for ref, meta in takes:
        end = int(meta['timeline']['end_frame']) * 2000
        if meta.get('source_sound') == mode:
            block = storage.read_take(ref, streams=('locked_pcm',))[0]['locked_pcm']
            if block.shape != (1, 2, end-start) or not torch.isfinite(block).all():
                raise ValueError('Saved soundtrack does not match the scene')
            wave[..., start:end] = block
        start = end
    return wave


def _convert_rate(wave, src, dst, n):
    if src == dst:
        return wave
    import av
    import numpy as np
    frame = av.AudioFrame.from_ndarray(wave[0].detach().cpu().float().contiguous().numpy(),
                                      format='fltp', layout='stereo')
    frame.sample_rate = src
    converter = av.AudioResampler(format='fltp', layout='stereo', rate=dst)
    parts = converter.resample(frame) + converter.resample(None)
    result = torch.from_numpy(np.concatenate([f.to_ndarray() for f in parts], axis=-1))[None]
    delta = n - result.shape[-1]
    if abs(delta) > 2:
        raise ValueError('Audio conversion changed the film length')
    return torch.nn.functional.pad(result, (0, delta))


def _decode_master(takes, vae, latent, frames, locked, fades=False):
    if not locked:
        return decode_continuous_audio(vae, latent, frames, fade_edges=bool(fades))
    base = None
    if not all(m.get('source_sound') == 'lock' for _, m in takes):
        decoded = decode_continuous_audio(vae, latent, frames, fade_edges=False)
        base = _convert_rate(decoded['waveform'], int(decoded['sample_rate']), 48000, frames*2000)
    wave = _saved_sound(takes, 'lock', frames, base)
    if fades:
        from .audio_fusion import _fade_edges
        wave = _fade_edges(wave, 48000)
    return dict(waveform=wave, sample_rate=48000)


def prepare_audio(takes, audio_vae, repair_audio=True, fade_edges=True, locked=None):
    latent, checks = assemble_audio(takes)
    if locked is None:
        locked = any(m.get('source_sound') == 'lock' for _, m in takes)
    audio = _decode_master(takes, audio_vae, latent, int(takes[-1][1]['timeline']['end_frame']), locked, fade_edges)
    waveform, seams = apply_audio_fusion(audio['waveform'], audio['sample_rate'],
        [m['timeline']['end_frame'] for _, m in takes[:-1]],
        AUDIO_AUTO_V2 if repair_audio else AUDIO_LATENT_ONLY)
    for scene, report in enumerate(seams, start=2):
        report.update(join_from_scene=scene - 1, join_to_scene=scene)
    return waveform, int(audio['sample_rate']), checks, seams, audio['waveform']


def export_chain(take, video_vae, audio_vae, repair_audio=True, repair_video=False, crf=18, encoding_speed="medium", fade_edges=True, status=None, metadata_mode='RECOVERY', diagnostic_wavs=False, export_settings=None, interpolation_model=None, befores=None):
    if encoding_speed not in {"ultrafast","veryfast","fast","medium","slow"} or not 0 <= int(crf) <= 40:
        raise ValueError("Unsupported encoder settings")
    ffmpeg = resolve_ffmpeg()
    from .profiles import normalize, select_encoder, command as profile_command, compatible_preview
    from .interpolation import chunks as interpolate_chunks
    from . import rtx
    profile, rtx_plan = rtx.prepare(normalize(export_settings))
    wide_rgb = rtx_plan is not None and profile['bit_depth'] == '10'
    hdr_transfer = rtx_plan.transfer if rtx_plan is not None else None
    if wide_rgb:
        from .media_io import _write_rgb48
    write_frames = _write_rgb48 if wide_rgb else _write_rgb24
    encoder, encoder_report = select_encoder(ffmpeg, profile, encoding_speed, crf)
    if profile['interpolation_factor'] > 1 and interpolation_model is None:
        raise ValueError('Connect a native interpolation model or set Frame interpolation to 1')
    befores = list(befores or [])
    if befores:
        # 7.7 Before N; imported only when the film has Before scenes.
        from .. import before as before_scenes
    with storage.fresh_digests():   # the delivered film re-verifies every take once
        takes = storage.chain(take)
        storage.verify_video_handover(takes)
        if befores:
            befores = [(dict(ref, sha256=storage.read_take(ref, streams=())[2]['sha256']), meta) for ref, meta in befores]
            before_scenes.verify_contents(befores, takes[0])
    total_frames = int(takes[-1][1]["timeline"]["end_frame"])
    project_dir = storage.resolve_file(takes[-1][0]["file"]).parent.parent
    export_dir = storage.project_subdir(project_dir, 'exports')
    from . import trim as export_trim
    trim_plan = export_trim.plan(project_dir, takes)
    from . import loop as export_loop
    leading = int((takes[0][1].get('provenance', {}).get('source_import') or {}).get('leading_pad_frames', 0))
    cuts = [right['output_start'] for left, right in zip(trim_plan['ranges'], trim_plan['ranges'][1:])
            if left['source_end'] != right['source_start']] if trim_plan else ()
    film_frames = trim_plan['total_frames'] if trim_plan else total_frames - leading
    before_plan = before_scenes.export_plan(project_dir, takes, befores, leading) if befores else None
    if before_plan:
        # Before scenes come first: every later position moves by their visible length.
        shift = before_plan['frames']
        cuts = [shift + c for c in cuts] + ([] if before_plan['continuous'] else [shift])
        film_frames += shift
    loop_plan = export_loop.plan(profile, film_frames, cuts)
    from . import color as export_color
    color_recipe = None
    if export_color.enabled(profile):
        # Fail before any decode when the reference scene does not exist.
        export_color.check_reference(profile, len(takes))
    best_match = bool(loop_plan and loop_plan.get('search') is not None)
    if best_match or export_color.enabled(profile):
        from . import measure_cache
        color = export_color.enabled(profile)
        token = measure_cache.key(video_vae, takes, befores, trim_plan, leading, repair_video, color, best_match)
        cached = measure_cache.get(token)
        if cached is None:
            if status:
                status('Color drift: measuring the film' if not best_match else
                       'Loop BEST MATCH: searching the loop point', None)
            measurement = export_color.Measurement(film_frames) if color else None
            thumbs = None
            with closing(_film_chunks(takes, video_vae, repair_video, [], status, trim_plan, leading, before_plan)) as search:
                source = measurement.tap(search) if measurement else search
                if best_match:
                    thumbs = export_loop.thumbnails(source)
                else:
                    for _ in source:
                        pass
            statistics = measurement.finish() if measurement else None
            measure_cache.put(token, (statistics, thumbs))
        else:
            statistics, thumbs = cached
            if status:
                status('Reusing color / loop measurements', None)
        if color:
            ranges = export_color.scene_ranges(takes, trim_plan, leading)
            if before_plan:
                ranges = [(a + before_plan['frames'], b + before_plan['frames']) for a, b in ranges]
            color_recipe = export_color.plan(profile, statistics, ranges)
        if best_match:
            # BEST MATCH compares the frames that will actually be exported.
            loop_plan = export_loop.choose_best_match(loop_plan, export_color.apply_thumbnails(thumbs, color_recipe))
            del thumbs
    requested_fades = fade_edges
    if loop_plan:
        fade_edges = False  # A cyclic join must not acquire a dip on every wrap.
    film_fades = fade_edges
    if before_plan:
        fade_edges = False  # The film starts with Before N: fade the combined audio once below.
    master = profile['audio_master']
    modes = {m.get('source_sound') for _, m in takes}
    if master == 'ORIGINAL TRACK' and 'lock' not in modes:
        raise ValueError('No saved Lock track in this film. Use AUTO or VAE.')
    if master == 'MIX (BGM + VAE)' and 'bgm' not in modes:
        raise ValueError('No saved Background mix in this film. Use AUTO or VAE.')
    used_original_track = 'lock' in modes and master != 'VAE'
    mix = 'bgm' in modes and master in ('AUTO', 'MIX (BGM + VAE)')
    bgm_sr = 48000
    bgm_wave = None
    if mix:
        bgm_wave = _saved_sound(takes, 'bgm', total_frames)
        if trim_plan:
            bgm_wave, _ = export_trim.audio(bgm_wave, bgm_sr, trim_plan['ranges'])
        elif leading:
            bgm_wave = bgm_wave[..., leading * 2000:]
    if used_original_track:
        repair_audio = False
    if trim_plan:
        latent_audio, audio_checks = assemble_audio(takes)
        decoded = _decode_master(takes, audio_vae, latent_audio, total_frames, used_original_track)
        del latent_audio
        sr = int(decoded['sample_rate'])
        raw_waveform, corrections = export_trim.audio(decoded['waveform'], sr, trim_plan['ranges'])
        del decoded
        waveform, audio_seams = apply_audio_fusion(raw_waveform, sr,
            [r['output_start'] for r in trim_plan['ranges'][1:]],
            AUDIO_AUTO_V2 if repair_audio else AUDIO_LATENT_ONLY, seam_samples=export_trim.audio_seams(trim_plan['ranges'], sr))
        if fade_edges:
            from .audio_fusion import _fade_edges
            waveform = _fade_edges(waveform, sr)
        for index, report in enumerate(audio_seams, start=2):
            report.update(join_from_scene=index - 1, join_to_scene=index,
                          export_trim=True)
        trim_plan = dict(trim_plan, audio_sample_corrections=corrections)
        total_frames = trim_plan['total_frames']
    else:
        waveform, sr, audio_checks, audio_seams, raw_waveform = prepare_audio(takes, audio_vae, repair_audio, fade_edges, used_original_track)
    if not diagnostic_wavs:
        raw_waveform = None
    if leading and not trim_plan:
        offset = pcm_boundary(leading, sr)
        waveform = waveform[..., offset:]
        if raw_waveform is not None: raw_waveform = raw_waveform[..., offset:]
        total_frames -= leading
        # Rounding absolute 24 FPS PCM boundaries can leave one extra sample
        # after removing a non-integer-duration pad. Preserve the exact output
        # length without moving any scene joins.
        wanted = pcm_boundary(total_frames, sr)
        def align(wave):
            delta = wanted - wave.shape[-1]
            if abs(delta) > 1: raise ValueError('Imported audio padding disagrees with the film timeline')
            return torch.nn.functional.pad(wave, (0, delta)) if delta > 0 else wave[..., :wanted]
        waveform = align(waveform)
        if raw_waveform is not None: raw_waveform = align(raw_waveform)
        if fade_edges:
            from .audio_fusion import _fade_edges
            # prepare_audio already faded the decoded end (possibly before PCM
            # padding). Only the starting ramp was removed with the import pad.
            waveform = _fade_edges(waveform, sr, fade_end=False)
    before_seams = []
    if before_plan:
        if status: status('Decoding Before scene audio', None)
        before_wave, before_sr, layout = before_scenes.audio_part(before_plan, audio_vae)
        if used_original_track and before_sr != sr:
            before_wave = _convert_rate(before_wave, before_sr, sr, round(before_wave.shape[-1]*sr/before_sr))
            before_sr = sr
        if before_sr != sr:
            raise ValueError('Before and film audio use different sample rates')
        forward_frames = total_frames
        if raw_waveform is not None:
            raw_waveform, _, _ = before_scenes.combine_audio(before_plan, before_wave, sr, layout, raw_waveform,
                                                             forward_frames, False)
        waveform, _, before_seams = before_scenes.combine_audio(before_plan, before_wave, sr, layout, waveform,
                                                                forward_frames, repair_audio)
        del before_wave
        total_frames = forward_frames + before_plan['frames']
        if bgm_wave is not None:
            lead_bgm = pcm_boundary(before_plan['frames'], bgm_sr)
            if lead_bgm > 0:
                pad_sil = torch.zeros((bgm_wave.shape[0], bgm_wave.shape[1], lead_bgm), dtype=bgm_wave.dtype)
                bgm_wave = torch.cat([pad_sil, bgm_wave], dim=-1)
        if film_fades:
            from .audio_fusion import _fade_edges
            waveform = _fade_edges(waveform, sr)
    if loop_plan:
        if total_frames != loop_plan['source_frames']:
            raise ValueError('Loop source duration disagrees with the export timeline')
        loop_audio_details = {}
        waveform = export_loop.audio(waveform, sr, loop_plan, loop_audio_details)
        if bgm_wave is not None:
            bgm_wave = export_loop.audio(bgm_wave, bgm_sr, loop_plan)
        if raw_waveform is not None:
            raw_waveform = export_loop.audio(raw_waveform, sr, loop_plan)
        total_frames = loop_plan['output_frames']
    fps_factor = profile['interpolation_factor'] * (rtx_plan.factor if rtx_plan else 1)
    fps = FPS * fps_factor
    export_frames = total_frames * fps_factor
    export_dir.mkdir(exist_ok=True)
    export_id = 'film_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:12]
    final = export_dir / f"{export_id}.{profile['container'].lower()}"
    preview_final = export_dir / f'{export_id}.preview.mp4'
    qa = {"schema": 1, "takes": [ref for ref,_ in takes], "total_frames": total_frames, "output_frames": export_frames, "native_fps": FPS, "fps": fps, "profile": profile, "encoder": encoder_report, "source_padding_trimmed": leading,
          "audio_checks": audio_checks, "audio_seams": audio_seams, "video_seams": []}
    if (project_dir / 'retakes').is_dir():
        from ..retake import state as retake_state
        edits = []
        for number, (ref, _) in enumerate(takes, 1):
            saved = retake_state(ref)
            if saved['edits']:
                edits.append({'scene': number, 'revision': saved['revision'], 'edits': saved['edits']})
        if edits:
            qa['retakes'] = edits
    if trim_plan:
        qa['export_trim'] = trim_plan
    if used_original_track or mix:
        qa['audio_master'] = dict(mode='LOCK + BGM' if mix and used_original_track else
                                  'BACKGROUND MIX' if mix else 'ORIGINAL TRACK', sample_rate=48000)
    if not used_original_track and profile['audio_mastering'] != 'OFF':
        qa['audio_mastering'] = profile['audio_mastering']
    if before_plan:
        qa['before'] = {'scenes': before_plan['scenes'], 'frames': before_plan['frames'],
                        'continuous': before_plan['continuous'],
                        'takes': [p['ref'] for p in before_plan['parts']],
                        'audio_seams': before_seams, 'video_seams': []}
    if color_recipe is not None:
        qa['color_drift'] = export_color.summary(color_recipe)
    if loop_plan:
        qa['loop'] = dict(loop_plan, edge_fades_disabled=bool(requested_fades))
        if loop_audio_details:
            qa['loop']['audio_crossfade'] = loop_audio_details
    with tempfile.TemporaryDirectory(prefix=".pending-export-", dir=export_dir) as temp_name, ExitStack() as resources:
        temp = Path(temp_name)
        if diagnostic_wavs:
            raw_channels, raw_samples, _ = _write_audio_f32(temp / 'audio_before_repair.f32', raw_waveform)
            if raw_samples != pcm_boundary(total_frames, sr):
                raise ValueError('Unrepaired audio duration does not match timeline')
            _write_lossless_wav(ffmpeg, temp / 'audio_before_repair.f32', temp / 'before_repair.wav',
                                sr, raw_channels, raw_samples)
            del raw_waveform
        channels, samples, peak = _write_audio_f32(temp / "audio.f32", waveform)
        del waveform
        if samples != pcm_boundary(total_frames, sr):
            raise ValueError("Decoded audio duration does not match timeline")
        if diagnostic_wavs and (raw_channels, raw_samples) != (channels, samples):
            raise ValueError('Seam repair changed diagnostic audio length or channel layout')
        qa["audio"] = {"sample_rate": sr, "samples": samples, "channels": channels, "peak": peak}
        if diagnostic_wavs:
            _write_lossless_wav(ffmpeg, temp / 'audio.f32', temp / 'before_aac.wav',
                                sr, channels, samples)
        audio_path = temp / 'audio.f32'
        if bgm_wave is not None:
            from .profiles import render_background
            wanted = pcm_boundary(total_frames, bgm_sr)
            if bgm_wave.shape[-1] != wanted:
                raise ValueError('Music length does not match the film')
            bgm_path = temp / 'bgm.f32'
            bgm_channels, _, _ = _write_audio_f32(bgm_path, bgm_wave)
            del bgm_wave
            if bgm_channels != 2:
                raise ValueError('Background mix requires stereo source audio')
            output = temp / 'mixed.f32'
            render_background(ffmpeg, audio_path, sr, channels, bgm_path, wanted,
                              qa.get('audio_mastering', 'OFF'), output)
            audio_path, sr, channels = output, bgm_sr, 2
            qa['audio_master']['mixed_samples'] = wanted
        chunks = _film_chunks(takes, video_vae, repair_video, qa['video_seams'], status, trim_plan, leading, before_plan,
                              qa['before']['video_seams'] if before_plan else None)
        if color_recipe is not None:
            # Before looping and interpolation: both work on the corrected frames.
            chunks = export_color.apply_chunks(chunks, color_recipe)
        if loop_plan:
            chunks = export_loop.video_chunks(chunks, loop_plan, temp)
            resources.callback(chunks.close)
            cuts = loop_plan['cut_frames']
        # Stop interpolation at actual removed ranges; ordinary scene joins
        # retain the existing interpolation behavior.
        options = {'cut_frames': cuts} if cuts else {}
        if loop_plan:
            options['loop'] = True
        chunks = interpolate_chunks(chunks, interpolation_model, profile['interpolation_factor'], **options)
        resources.callback(chunks.close)
        if rtx_plan:
            qa['rtx'] = rtx_plan.report()
            if status: status('Applying NVIDIA RTX effects', None)
            chunks = rtx.chunks(chunks, rtx_plan, cuts, bool(loop_plan))
            resources.callback(chunks.close)
        first_chunk = next(chunks)
        height, width = first_chunk[1].shape[1:3]
        chunks = itertools.chain((first_chunk,), chunks)
        del first_chunk
        tags = recovery.video_tags(takes, metadata_mode, **({'befores': [(p['ref'], p['meta']) for p in reversed(before_plan['parts'])]}
                                                            if before_plan else {}))
        if tags and trim_plan:
            tags['longforge_export_trim'] = json.dumps(trim_plan, ensure_ascii=False, separators=(',', ':'))
        if tags and loop_plan:
            tags['longforge_loop'] = json.dumps(loop_plan, ensure_ascii=False, separators=(',', ':'))
        if tags and color_recipe is not None:
            tags['longforge_color_drift'] = json.dumps(qa['color_drift'], ensure_ascii=False, separators=(',', ':'))
        metadata_path = temp / 'metadata.txt' if tags else None
        if tags:
            recovery.write_tags(metadata_path, tags)
        staged_video = temp / ('film.' + profile['container'].lower())
        command = profile_command(ffmpeg, width, height, export_frames, sr, channels,
                                  audio_path, staged_video, encoding_speed, crf,
                                  profile, encoder, metadata_path,
                                  apply_mastering=not (used_original_track or mix),
                                  **({'fps':fps, 'hdr_transfer':hdr_transfer, 'wide_rgb':wide_rgb} if rtx_plan else {}))
        emitted, proc = 0, None
        # File-backed stderr cannot deadlock behind an undrained pipe during a long render.
        with open(temp / "ffmpeg.log", "w+b") as log:
            try:
                proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log)
                encode_timeout = max(180, int(total_frames / max(FPS, 1) * 12) + 90)
                for start, images in chunks:
                    if start != emitted:
                        raise ValueError('Video chunk position disagrees with export cursor')
                    emitted += write_frames(proc.stdin, images, expected_hw=(height,width))[0]
                    del images
                proc.stdin.close()
                code = proc.wait(timeout=encode_timeout)
                if code:
                    log.seek(0)
                    raise RuntimeError(f"ffmpeg exited {code}: {log.read().decode(errors='replace')[-4000:]}")
            finally:
                if proc:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait(timeout=10)
                    if proc.stdin and not proc.stdin.closed:
                        try:
                            proc.stdin.close()
                        except OSError:
                            pass
        if emitted != export_frames:
            raise ValueError(f"Export emitted {emitted} frames instead of {export_frames}")
        qa.update({"emitted_frames": emitted, "width": width, "height": height, "crf": int(crf), "encoding_speed": encoding_speed})
        qa["recommendations"] = _seam_recommendations(qa["audio_seams"], qa["video_seams"])
        if before_plan:
            qa['before']['recommendations'] = before_scenes.recommendations(qa['before']['audio_seams'],
                                                                            qa['before']['video_seams'])
        if trim_plan:
            # Source scores apply only where the original join survived the edit.
            qa['source_video_seams'] = qa['video_seams']
            edited = {right['scene'] for left, right in zip(trim_plan['ranges'], trim_plan['ranges'][1:])
                      if left['source_end'] != right['source_start']}
            qa['video_seams'] = [s for s in qa['source_video_seams'] if s.get('join_to_scene') not in edited]
            qa['recommendations'] = _seam_recommendations(qa['audio_seams'], qa['video_seams'])
            for recommendation in qa['recommendations']:
                if recommendation['kind'] == 'audio' and recommendation['join_to_scene'] in edited:
                    recommendation.update(reason='audio discontinuity at edited cut',
                        action='Listen to this edited cut; adjust or reset the export trims if needed.')
        if diagnostic_wavs:
            qa['diagnostic_wavs'] = {
                'before_repair': str(export_dir / f'{export_id}.before_repair.wav'),
                'before_aac': str(export_dir / f'{export_id}.before_aac.wav'),
            }
        # The ordinary browser proxy is SDR and does not tone-map HDR.
        make_preview = not hdr_transfer and profile['browser_preview'] and (profile['container'] != 'MP4' or profile['codec'] != 'H264')
        if make_preview:
            if status: status('Preparing compatible browser preview', None)
            compatible_preview(ffmpeg, staged_video, temp / 'preview.mp4', export_frames, fps)
            qa['browser_preview'] = str(preview_final)
        published = []
        try:
            if diagnostic_wavs:
                for stage, target in ((temp / 'before_repair.wav', qa['diagnostic_wavs']['before_repair']),
                                      (temp / 'before_aac.wav', qa['diagnostic_wavs']['before_aac'])):
                    storage.publish_once(stage, target)
                    published.append(target)
            if make_preview:
                storage.publish_once(temp / 'preview.mp4', preview_final); published.append(preview_final)
            storage.publish_once(staged_video, final)
        except OSError:
            for path in published:
                try:
                    Path(path).unlink(missing_ok=True)
                except OSError:
                    pass
            raise
    return final, qa


def _film_chunks(takes, video_vae, repair_video, reports, status, trim_plan, leading, before_plan=None, before_reports=None):
    """The exported film frames before looping and interpolation."""
    if before_plan:
        from .. import before as before_scenes
        return before_scenes.film_chunks(before_plan, video_vae, repair_video, before_reports, status,
                                         _film_chunks(takes, video_vae, repair_video, reports, status, trim_plan, leading))
    if trim_plan:
        from . import trim as export_trim
        # A removed native join no longer needs its 1–3 frame visual rewind.
        repair_joins = {right['scene'] - 1 for left, right in zip(trim_plan['ranges'], trim_plan['ranges'][1:])
                        if left['source_end'] == right['source_start']}
        chunks = iter_video_chunks(takes, video_vae, repair_video, reports, status, repair_joins=repair_joins, apply_retakes=True)
        chunks = export_trim.video_chunks(chunks, trim_plan['ranges'])
    else:
        chunks = iter_video_chunks(takes, video_vae, repair_video, reports, status, apply_retakes=True)
    if leading and not trim_plan:
        chunks = trim_leading(chunks, leading)
    return chunks


def trim_leading(source, frames):
    """Remove import-only grid padding while retaining an exact output clock."""
    skip, emitted = int(frames), 0
    for _, images in source:
        drop = min(skip, len(images)); skip -= drop
        images = images[drop:]
        if len(images):
            yield emitted, images
            emitted += len(images)
    if skip: raise ValueError('Import padding exceeds the assembled film')
