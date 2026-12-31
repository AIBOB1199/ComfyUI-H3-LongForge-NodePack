"""Local reference media using ComfyUI's existing Pillow/PyAV dependencies."""
from fractions import Fraction
from pathlib import Path
import json
import math
import numpy as np
import torch
import folder_paths

MAX_VIDEO_FRAMES = 24 * 15 + 8
# Containers such as MKV and WebM store timestamps and durations in whole milliseconds,
# and End is typed in decimal seconds. A frame timestamped up to 1.5 ms after a 24 FPS
# film tick still belongs to that tick, and a frame starting less than 1.5 ms before End
# is not part of the clip. (1.5 ms is far below one frame at any common rate.)
TIMESTAMP_TOLERANCE = 1.5e-3
# A soundtrack that starts later (or earlier) than the video keeps that delay. Offsets up
# to 50 ms are encoder priming (AAC, MP3, Opus) or muxing jitter, not a delay of the
# recording, and are left as before.
AUDIO_LEAD_IGNORE = Fraction(1, 20)
MAX_AUDIO_SECONDS = 16


def parse_items(state):
    try:
        items = json.loads(state or '[]')
    except (TypeError, ValueError) as exc:
        raise ValueError('Invalid media list. Remove and re-add the affected reference.') from exc
    if not isinstance(items, list):
        raise ValueError('Media list must be a JSON array')
    active = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError('Invalid media entry')
        if type(item.get('enabled', True)) is not bool:
            raise ValueError('Reference enabled must be on or off')
        if item.get('enabled', True) is False:
            continue
        if item.get('kind') not in ('picture', 'video', 'audio') or not isinstance(item.get('file'), str) or not item['file']:
            raise ValueError('Every enabled reference needs a file and media type')
        if item.get('audio_mode', 'paired') not in ('paired', 'off', 'standalone', 'audio_only'):
            raise ValueError('Video audio mode must be paired, off, standalone or audio_only')
        timing = item.get('audio_timing', 'clip')
        if timing not in ('clip', 'follow', 'lock', 'bgm'):
            raise ValueError('Audio use must be clip, follow, lock or bgm')
        if timing == 'follow' and item['kind'] not in ('audio', 'video'):
            raise ValueError('Follow scenes is supported for audio and video files')
        if timing in ('lock', 'bgm') and item['kind'] != 'audio':
            raise ValueError('Lock track (1:1) and Background mix (1:1) are supported for audio files')
        offset_frames = item.get('offset_frames', 0)
        if isinstance(offset_frames, bool) or not isinstance(offset_frames, int) or offset_frames < 0:
            raise ValueError('Follow scenes frame offset must be a non-negative integer')
        trim = item.get('trim') or {}
        if not isinstance(trim, dict):
            raise ValueError('Invalid reference trim')
        start, end = float(trim.get('start') or 0), float(trim.get('end') or 0)
        edge = int(item.get('max_edge') or 0)
        if not all(math.isfinite(v) and v >= 0 for v in (start, end, edge)) or (end and end <= start):
            raise ValueError('Reference trim: start must be non-negative and end must be later, or 0 for full length')
        from .reference_roles import normalized_role
        active.append(dict(item, **normalized_role(item), trim={'start': start, 'end': end}, max_edge=edge, audio_timing=timing, offset_frames=offset_frames))
    for kind, limit in [('picture', 9), ('video', 3), ('audio', 3)]:
        count = sum((i['kind'] == kind and i['audio_timing'] not in ('lock', 'bgm') and not (kind == 'video' and i.get('audio_mode') == 'audio_only')) or
                    (kind == 'audio' and i['kind'] == 'video' and i.get('audio_mode') in ('standalone', 'audio_only')) for i in active)
        if count > limit:
            raise ValueError(f'H3 accepts at most {limit} enabled {kind} references; received {count}')
    if sum(1 for i in active if i.get('audio_timing') in ('lock', 'bgm')) > 1:
        raise ValueError('At most one enabled audio file can use Lock track (1:1) or Background mix (1:1).')
    return active


def resolve_media(name):
    path = Path(folder_paths.get_annotated_filepath(name)).resolve()
    roots = [Path(getattr(folder_paths, method)()).resolve() for method in
             ('get_input_directory', 'get_output_directory', 'get_temp_directory')]
    if not any(path.is_relative_to(root) for root in roots):
        raise ValueError('Reference files must be inside ComfyUI input, output or temp')
    if not path.is_file():
        raise ValueError(f'Reference file not found: {Path(name).name}. Select it again.')
    return path


def fingerprint(state):
    return tuple((str(path), path.stat().st_mtime_ns, path.stat().st_size)
                 for item in parse_items(state) for path in [resolve_media(item['file'])])


def _bundle_layout(state, allow_audio):
    bundle = {'pictures': [], 'videos': [], 'video_audios': [], 'audios': [], 'follow_videos': set()}
    follow_slots, rows = set(), []
    import av
    for item in parse_items(state):
        row = []
        rows.append(row)
        kind = item['kind']
        if kind == 'picture':
            row.append('image' + str(len(bundle['pictures']) + 1))
            bundle['pictures'].append(True)
            continue
        mode = item.get('audio_mode', 'paired')
        sound = False
        if allow_audio and (kind == 'audio' or mode != 'off'):
            with av.open(str(resolve_media(item['file']))) as container:
                sound = bool(container.streams.audio)
            if (kind == 'audio' or mode == 'audio_only') and not sound:
                raise ValueError('This reference has no audio stream')
        follows = item['audio_timing'] == 'follow'
        if kind == 'video':
            if mode == 'audio_only':
                if sound:
                    row.append('audio' + str(len(bundle['audios']) + 1))
                    if follows:
                        follow_slots.add(len(bundle['audios']))
                    bundle['audios'].append(True)
                continue
            row.append('video' + str(len(bundle['videos']) + 1))
            if sound and mode == 'paired':row.append('video' + str(len(bundle['videos']) + 1) + '_audio')
            if follows:
                bundle['follow_videos'].add(len(bundle['videos']))
            bundle['videos'].append(True)
            bundle['video_audios'].append(True if sound and mode == 'paired' else None)
            if sound and mode == 'standalone':
                row.append('audio' + str(len(bundle['audios']) + 1))
                if follows:
                    follow_slots.add(len(bundle['audios']))
                bundle['audios'].append(True)
        else:
            if item['audio_timing'] == 'lock':
                row.append('_locked_audio')
                continue
            if item['audio_timing'] == 'bgm':
                row.append('_bgm_audio')
                continue
            row.append('audio' + str(len(bundle['audios']) + 1))
            if follows:
                follow_slots.add(len(bundle['audios']))
            bundle['audios'].append(True)
    return bundle, follow_slots, rows


def media_labels(state, allow_audio=True):
    from .references import prepare_media, reference_slots
    bundle, _, rows = _bundle_layout(state, allow_audio)
    slots = reference_slots(prepare_media({'reference_bundle': bundle, 'use_reference_audio': allow_audio}, validate_audio=False))
    special = {
        '_locked_audio': 'LOCKED AUDIO (1:1)',
        '_bgm_audio': 'BACKGROUND MIX (1:1 · Export only)',
    }
    return [
        [special[key] if key in special else slots[key]
         for key in row if key in special or key in slots]
        for row in rows
    ]


def marker_counts(context, scene_index, pipeline, allow_audio, with_slots=False, before=False):
    """Mirror native slot merging for UI mapping without decoding media/VAEs.

    Silent videos do not reserve an Audio marker. Direct ports replace the
    corresponding bundle slot; following audio and video survive FIRST SCENE
    policy. A following video is counted on every numbered scene; Check mapping
    reports when the source has ended for the selected card.
    """
    from .references import BUNDLE_GROUPS, prepare_media, reference_slots
    if not isinstance(context, dict):
        raise ValueError('native_media must be an object')
    if type(context.get('enabled', False)) is not bool:
        raise ValueError('Native references must be enabled or disabled')
    if not context.get('enabled', False):
        return ([], {'image': 0, 'video': 0, 'audio': 0}, {}) if with_slots else ([], {'image': 0, 'video': 0, 'audio': 0})
    if pipeline == 'FL2VA':
        guidance = context.get('frame_guidance', 'none')
        count = 2 if guidance == 'both' else 0 if guidance == 'none' else 1
        result = ([f'<Picture {i+1}>' for i in range(count)], {'image': count, 'video': 0, 'audio': 0})
        return (*result, {}) if with_slots else result
    if pipeline != 'REF2VA':
        raise ValueError('Unknown generation pipeline')
    policy = context.get('reference_policy', 'EVERY SCENE')
    if policy not in ('FIRST SCENE', 'EVERY SCENE'):
        raise ValueError('Unknown native reference policy')
    static = int(scene_index) == 0 or policy == 'EVERY SCENE'
    bundle, follow_slots, _ = _bundle_layout(context.get('media_state', '[]'), allow_audio)
    follow_videos = set(bundle.pop('follow_videos', ()))
    follow_sounds = set(follow_videos)   # their soundtracks follow even when the video is replaced directly
    values = {'reference_bundle': bundle, 'use_reference_audio': allow_audio}
    for _, group, prefix, limit in BUNDLE_GROUPS:
        ports = context.get(group, [])
        if not isinstance(ports, list) or any(type(i) is not int or not 0 <= i < limit for i in ports):
            raise ValueError(f'{group}: invalid connected port list')
        values[group] = {prefix + str(i): True for i in ports}
        if group == 'ref_audios':
            follow_slots.difference_update(ports)
        if group == 'ref_videos':
            follow_videos.difference_update(ports)
        if group == 'ref_video_audios':
            follow_sounds.difference_update(ports)
    refs = prepare_media(values, validate_audio=False)
    number = lambda key: int(key.rsplit('_', 1)[-1])
    original_slots = reference_slots(refs) if before and static and (follow_slots or follow_videos or follow_sounds) else None
    if not static:
        refs['ref_images'] = {}
        for group in ('ref_videos', 'ref_video_audios'):
            refs[group] = {k: v for k, v in refs[group].items() if not before and number(k) in follow_videos}
        refs['ref_audios'] = {k: v for k, v in refs['ref_audios'].items()
                              if not before and number(k) in follow_slots}
    elif before:
        refs['ref_videos'] = {k: v for k, v in refs['ref_videos'].items() if number(k) not in follow_videos}
        refs['ref_video_audios'] = {k: v for k, v in refs['ref_video_audios'].items()
                                    if number(k) not in follow_videos | follow_sounds}
        refs['ref_audios'] = {k: v for k, v in refs['ref_audios'].items()
                              if number(k) not in follow_slots}
    slots = reference_slots(refs)
    if original_slots is not None:
        # Before removes Follow audio at render time and remaps the original
        # ordinals. Drafts must use those same original labels for kept slots.
        slots = {slot: original_slots[slot] for slot in slots}
    markers = list(slots.values())
    occupied = original_slots.values() if original_slots is not None else markers
    counts = {kind: sum(m.startswith('<' + label + ' ') for m in occupied)
              for kind, label in [('image', 'Picture'), ('video', 'Video'), ('audio', 'Audio')]}
    return (markers, counts, slots) if with_slots else (markers, counts)


def load_picture(path):
    from PIL import Image, ImageOps
    with Image.open(path) as image:
        pixels = np.array(ImageOps.exif_transpose(image).convert('RGB'), dtype=np.float32, copy=True)
    return torch.from_numpy(pixels).unsqueeze(0) / 255.0


def _check_interrupt():
    import comfy.model_management as mm
    mm.throw_exception_if_processing_interrupted()


def load_video(path, start=0, end=0, max_edge=1024):
    import av
    frames = []
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError('This reference has no video stream')
        stream = container.streams.video[0]
        rate = float(stream.average_rate or 24)
        origin = float((stream.start_time or 0) * stream.time_base)
        if start and stream.time_base:
            container.seek(int((start + origin) / stream.time_base), stream=stream, backward=True)
        previous = None
        final_time = start
        def append(frame):
            # Bound allocation while decoding, including repeated frames from
            # sparse timestamps. Checking after np.stack is too late.
            if len(frames) >= MAX_VIDEO_FRAMES:
                raise ValueError('H3 reference video is limited to about 15 s at 24 fps. Shorten End.')
            width, height = frame.width, frame.height
            if max_edge and max(width, height) > max_edge:
                scale = max_edge / max(width, height)
                width, height = max(1, round(width*scale)), max(1, round(height*scale))
            pixels = frame.reformat(width=width, height=height, format='rgb24').to_ndarray()
            # Phone videos store portrait footage with a display rotation; show it as players do.
            turns = round(float(getattr(frame, 'rotation', 0) or 0) / 90) % 4
            frames.append(np.ascontiguousarray(np.rot90(pixels, turns)) if turns else pixels)
        for index, frame in enumerate(container.decode(stream)):
            _check_interrupt()
            timestamp = float(frame.time) - origin if frame.time is not None else index / rate
            while start + len(frames) / 24 < timestamp - TIMESTAMP_TOLERANCE:
                target = start + len(frames) / 24
                if end and target >= end - TIMESTAMP_TOLERANCE:
                    break
                append(previous if previous is not None else frame)
            if end and timestamp >= end - TIMESTAMP_TOLERANCE:
                final_time = end
                break
            previous = frame
            final_time = timestamp + (float(frame.duration * frame.time_base) if frame.duration and frame.time_base else 1 / rate)
        if previous is not None:
            stop = min(end, final_time) if end else final_time
            while start + len(frames) / 24 < stop - TIMESTAMP_TOLERANCE:
                append(previous)
    if not frames:
        raise ValueError('No video frames in the selected range. Check Start and End.')
    return torch.from_numpy(np.stack(frames)).float() / 255.0


def film_clock_origin(container):
    """Container time of the first picture, or None for a file without a video stream.

    load_video subtracts the same start time. Cover art is not a video stream.
    """
    import av
    attached = getattr(getattr(av.stream, 'Disposition', None), 'attached_pic', None)
    video = next((stream for stream in container.streams.video
                  if attached is None or not (stream.disposition & attached)), None)
    if video is None:
        return None
    return (video.start_time or 0) * Fraction(video.time_base) if video.time_base else Fraction(0)


def audio_lead_samples(container, first_frame, rate=32000):
    """Samples of silence before a video file's soundtrack starts (negative: samples to drop).

    Audio placed later by its timestamps starts later on the film clock too. Files
    without a video stream start with their audio.
    """
    origin = film_clock_origin(container)
    if origin is None or first_frame is None or first_frame.pts is None or not first_frame.time_base:
        return 0
    # Subtract exact timestamps before comparing with the inclusive 50 ms limit.
    lead = first_frame.pts * Fraction(first_frame.time_base) - origin
    return round(lead * rate) if abs(lead) > AUDIO_LEAD_IGNORE else 0


def aligned_audio(container, rate=32000):
    """Yield stereo float32 blocks on the source clock. Keep resampling continuous
    inside each segment, but flush the filter before a timestamp discontinuity.
    Always round absolute offsets, never individual packet durations.
    """
    import av
    resampler = None
    start = expected = None
    cursor = written = 0

    def accept(output):
        nonlocal cursor, written
        data = output.to_ndarray()
        while written < cursor:
            _check_interrupt()
            count = min(rate, cursor - written)
            written += count
            yield np.zeros((2, count), dtype=np.float32)
        skip = max(0, written - cursor)
        cursor += data.shape[-1]
        if skip < data.shape[-1]:
            written = cursor
            yield data[:, skip:]

    for frame in container.decode(container.streams.audio[0]):
        _check_interrupt()
        pts = frame.pts * Fraction(frame.time_base) if frame.pts is not None and frame.time_base else None
        if resampler is None:
            # Compare with the film clock itself, not with the first audio packet: a
            # small ignored start offset and later gaps must not add up beyond the limit.
            start = film_clock_origin(container)
            cursor = audio_lead_samples(container, frame, rate)
            expected = Fraction(cursor, rate)
        if start is None and pts is not None:
            start = pts - expected
        at = pts - start if pts is not None else expected
        # Phones, screen recorders and MediaRecorder write packet timestamps that
        # jitter by several ms while the samples themselves are continuous. Cutting
        # at each one inserts clicks, so return to the clock only when the whole
        # difference, the ignored start offset included, exceeds the same limit.
        if resampler is not None and abs(at - expected) > AUDIO_LEAD_IGNORE:
            for out in resampler.resample(None):
                yield from accept(out)
            resampler = None
            cursor = round(at * rate)
            expected = at
        if resampler is None:
            resampler = av.AudioResampler(format='fltp', layout='stereo', rate=rate)
        expected += Fraction(frame.samples, frame.sample_rate)
        frame.pts = None
        for out in resampler.resample(frame):
            yield from accept(out)
    if resampler is not None:
        for out in resampler.resample(None):
            yield from accept(out)
        if not written:
            # Decoded audio ended before video time zero.
            yield np.empty((2, 0), dtype=np.float32)


def load_audio(path, start=0, end=0, optional=False):
    import av
    rate, cursor, retained, parts = 32000, 0, 0, []
    first = round(start * rate)
    stop = round(end * rate) if end else None
    with av.open(str(path)) as container:
        if not container.streams.audio:
            if optional:
                return None
            raise ValueError('This reference has no audio stream')
        for samples in aligned_audio(container, rate):
            left = max(0, first - cursor)
            right = min(samples.shape[-1], stop - cursor) if stop is not None else samples.shape[-1]
            if right > left:
                retained += right - left
                if retained > rate * MAX_AUDIO_SECONDS:
                    raise ValueError(f'H3 reference audio clips are limited to {MAX_AUDIO_SECONDS} s. Shorten End or use Follow scenes.')
                parts.append(samples[:, left:right].copy())
            cursor += samples.shape[-1]
            if stop is not None and cursor >= stop:
                break
    if not parts:
        if optional:
            return None
        raise ValueError('No audio samples in the selected range. Check Start and End.')
    return {'waveform': torch.from_numpy(np.concatenate(parts, axis=1)).unsqueeze(0), 'sample_rate': rate}


def _has_audio(path):
    import av
    with av.open(str(path)) as container:
        return bool(container.streams.audio)


def load_bundle(state):
    result = {'pictures': [], 'videos': [], 'video_audios': [], 'audios': []}
    for item in parse_items(state):
        path = resolve_media(item['file'])
        start, end = item['trim']['start'], item['trim']['end']
        try:
            if item['kind'] == 'picture':
                result['pictures'].append(load_picture(path))
            elif item['kind'] == 'audio':
                if item['audio_timing'] == 'lock':
                    from .audio_timeline import descriptor
                    result['locked_audio'] = descriptor(item, path)
                elif item['audio_timing'] == 'bgm':
                    from .audio_timeline import descriptor
                    result['bgm_audio'] = descriptor(item, path)
                elif item['audio_timing'] == 'follow':
                    from .audio_timeline import descriptor
                    result['audios'].append(descriptor(item, path))
                else:
                    result['audios'].append(load_audio(path, start, end))
            elif item['audio_timing'] == 'follow':
                # Follow scenes: each scene decodes only its own segment later.
                from .audio_timeline import descriptor as audio_track
                from .video_timeline import descriptor as video_track
                mode = item.get('audio_mode', 'paired')
                if mode == 'audio_only':
                    result['audios'].append(audio_track(item, path))
                    continue
                result['videos'].append(video_track(item, path))
                sound = mode != 'off' and _has_audio(path)
                result['video_audios'].append(audio_track(item, path) if sound and mode == 'paired' else None)
                if mode == 'standalone' and sound:
                    result['audios'].append(audio_track(item, path))
            else:
                mode = item.get('audio_mode', 'paired')
                if mode == 'audio_only':
                    result['audios'].append(load_audio(path, start, end))
                    continue
                result['videos'].append(load_video(path, start, end, item['max_edge']))
                sound = None if mode == 'off' else load_audio(path, start, end, optional=True)
                result['video_audios'].append(sound if mode == 'paired' else None)
                if mode == 'standalone' and sound is not None:
                    result['audios'].append(sound)
        except Exception as exc:
            # Preserve interruption classes so ComfyUI can cancel normally.
            import comfy.model_management as mm
            if isinstance(exc, getattr(mm, 'InterruptProcessingException', ())):
                raise
            raise ValueError(f'{path.name}: {exc}') from exc
    return result
