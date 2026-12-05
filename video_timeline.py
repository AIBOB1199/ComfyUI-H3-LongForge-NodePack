"""Frame-addressed reference videos (Media → Video use: Follow scenes).

A following video is not decoded when the Media node runs. Each scene reads only
its own source segment: the part of the source that matches the scene's new frames
on the film clock (24 FPS, before export Trim). Past the end of the source the scene
gets no video reference, like a Follow audio track that becomes silence.
"""
from fractions import Fraction
import json
import math
from .core.timeline import FPS

TRACK_KEY = '_longforge_video_track'
MIN_FRAMES = 5   # MiniMax H3 refuses shorter reference videos
# A film frame exists while it starts at least TIMESTAMP_TOLERANCE (1.5 ms) before the
# source end: the decoder's rule (media_loader.load_video). Container durations are
# rounded (microseconds in MP4, milliseconds in MKV/WebM) and End values are decimal;
# without the tolerance a complete 107-frame file read as 106.99999 frames would lose
# a whole 17-frame block of the H3 reference. In film frames:
END_TOLERANCE = Fraction(3, 2000) * FPS


def is_track(value):
    return isinstance(value, dict) and TRACK_KEY in value


def descriptor(item, path):
    from .audio_timeline import source_signature
    return {TRACK_KEY: {'file': item['file'], 'trim': dict(item['trim']),
                        'offset_frames': int(item.get('offset_frames', 0)),
                        'max_edge': int(item.get('max_edge') or 0),
                        'signature': source_signature(path)}}


def source_time(frame, offset_seconds=0, offset_frames=0):
    """Exact source time of a film frame; endpoints are never accumulated."""
    return Fraction(str(offset_seconds)) + Fraction(int(frame) + int(offset_frames), FPS)


def source_duration(path):
    """Duration of the video stream in seconds, or None when the file does not report it.

    The stream's own duration (exact in its time base) is preferred: the container
    duration is rounded and also covers a longer audio stream. MKV/WebM usually report
    only the container duration.
    """
    import av
    with av.open(str(path)) as container:
        stream = container.streams.video[0] if container.streams.video else None
        if stream is not None and stream.duration and stream.time_base:
            return float(stream.duration * stream.time_base)
        if container.duration:
            return container.duration / 1_000_000
    return None


def plan_window(trim, offset_frames, start_frame, end_frame, duration=None):
    """Exact source range [start, end) of film frames: (start_seconds, end_seconds, state).

    state is 'active', 'shortened' (the source ends inside the range) or 'ended'.
    """
    first = source_time(start_frame, trim['start'], offset_frames)
    stop = source_time(end_frame, trim['start'], offset_frames)
    limit = _source_limit(trim, duration)
    state = 'active'
    if limit is not None and stop > limit:
        stop, state = limit, 'shortened'
    if (stop - first) * FPS < MIN_FRAMES:
        return first, max(first, stop), 'ended'
    return first, stop, state


def _source_limit(trim, duration):
    limit = Fraction(str(trim['end'])) if trim.get('end') else None
    if duration is not None:
        known = Fraction(str(duration))
        limit = known if limit is None else min(limit, known)
    return limit


def source_end_frame(trim, offset_frames, duration=None):
    """First film frame past the usable source, or None when its end is unknown.

    Film frame n shows source time start + n/24; it exists while that time is before
    the source end (the decoder's rule), with END_TOLERANCE for rounded durations.
    """
    limit = _source_limit(trim, duration)
    if limit is None:
        return None
    return math.ceil((limit - Fraction(str(trim['start']))) * FPS - END_TOLERANCE) - int(offset_frames)


def max_reference_length():
    """Longest H3 reference length within LongForge's reference video limit (about 15 s)."""
    from .media_loader import MAX_VIDEO_FRAMES
    return valid_length(MAX_VIDEO_FRAMES)


def valid_length(count):
    """Largest H3 reference length 5 + 17k not above count (0 when below 5)."""
    count = int(count)
    return 0 if count < MIN_FRAMES else count - (count - MIN_FRAMES) % 17


def covering_length(count):
    """Smallest H3 reference length 5 + 17k not below count."""
    count = max(int(count), MIN_FRAMES)
    return count + (-(count - MIN_FRAMES)) % 17


def aligned_window(window_start, new_start, end_frame, trim, offset_frames, duration=None, source_end=None):
    """Film frames [first, stop) of one scene's Follow reference, sized for H3.

    MiniMax H3 encodes a reference video only in lengths 5 + 17k and drops the
    remainder. The reference therefore ends at the scene end and reaches back into
    the scene's overlap frames to the nearest valid length, so every new frame of
    the scene is encoded. When the source ends inside the scene and even the overlap
    cannot complete a valid length, the clip starts at the first new frame and the
    last few source frames (fewer than 17) are left out. A scene with more new frames
    than the longest allowed reference keeps the reference at that length, ending at
    the scene end. ``source_end`` (a film frame) overrides the end computed from trim
    and duration. Returns (first, stop, state).
    """
    stop, state = int(end_frame), 'active'
    if source_end is None:
        source_end = source_end_frame(trim, offset_frames, duration)
    if source_end is not None and source_end < stop:
        stop, state = int(source_end), 'shortened'
    lower = max(int(window_start), -int(offset_frames))
    if stop - max(int(new_start), lower) <= 0:
        return stop, stop, 'ended'
    new_start = max(int(new_start), lower)
    length = covering_length(stop - new_start)
    cap = max_reference_length()
    if length > cap:
        return stop - cap, stop, state
    if stop - length >= lower:
        return stop - length, stop, state
    length = valid_length(stop - new_start)
    if length < MIN_FRAMES:
        return stop, stop, 'ended'
    return new_start, new_start + length, 'shortened' if new_start + length < int(end_frame) else state


def read_window(value, start_frame, end_frame, window_start=None):
    """Decode a segment. Returns (frames or None, window description).

    With ``window_start`` (the scene window) the range is sized for H3 by
    aligned_window: [start_frame, end_frame) are the scene's new frames. Without
    it, exactly [start_frame, end_frame) is decoded.
    """
    from .media_loader import resolve_media, parse_items, load_video, MAX_VIDEO_FRAMES, _check_interrupt
    from .audio_timeline import source_signature
    track = value[TRACK_KEY]
    # Revalidate descriptions received through a custom socket before any I/O.
    item = parse_items(json.dumps([dict(track, kind='video', audio_timing='follow', audio_mode='off')]))[0]
    path = resolve_media(item['file'])
    signature = track.get('signature')
    if not isinstance(signature, list) or len(signature) != 2:
        raise ValueError('Follow scenes video needs a source signature. Reload its media node.')
    if source_signature(path) != signature:
        raise ValueError(f'{path.name}: source video changed. Run the workflow again to reload it.')
    start_frame, end_frame = int(start_frame), int(end_frame)
    if end_frame <= start_frame:
        raise ValueError('Follow scenes video requires a positive scene window')
    # The limit concerns this scene's new frames (the reference is at most their H3
    # length), not the whole generation window with its overlap.
    if end_frame - start_frame > MAX_VIDEO_FRAMES:
        raise ValueError('Follow scenes video: this scene is longer than an H3 reference video (about 15 s). '
                         'Shorten the scene or use Reference clip.')
    _check_interrupt()
    duration = source_duration(path)
    window = {'source': path.name, 'max_edge': item['max_edge'], 'frames': 0,
              'new_start_frame': start_frame, 'requested_end_frame': end_frame}
    if window_start is None:
        first, stop, state = plan_window(item['trim'], item['offset_frames'], start_frame, end_frame, duration)
        window.update(start_frame=start_frame, end_frame=end_frame)
    else:
        first_frame, stop_frame, state = aligned_window(window_start, start_frame, end_frame, item['trim'],
                                                        item['offset_frames'], duration)
        first = source_time(first_frame, item['trim']['start'], item['offset_frames'])
        stop = source_time(stop_frame, item['trim']['start'], item['offset_frames'])
        window.update(start_frame=first_frame, end_frame=stop_frame, h3_aligned=True)
    frames = None
    if state != 'ended':
        try:
            frames = load_video(path, float(first), float(stop), item['max_edge'])
        except ValueError as exc:
            if 'No video frames' not in str(exc):
                raise
            frames = None
        expected = window['end_frame'] - window['start_frame']
        if frames is not None and window_start is not None and frames.shape[0] < expected:
            # The video ended earlier than the file reported: plan again from the
            # last decoded frame, as if that were the reported end.
            decoded_from, decoded = window['start_frame'], int(frames.shape[0])
            first_frame, stop_frame, state = aligned_window(window_start, start_frame, end_frame, item['trim'],
                                                            item['offset_frames'], source_end=decoded_from + decoded)
            if state == 'ended':
                frames = None
            elif first_frame >= decoded_from:
                frames = frames[first_frame - decoded_from:stop_frame - decoded_from]
            else:
                _check_interrupt()
                frames = load_video(path, float(source_time(first_frame, item['trim']['start'], item['offset_frames'])),
                                    float(source_time(stop_frame, item['trim']['start'], item['offset_frames'])),
                                    item['max_edge'])
                if frames.shape[0] != stop_frame - first_frame:
                    # Still shorter: keep a valid H3 length ending at the last decoded frame.
                    count = min(int(frames.shape[0]), stop_frame - first_frame)
                    keep = valid_length(count)
                    frames = frames[count - keep:count] if keep else None
                    first_frame, stop_frame = first_frame + count - keep, first_frame + count
            window.update(start_frame=first_frame, end_frame=stop_frame)
            first = source_time(first_frame, item['trim']['start'], item['offset_frames'])
            stop = source_time(stop_frame, item['trim']['start'], item['offset_frames'])
            state = 'shortened' if state != 'ended' else state
        if frames is not None and frames.shape[0] < MIN_FRAMES:
            frames = None
        if frames is None:
            state = 'ended'
        else:
            window['frames'] = int(frames.shape[0])
    window.update(start_seconds=float(first), end_seconds=float(max(first, stop)), state=state)
    _check_interrupt()
    return frames, window
