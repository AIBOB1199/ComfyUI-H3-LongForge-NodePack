"""Frame-addressed audio references; one streaming PCM cache per source file."""
from fractions import Fraction
from pathlib import Path
import hashlib
import json
import os
import tempfile
import numpy as np
import torch
import folder_paths
from .core.timeline import FPS

RATE = 32000
CHANNELS = 2
FRAME_BYTES = CHANNELS * 4
TRACK_KEY = '_longforge_audio_track'


def is_track(value):
    return isinstance(value, dict) and TRACK_KEY in value


def source_signature(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def descriptor(item, path):
    return {TRACK_KEY: {'file': item['file'], 'trim': dict(item['trim']),
                        'offset_frames': int(item.get('offset_frames', 0)),
                        'signature': source_signature(path)}}


def sample_boundary(frame, offset_seconds=0, offset_frames=0):
    """Round absolute endpoints, never accumulate rounded segment lengths."""
    return round((Fraction(str(offset_seconds)) + Fraction(int(frame) + int(offset_frames), FPS)) * RATE)


def pcm_cache(path, signature):
    import av
    from .media_loader import _check_interrupt, audio_lead_samples
    if source_signature(path) != signature:
        raise ValueError(f'{path.name}: source audio changed. Run the workflow again to reload it.')
    # v2: a video file's soundtrack keeps its start delay (caches from v1 are rebuilt).
    key = hashlib.sha256(json.dumps(['longforge-pcm-f32le-v2', str(path), signature]).encode()).hexdigest()
    root = Path(folder_paths.get_temp_directory()) / 'h3_longforge_audio'
    final = root / (key + '.pcm')
    # A separate name marks an intentionally empty result. An empty ordinary PCM
    # file remains invalid and is rebuilt, as before.
    silent = root / (key + '.silent.pcm')
    if final.is_file() and final.stat().st_size > 0 and final.stat().st_size % FRAME_BYTES == 0:
        return final
    if silent.is_file() and silent.stat().st_size == 0:
        return silent
    root.mkdir(parents=True, exist_ok=True)
    fd, pending = tempfile.mkstemp(prefix=key + '-', suffix='.pending', dir=root)
    try:
        with os.fdopen(fd, 'wb') as out, av.open(str(path)) as container:
            if not container.streams.audio:
                raise ValueError(f'{path.name}: no audio stream')
            resampler = av.AudioResampler(format='fltp', layout='stereo', rate=RATE)
            skip, lead, decoded_samples = 0, None, 0
            def write(frame):
                nonlocal skip, decoded_samples
                samples = frame.to_ndarray().T
                decoded_samples += samples.shape[0]
                if skip:
                    dropped = min(skip, samples.shape[0])
                    samples, skip = samples[dropped:], skip - dropped
                out.write(np.asarray(samples, dtype='<f4', order='C').tobytes())
            for frame in container.decode(container.streams.audio[0]):
                _check_interrupt()
                if lead is None:
                    # The cache starts at the film clock's zero: silence before a delayed
                    # soundtrack, or the part before the video dropped.
                    lead = audio_lead_samples(container, frame, RATE)
                    if lead > 0:
                        # Bound working memory to one second, even for a long gap.
                        silence = bytes(min(lead, RATE) * FRAME_BYTES)
                        remaining = lead
                        while remaining:
                            _check_interrupt()
                            count = min(remaining, RATE)
                            out.write(silence[:count * FRAME_BYTES])
                            remaining -= count
                    skip = max(0, -lead)
                frame.pts = None
                for output in resampler.resample(frame):
                    write(output)
            for output in resampler.resample(None):
                write(output)
            if out.tell() == 0:
                if decoded_samples and lead is not None and lead < 0:
                    # Audio existed, but all of it was before the first video
                    # frame. read_window pads this valid empty track with silence.
                    final = silent
                else:
                    raise ValueError(f'{path.name}: no decoded audio samples')
        if source_signature(path) != signature:
            raise ValueError(f'{path.name}: audio changed while preparing it. Run the workflow again.')
        _check_interrupt()
        try:
            os.replace(pending, final)
        except PermissionError:
            # Another worker may have published the same complete source on Windows.
            if not final.is_file() or final.stat().st_size != Path(pending).stat().st_size:
                raise
        return final
    finally:
        Path(pending).unlink(missing_ok=True)


def read_window(value, start_frame, end_frame):
    from .media_loader import resolve_media, parse_items, _check_interrupt
    track = value[TRACK_KEY]
    # Revalidate descriptions received through a custom socket before any I/O.
    item = parse_items(json.dumps([dict(track, kind='audio', audio_timing='follow')]))[0]
    path = resolve_media(item['file'])
    signature = track.get('signature')
    if not isinstance(signature, list) or len(signature) != 2:
        raise ValueError('Timeline audio needs a source signature. Reload its media node.')
    first = sample_boundary(start_frame, item['trim']['start'], item['offset_frames'])
    stop = sample_boundary(end_frame, item['trim']['start'], item['offset_frames'])
    if first < 0 or stop <= first:
        raise ValueError('Timeline audio requires a positive scene window')
    _check_interrupt()
    cache = pcm_cache(path, signature)
    available = cache.stat().st_size // FRAME_BYTES
    if item['trim']['end']:
        available = min(available, round(Fraction(str(item['trim']['end'])) * RATE))
    count = max(0, min(stop, available) - first)
    samples = np.zeros((CHANNELS, stop - first), dtype=np.float32)
    if count:
        with cache.open('rb') as handle:
            handle.seek(first * FRAME_BYTES)
            data = handle.read(count * FRAME_BYTES)
        if len(data) != count * FRAME_BYTES:
            raise ValueError('Audio cache was removed or changed. Run again to rebuild it.')
        samples[:, :count] = np.frombuffer(data, dtype='<f4').reshape(-1, CHANNELS).T
    _check_interrupt()
    window = {'source': path.name, 'source_key': cache.stem, 'sample_rate': RATE,
              'start_frame': int(start_frame), 'end_frame': int(end_frame),
              'start_sample': first, 'end_sample': stop,
              'start_seconds': first / RATE, 'end_seconds': stop / RATE,
              'padded_samples': stop - first - count}
    return {'waveform': torch.from_numpy(samples).unsqueeze(0), 'sample_rate': RATE}, window


def cleanup_pcm_cache(max_age_seconds=7 * 24 * 3600):
    """Delete stale PCM caches so temp does not grow without bound."""
    import time
    root = Path(folder_paths.get_temp_directory()) / 'h3_longforge_audio'
    if not root.is_dir():
        return 0
    cutoff = time.time() - int(max_age_seconds)
    removed = 0
    for path in root.glob('*.pcm'):
        try:
            if path.stat().st_mtime < cutoff:
                path.unlink()
                removed += 1
        except OSError:
            pass
    # A crash while decoding leaves a staging file that no reader ever uses.
    stale = time.time() - 24 * 3600
    for path in root.glob('*.pending'):
        try:
            if path.stat().st_mtime < stale:
                path.unlink()
                removed += 1
        except OSError:
            pass
    return removed
