"""Frame-addressed audio references; streaming PCM caches by source file and sample rate."""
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


def pcm_cache(path, signature, rate=RATE):
    import av
    from .media_loader import _check_interrupt, aligned_audio
    if source_signature(path) != signature:
        raise ValueError(f'{path.name}: source audio changed. Run the workflow again to reload it.')
    # v6 evaluates the 50 ms boundary without rounding the two timestamps separately.
    key = hashlib.sha256(json.dumps(['longforge-pcm-f32le-v6' if rate == RATE else 'longforge-pcm-f32le-48k-v6', str(path), signature]).encode()).hexdigest()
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
            decoded = False
            for block in aligned_audio(container, rate):
                decoded = True
                out.write(np.asarray(block.T, dtype='<f4', order='C').tobytes())
            if not decoded:
                raise ValueError(f'{path.name}: no decoded audio samples')
            if not out.tell():
                final = silent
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
def encode_locked_window(value, audio_vae, start_frame, end_frame, visible_start, bgm=False):
    """Encode exact 40 Hz H3 audio latents for [start_frame, end_frame) with PCM context."""
    from .media_loader import resolve_media, parse_items, _check_interrupt
    from .core.timeline import audio_latent_boundary
    from .runtime.source_audio import encode as encode_source_audio
    track = value[TRACK_KEY]
    item = parse_items(json.dumps([dict(track, kind='audio', audio_timing='bgm' if bgm else 'lock')]))[0]
    path = resolve_media(item['file'])
    signature = track.get('signature')
    if not isinstance(signature, list) or len(signature) != 2:
        raise ValueError('Locked audio needs a source signature. Reload its media node.')
    start_step = audio_latent_boundary(int(start_frame))
    end_step = audio_latent_boundary(int(end_frame))
    steps = end_step - start_step
    if steps < 1:
        raise ValueError('Locked audio requires a positive scene window')
    origin_offset = sample_boundary(0, item['trim']['start'], item['offset_frames'])
    base_sample = start_step * 800 + origin_offset
    sample_count = steps * 800
    _check_interrupt()

    def read_waveform(left, right):
        req_start = base_sample + int(left)
        req_stop = base_sample + int(right)
        length = req_stop - req_start
        samples = np.zeros((CHANNELS, length), dtype=np.float32)
        read_start = max(0, req_start)
        read_stop = min(available, req_stop)
        if read_stop > read_start:
            with cache.open('rb') as handle:
                handle.seek(read_start * FRAME_BYTES)
                data = handle.read((read_stop - read_start) * FRAME_BYTES)
            if len(data) != (read_stop - read_start) * FRAME_BYTES:
                raise ValueError('Audio cache was removed or changed. Run again to rebuild it.')
            dst = read_start - req_start
            samples[:, dst:dst + (read_stop - read_start)] = np.frombuffer(data, dtype='<f4').reshape(-1, CHANNELS).T
        return torch.from_numpy(samples.T.copy()).unsqueeze(0)


    latent = None
    if not bgm:
        cache = pcm_cache(path, signature)
        available = cache.stat().st_size // FRAME_BYTES
        if item['trim']['end']:
            available = min(available, round(Fraction(str(item['trim']['end'])) * RATE))
        # Feed H3 extra context at both edges without shifting the absolute token grid.
        left = min(start_step, 32)
        right = min(32, max(0, (available - base_sample - sample_count + 799) // 800))
        latent = encode_source_audio(audio_vae,
            lambda a, b: read_waveform(a - left * 800, b - left * 800),
            sample_count + 800 * (left + right))[..., left:left+steps].contiguous()
    # Keep only the audible frames, independently of the 40 Hz conditioning clock.
    # 48 kHz / 24 fps = exactly 2000 samples per frame.
    cache = pcm_cache(path, signature, 48000)
    available = cache.stat().st_size // FRAME_BYTES
    if item['trim']['end']:
        available = min(available, round(Fraction(str(item['trim']['end'])) * 48000))
    origin = round(Fraction(str(item['trim']['start'])) * 48000) + item['offset_frames'] * 2000
    base_sample = origin + visible_start * 2000
    count = (end_frame - visible_start) * 2000
    pcm = read_waveform(0, count).transpose(1, 2).contiguous()
    real = max(0, min(available, base_sample + count) - max(0, base_sample))
    window = dict(slot='BACKGROUND MIX' if bgm else 'LOCKED AUDIO', source=path.name,
        trim=dict(item['trim']), offset_frames=item['offset_frames'], signature=signature,
        sample_rate=48000, start_frame=visible_start, end_frame=end_frame,
        start_sample=base_sample, end_sample=base_sample+count, padded_samples=count-real,
        start_seconds=base_sample/48000, end_seconds=(base_sample+count)/48000,
        locked=not bgm, bgm=bgm)
    return latent, window, pcm
