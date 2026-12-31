"""One persistent preview per immutable take, with closed media/file handles."""
import hashlib
from functools import lru_cache
import os
import subprocess
import tempfile
from pathlib import Path
from . import storage, recovery
from .export.audio_fusion import decode_continuous_audio
from .export.media_io import _decode_video, _write_audio_f32, _write_rgb24, _ffmpeg_command
from .export.ffmpeg import resolve_ffmpeg


def cached_preview_paths(ref, metadata_mode=None):
    file = ref['file'] if isinstance(ref, dict) else ref
    project = storage.resolve_file(file).parent.parent
    root = storage.project_subdir(project, 'previews')
    stem = Path(file).stem
    if (project / 'retakes').exists():
        from .retake import state as retake_state
        edits = retake_state(ref)
        if edits['edits']:
            stem += '.retake-' + edits['revision']
    if metadata_mode is not None:
        stem += '.recovery' if recovery.enabled(metadata_mode) else '.clean'
    return {'preview': root / (stem + '.mp4'), 'thumbnail': root / (stem + '.jpg'),
            'poster': root / (stem + '.first.jpg')}


@lru_cache(maxsize=256)
def _readable_clip(identity):
    import av
    path, _, _, size, *_ = identity
    # Skip over MP4 atoms without loading mdat. Fast-start MP4s may still
    # decode the first frame after the tail has been truncated.
    with open(path, 'rb') as src:
        while src.tell() < size:
            pos = src.tell()
            header = src.read(8)
            if len(header) != 8:
                return False
            length = int.from_bytes(header[:4], 'big')
            if length == 1:
                length = int.from_bytes(src.read(8), 'big')
            elif length == 0:
                length = size - pos
            if length < src.tell() - pos or pos + length > size:
                return False
            src.seek(pos + length)
    with av.open(path, format='mp4') as clip:
        if not clip.streams.video:
            return False
        clip.streams.video[0].codec_context.thread_count = 1
        return next(clip.decode(video=0), None) is not None


def valid_preview(path, meta=None, ref=None):
    try:
        if path.is_symlink() or not path.is_file():
            return False
        storage.media_reference(path)
        identity = storage._digest_key(path)
        if identity[3] <= 8 or not _readable_clip(identity):
            return False
        # An older preview can decode correctly yet carry a stale workflow.
        # Use the same test for lazy VAE selection and publishing.
        if (meta and ref and path.name.endswith('.recovery.mp4')
                and (meta.get('provenance') or {}).get('recovery')
                and (meta.get('spliced') or recovery.stale_snapshot(ref, meta))):
            return recovery.relinked_preview(path, recovery.scene_number(meta))
        return True
    except (OSError, ValueError, RuntimeError, EOFError, OverflowError):
        return False


def available_preview_paths(ref, metadata_mode=None):
    paths = cached_preview_paths(ref, metadata_mode)
    if metadata_mode is not None:
        return paths
    variants = [cached_preview_paths(ref, mode) for mode in ('NONE', 'RECOVERY')]
    existing = [item for item in [paths, *variants] if valid_preview(item['preview'])]
    if existing:
        return max(existing, key=lambda item: item['preview'].stat().st_mtime_ns)
    project = paths['preview'].parent.parent
    key = hashlib.sha256(str(project).encode()).hexdigest()[:24]
    legacy = storage.temp_root() / 'h3_longforge_unified' / key
    for kind, path in paths.items():
        old = legacy / path.name
        if not path.is_file() and old.is_file():
            paths[kind] = old
    if valid_preview(paths['preview']):
        paths['poster'] = paths['preview'].with_suffix('.first.jpg')
    return paths


def _write_thumbnail(images, path):
    from PIL import Image
    indices = [0, len(images) // 2, len(images) - 1]
    panels = []
    for index in indices:
        pixels = (images[index].detach().cpu().float().clamp(0, 1).numpy() * 255).astype('uint8')
        panel = Image.fromarray(pixels[..., :3])
        panel.thumbnail((240, 160))
        panels.append(panel)
    sheet = Image.new('RGB', (sum(p.width for p in panels), max(p.height for p in panels)), '#202020')
    x = 0
    for panel in panels:
        sheet.paste(panel, (x, 0)); x += panel.width
    sheet.save(path, format='JPEG', quality=75, optimize=True)


def _write_first_frame(images, path):
    """The first visible frame, not the context prefix or the contact sheet."""
    from PIL import Image
    if not len(images):
        raise ValueError('Cannot create a scene miniature from an empty preview')
    pixels = (images[0, ..., :3].detach().cpu().float().clamp(0, 1).numpy() * 255).astype('uint8')
    image = Image.fromarray(pixels).convert('RGB')
    image.thumbnail((240, 160), Image.Resampling.LANCZOS)
    image.save(path, format='JPEG', quality=82, optimize=True)


def _valid_first_frame(path):
    from PIL import Image
    try:
        storage.media_reference(path)   # reject a cache symlink outside ComfyUI media roots
        with Image.open(path) as image:
            if image.format != 'JPEG' or not 1 <= image.width <= 240 or not 1 <= image.height <= 160:
                return False
            image.load()   # JPEG verify() alone does not decode a truncated pixel payload
        return True
    except (OSError, ValueError, RuntimeError, SyntaxError, Image.DecompressionBombError):
        return False


def scene_thumbnail(ref):
    """Read/build one small first frame using a cached video only; never load latents.

    Old projects migrate lazily through FFmpeg on CPU. No folders are created on
    this path: a concurrent Delete film must not resurrect the project directory.
    A failed optional miniature does not make a saved scene unusable.
    """
    try:
        paths = available_preview_paths(ref)
        target = paths['poster']
        candidates = [target, *(cached_preview_paths(ref, mode)['poster'] for mode in (None, 'NONE', 'RECOVERY'))]
        for candidate in dict.fromkeys(candidates):
            if _valid_first_frame(candidate):
                return candidate
        source = paths['preview']
        if not valid_preview(source):
            return None
        storage.media_reference(source)
        ffmpeg = resolve_ffmpeg()
        with tempfile.TemporaryDirectory(prefix='.pending-miniature-', dir=target.parent) as tmp:
            candidate = Path(tmp) / 'first.jpg'
            command = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin', '-y',
                       '-threads', '1', '-filter_threads', '1', '-i', str(source),
                       '-map', '0:v:0', '-frames:v', '1', '-an', '-sn', '-dn',
                       '-map_metadata', '-1',
                       '-vf', 'scale=240:160:force_original_aspect_ratio=decrease',
                       '-q:v', '3', str(candidate)]
            options = {'creationflags': subprocess.CREATE_NO_WINDOW} if hasattr(subprocess, 'CREATE_NO_WINDOW') else {}
            subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                           check=True, timeout=10, **options)
            if not _valid_first_frame(candidate):
                return None
            os.replace(candidate, target)
        return target
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        return None


def preview_scene(latent, video_vae, audio_vae, ref, overlap, crf=20, meta=None, metadata_mode='RECOVERY', capture_base_frame=None, tail=0):
    existing = available_preview_paths(ref, metadata_mode)['preview']
    if valid_preview(existing, meta, ref):
        scene_thumbnail(ref)
        return existing
    video, audio, timeline = storage.validate_latent(latent)
    delivery = storage.validate_delivery(latent, video)
    if delivery is not None:
        video = delivery
    meta = meta if meta is not None else storage.read_take_header(ref)
    if (meta.get('provenance') or {}).get('continuation_cut'):
        video = storage.read_decode_video(ref)
    overlap = int(overlap) + int((meta.get('provenance', {}).get('source_import') or {}).get('leading_pad_frames', 0))
    # A Before scene hides its ending (the beginning of the scene after it) instead of a head.
    tail = int(tail)
    if tail < 0 or overlap + tail >= timeline.frames:
        raise ValueError('Preview window must keep at least one visible frame')
    frames = timeline.frames - int(overlap) - tail
    from .retake import compose
    images = compose(_decode_video(video_vae, video, timeline.frames, 1), ref)[int(overlap):timeline.frames - tail]
    if capture_base_frame is not None and delivery is None:
        import torch
        capture_base_frame(images[-1:, ..., :3].to(dtype=torch.float32).clamp(0, 1).contiguous().clone())
    if meta.get('source_sound') == 'lock':
        from .export.audio_fusion import _fade_edges
        sr = 48000
        wave = _fade_edges(storage.read_take(ref, streams=('locked_pcm',))[0]['locked_pcm'], sr)
    else:
        decoded = decode_continuous_audio(audio_vae, audio, timeline.frames - tail,
            start_frame=timeline.start_frame, trim_start_frames=int(overlap), fade_edges=True)
        sr = int(decoded['sample_rate'])
        wave = decoded['waveform']
    ffmpeg = resolve_ffmpeg()
    paths = cached_preview_paths(ref, metadata_mode)
    final = paths['preview']
    root = final.parent
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.pending-', dir=root) as tmp:
        tmp = Path(tmp)
        channels, _, _ = _write_audio_f32(tmp / 'audio.f32', wave)
        h, w = images.shape[1:3]
        meta = meta if meta is not None else storage.read_take_header(ref)
        tags = recovery.video_tags([(ref, meta)], metadata_mode)
        metadata_path = tmp / 'metadata.txt' if tags else None
        if tags:
            recovery.write_tags(metadata_path, tags)
        cmd = _ffmpeg_command(ffmpeg, w, h, frames, sr, channels, tmp / 'audio.f32', tmp / 'clip.mp4', 'veryfast', int(crf), metadata_path)
        with open(tmp / 'ffmpeg.log', 'w+b') as log:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log)
            try:
                _write_rgb24(proc.stdin, images, expected_hw=(h, w))
                proc.stdin.close()
                code = proc.wait(timeout=max(180, int(frames / 2) + 60))
                if code:
                    log.seek(0)
                    raise RuntimeError(log.read().decode(errors='replace')[-2000:])
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=10)
                if proc.stdin and not proc.stdin.closed:
                    try:
                        proc.stdin.close()
                    except OSError:
                        pass
        _write_thumbnail(images, tmp / 'thumbnail.jpg')
        _write_first_frame(images, tmp / 'first.jpg')
        for source, target in [(tmp / 'thumbnail.jpg', paths['thumbnail']),
                               (tmp / 'first.jpg', paths['poster']), (tmp / 'clip.mp4', final)]:
            try:
                storage.publish_once(source, target)
            except FileExistsError:
                if target == final and not valid_preview(final, meta, ref):
                    if target.is_symlink():
                        raise ValueError('Invalid preview cache location.')
                    os.replace(source, target)
        if not valid_preview(final, meta, ref):
            raise ValueError('Could not create a readable scene preview.')
    return final
