"""Ordinary-video import: streamed pixels, native VAE calls, immutable cache."""
from pathlib import Path
import hashlib
import math
import json
import shutil
import subprocess
import tempfile
import uuid
import numpy as np
import torch
from safetensors import SafetensorError
from . import storage, project, hq
from .media_loader import resolve_media
from .core.timeline import H3Timeline, LATENT_TIMELINE_KEY, audio_latent_boundary
from .runtime.direct_core import video_steps_for_pixel_frames
from .export.ffmpeg import resolve_ffmpeg

VIDEO_EXTENSIONS = {'.mp4', '.mkv', '.mov', '.avi', '.webm', '.m4v'}

def choices():
    import folder_paths
    root = Path(folder_paths.get_input_directory())
    return ['SELECT VIDEO'] + sorted(p.relative_to(root).as_posix() for p in root.rglob('*')
                                     if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)

def probe(filename):
    import av
    path = resolve_media(filename)
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError('Select a file containing a video stream')
        stream = container.streams.video[0]
        seconds = float(stream.duration * stream.time_base) if stream.duration is not None else float(container.duration or 0) / 1000000
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError('Could not determine source duration')
        return {'seconds': seconds, 'width': stream.codec_context.width,
                'height': stream.codec_context.height, 'has_audio': bool(container.streams.audio)}

def _video_origin(path):
    """Absolute timestamp of the first decoded video frame, in seconds."""
    import av
    from fractions import Fraction
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        for frame in container.decode(stream):
            _interrupt()
            if frame.pts is not None and frame.time_base is not None:
                return Fraction(frame.pts) * Fraction(frame.time_base)
            break
        return Fraction(stream.start_time or 0) * Fraction(stream.time_base or 1)


def _interrupt():
    import comfy.model_management as mm
    mm.throw_exception_if_processing_interrupted()

def file_hash(path):
    value = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            _interrupt(); value.update(block)
    return value.hexdigest()

def vae_identity(vae, api_prompt, render_id, input_name):
    """Weight-file identity where available; opaque VAEs never share disk cache."""
    import folder_paths
    prompt = api_prompt or {}
    root = prompt.get(str(render_id), {}).get('inputs', {}).get(input_name)
    seen, found = set(), []
    def visit(link):
        if not isinstance(link, (list, tuple)) or not link:
            return
        node_id = str(link[0])
        if node_id in seen:
            return
        seen.add(node_id)
        entry = prompt.get(node_id, {})
        for key, value in entry.get('inputs', {}).items():
            if key in ('vae_name', 'model_name') and isinstance(value, str):
                path = folder_paths.get_full_path('vae', value)
                if path and Path(path).is_file():
                    p = Path(path); found.append([value, file_hash(p)])
            elif isinstance(value, (list, tuple)):
                visit(value)
    visit(root)
    return sorted(found) if found else [type(vae).__module__, type(vae).__name__, uuid.uuid4().hex]

def _command(command, log_path):
    with open(log_path, 'w+b') as log:
        proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=log)
        try:
            while proc.poll() is None:
                _interrupt()
                try: proc.wait(timeout=.2)
                except subprocess.TimeoutExpired: pass
            if proc.returncode:
                log.seek(0)
                raise RuntimeError('Source conversion failed: ' + log.read().decode(errors='replace')[-2400:])
        finally:
            if proc.poll() is None:
                proc.kill(); proc.wait(timeout=10)

def _stream_video(command, work, actual, total, width, height, video_vae):
    """One 124-frame RGB buffer. Carry 5 frames across adjacent H3 windows."""
    from concurrent.futures import ThreadPoolExecutor, wait

    def fill(pipe, block):
        target = memoryview(block).cast('B')
        while target:
            got = pipe.readinto(target)
            if not got:
                raise ValueError('Source video ended before its counted frames. Check the file and retry.')
            target = target[got:]

    pieces = []
    buffer = np.empty((min(total, 124), height, width, 3), dtype=np.uint8)
    with (work / 'video.log').open('w+b') as log, ThreadPoolExecutor(max_workers=1) as pool:
        proc = subprocess.Popen(command + ['-pix_fmt', 'rgb24', '-f', 'rawvideo', 'pipe:1'],
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=log)
        try:
            for start in range(0, total, 119):
                _interrupt()
                length = min(124, total - start)
                carry = 5 if start else total - actual
                if start:
                    buffer[:5] = buffer[119:124]
                read = pool.submit(fill, proc.stdout, buffer[carry:length])
                while not wait([read], timeout=.2).done:
                    _interrupt()
                read.result()
                if not start and carry:
                    buffer[:carry] = buffer[carry]
                image = torch.from_numpy(buffer[:length]).float().div_(255)
                latent = video_vae.encode(image)
                expected = video_steps_for_pixel_frames(length)
                if latent.ndim != 5 or tuple(latent.shape[:2]) != (1, 24) or latent.shape[2] != expected:
                    raise ValueError('Source import needs a compatible native H3 video VAE')
                last = start + length == total
                pieces.append((latent if last else latent[:, :, :-2]).detach().cpu().contiguous().clone())
                del image, latent
                if last:
                    break
            end = pool.submit(proc.stdout.read, 1)
            while not wait([end], timeout=.2).done:
                _interrupt()
            if end.result():
                raise ValueError('The source frame count changed during import. Retry.')
            if proc.wait(timeout=30):
                log.seek(0)
                raise RuntimeError('Source conversion failed: ' + log.read().decode(errors='replace')[-2400:])
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)
            proc.stdout.close()
    return torch.cat(pieces, 2)


def encode(filename, width, height, video_vae, audio_vae, fit='CONTAIN'):
    path, info = resolve_media(filename), probe(filename)
    ffmpeg = resolve_ffmpeg()
    if fit not in ('CONTAIN', 'CROP'):
        raise ValueError('Source fit must be CONTAIN or CROP')
    if int(getattr(audio_vae, 'audio_sample_rate', 32000)) != 32000:
        raise ValueError('Source import requires the H3 32000 Hz audio VAE')
    with tempfile.TemporaryDirectory(prefix='longforge-import-', dir=storage.temp_root()) as work:
        work = Path(work)
        identity = storage._digest_key(path)
        # Count actual output frames even for VFR. Padding belongs at the start,
        # so a duration estimate cannot replace this pass.
        progress = work / 'count.txt'
        base = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-i', str(path), '-map', '0:v:0', '-an']
        _command(base + ['-vf', 'setpts=PTS-STARTPTS,fps=24', '-progress', str(progress),
                         '-f', 'null', '-'], work / 'count.log')
        actual = 0
        with progress.open(encoding='utf-8') as report:
            for line in report:
                if line.startswith('frame='):
                    actual = int(line.split('=', 1)[1])
        if actual < 1:
            raise ValueError('Source did not decode into complete video frames')
        total = max(5, actual)
        total += (5 - total) % 17
        leading = total - actual
        estimate = audio_latent_boundary(total) * 800 * 8 if info['has_audio'] else 0
        if shutil.disk_usage(work).free < estimate * 1.15 + 64 * 1024**2:
            raise ValueError('Not enough temporary disk space for source audio.')
        vf = (f'setpts=PTS-STARTPTS,fps=24,scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2'
              if fit == 'CONTAIN' else f'setpts=PTS-STARTPTS,fps=24,scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height}')
        video = _stream_video(base + ['-vf', vf], work, actual, total, width, height, video_vae)
        tokens = audio_latent_boundary(total); sample_count = tokens * 800
        if info['has_audio']:
            audio_path = work / 'audio.f32'
            delay = round(leading / 24 * 32000)
            # Preserve the relative stream timestamps, not the muxer's global
            # start or the first audio packet. Align to the same first decoded
            # video frame as the RGB conversion, then add the H3 leading pad.
            origin = _video_origin(path)
            audio_filter = (f'asetpts=PTS-({origin.numerator}/{origin.denominator})/TB,'
                            f'aresample=32000:async=1:first_pts=0,adelay={delay}S:all=1,apad')
            _command([ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-copyts', '-i', str(path), '-map', '0:a:0',
                      '-af', audio_filter, '-ac', '2', '-ar', '32000',
                      '-t', str(sample_count / 32000), '-f', 'f32le', str(audio_path)], work / 'audio.log')
            size = audio_path.stat().st_size
            if size % 8:
                raise ValueError('Source audio did not decode into complete stereo samples')
            array = np.memmap(audio_path, dtype='<f4', mode='r') if size else None
        else: array = None
        from .runtime.source_audio import encode as encode_source_audio
        def read_waveform(start, end):
            count = end-start
            if array is None: return torch.zeros((1, count, 2), dtype=torch.float32)
            piece = np.array(array[start*2:end*2], copy=True)
            piece = np.pad(piece, (0, max(0, count*2-len(piece))))
            return torch.from_numpy(piece.reshape(1, count, 2))
        try:
            audio = encode_source_audio(audio_vae, read_waveform, sample_count)
        finally:
            if array is not None: array._mmap.close()
        if storage._digest_key(path) != identity:
            raise ValueError('The source file changed during import. Retry.')
        if tuple(audio.shape) != (1, 32, 2, tokens):
            raise ValueError('Source audio VAE returned a duration incompatible with H3')
        import comfy.nested_tensor
        return {'samples': comfy.nested_tensor.NestedTensor((video, audio)),
                LATENT_TIMELINE_KEY: H3Timeline(0, total).as_dict()}, dict(info, decoded_frames=actual,
                leading_pad_frames=leading, fit=fit, audio='encoded' if info['has_audio'] else 'encoded silence')

def import_project(job, settings, source, video_vae, audio_vae, hq_settings=None,
                   api_prompt=None, render_id=None):
    if job.get('head'):
        raise ValueError('Import needs an empty project. Use a new project name.')
    if not source or not source.get('enabled') or source.get('video_file') == 'SELECT VIDEO':
        raise ValueError('Enable Source Video, select a video and choose IMPORT VIDEO')
    filename = source['video_file']; path = resolve_media(filename); digest = file_hash(path)
    geometry = [int(settings['width']), int(settings['height'])]
    delivery_settings = hq.normalized(hq_settings, *geometry)
    upscale_identity = None
    if delivery_settings['mode'] != 'OFF':
        import folder_paths
        upscale_identity = file_hash(folder_paths.get_full_path_or_raise(hq.MODEL_FOLDER, delivery_settings['model_name']))
    identity = [4, digest, geometry, source.get('fit', 'CONTAIN'), delivery_settings, upscale_identity,
                vae_identity(video_vae, api_prompt, render_id, 'video_vae'),
                vae_identity(audio_vae, api_prompt, render_id, 'audio_vae')]
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    root = project.project_dir(job['name']); cache_path = root / 'import-cache.json'
    cached = None
    try:
        if cache_path.is_file():
            candidate = json.loads(cache_path.read_text(encoding='utf-8'))
            if isinstance(candidate, dict) and candidate.get('key') == key:
                latent, old, _ = storage.load_latent(candidate['take'])
                if old.get('delivery', {}).get('enabled'):
                    latent[storage.DELIVERY_VIDEO_KEY] = storage.read_output_video(candidate['take'])
                info = old['provenance']['source_import']; cached = candidate
    except (OSError, ValueError, KeyError, TypeError, SafetensorError):
        # An optional cache may be missing after housekeeping. The selected
        # source and native VAEs remain authoritative; rebuild, never guess.
        cached = None
    if not cached:
        latent, info = encode(filename, *geometry, video_vae, audio_vae, source.get('fit', 'CONTAIN'))
        if delivery_settings['mode'] != 'OFF':
            from .runtime.direct_core import _extract_h3_av_streams
            latent[storage.DELIVERY_VIDEO_KEY] = hq.upscale_video(_extract_h3_av_streams(latent, 'source')[0], delivery_settings)
    if file_hash(path) != digest:
        raise ValueError('Source video changed while importing. Select it again.')
    info = dict(info, filename=filename, sha256=digest,
                hq='off' if delivery_settings['mode']=='OFF' else 'learned upscale only; refinement applies to generated continuations')
    story = list(job['story']) or [{'name': 'Imported video', 'prompt': ''}]
    story[0] = dict(story[0], name='Imported video', prompt='Imported source video. Add continuation prompts in the following scenes.', imported=True)
    record = {'video': settings, 'hq': delivery_settings, 'source_import': info}
    head = project.commit(job['name'], None, latent, 'Imported video', 1, story, record,
                          hashlib.sha256(json.dumps(story, ensure_ascii=False, sort_keys=True).encode()).hexdigest())
    project.atomic_json(cache_path, {'key': key, 'take': head['take']})
    return head, info
