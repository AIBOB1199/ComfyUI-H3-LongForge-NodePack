"""Optional file-to-file H3 pass. Generation and saved scene tensors never enter it."""
from __future__ import annotations

import hashlib
import inspect
from pathlib import Path
from tempfile import TemporaryDirectory
import time

DEFAULTS = dict(film_method='OFF', film_network='3D', film_mp=2.0, film_denoise=0.8,
                film_steps='2', film_start=0.6, film_faces='off', film_sharpness=1,
                film_quality='max', film_seed=42, film_tile_tokens=0, film_sampler='euler',
                film_attention='sparse', film_join='stepped', film_chunking=True, film_tiling=True,
                film_codec='auto', film_rate='source', film_interpolate='off', film_cache=False,
                film_style='', film_live_ic=False, film_dit='AUTO', film_upscaler='AUTO', film_lora='AUTO')
REGEN = 'open_h3_regenerate_2k_r256pp_bf16.safetensors'
IC = 'minimax_h3_open_regenerate_2k_ic_lora_avg_rank_21_bf16.safetensors'
HYPER = 'minimax_h3_hyperflow_8step_v1.0.safetensors'
DIT = {'regen2k': 'minimax_h3_fl2va_pruned_int8_convrot.safetensors',
       'ic': 'minimax_h3_ref2va_int8_convrot.safetensors'}
UP = {'3D': ('minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors',
             'minimax_h3_latent_upscaler_3d_bf16.safetensors'),
      '2D': ('minimax_h3_latent_upscaler_2d_conv_v1_bf16.safetensors',)}


def inputs(io):
    import comfy.samplers
    def combo(key, title, options, tip):
        return io.Combo.Input(key, display_name=title, options=options, optional=True,
                              default=DEFAULTS[key], tooltip=tip)
    return [
        combo('film_method', 'After export · H3', ['OFF', 'regen2k', 'ic'],
              'Built-in sandpies H3 Video Upsampler. Keeps the original export. Use HQ mode OFF for a single film pass. '
              'regen2k uses clean FL2VA, ic uses REF2VA. No effect on scene generation.'),
        combo('film_network', 'Film upscaler', ['3D', '2D'], 'Install the matching LBH latent upscaler. Only 2D has sharpness.'),
        io.Float.Input('film_mp', display_name='Film target · MP', default=2.0, min=0.1, max=16.0, step=0.05,
                       optional=True, tooltip='Choose more than the final film size including RTX scaling. 2 MP is about 1080p.'),
        io.Float.Input('film_denoise', display_name='Film denoise', default=0.8, min=0.0, max=1.0, step=0.01,
                       optional=True, tooltip='0 enlarges without redraw. Higher values may change identity or lip motion.'),
        combo('film_steps', 'Redraw steps', ['2', '3 (recipe)'], 'Two passes for speed or the three-step recipe.'),
        io.Float.Input('film_start', display_name='Redraw start', default=0.6, min=0.3, max=0.95, step=0.05,
                       optional=True, tooltip='Lower values preserve the source. In ic this applies to face close-ups only.'),
        combo('film_faces', 'Small faces', ['off', 'auto', 'on'],
              'Needs OpenCV and local YuNet. auto runs in regen2k only. on also uses a separate Regen2K face pass in ic.'),
        io.Int.Input('film_sharpness', display_name='2D sharpness', default=1, min=1, max=6,
                     optional=True, tooltip='1 preserves the source. 6 is sharpest. Ignored for 3D.'),
        combo('film_quality', 'Video quality', ['high', 'max', 'archive'], 'Quality of the enlarged video only. Audio is copied.'),
        io.Int.Input('film_seed', display_name='Redraw seed', default=42, min=0, max=2147483647, optional=True,
                     tooltip='Independent of scene seeds.'),
        io.Int.Input('film_tile_tokens', display_name='Tile tokens · 0 auto', default=0, min=0, max=1048576,
                     step=1024, optional=True, tooltip='Lower to limit VRAM. Zero learns a budget for this GPU.'),
        combo('film_sampler', 'Film sampler', list(comfy.samplers.KSampler.SAMPLERS), 'Regen2K is tuned for euler.'),
        combo('film_attention', 'Attention', ['sparse', 'dense'], 'Sparse saves compute on supported cards.'),
        combo('film_join', 'Chunk join', ['stepped', 'crossfade', 'windowed'], 'Join redraw chunks within the film.'),
        io.Boolean.Input('film_chunking', display_name='Temporal chunks', default=True, optional=True,
                         tooltip='Keep on for long films. Turning off can exhaust VRAM.'),
        io.Boolean.Input('film_tiling', display_name='Spatial tiles', default=True, optional=True,
                         tooltip='Allow spatial tiles to fit high resolutions.'),
        combo('film_codec', 'Film codec', ['auto', 'h264', 'hevc', 'av1'], 'Only affects the second file.'),
        combo('film_rate', 'Base frame rate', ['source', '24 (H3 native)'], 'Keep source unless deliberately resampling to 24 fps.'),
        combo('film_interpolate', 'RTX frame generation', ['off', 'x2', 'x3', 'x4'], 'Needs RTX and nvvfx. Use only one interpolation stage.'),
        io.Boolean.Input('film_cache', display_name='Reuse VAE encoding', default=False, optional=True,
                         tooltip='Cache encoded video in the ComfyUI temp directory. Audio always comes from this export.'),
        io.String.Input('film_style', display_name='Film description', default='', optional=True,
                        tooltip='Optional short description for Regen2K. Uses the connected text encoder.'),
        io.Boolean.Input('film_live_ic', display_name='IC · read each chunk', default=False, optional=True,
                         tooltip='Use the H3 text encoder on each chunk instead of the included IC embedding. Uses more VRAM.'),
        *[io.String.Input(key, display_name=label, default='AUTO', optional=True,
                          tooltip='AUTO or an exact registered .safetensors filename with its relative subfolder.')
          for key, label in [('film_dit', 'Clean DiT'), ('film_upscaler', 'Latent upscaler'), ('film_lora', 'Redraw LoRA')]],
    ]


def native(settings):
    if not settings:
        return settings
    return {k: v for k, v in settings.items() if k not in DEFAULTS}


def _weight(folder, *names, root_only=False):
    import folder_paths
    files = folder_paths.get_filename_list(folder)
    for name in names:
        hits = [name] if name in files else ([] if root_only else [
            f for f in files if f.replace('\\', '/').split('/')[-1] == name])
        if len(hits) > 1:
            raise ValueError(f'Multiple copies of {name}. Place the preferred one directly in models/{folder}/.')
        if hits and folder_paths.get_full_path(folder, hits[0]):
            return hits[0]
    raise ValueError(f'Missing models/{folder}/{names[0]}')


def _faces():
    import folder_paths
    path = Path(folder_paths.models_dir, 'facedetection', 'face_detection_yunet_2023mar.onnx')
    if (not path.is_file() or path.stat().st_size > 1024 * 1024 or
            hashlib.sha256(path.read_bytes()).hexdigest() !=
            '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4'):
        raise ValueError(f'Install the official YuNet detector at {path} or set Small faces to off.')
    try:
        import cv2
        cv2.FaceDetectorYN.create(str(path), '', (320, 320))
    except Exception as error:
        raise ValueError('Small faces requires OpenCV with FaceDetectorYN. Set Small faces to off.') from error


def _task_file(adapter):
    """A GitHub source archive may contain a Git LFS pointer instead of tensors."""
    path = Path(inspect.getfile(adapter)).resolve().with_name('upsample_ic_task.safetensors')
    try:
        with path.open('rb') as f:
            if f.read(48).startswith(b'version https://git-lfs.github.com/spec/'):
                raise ValueError('Git LFS pointer')
        from safetensors import safe_open
        with safe_open(str(path), framework='pt', device='cpu') as archive:
            if 'emb' not in archive.keys():
                raise ValueError('missing IC embeddings')
    except Exception as exc:
        raise ValueError('IC needs the complete upsample_ic_task.safetensors next to upsample_ic.py '
                         'in sandpies_h3. Reinstall LongForge or choose regen2k.') from exc


def _backend():
    from .sandpies_h3.video_upsampler import HTCVideoUpsamplerToFile
    return HTCVideoUpsamplerToFile


def needs_clip(settings):
    s = settings or {}
    if s.get('film_denoise', DEFAULTS['film_denoise']) <= 0:
        return False
    return bool((s.get('film_method') == 'regen2k' and s.get('film_style', '').strip())
                or (s.get('film_method') == 'ic' and s.get('film_live_ic')))


def _choice(value, folder, *names):
    name = value.strip()
    if not name or name == 'AUTO':
        return _weight(folder, *names)
    if (not name.endswith('.safetensors') or ':' in name or name.startswith(('/', chr(92)))
            or '..' in name.replace(chr(92), '/').split('/')):
        raise ValueError('Use a registered relative .safetensors filename or AUTO.')
    return _weight(folder, name, root_only=True)


def prepare(settings, export, clip=None):
    """No downloads or external node registration. Validate before export."""
    if not settings or settings.get('film_method', 'OFF') == 'OFF':
        return None
    adapter = _backend()
    if needs_clip(settings) and clip is None:
        raise ValueError('Connect the H3 text encoder or disable film text guidance.')
    if str((export or {}).get('bit_depth', '8')) != '8' or 'hdr' in ((export or {}).get('rtx') or {}):
        raise ValueError('H3 film upscale outputs SDR 8-bit. Use SDR 8-bit or switch After export off.')
    opts = {**DEFAULTS, **settings}
    if opts['film_interpolate'] != 'off':
        if ((export or {}).get('interpolation_factor', 1) > 1
                or 'frames' in ((export or {}).get('rtx') or {})):
            raise ValueError('Use only one interpolation stage. Disable export interpolation first.')
        try:
            import nvvfx
            import torch
            if not torch.cuda.is_available() or not hasattr(nvvfx, 'VideoFrameGeneration'):
                raise ImportError
        except (ImportError, OSError) as exc:
            raise ValueError('RTX frame generation requires CUDA and nvvfx VideoFrameGeneration.') from exc
    method = opts['film_method']
    network = opts['film_network']
    drawing = opts['film_denoise'] > 0
    face = opts['film_faces'] if drawing else 'off'
    if method == 'ic' and face == 'auto':
        face = 'off'
    upscaler = _choice(opts['film_upscaler'], 'latent_upscale_models', *UP[network])
    if opts['film_upscaler'].strip() not in ('', 'AUTO'):
        from .sandpies_h3.tiled_upsampler import is_2d_file
        if is_2d_file(upscaler) != (network == '2D'):
            raise ValueError('Selected file does not match Film upscaler. Check 2D or 3D.')
    dit = _choice(opts['film_dit'], 'diffusion_models', DIT[method])
    lora = 'None'
    if drawing:
        if method == 'ic':
            if not opts['film_live_ic']:
                _task_file(adapter)
            lora = _choice(opts['film_lora'], 'loras', IC, 'open_h3_regenerate_2k_ic_lora.safetensors')
            if 'regenerate_2k_ic' not in lora.lower():
                raise ValueError('IC requires a regenerate_2k_ic LoRA.')
            _weight('loras', HYPER, root_only=True)
            if face == 'on':
                _weight('loras', REGEN, root_only=True)
        else:
            lora = _choice(opts['film_lora'], 'loras', REGEN)
            if 'regenerate_2k_ic' in lora.lower():
                raise ValueError('Select the Regen2K LoRA or AUTO before switching from IC.')
    if face != 'off':
        _faces()
    args = dict(upscale_model=upscaler, megapixels=opts['film_mp'], denoise=opts['film_denoise'],
                lora=lora, tile_tokens=opts['film_tile_tokens'], sampler_name=opts['film_sampler'], redraw_seed=opts['film_seed'],
                attention=opts['film_attention'], chunk_join=opts['film_join'], chunking=opts['film_chunking'], tiling=opts['film_tiling'],
                redraw_start=opts['film_start'], redraw_steps=opts['film_steps'],
                frame_gen=opts['film_interpolate'], codec=opts['film_codec'], quality=opts['film_quality'], frame_rate=opts['film_rate'],
                reuse_encoded=opts['film_cache'], method=method, sharpness=opts['film_sharpness'] if network == '2D' else 1,
                face_pass=face)
    if needs_clip(opts):
        if method == 'ic':
            args['clip'] = clip
        else:
            args['conditioning'] = clip.encode_from_tokens_scheduled(clip.tokenize(opts['film_style'].strip()))
    run = adapter().run
    try:
        inspect.signature(run).bind(video=None, model=None, vae=None, audio_vae=None, filename_prefix='', **args)
    except TypeError as error:
        raise ValueError('Incompatible H3 Video Upsampler API. Reinstall the complete LongForge package.') from error
    return run, dit, args


def _timing(frames, fps, args):
    base = 24 if args.get('frame_rate') == '24 (H3 native)' else fps
    factor = {'off': 1, 'x2': 2, 'x3': 3, 'x4': 4}[args.get('frame_gen', 'off')]
    if (frames * base) % fps:
        raise ValueError('Cannot convert to 24 fps without changing duration. Choose source.')
    return int(frames * base // fps) * factor, base * factor


def _inspect(path, expected, fps, *, sound=True):
    """Stream packets in bounded memory, checking the clock and compressed audio."""
    import av
    from .video_source import _interrupt
    with av.open(str(path)) as movie:
        if len(movie.streams.video) != 1 or (sound and len(movie.streams.audio) != 1):
            raise ValueError('Expected one video and one soundtrack.')
        video = movie.streams.video[0]
        width, height = video.codec_context.width, video.codec_context.height
        if width <= 0 or height <= 0 or not video.average_rate or abs(float(video.average_rate) - fps) > .01:
            raise ValueError('Unexpected frame rate or invalid video dimensions.')
        audio = movie.streams.audio[0] if sound else None
        digest = hashlib.sha256()
        count = 0
        start = end = audio_start = None
        for packet in movie.demux():
            if not packet.size:
                continue
            if packet.stream == video:
                if count % 128 == 0:
                    _interrupt()
                t = float(packet.pts * packet.time_base)
                start = t if start is None else min(start, t)
                end = t if end is None else max(end, t)
                count += 1
            elif sound and packet.stream == audio:
                if audio_start is None:
                    audio_start = float(packet.pts * packet.time_base)
                digest.update(packet.size.to_bytes(8, 'big'))
                digest.update(bytes(packet))
        if count != expected or not count or abs(end - start - (count - 1) / fps) > .002:
            raise ValueError(f'Film frame count or duration changed ({count} vs {expected} frames).')
        if sound and audio_start is None:
            raise ValueError('Empty soundtrack.')
        return dict(width=width, height=height, codec=video.codec_context.name,
                    start=start, offset=audio_start - start if sound else None,
                    audio=digest.hexdigest())


def _check_audio_clock(source, candidate, source_start, candidate_start):
    """Stream corresponding packets to check relative timing and codec trim.

    Matching compressed bytes and the first packet offset alone do not prove
    that the remux kept each packet on its original A/V clock.
    """
    import av
    from itertools import zip_longest
    from .video_source import _interrupt

    def packets(movie, audio, start, exact_aac):
        for index, packet in enumerate(movie.demux(audio)):
            if index % 128 == 0:
                _interrupt()
            if not packet.size:
                continue
            if packet.pts is None or packet.time_base is None:
                raise ValueError('Audio packet has no timestamp.')
            tb = packet.time_base
            # Codec delay, pre-skip and discard padding affect decoded samples
            # but are not part of the compressed packet bytes.
            trim = tuple(bytes(memoryview(data)) for data in packet.iter_sidedata()
                         if data.data_type == 'skip_samples')
            duration = packet.duration
            # MP4 can constrain the effective last packet with the track
            # end. Do not reject differences in unused encoder padding.
            if (exact_aac and duration is not None and tb == audio.time_base
                    and audio.start_time is not None and audio.duration is not None):
                remaining = audio.start_time + audio.duration - packet.pts
                duration = min(duration, max(remaining, 0))
            yield (float(packet.pts * tb) - start,
                   None if packet.dts is None else float(packet.dts * tb) - start,
                   None if duration is None else float(duration * tb),
                   trim)

    with av.open(str(source)) as original, av.open(str(candidate)) as result:
        a, b = original.streams.audio[0], result.streams.audio[0]
        def signature(stream):
            ctx = stream.codec_context
            return (ctx.name, ctx.sample_rate, ctx.layout.name, ctx.extradata)
        if signature(a) != signature(b):
            raise ValueError('Audio codec parameters changed. Original export retained.')
        # Some PyAV builds omit the final AAC skip_samples side data.
        # With sample-accurate clocks, do not allow remuxing to change
        # the effective duration even by one sample. Keep the original
        # tolerance for the A/V origin and coarser clocks such as MKV.
        exact_aac = (a.codec_context.name == 'aac' and a.time_base is not None
                     and a.time_base == b.time_base and a.time_base * a.codec_context.sample_rate == 1)
        for left, right in zip_longest(packets(original, a, source_start, exact_aac),
                                       packets(result, b, candidate_start, exact_aac)):
            if left is None or right is None:
                raise ValueError('Audio packet count changed. Original export retained.')
            for x, y in zip(left[:3], right[:3]):
                if (x is None) != (y is None) or (x is not None and abs(x - y) > .002):
                    raise ValueError('Audio packet timing changed. Original export retained.')
            if exact_aac and left[2] != right[2]:
                raise ValueError('AAC sample duration changed. Original export retained.')
            if left[3] != right[3]:
                raise ValueError('Audio packet trim changed. Original export retained.')


def _alternate_ffmpeg(primary):
    """A newer bundled FFmpeg may retain codec trimming lost by PATH FFmpeg."""
    from .export.ffmpeg import _check
    try:
        from imageio_ffmpeg._utils import _get_bin_dir, FNAME_PER_PLATFORM, get_platform
        name = FNAME_PER_PLATFORM.get(get_platform())
        if not name:
            return None
        candidate = Path(_get_bin_dir()) / name
        if candidate.resolve() == Path(primary).resolve():
            return None
        stat = candidate.stat()
        if _check(str(candidate), stat.st_mtime_ns, stat.st_size):
            return str(candidate)
    except (ImportError, RuntimeError, OSError):
        pass
    return None


def finish(plan, result, vae, audio_vae, status):
    if plan is None or result.get('kind') != 'export':
        return result
    from . import project, storage
    from .export.ffmpeg import resolve_ffmpeg
    from .video_source import _command, _interrupt
    import nodes
    from comfy_api.latest import InputImpl

    begin = time.perf_counter()
    run, dit, args = plan
    root = storage.output_root()
    dest = storage.project_subdir(project.project_dir(result['project']), 'exports')
    source = Path(result['export_file'])
    if (not dest.is_relative_to(root) or dest.is_symlink() or source.is_symlink()
            or source.resolve(strict=True).parent != dest or not source.is_file()
            or source.suffix not in ('.mp4', '.mkv', '.webm')):
        raise ValueError('Expected a completed LongForge export inside the current project.')
    # AV1/VP9 WebM cannot contain the H.264/HEVC video produced by the plugin.
    suffix = '.mp4' if source.suffix == '.mp4' else '.mkv'
    final = dest / (source.stem + '.upscaled' + suffix)
    frames = result['qa']['output_frames']
    fps = result['qa']['fps']
    status('Checking film for H3 upscale', None)
    original = _inspect(source, frames, fps)
    frames, fps = _timing(frames, fps, args)
    if args['megapixels'] * 1024**2 <= original['width'] * original['height']:
        raise ValueError('Film target MP must exceed the exported resolution including any prior upscaling.')
    with TemporaryDirectory(prefix='lf_up_', dir=dest) as folder:
        stage = Path(folder)
        status('Loading H3 film upscaler', None)
        _interrupt()
        model = nodes.UNETLoader().load_unet(dit, 'default')[0]
        status('Upscaling film · ' + args['method'], None)
        try:
            response = run(video=InputImpl.VideoFromFile(str(source)), model=model,
                           vae=vae, audio_vae=audio_vae,
                           filename_prefix=(stage / 'picture').relative_to(root).as_posix(), **args)
        finally:
            del model
        _interrupt()
        if not isinstance(response, dict) or len(response.get('result') or ()) != 3:
            raise ValueError('Unexpected H3 Video Upsampler response.')
        _, raw, note = response['result']
        picture = Path(raw)
        if picture.is_symlink() or picture.resolve(strict=True).parent != stage or not picture.is_file():
            raise ValueError('H3 Video Upsampler did not return the staged video.')
        status('Preserving the original soundtrack', None)
        changed = _inspect(picture, frames, fps, sound=False)
        if any(changed[k] <= original[k] for k in ('width', 'height')):
            raise ValueError('Upscale target is too small after rounding. Increase Film target MP.')
        candidate = stage / final.name
        primary = resolve_ffmpeg()
        cmd = [primary, '-nostdin', '-v', 'error', '-n', '-copyts',
               '-itsoffset', f"{original['start'] - changed['start']:.9f}", '-i', str(picture),
               '-i', str(source), '-map', '0:v:0', '-map', '1:a:0', '-c', 'copy',
               '-map_metadata', '1', '-avoid_negative_ts', 'disabled']
        if suffix == '.mp4':
            cmd += ['-movflags', '+faststart+use_metadata_tags']
            if changed['codec'] == 'hevc':
                cmd += ['-tag:v', 'hvc1']
        def validate():
            checked = _inspect(candidate, frames, fps)
            if checked['audio'] != original['audio'] or abs(checked['offset'] - original['offset']) > .002:
                raise ValueError('Audio packet or A/V offset mismatch. Original export retained.')
            _check_audio_clock(source, candidate, original['start'], checked['start'])
            return checked

        _command(cmd + [str(candidate)], stage / 'remux.log')
        try:
            check = validate()
        except ValueError:
            # FFmpeg 7 can round off the AAC end-trim when reading an MP4.
            # Never publish even a slightly altered trim; retry using the bundled
            # binary (if distinct), then enforce the same validation.
            alternate = _alternate_ffmpeg(primary)
            if alternate is None:
                raise
            candidate.unlink()
            status('Retrying soundtrack remux with bundled FFmpeg', None)
            _command([alternate, *cmd[1:], str(candidate)], stage / 'remux-bundled.log')
            check = validate()
        _interrupt()
        storage.publish_once(candidate, final)
    info = dict(method=args['method'], path=str(final), fps=fps, frames=frames,
                width=check['width'], height=check['height'], audio='stream copy',
                seconds=round(time.perf_counter() - begin, 2), backend_report=str(note))
    message = f"H3 · {check['width']}×{check['height']} · {fps} FPS · audio copied · {final.name}"
    updated = dict(result, upscaled_file=str(final), original_export_file=str(source),
                   export_file=str(final), film_upscale=info, summary=result['summary'] + ' · ' + message)
    if suffix == '.mp4' and check['codec'] == 'h264':
        updated['preview'] = str(final)
    else:
        updated['summary'] += ' · preview shows the original'
    return updated
