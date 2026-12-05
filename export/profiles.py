"""Validated export profiles, tested hardware choice, browser playback copy."""
import subprocess
import math
from pathlib import Path

SOFTWARE = {'H264': 'libx264', 'HEVC': 'libx265', 'AV1': 'libsvtav1', 'VP9': 'libvpx-vp9'}
HARDWARE = {'NVENC': {'H264': 'h264_nvenc', 'HEVC': 'hevc_nvenc', 'AV1': 'av1_nvenc'},
            'QSV': {'H264': 'h264_qsv', 'HEVC': 'hevc_qsv', 'AV1': 'av1_qsv', 'VP9': 'vp9_qsv'},
            'AMF': {'H264': 'h264_amf', 'HEVC': 'hevc_amf', 'AV1': 'av1_amf'}}

def normalize(settings=None):
    s = dict(container='MP4', codec='H264', encoder='CPU', bit_depth='8',
             interpolation_factor=1, browser_preview=True,
             loop_mode='OFF', loop_seconds=1.0, loop_audio='CROSSFADE',
             color_drift='OFF', color_strength=0.5, color_reference_scene=1)
    s.update(settings or {})
    if s['container'] not in ('MP4', 'MKV', 'WEBM') or s['codec'] not in SOFTWARE or s['encoder'] not in ('CPU', 'AUTO', *HARDWARE):
        raise ValueError('Unsupported export format or encoder')
    if str(s['bit_depth']) not in ('8', '10'):
        raise ValueError('Export bit depth must be 8 or 10')
    s['bit_depth'] = str(s['bit_depth'])
    if s['container'] == 'WEBM' and s['codec'] not in ('AV1', 'VP9'):
        raise ValueError('WebM needs AV1 or VP9; use MP4/MKV for H264/HEVC')
    if s['codec'] == 'H264' and s['bit_depth'] == '10':
        raise ValueError('Use HEVC, AV1 or VP9 for 10-bit export')
    if isinstance(s['interpolation_factor'], str) and s['interpolation_factor'].strip().isdigit():
        s['interpolation_factor'] = int(s['interpolation_factor'].strip())
    if type(s['interpolation_factor']) is not int or s['interpolation_factor'] not in (1, 2, 4):
        raise ValueError('Interpolation factor must be 1, 2 or 4')
    if type(s['browser_preview']) is not bool:
        raise ValueError('Browser preview must be enabled or disabled')
    if s['loop_mode'] not in ('OFF', 'CROSSFADE', 'BEST MATCH', 'PING-PONG') or s['loop_audio'] not in ('CROSSFADE', 'MUTE'):
        raise ValueError('Invalid loop mode or loop audio setting')
    if (type(s['loop_seconds']) not in (int, float) or not math.isfinite(s['loop_seconds'])
            or not 0.1 <= s['loop_seconds'] <= 5.0):
        raise ValueError('Loop transition must be 0.1–5 seconds')
    if s['color_drift'] not in ('OFF', 'BRIGHTNESS', 'COLOR'):
        raise ValueError('Color drift must be OFF, BRIGHTNESS or COLOR')
    if (type(s['color_strength']) not in (int, float) or not math.isfinite(s['color_strength'])
            or not 0.0 <= s['color_strength'] <= 1.0):
        raise ValueError('Color drift strength must be 0–1')
    s['color_strength'] = float(s['color_strength'])
    if type(s['color_reference_scene']) is not int or not 1 <= s['color_reference_scene'] <= 9999:
        raise ValueError('Color reference scene must be a scene number from 1')
    return s

def video_options(encoder, s, preset, quality):
    hardware = encoder not in SOFTWARE.values()
    pixel = 'yuv420p10le' if s['bit_depth'] == '10' else 'yuv420p'
    if hardware and s['bit_depth'] == '10': pixel = 'p010le'
    options = ['-c:v', encoder, '-pix_fmt', pixel]
    if encoder in ('libx264', 'libx265'):
        options += ['-preset', preset, '-crf', str(quality)]
        if encoder == 'libx265': options += ['-x265-params', 'log-level=error']
    elif encoder == 'libsvtav1': options += ['-preset', '8', '-crf', str(quality)]
    elif encoder == 'libvpx-vp9': options += ['-crf', str(quality), '-b:v', '0', '-row-mt', '1']
    elif encoder.endswith('_nvenc'): options += ['-preset', 'p4', '-rc', 'vbr', '-cq', str(quality), '-b:v', '0']
    elif encoder.endswith('_qsv'): options += ['-global_quality', str(quality)]
    elif encoder.endswith('_amf'): options += ['-rc', 'cqp', '-qp_i', str(quality), '-qp_p', str(quality)]
    return options

def select_encoder(ffmpeg, settings, preset='medium', quality=18):
    """Try a tiny real encode before decoding the film; compiled != usable GPU."""
    s = normalize(settings)
    preferred = s['encoder']
    families = list(HARDWARE) if preferred == 'AUTO' else [preferred]
    names = [HARDWARE.get(f, {}).get(s['codec']) for f in families]
    if preferred in ('CPU', 'AUTO'): names.append(SOFTWARE[s['codec']])
    errors = []
    for name in filter(None, names):
        try:
            command = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin', '-filter_threads', '1', '-f', 'lavfi',
                       # Hardware encoders reject tiny frames (NVENC has a minimum
                       # size); probe a size every listed encoder accepts.
                       '-i', 'color=size=256x256:rate=24', '-frames:v', '1']
            # A one-frame availability probe must not reserve the host's full
            # CPU thread pool alongside ComfyUI. Final encoding is unaffected.
            result = subprocess.run(command + video_options(name, s, preset, quality) + ['-threads', '1', '-f', 'null', '-'],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=20)
            if result.returncode == 0:
                return name, {'requested': preferred, 'selected': name, 'fallback': bool(errors)}
            reason = result.stderr.decode(errors='replace').strip()[-400:] if isinstance(result.stderr, bytes) else str(result.stderr or '')[-400:]
            errors.append(f'{name} (exit {result.returncode}: {reason})')
        except subprocess.TimeoutExpired:
            errors.append(f'{name} (probe timed out after 20s)')
        except OSError as error:
            errors.append(f'{name} ({error})')
    raise RuntimeError('No usable encoder for this profile. Select CPU with H264/MP4, or install an FFmpeg build supporting the requested codec. Tried: ' + ', '.join(errors or [preferred]))

def command(ffmpeg, width, height, frames, sr, channels, audio, output, preset, quality,
            settings, encoder, metadata=None, *, fps=None, hdr_transfer=None, wide_rgb=False):
    s = normalize(settings)
    fps = fps if fps is not None else 24 * s['interpolation_factor']
    if hdr_transfer and (hdr_transfer not in ('arib-std-b67', 'smpte2084') or s['bit_depth'] != '10' or not wide_rgb):
        raise ValueError('HDR encoding requires a supported transfer and a wide RGB source.')
    out = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo',
           '-pix_fmt', 'rgb48le' if wide_rgb else 'rgb24',
           '-s:v', f'{width}x{height}', '-r', str(fps), '-i', 'pipe:0', '-f', 'f32le', '-ar', str(sr),
           '-ac', str(channels), '-i', str(audio)]
    if metadata:
        out += ['-f', 'ffmetadata', '-i', str(metadata), '-map_metadata', '2']
    else: out += ['-map_metadata', '-1']
    out += ['-map', '0:v:0', '-map', '1:a:0']
    if hdr_transfer:
        # NVIDIA outputs already transfer-encoded R'G'B'. Convert only the
        # matrix/range; applying another transfer function would damage HDR.
        out += ['-vf', 'scale=out_color_matrix=bt2020:out_range=tv',
                '-color_primaries', 'bt2020', '-color_trc', hdr_transfer,
                '-colorspace', 'bt2020nc', '-color_range', 'tv']
    codec_options = video_options(encoder, s, preset, quality)
    if hdr_transfer and encoder == 'libx265':
        # Some FFmpeg/libx265 builds do not propagate the generic colour flags
        # into HEVC VUI. Keep the bitstream and container on the same HDR clock.
        index = codec_options.index('-x265-params') + 1
        codec_options[index] += f':colorprim=bt2020:transfer={hdr_transfer}:colormatrix=bt2020nc:range=limited'
    out += codec_options
    out += ['-c:a', 'libopus' if s['container'] == 'WEBM' else 'aac', '-b:a', '192k', '-t', f'{frames / fps:.9f}']
    if s['container'] == 'MP4':
        out += ['-movflags', '+faststart' + ('+use_metadata_tags' if metadata else '')]
        if s['codec'] == 'HEVC': out += ['-tag:v', 'hvc1']
    return out + [str(output)]

def compatible_preview(ffmpeg, source, target, frames, fps):
    from ..video_source import _command
    _command([ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', '-i', str(source),
              '-map', '0:v:0', '-map', '0:a:0?', '-vf', f'setpts=N/({fps}*TB)', '-af', 'asetpts=PTS-STARTPTS',
              # Audio keeps its sample-rate timebase. A video frame cap can
              # stop muxing before the final AAC packet; bound duration with -t.
              # An explicit CFR clock also gives the final packet its duration.
              # FFmpeg 7.1 passthrough can write a zero-duration last packet
              # from Matroska, causing MP4's edit list to hide that frame.
              '-fps_mode', 'cfr', '-r', str(fps), '-enc_time_base:v', f'1:{fps}', '-t', f'{frames/fps:.9f}',
              '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '22',
              '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k', '-map_metadata', '-1',
              '-movflags', '+faststart', str(target)], Path(target).with_suffix('.log'))
