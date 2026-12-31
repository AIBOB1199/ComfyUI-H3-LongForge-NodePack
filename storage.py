"""Immutable single-file takes. Reads/import/schema never create directories.

A take and its metadata are one safetensors file, published atomically
from a closed staging file. There is no shared mutable take index and no lease.
Concurrent saves use different IDs; project.json is also published only once.
"""
from __future__ import annotations
import collections
import contextlib
import hashlib
import threading
import json
import os
import re
import tempfile
import time
import uuid
from pathlib import Path

import torch
from safetensors import safe_open, SafetensorError
from safetensors.torch import save_file
import comfy.nested_tensor
import folder_paths
from .core.timeline import LATENT_TIMELINE_KEY, latent_timeline, audio_latent_boundary
from .runtime.direct_core import _extract_h3_av_streams, pixel_frames_for_video_steps
from .core.audio_transition import TRANSITION_KEY, validate_transition

SCHEMA = "longforge.native.take.v1"
PARENT_KEY = "longforge_native_parent"
CONTEXT_KEY = "longforge_native_context"
PRESERVE_KEY = "longforge_native_preserve_audio"
DELIVERY_VIDEO_KEY = "longforge_delivery_video"
BEFORE_DIR = "befores"
BEFORE_METHODS = ("PROTECTED", "GUIDE", "LAST FRAME")


def validate_before(value, timeline, context=0, parent=None):
    """Contract of a scene generated before Scene 1 (7.7 Before N).

    A Before take has no parent and no head context. Its hidden overlap is its
    *ending*: the first ``overlap_frames`` of the scene after it (``anchor``).
    The window starts at frame 0, 1 or 2 so the ending lies on the same 40 Hz
    phase as the anchor frames it copies.
    """
    if not isinstance(value, dict) or type(value.get('schema')) is not int or value['schema'] != 1:
        raise ValueError('Invalid Before scene metadata')
    index = value.get('index')
    if type(index) is not int or index < 1:
        raise ValueError('Invalid Before scene number')
    anchor = value.get('anchor')
    if (not isinstance(anchor, dict) or not isinstance(anchor.get('file'), str) or not anchor['file']
            or not isinstance(anchor.get('sha256'), str) or not re.fullmatch('[0-9a-f]{64}', anchor['sha256'])):
        raise ValueError('Invalid Before scene anchor')
    kind = value.get('anchor_kind')
    if kind not in ('scene', 'before') or (kind == 'before') != (index > 1):
        raise ValueError('Before scene anchor kind disagrees with its number')
    overlap = value.get('overlap_frames')
    if type(overlap) is not int or overlap < 5 or (overlap - 5) % 17 or overlap >= timeline.frames:
        raise ValueError('Before scene overlap must follow 5 + 17*k and be shorter than the window')
    anchor_frame = value.get('anchor_frame')
    if type(anchor_frame) is not int or anchor_frame < 0:
        raise ValueError('Invalid Before scene anchor frame')
    trim = value.get('trim_in_frame', 0)
    if type(trim) is not int or trim < 0:
        raise ValueError('Invalid Before scene trim position')
    if value.get('source') not in ('latent', 'encoded') or value.get('method') not in BEFORE_METHODS:
        raise ValueError('Invalid Before scene overlap source or method')
    mode, soft = value.get('audio_continuity'), value.get('soft_steps')
    if mode not in ('HARD', 'SOFT', 'OFF') or type(soft) is not int or soft != (soft if mode == 'SOFT' else 0) \
            or (mode == 'SOFT' and soft not in (4, 8)):
        raise ValueError('Invalid Before scene audio continuity')
    if parent or int(context) or timeline.continuation_depth or not 0 <= timeline.start_frame <= 2:
        raise ValueError('A Before scene has no parent or head context and starts at frame 0, 1 or 2')
    tail_start = timeline.end_frame - overlap
    if (tail_start - anchor_frame) % 3:
        raise ValueError('Before scene ending is not on the 40 Hz phase of its anchor')
    if mode == 'SOFT' and soft >= audio_latent_boundary(timeline.end_frame) - audio_latent_boundary(tail_start):
        raise ValueError('Soft Before audio must leave a hard protected core')
    return value


class DamagedTakeError(ValueError):
    """A take file exists but its safetensors header/body cannot be read."""


@contextlib.contextmanager
def open_take(path):
    """safe_open with a clear, catchable error for damaged scene files."""
    try:
        handle_context = safe_open(path, framework="pt", device="cpu")
        handle = handle_context.__enter__()
    except (SafetensorError, OSError, RuntimeError) as exc:
        raise DamagedTakeError(
            f"Saved scene file is damaged or incomplete: {Path(path).name}. "
            "It was not changed. Restore it from a backup, or recover another saved chain."
        ) from exc
    try:
        yield handle
    except SafetensorError as exc:
        raise DamagedTakeError(f"Saved scene file is damaged: {Path(path).name}") from exc
    finally:
        handle_context.__exit__(None, None, None)


def _take_metadata(handle):
    try:
        meta = json.loads((handle.metadata() or {}).get("longforge", "{}"))
    except (ValueError, RecursionError) as exc:
        raise DamagedTakeError("Saved scene metadata is not valid JSON") from exc
    if not isinstance(meta, dict):
        raise DamagedTakeError("Saved scene metadata must be an object")
    return meta


def _validate_take_header(handle, meta, path):
    """Validate navigation and tensor geometry without allocating tensor bodies."""
    from .core.timeline import H3Timeline
    from .runtime.last_frame import is_last_frame
    try:
        if meta.get('schema') != SCHEMA:
            raise ValueError('Unsupported scene format; expected longforge.native.take.v1')
        value = meta.get('timeline')
        if not isinstance(value, dict):
            raise ValueError('Missing take timeline')
        for key in ('start_frame', 'end_frame', 'continuation_depth'):
            if type(value.get(key, 0 if key == 'continuation_depth' else None)) is not int:
                raise ValueError(f'Invalid timeline {key}')
        timeline = H3Timeline.from_dict(value)
        context = meta.get('context_frames', 0)
        if type(context) is not int or context < 0 or context >= timeline.frames:
            raise ValueError('Invalid context_frames')
        if context and (context < 5 or (context - 5) % 17):
            raise ValueError('Context must follow H3 temporal grid 5 + 17*k')
        parent = meta.get('parent')
        if parent is not None and not (isinstance(parent, str) and parent or
                isinstance(parent, dict) and isinstance(parent.get('file'), str) and parent['file']):
            raise ValueError('Invalid saved parent reference')
        if isinstance(parent, dict) and parent.get('sha256') is not None and not (
                isinstance(parent['sha256'], str) and re.fullmatch('[0-9a-f]{64}', parent['sha256'])):
            raise ValueError('Invalid parent checksum')
        if parent and (context == 0 or timeline.continuation_depth < 1):
            raise ValueError('Continuation parent needs context and a positive depth')
        if meta.get('before') is not None:
            validate_before(meta['before'], timeline, context, parent)
        elif not parent and (context or timeline.start_frame or timeline.continuation_depth):
            raise ValueError('Root take must start at frame zero without continuation context')
        for key in ('provenance', 'delivery'):
            if meta.get(key) is not None and not isinstance(meta[key], dict):
                raise ValueError(f'Invalid {key} metadata')
        provenance = meta.get('provenance') or {}
        for key in ('video', 'sampling', 'hq', 'source_import', 'diagnostics', 'scene_refmods', 'refmod_settings'):
            if provenance.get(key) is not None and not isinstance(provenance[key], dict):
                raise ValueError(f'Invalid provenance {key}')
        if provenance.get('prompt') is not None and not isinstance(provenance['prompt'], str):
            raise ValueError('Invalid saved prompt')
        padding = (provenance.get('source_import') or {}).get('leading_pad_frames', 0)
        if type(padding) is not int or not 0 <= padding < timeline.frames:
            raise ValueError('Invalid imported source padding')
        if type(meta.get('preserve_audio', True)) is not bool:
            raise ValueError('Invalid preserve_audio flag')
        keys = set(handle.keys())
        if not {'video', 'audio'}.issubset(keys) or keys - {'video', 'audio', 'delivery_video', 'locked_pcm'}:
            raise ValueError('Take must contain base video/audio and optional HQ delivery video')
        shapes = {key: tuple(handle.get_slice(key).get_shape()) for key in keys}
        mode = meta.get('source_sound')
        if mode not in (None, 'lock', 'bgm') or ('locked_pcm' in keys) != (mode is not None):
            raise ValueError('Missing or inconsistent saved soundtrack')
        if mode and (shapes['locked_pcm'] != (1, 2, (timeline.frames-context)*2000)
                     or handle.get_slice('locked_pcm').get_dtype() != 'F32'):
            raise ValueError('Invalid saved soundtrack length or type')
        video, audio = shapes['video'], shapes['audio']
        if len(video) != 5 or video[0] != 1 or video[1] != 24 or min(video) < 1:
            raise ValueError('Invalid base video shape')
        if pixel_frames_for_video_steps(video[2]) != timeline.frames:
            raise ValueError('Video duration differs from its timeline')
        expected = audio_latent_boundary(timeline.end_frame) - audio_latent_boundary(timeline.start_frame)
        if audio != (1, 32, 2, expected):
            raise ValueError('Audio geometry differs from its timeline')
        for key in keys:
            if handle.get_slice(key).get_dtype() not in ('F16', 'BF16', 'F32', 'F64'):
                raise ValueError(f'{key} must be floating point')
        delivery = meta.get('delivery') or {}
        if type(delivery.get('enabled', False)) is not bool:
            raise ValueError('Invalid HQ enabled flag')
        if delivery.get('enabled') and 'delivery_video' not in keys:
            raise ValueError('HQ metadata exists but delivery_video is missing')
        if 'delivery_video' in keys:
            hq = shapes['delivery_video']
            if len(hq) != 5 or hq[:3] != video[:3] or any(hq[i] < video[i] for i in (3, 4)):
                raise ValueError('HQ video geometry differs from its base')
        validate_transition(meta.get('audio_transition'), timeline.start_frame, context,
                            meta.get('preserve_audio', True))
        is_last_frame(meta)
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise DamagedTakeError(f'Saved scene metadata is damaged: {Path(path).name}: {exc}') from exc


def output_root():
    return Path(folder_paths.get_output_directory()).resolve()


def store_root():
    return output_root() / "longforge_native"


def temp_root():
    return Path(folder_paths.get_temp_directory()).resolve()


def media_reference(path):
    path = Path(path).resolve()
    for kind, root in [('temp', temp_root()), ('output', output_root())]:
        if path.is_relative_to(root):
            return {'type': kind, 'file': path.relative_to(root).as_posix()}
    raise ValueError('Preview/export must be inside the ComfyUI temp or output directory')


def media_path(reference):
    if not reference:
        return None
    if isinstance(reference, str):  # RC2 stored an output-relative string.
        reference = {'type': 'output', 'file': reference}
    kind = reference.get('type')
    if kind not in ('temp', 'output'):
        raise ValueError('Unknown saved preview location')
    root = temp_root() if kind == 'temp' else output_root()
    path = (root / reference['file']).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Preview path escapes its ComfyUI directory')
    return str(path) if path.is_file() else None


def choices():
    root = store_root()
    return ["SELECT A SAVED TAKE"] + sorted(
        (p.relative_to(output_root()).as_posix() for p in root.glob("*/takes/*.safetensors")), reverse=True
    ) if root.is_dir() else ["SELECT A SAVED TAKE"]


def resolve_file(file):
    if isinstance(file, dict):
        file = file.get('file')
    path = Path(str(file))
    if not path.is_absolute():
        path = output_root() / path
    path = path.resolve()
    if not path.is_relative_to(output_root()):
        raise ValueError("Take must be inside ComfyUI/output; external paths are not accepted")
    if not path.is_file():
        raise FileNotFoundError(f"Saved scene file is missing: {path}. Restore that file or open an existing project.")
    return path


_DIGEST_CACHE = collections.OrderedDict()
_DIGEST_LOCK = threading.Lock()
_DIGEST_LIMIT = 4096
_FRESH = threading.local()


def _digest_key(path):
    """Identity of one immutable file version: path, inode and size/time stamps."""
    st = os.stat(path)
    return (os.path.normcase(os.path.abspath(path)), st.st_dev, st.st_ino, st.st_size,
            st.st_mtime_ns, getattr(st, "st_ctime_ns", 0))


@contextlib.contextmanager
def fresh_digests():
    """Re-read every file inside this scope (destructive operations, export, recovery)."""
    _FRESH.depth = getattr(_FRESH, "depth", 0) + 1
    try:
        yield
    finally:
        _FRESH.depth -= 1


def digest(path):
    """SHA-256 of a file. Takes are published once and never rewritten, so a
    result is reused while the file's inode, size and timestamps are unchanged.
    6.5 re-read every take of the film on every GENERATE NEXT (N+3 full reads
    per scene). fresh_digests() forces a full read.
    """
    key = None
    try:
        key = _digest_key(path)
    except OSError:
        pass
    if key is not None and not getattr(_FRESH, "depth", 0):
        with _DIGEST_LOCK:
            cached = _DIGEST_CACHE.get(key)
            if cached is not None:
                _DIGEST_CACHE.move_to_end(key)
                return cached
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            sha.update(block)
    value = sha.hexdigest()
    try:
        unchanged = key is not None and _digest_key(path) == key
    except OSError:
        unchanged = False
    if unchanged:
        with _DIGEST_LOCK:
            _DIGEST_CACHE[key] = value
            _DIGEST_CACHE.move_to_end(key)
            while len(_DIGEST_CACHE) > _DIGEST_LIMIT:
                _DIGEST_CACHE.popitem(last=False)
    return value


def project_subdir(project, name):
    """Resolve a generated-media folder before any write can follow a symlink."""
    root = Path(project).resolve()
    path = (root / name).resolve()
    if path.parent != root:
        raise ValueError(f'Project {name} folder escapes its project directory')
    return path


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def publish_once(source, target):
    """Closed-file publication without replacing a reader's immutable file.

    Windows rename fails if the destination exists and supports exFAT.
    POSIX rename replaces files, so use a same-filesystem hard link there,
    falling back to exclusive target creation if hard links are unsupported.
    """
    if os.name == 'nt':
        os.rename(source, target)
    else:
        try:
            os.link(source, target)
        except FileExistsError:
            raise
        except OSError:
            fd = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            os.close(fd)
            try:
                os.replace(source, target)
            except BaseException:
                try:
                    os.unlink(target)
                except OSError:
                    pass
                raise


def read_take(reference, streams=("video", "audio")):
    ref = {"file": reference} if isinstance(reference, str) else dict(reference)
    path = resolve_file(ref["file"])
    sha = digest(path)
    if ref.get("sha256") and ref["sha256"] != sha:
        raise ValueError(f"Take checksum mismatch: {path.name}")
    # clone releases mmap storage on Windows; no safe_open-backed tensor escapes.
    with open_take(path) as f:
        meta = _take_metadata(f)
        _validate_take_header(f, meta, path)
        if meta.get("schema") != SCHEMA:
            raise ValueError("Unsupported scene format. LongForge reads longforge.native.take.v1; other legacy project formats require separate conversion.")
        keys = set(f.keys())
        if not {"video", "audio"}.issubset(keys) or keys - {"video", "audio", "delivery_video", "locked_pcm"}:
            raise ValueError("Take must contain base video/audio and may contain one HQ delivery video")
        missing = set(streams) - keys
        if missing:
            raise ValueError(f"Take does not contain requested stream(s): {', '.join(sorted(missing))}")
        tensors = {key: f.get_tensor(key).clone() for key in streams}
        if any(not bool(torch.isfinite(tensor).all()) for tensor in tensors.values()):
            raise DamagedTakeError(f'Saved scene contains NaN or infinity: {path.name}')
    if not isinstance(meta.get("timeline"), dict):
        raise ValueError("Missing take timeline")
    validate_transition(meta.get("audio_transition"), meta["timeline"]["start_frame"],
                        int(meta.get("context_frames", 0)), meta.get("preserve_audio", True))
    from .runtime.last_frame import is_last_frame
    is_last_frame(meta)
    ref = {"file": path.relative_to(output_root()).as_posix(), "sha256": sha}
    return tensors, meta, ref


def read_take_header(reference):
    """Read scene-navigation metadata without loading or hashing tensor bodies.

    Sampling and export still use read_take(), which verifies the complete take.
    """
    ref = {"file": reference} if isinstance(reference, str) else dict(reference)
    path = resolve_file(ref["file"])
    with open_take(path) as handle:
        meta = _take_metadata(handle)
        _validate_take_header(handle, meta, path)
    validate_transition(meta.get("audio_transition"), meta["timeline"]["start_frame"],
                        int(meta.get("context_frames", 0)), meta.get("preserve_audio", True))
    from .runtime.last_frame import is_last_frame
    is_last_frame(meta)
    return meta


def load_latent(reference):
    tensors, meta, ref = read_take(reference)
    latent = {"samples": comfy.nested_tensor.NestedTensor((tensors["video"], tensors["audio"])),
              LATENT_TIMELINE_KEY: meta["timeline"]}
    validate_latent(latent)
    return latent, meta, ref


def load_output_latent(reference):
    """Load delivery video when present while retaining the untouched base audio."""
    header = read_take_header(reference)
    stream = "delivery_video" if (header.get("delivery") or {}).get("enabled") else "video"
    tensors, meta, ref = read_take(reference, streams=(stream, "audio"))
    latent = {"samples": comfy.nested_tensor.NestedTensor((tensors[stream], tensors["audio"])),
              LATENT_TIMELINE_KEY: meta["timeline"]}
    validate_latent(latent)
    return latent, meta, ref


def read_output_video(reference):
    header = read_take_header(reference)
    stream = "delivery_video" if (header.get("delivery") or {}).get("enabled") else "video"
    tensors, _, _ = read_take(reference, streams=(stream,))
    return tensors[stream]


def decode_source_reference(reference, verify=False):
    """Retain the original ViT3D decode context for a shortened scene.

    The generated AV streams stay phase-safe and short. Display decoding uses
    the immutable original window and trims its RGB result afterwards: temporal
    attention/padding must not change the frame selected in the old preview.
    """
    from .seam_continuation import METHOD, DROP_FRAMES
    ref, seen = reference, set()
    while True:
        file = ref.get('file') if isinstance(ref, dict) else ref
        path = resolve_file(file)
        if str(path) in seen:
            raise ValueError('Cyclic continuation decode source. Use Saved chains to restore the original film.')
        seen.add(str(path))
        meta = read_take_header(ref)
        cut = (meta.get('provenance') or {}).get('continuation_cut')
        if not cut:
            if verify:
                _, _, ref = read_take(ref, streams=())
            return ref
        if not isinstance(cut, dict) or cut.get('method') not in ('LAST FRAME', METHOD):
            raise ValueError('Invalid continuation decode source metadata.')
        if verify:
            read_take(ref, streams=())
        source = cut.get('decode_source_take',cut.get('source_take'))
        if not isinstance(source, dict) or not source.get('sha256') or resolve_file(source.get('file')).parent != path.parent:
            raise ValueError('The continuation decode source must belong to this project.')
        original = read_take_header(source)
        a,b = meta['timeline'],original['timeline']
        if (a['start_frame']!=b['start_frame'] or a['end_frame']>b['end_frame']
                or (cut['method'] == METHOD and (source != cut.get('source_take')
                                                or b['end_frame'] - a['end_frame'] != DROP_FRAMES))
                or a['continuation_depth']!=b['continuation_depth']
                or meta.get('parent')!=original.get('parent')
                or meta.get('context_frames',0)!=original.get('context_frames',0)
                or bool((meta.get('delivery') or {}).get('enabled'))!=bool((original.get('delivery') or {}).get('enabled'))):
            raise ValueError('The continuation decode source disagrees with the shortened scene.')
        ref=source


def read_decode_video(reference, base=False):
    ref=decode_source_reference(reference)
    if base:
        tensors,_,_=read_take(ref,streams=('video',))
        return tensors['video']
    return read_output_video(ref)


def verify_decode_sources(takes):
    for ref,meta in takes:
        if (meta.get('provenance') or {}).get('continuation_cut'):
            decode_source_reference(ref,verify=True)


def _grid_frames(frames):
    frames = int(frames)
    if frames < 5:
        return 5
    extra = frames - 5
    return 5 + 17 * ((extra + 16) // 17)


def load_latent_tail(reference, video_frames, audio_frames=0, *, drop_frames=0):
    """Load only the continuation tail instead of the whole previous take."""
    from .runtime.direct_core import video_steps_for_pixel_frames, audio_steps_for_window

    header = read_take_header(reference)
    timeline = header["timeline"]
    end_frame = int(timeline["end_frame"]) - drop_frames
    available = end_frame - int(timeline["start_frame"])
    need_video = _grid_frames(max(int(video_frames), 5))
    need_span = _grid_frames(max(need_video, int(audio_frames or 0), 5))
    if need_span > available:
        need_span = available
        if need_span < int(video_frames):
            raise ValueError(
                f"source_latent covers only {available} frames; cannot copy a {video_frames}-frame context"
            )
    if need_span == available and not drop_frames:
        return load_latent(reference)

    ref = {"file": reference} if isinstance(reference, str) else dict(reference)
    path = resolve_file(ref["file"])
    sha = digest(path)
    if ref.get("sha256") and ref["sha256"] != sha:
        raise ValueError(f"Take checksum mismatch: {path.name}")
    start_frame = end_frame - need_span
    video_steps = video_steps_for_pixel_frames(need_span)
    audio_steps = audio_steps_for_window(start_frame, end_frame)
    video_skip = (drop_frames // 17) * 5
    audio_skip = audio_steps_for_window(end_frame, timeline["end_frame"]) if drop_frames else 0
    with open_take(path) as handle:
        keys = set(handle.keys())
        if not {"video", "audio"}.issubset(keys) or keys - {"video", "audio", "delivery_video", "locked_pcm"}:
            raise ValueError("Take must contain base video/audio and may contain one HQ delivery video")
        def _tail(name, time_axis, steps, skip):
            try:
                sl = handle.get_slice(name)
                shape = tuple(sl.get_shape())
                stop = shape[time_axis] - skip
                if stop < steps:
                    raise ValueError("Saved take is shorter than the requested continuation tail")
                start = stop - steps
                if time_axis == 2:
                    tensor = sl[:, :, start:stop, :, :]
                else:
                    tensor = sl[:, :, :, start:stop]
                return tensor.contiguous().clone() if hasattr(tensor, "contiguous") else tensor.clone()
            except Exception:
                full = handle.get_tensor(name)
                stop = full.shape[time_axis] - skip
                if stop < steps:
                    raise ValueError("Saved take is shorter than the requested continuation tail")
                piece = full[:, :, stop-steps:stop] if time_axis == 2 else full[..., stop-steps:stop]
                out = piece.contiguous().clone()
                del full
                return out
        video = _tail("video", 2, video_steps, video_skip)
        audio = _tail("audio", 3, audio_steps, audio_skip)
    sliced_time = {
        "schema": timeline.get("schema", 1),
        "start_frame": start_frame,
        "end_frame": end_frame,
        "fps": timeline.get("fps", 24),
        "audio_latent_fps": timeline.get("audio_latent_fps", 40),
        "continuation_depth": timeline.get("continuation_depth", 0),
    }
    latent = {"samples": comfy.nested_tensor.NestedTensor((video, audio)), LATENT_TIMELINE_KEY: sliced_time}
    validate_latent(latent)
    out_ref = {"file": path.relative_to(output_root()).as_posix(), "sha256": sha}
    return latent, dict(header, timeline=sliced_time), out_ref


def read_head_slices(reference, frame_offset, frames, delivery=False):
    """Read ``frames`` video frames (as latent steps) and their 40 Hz audio tokens.

    ``frame_offset`` is relative to the take start and must start an H3 temporal
    cycle (a multiple of 17 frames): only there do the stored latent steps form a
    standalone 5 + 17*k clip. Used by Before N to copy the beginning of the next
    scene into the ending of the scene generated before it.
    """
    from .runtime.direct_core import video_steps_for_pixel_frames
    frame_offset, frames = int(frame_offset), int(frames)
    if frame_offset < 0 or frame_offset % 17:
        raise ValueError("A latent head slice must start on a 17-frame H3 cycle")
    header = read_take_header(reference)
    timeline = header["timeline"]
    start = int(timeline["start_frame"])
    if frame_offset + frames > int(timeline["end_frame"]) - start:
        raise ValueError("The requested head slice is longer than the saved scene")
    first_step = 5 * (frame_offset // 17)
    steps = video_steps_for_pixel_frames(frames)
    first_token = audio_latent_boundary(start + frame_offset) - audio_latent_boundary(start)
    tokens = audio_latent_boundary(start + frame_offset + frames) - audio_latent_boundary(start + frame_offset)
    ref = {"file": reference} if isinstance(reference, str) else dict(reference)
    path = resolve_file(ref["file"])
    sha = digest(path)
    if ref.get("sha256") and ref["sha256"] != sha:
        raise ValueError(f"Take checksum mismatch: {path.name}")
    stream = "delivery_video" if delivery else "video"
    with open_take(path) as handle:
        if stream not in handle.keys():
            raise ValueError("The saved scene has no HQ delivery video")
        video = handle.get_slice(stream)[:, :, first_step:first_step + steps, :, :].contiguous().clone()
        audio = None if delivery else handle.get_slice("audio")[:, :, :, first_token:first_token + tokens].contiguous().clone()
    if video.shape[2] != steps or (audio is not None and audio.shape[-1] != tokens):
        raise ValueError("Saved scene is shorter than the requested head slice")
    if not bool(torch.isfinite(video).all()) or (audio is not None and not bool(torch.isfinite(audio).all())):
        raise DamagedTakeError(f"Saved scene contains NaN or infinity: {path.name}")
    return video, audio, {"file": path.relative_to(output_root()).as_posix(), "sha256": sha}


def load_output_video_tail(reference, video_frames, *, drop_frames=0):
    """Read only the high-resolution protected prefix source for the next HQ take."""
    from .runtime.direct_core import video_steps_for_pixel_frames
    header = read_take_header(reference)
    if not (header.get("delivery") or {}).get("enabled"):
        raise ValueError("Previous scene has no HQ delivery latent. Regenerate from Scene 1 with one HQ mode.")
    steps = video_steps_for_pixel_frames(int(video_frames))
    ref = {"file": reference} if isinstance(reference, str) else dict(reference)
    path = resolve_file(ref["file"])
    sha = digest(path)
    if ref.get("sha256") and ref["sha256"] != sha:
        raise ValueError(f"Take checksum mismatch: {path.name}")
    with open_take(path) as handle:
        if "delivery_video" not in handle.keys():
            raise ValueError("HQ metadata exists but delivery_video is missing")
        source = handle.get_slice("delivery_video")
        shape = tuple(source.get_shape())
        stop = shape[2] - (drop_frames // 17) * 5
        if stop < steps:
            raise ValueError("Previous HQ delivery is shorter than the protected continuation prefix")
        return source[:, :, stop-steps:stop, :, :].contiguous().clone()


def validate_latent(latent):
    video, audio = _extract_h3_av_streams(latent, "take")
    timeline = latent_timeline(latent, pixel_frames_for_video_steps(video.shape[2]))
    expected = audio_latent_boundary(timeline.end_frame) - audio_latent_boundary(timeline.start_frame)
    if audio.shape[-1] != expected:
        raise ValueError(f"Audio has {audio.shape[-1]} steps; absolute timeline requires {expected}")
    if not all(bool(torch.isfinite(x).all()) for x in (video, audio)):
        raise ValueError("Cannot save a latent containing NaN or infinity")
    return video, audio, timeline


def validate_delivery(latent, base_video):
    delivery = latent.get(DELIVERY_VIDEO_KEY)
    if delivery is None:
        return None
    if not torch.is_tensor(delivery) or delivery.ndim != 5:
        raise ValueError("HQ delivery video must be a tensor [B,24,T,H,W]")
    if tuple(delivery.shape[:3]) != tuple(base_video.shape[:3]):
        raise ValueError("HQ delivery video must preserve base batch, channels and time")
    if int(delivery.shape[3]) < int(base_video.shape[3]) or int(delivery.shape[4]) < int(base_video.shape[4]):
        raise ValueError("HQ delivery video cannot be smaller than the base video")
    if not delivery.is_floating_point() or not bool(torch.isfinite(delivery).all()):
        raise ValueError("HQ delivery video must contain finite floating-point values")
    return delivery


def _publish_json_once(path, value):
    fd, temp = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(_json(value)); f.flush(); os.fsync(f.fileno())
        try:
            publish_once(temp, path)
        except FileExistsError:
            pass
    finally:
        Path(temp).unlink(missing_ok=True)
    return json.loads(path.read_text(encoding="utf-8"))


def save_take(latent, project_name, label, provenance=None, before=None):
    video, audio, timeline = validate_latent(latent)
    delivery = validate_delivery(latent, video)
    name = str(project_name).strip()
    if not re.fullmatch(r"[\w-][\w .-]{0,79}", name, flags=re.UNICODE) or name.endswith((".", " ")):
        raise ValueError("project_name: use 1–80 letters, digits, spaces, - or _; no path separators")
    if name.split(".")[0].upper() in {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1,10)), *(f"LPT{i}" for i in range(1,10))}:
        raise ValueError("project_name is a reserved Windows filename")
    parent = latent.get(PARENT_KEY)
    context = int(latent.get(CONTEXT_KEY, 0))
    if parent:
        _, previous, parent = read_take(parent, streams=())
        previous_time = previous["timeline"]
        if timeline.start_frame != int(previous_time["end_frame"]) - context:
            raise ValueError("Parent timeline does not match this continuation")
        if timeline.end_frame <= int(previous_time["end_frame"]):
            raise ValueError("Continuation must add frames")
        if timeline.continuation_depth != int(previous_time["continuation_depth"]) + 1:
            raise ValueError("Parent depth does not match this continuation")
    elif before is not None:
        validate_before(before, timeline, context, parent)
    elif timeline.start_frame or timeline.continuation_depth or context:
        raise ValueError("Continuation is missing its saved parent metadata. Reopen the project and run from its saved end.")
    transition = validate_transition(latent.get(TRANSITION_KEY), timeline.start_frame, context,
                                     bool(latent.get(PRESERVE_KEY, True)))
    from .runtime.last_frame import HANDOVER_KEY, validate_handover
    handover = latent.get(HANDOVER_KEY)
    if handover is not None:
        validate_handover(handover, timeline.as_dict(), context, parent)
        if (handover['height'], handover['width']) != (int(video.shape[-2])*16, int(video.shape[-1])*16):
            raise ValueError('LAST FRAME image geometry differs from its base video')
    root = store_root() / name
    if root.resolve().parent != store_root().resolve():
        raise ValueError("Project path escapes LongForge storage")
    # All validation and source reads happen before the first filesystem mutation.
    root.mkdir(parents=True, exist_ok=True)
    manifest = _publish_json_once(root / "project.json", {
        "schema": "longforge.native.project.v1", "project_id": uuid.uuid4().hex, "name": name})
    if manifest.get("schema") != "longforge.native.project.v1":
        raise ValueError("Unsupported project manifest")
    friendly_label = re.sub(r"[^\w-]+", "_", str(label), flags=re.UNICODE).strip("_")[:40] or "take"
    take_id = time.strftime("%Y%m%d_%H%M%S") + "__" + friendly_label + "__" + uuid.uuid4().hex[:16]
    take_dir = root / (BEFORE_DIR if before is not None else "takes")
    take_dir.mkdir(exist_ok=True)
    if take_dir.resolve().parent != root.resolve():
        raise ValueError("Take directory escapes project")
    delivery_meta = {"enabled": delivery is not None}
    if delivery is not None:
        delivery_meta.update({"width": int(delivery.shape[-1]) * 16,
                              "height": int(delivery.shape[-2]) * 16,
                              "mode": ((provenance or {}).get("hq") or {}).get("mode", "UPSCALE")})
    meta = {"schema": SCHEMA, "take_id": take_id, "project_id": manifest["project_id"],
            "label": str(label), "created_at": time.time(), "timeline": timeline.as_dict(),
            "context_frames": context, "preserve_audio": bool(latent.get(PRESERVE_KEY, True)),
            "parent": parent, "provenance": provenance or {}, "delivery": delivery_meta}
    if transition is not None:
        meta["audio_transition"] = transition
    if before is not None:
        meta["before"] = dict(before)
    if handover is not None:
        meta["video_handover"] = dict(handover)
    from .runtime.last_frame import is_last_frame
    is_last_frame(meta)
    pcm = latent.get('locked_pcm')
    if pcm is not None:
        if (latent.get('source_sound') not in ('lock', 'bgm') or pcm.shape != (1, 2, (timeline.frames-context)*2000)
                or pcm.dtype != torch.float32 or not torch.isfinite(pcm).all()):
            raise ValueError('Invalid scene soundtrack')
        meta['source_sound'] = latent['source_sound']
    # Serialize metadata before creating the staging file, catching invalid JSON.
    serialized = _json(meta)
    fd, temp = tempfile.mkstemp(prefix=".pending-", dir=take_dir)
    os.close(fd)
    final = take_dir / f"{take_id}.safetensors"
    try:
        tensors = {"video": video.detach().cpu().contiguous().clone(),
                   "audio": audio.detach().cpu().contiguous().clone()}
        if delivery is not None:
            tensors["delivery_video"] = delivery.detach().cpu().contiguous().clone()
        if pcm is not None:
            tensors['locked_pcm'] = pcm.detach().cpu().contiguous().clone()
        save_file(tensors, temp, metadata={"longforge": serialized})
        with open(temp, "r+b") as f:
            os.fsync(f.fileno())
        if parent:
            # A project deleted during sampling must not be resurrected as an append.
            read_take(parent, streams=())
        sha = digest(temp)
        publish_once(temp, final)
    finally:
        Path(temp).unlink(missing_ok=True)
    return {"file": final.relative_to(output_root()).as_posix(), "sha256": sha}, meta


def verify_video_handover(takes):
    """Validate geometry and each continuation's saved video handover contract.

    Generation copies the parent tail (cast to the child dtype) into the masked
    head and restores it exactly after sampling, for PROTECTED and GUIDE alike.
    Only the base ``video`` stream is compared; HQ delivery video is decoded
    output and is never required to be a bit-exact copy. LAST FRAME records its
    source image/timing and has a regenerated hidden head. Nothing is rewritten.
    """
    from .runtime.direct_core import video_steps_for_pixel_frames
    from .runtime.last_frame import is_last_frame
    if len(takes) == 1:
        # A single root has no prefix comparison, but its video body still must be valid.
        tensors, _, _ = read_take(takes[0][0], streams=('video',))
        del tensors
    for index in range(1, len(takes)):
        (parent_ref, _), (child_ref, child_meta) = takes[index - 1], takes[index]
        context = int(child_meta.get("context_frames", 0))
        steps = video_steps_for_pixel_frames(context)
        with open_take(resolve_file(parent_ref["file"])) as handle:
            parent = handle.get_slice("video")
            shape = tuple(parent.get_shape())
            if len(shape) != 5 or shape[2] < steps:
                raise ValueError(f"Scene {index}: base video is shorter than the {context}F continuation context")
            tail = parent[:, :, shape[2] - steps:, :, :]
        with open_take(resolve_file(child_ref["file"])) as handle:
            child = handle.get_slice("video")
            child_shape = tuple(child.get_shape())
            if len(child_shape) != 5 or child_shape[2] < steps or child_shape[:2] != shape[:2] or child_shape[3:] != shape[3:]:
                raise ValueError(f"Scene {index + 1}: base video geometry does not match its parent "
                                 f"({child_shape} vs {shape})")
            head = child[:, :, :steps, :, :]
        if is_last_frame(child_meta):
            tensors, _, _ = read_take(child_ref, streams=('video',))
            del tensors
            handover = child_meta['video_handover']
            if (handover['height'], handover['width']) != (shape[-2]*16, shape[-1]*16):
                raise ValueError(f'Scene {index + 1}: LAST FRAME source geometry differs from its parent')
            continue
        if not torch.equal(tail.to(head.dtype), head):
            difference = float((tail.float() - head.float()).abs().max())
            raise ValueError(
                f"Scene {index + 1}: protected video prefix differs from the tail of scene {index} "
                f"(max |difference| {difference:.3g} over {steps} latent steps). This saved chain does not continue "
                "exactly; it may come from an edited file or an older build. Choose another chain or regenerate "
                f"from scene {index + 1}. No file was changed.")
    return True


def chain(reference):
    result, seen = [], set()
    while reference:
        _, meta, ref = read_take(reference, streams=())
        if ref["file"] in seen:
            raise ValueError("Cycle in take ancestry")
        seen.add(ref["file"])
        result.append((ref, meta))
        reference = meta.get("parent")
    result.reverse()
    if not result or result[0][1]["timeline"]["start_frame"] != 0:
        raise ValueError("Export chain must start at frame zero")
    previous = None
    for _, meta in result:
        t = meta["timeline"]
        if previous:
            context = int(meta["context_frames"])
            if context < 5 or (context - 5) % 17 or t["start_frame"] != previous["end_frame"] - context or t["end_frame"] <= previous["end_frame"]:
                raise ValueError("Invalid continuation timeline in saved chain")
        previous = t
    return result


def copy_locked_pcm(ref, meta, latent):
    if meta.get('source_sound'):
        from .core.timeline import H3Timeline
        timeline = H3Timeline.from_dict(latent[LATENT_TIMELINE_KEY])
        n = (timeline.frames - int(latent.get(CONTEXT_KEY, 0))) * 2000
        latent['locked_pcm'] = read_take(ref, streams=('locked_pcm',))[0]['locked_pcm'][..., :n].contiguous()
        latent['source_sound'] = meta['source_sound']
