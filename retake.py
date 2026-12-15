"""Frame-addressed, reversible picture edits on saved numbered takes."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import tempfile
import uuid
import zipfile

from . import project, storage

SCHEMA = 'longforge.retake.v1'


def location(ref):
    take = storage.resolve_file(ref)
    root = storage.project_subdir(take.parent.parent, 'retakes')
    if root.is_symlink() or root != take.parent.parent / 'retakes':
        raise ValueError('Invalid retakes directory.')
    return root, root / (take.stem + '.json')


def state(ref):
    _, path = location(ref)
    if path.is_symlink():
        raise ValueError('Invalid retake manifest.')
    if not path.exists():
        return {'revision': None, 'edits': []}
    if path.stat().st_size > 256 * 1024:
        raise ValueError('Retake manifest is too large.')
    data = json.loads(path.read_text(encoding='utf-8'))
    if (not isinstance(data, dict) or data.get('schema') != SCHEMA
            or not re.fullmatch('[a-f0-9]{32}', str(data.get('revision')))
            or not isinstance(data.get('edits'), list) or len(data['edits']) > 128):
        raise ValueError('Invalid retake manifest.')
    for edit in data['edits']:
        if (not isinstance(edit, dict) or not re.fullmatch('[a-f0-9]{64}', str(edit.get('asset')))
                or type(edit.get('first')) is not int or type(edit.get('stop')) is not int
                or not 0 <= edit['first'] < edit['stop']):
            raise ValueError('Invalid retake interval.')
    if isinstance(ref, dict) and ref.get('sha256') and data.get('source') != ref['sha256']:
        raise ValueError('Retake manifest belongs to another take.')
    return data


def write_state(ref, edits):
    root, path = location(ref)
    root.mkdir(exist_ok=True)
    sha = ref.get('sha256') if isinstance(ref, dict) else None
    project.atomic_json(path, {'schema': SCHEMA, 'revision': uuid.uuid4().hex, 'source': sha or storage.digest(storage.resolve_file(ref)), 'edits': edits})


def inherit(source, target):
    """A metadata-only relink preserves the source pixels."""
    edits = state(source)['edits']
    if edits:
        write_state(target, edits)


def resolve_request(name, head, selected, spec):
    if (not isinstance(spec, dict) or type(selected) is not int or type(spec.get('scene')) is not int
            or not head or head['revision'] != spec.get('revision') or spec['scene'] != selected):
        raise ValueError('Scene selection changed. Open its preview and mark the moment again.')
    ref, meta = project.scene_take(name, head, selected)
    if ref != spec.get('take'):
        raise ValueError('The selected take changed. Reload the scene preview.')
    saved = state(ref)
    if 'edit_revision' not in spec or spec['edit_revision'] != saved['revision']:
        raise ValueError('Retakes changed. Reload the scene preview.')
    return ref, meta, saved


def prune(root):
    """Called under the project operation lock. Only drop unreachable edit assets."""
    folder = storage.project_subdir(root, 'retakes')
    if folder != root / 'retakes' or not folder.is_dir():
        return
    live = set()
    stale = []
    for manifest in folder.glob('*.json'):
        take = root / 'takes' / (manifest.stem + '.safetensors')
        if take.is_file():
            live.update(edit['asset'] for edit in state(str(take))['edits'])
        elif not manifest.is_symlink() and manifest.stat().st_size <= 256 * 1024:
            try:
                data = json.loads(manifest.read_text(encoding='utf-8'))
            except (ValueError, UnicodeError):
                continue
            if isinstance(data, dict) and data.get('schema') == SCHEMA:
                stale.append(manifest)
    for path in stale:
        path.unlink()
    for asset in folder.glob('*.npz'):
        if re.fullmatch('[a-f0-9]{64}', asset.stem) and asset.stem not in live:
            asset.unlink()


def prune_after_edit(name):
    """Housekeeping cannot roll back an already published edit or mask an interruption."""
    try:
        prune(project.project_dir(name))
    except (OSError, ValueError):
        import logging
        logging.getLogger('LongForge').warning('Retake assets need Clean unused.', exc_info=True)


def bounds(meta, first, stop):
    timeline = meta['timeline']
    frames = timeline['end_frame'] - timeline['start_frame']
    context = meta.get('context_frames', 0)
    if type(first) is not int or type(stop) is not int or not 0 < first < stop < frames - context:
        raise ValueError('Mark an interior interval. Keep at least one visible frame at each end.')
    return first + context, stop + context


def token_range(first, stop, steps, frames, period):
    cursor, active = 0, []
    for index in range(steps):
        end = cursor + period[index % len(period)]
        if first < end and cursor < stop:
            active.append(index)
        cursor = end
    if cursor != frames or not active or active[0] == 0 or active[-1] == steps - 1:
        raise ValueError('Retake needs protected H3 tokens on both sides. Move the selection farther from the edges.')
    return active[0], active[-1] + 1


def validate_edits(root, edits, frames, *, full=True, checked=None):
    """Read each NPZ directory once, but validate every interval, including shared assets.

    Keep state() readable when the asset is damaged so Undo can still remove it.
    """
    if checked is None:
        checked = {}
    previous_stop = 0
    for edit in sorted(edits, key=lambda item: item['first']):
        first, stop = edit['first'], edit['stop']
        if first < previous_stop or stop > frames:
            raise ValueError('Retake intervals overlap or extend past the take. Restore the edits or undo the last retake.')
        previous_stop = stop
        asset = root / (edit['asset'] + '.npz')
        if asset not in checked:
            if asset.is_symlink() or not asset.is_file() or not asset.stat().st_size:
                raise ValueError(f'Missing or empty Retake file {asset.name}. Restore it or undo the edit.')
            if full and storage.digest(asset) != edit['asset']:
                raise ValueError(f'Retake checksum mismatch for {asset.name}.')
            try:
                with zipfile.ZipFile(asset) as archive:
                    entries = archive.infolist()
                    names = {entry.filename for entry in entries if entry.file_size > 0}
                    count = len(entries)
                    if (not count or len(names) != count
                            or any(f'{i}.npy' not in names for i in range(count))):
                        raise ValueError(f'Invalid Retake frame index in {asset.name}. Restore it or undo the edit.')
            except (zipfile.BadZipFile, EOFError, UnicodeError) as exc:
                raise ValueError(f'Unreadable Retake file {asset.name}. Restore it or undo the edit.') from exc
            checked[asset] = count
        if checked[asset] != stop - first:
            raise ValueError(f'Retake interval needs {stop - first} frames but the file contains {checked[asset]}. '
                             'Restore the matching Retake files or undo the edit.')


def preflight(ref, meta, saved, spec):
    if (meta.get('delivery') or {}).get('enabled') or any((meta.get('provenance') or {}).get(k) for k in ('source_import', 'continuation_cut')):
        raise ValueError('Retake needs a generated base-resolution take at its original length.')
    prompt = spec.get('prompt')
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 16000:
        raise ValueError('Write a retake prompt (1–16000 characters).')
    from comfy.ldm.minimax.model import FRAME_PER_TOKEN
    from .runtime.direct_core import video_steps_for_pixel_frames
    first, stop = bounds(meta, spec.get('in_frame'), spec.get('out_frame'))
    timeline = meta['timeline']
    frames = timeline['end_frame'] - timeline['start_frame']
    token_range(first, stop, video_steps_for_pixel_frames(frames), frames, FRAME_PER_TOKEN)
    if saved['edits']:
        validate_edits(location(ref)[0], saved['edits'], frames)
    if len(saved['edits']) >= 128:
        raise ValueError('This take already has 128 edits.')
    if any(first < edit['stop'] and edit['first'] < stop for edit in saved['edits']):
        raise ValueError('The selection overlaps an active retake. Undo the overlapping edit first.')
    return first, stop


def compose(images, ref):
    """Apply only the edited RGB slices after the temporal VAE decode."""
    import numpy as np

    saved = state(ref)
    if not saved['edits']:
        return images
    root, _ = location(ref)
    validate_edits(root, saved['edits'], len(images))
    for edit in saved['edits']:
        path = root / (edit['asset'] + '.npz')
        with np.load(path, allow_pickle=False) as pixels:
            for offset, index in enumerate(range(edit['first'], edit['stop'])):
                frame = unpack_frame(pixels[str(offset)])
                if frame.shape != tuple(images[index].shape) or frame.dtype != np.float32:
                    raise ValueError('Retake pixels do not match the saved scene geometry.')
                if isinstance(images, np.ndarray):
                    images[index] = frame
                else:
                    images[index].copy_(images.new_tensor(frame))
    return images


def unpack_frame(frame):
    import numpy as np
    # 8.0.3 and earlier saved ordinary float32 HWC arrays.
    if frame.dtype == np.uint8 and frame.ndim == 4 and frame.shape[0] == 4:
        return np.ascontiguousarray(frame.transpose(1, 2, 3, 0)).view('<f4')[..., 0].astype(np.float32, copy=False)
    return frame


def save_pixels(root, images, check_interrupt):
    import numpy as np

    root.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=root, prefix='.pending-', delete=False) as tmp:
        path = Path(tmp.name)
    try:
        with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            compact = os.environ.get('LONGFORGE_COMPACT_RETAKE') == '1'
            if compact:
                archive.comment = b'longforge.retake.byteplanes.v1'
            for i, frame in enumerate(images):
                check_interrupt()
                with archive.open(f'{i}.npy', 'w') as output:
                    array = frame.detach().float().cpu().numpy() if hasattr(frame, 'detach') else frame
                    # Group bytes of equal significance. No rounding or colour conversion.
                    array = np.ascontiguousarray(array, dtype='<f4')
                    if compact:
                        array = np.ascontiguousarray(array.view(np.uint8).reshape(*array.shape, 4).transpose(3, 0, 1, 2))
                    np.save(output, array, allow_pickle=False)
        with path.open('rb+') as handle:
            os.fsync(handle.fileno())
        digest = storage.digest(path)
        target = root / (digest + '.npz')
        try:
            storage.publish_once(path, target)
        except FileExistsError:
            if target.is_symlink() or storage.digest(target) != digest:
                raise ValueError('A damaged retake asset exists.')
        return digest
    finally:
        path.unlink(missing_ok=True)


@project.exclusive_operation
def undo(body):
    name = body['name']
    with project.commit_lock(name):
        ref, _, saved = resolve_request(name, project.read_head(name), body['scene'], body)
        if not saved['edits']:
            raise ValueError('No active retake to undo.')
        write_state(ref, saved['edits'][:-1])
        prune_after_edit(name)
    return {'ok': True}


def run(job, video, settings, runner, model, clip, video_vae, audio_vae, status):
    import comfy.model_management as mm
    from comfy.nested_tensor import NestedTensor
    from comfy.ldm.minimax.model import FRAME_PER_TOKEN
    from . import cache
    from .runtime.direct_core import _extract_h3_av_streams, _mask_streams, _require_h3_av_mask_support
    from .runtime.h3_mask_compat import ensure_h3_denoise_mask_velocity_compat
    from .runtime.memory import cleanup_dynamic_vram, prepare_decode
    from .export.media_io import _decode_video
    from .version import VERSION

    name, scene, spec = job['name'], job['selected_scene'], job['retake']
    head = project.read_head(name)
    ref, meta, saved = resolve_request(name, head, scene, spec)
    first, stop = preflight(ref, meta, saved, spec)
    tensors, _, verified = storage.read_take(ref)
    source, audio = tensors['video'], tensors['audio']
    frames = meta['timeline']['end_frame'] - meta['timeline']['start_frame']
    left, right = token_range(first, stop, source.shape[2], frames, FRAME_PER_TOKEN)
    saved_video = (meta.get('provenance') or {}).get('video') or {}
    config = dict(video, frames=frames)
    for key in ('width', 'height', 'pipeline'):
        if key in saved_video:
            config[key] = saved_video[key]
    _require_h3_av_mask_support()
    ensure_h3_denoise_mask_velocity_compat()
    if status:
        status('Preparing masked retake', scene)
    cond, target = runner.condition(clip, video_vae, audio_vae, spec['prompt'].strip(), config, None, False)
    target_v, target_a = _extract_h3_av_streams(target, 'retake target')
    if target_v.shape != source.shape or target_a.shape[:-1] != audio.shape[:-1] or abs(target_a.shape[-1] - audio.shape[-1]) > 1:
        raise ValueError('The connected H3 model produced a different latent geometry from the saved take.')
    original = source.to(target_v)
    sound = audio.to(target_a)
    video_mask, audio_mask = _mask_streams({}, original, sound)
    video_mask.zero_()
    video_mask[:, :, left:right] = 1
    audio_mask.zero_()
    target = dict(target, samples=NestedTensor((original.clone(), sound)), noise_mask=NestedTensor((video_mask, audio_mask)))
    cleanup_dynamic_vram()
    if status:
        status('Reshooting selected moment', scene)
    seed = int(settings['seed'])
    cache.prepare_run(model, uuid.uuid4().hex, settings, block_reason='Masked scene retake.')
    try:
        output = runner.sample(model, cond, target, settings, seed)
        generated, _ = _extract_h3_av_streams(output, 'retake result')
        if generated.shape != source.shape:
            raise ValueError('The sampler changed the saved scene geometry.')
        candidate = source.clone()
        candidate[:, :, left:right] = generated[:, :, left:right].to(source)
    except BaseException:
        cache.finish_run(model, aborted=True)
        raise
    cache.finish_run(model)
    del output, generated, target, cond, target_v, target_a, video_mask, audio_mask, original, sound
    prepare_decode()
    pixels = _decode_video(video_vae, candidate, frames, scene)[first:stop]
    root, _ = location(ref)
    asset = save_pixels(root, pixels, mm.throw_exception_if_processing_interrupted)
    try:
        with project.commit_lock(name):
            resolve_request(name, project.read_head(name), scene, spec)
            mm.throw_exception_if_processing_interrupted()
            write_state(verified, saved['edits'] + [{'first': first, 'stop': stop, 'asset': asset, 'seed': seed}])
    except BaseException:
        # An interrupted or stale run never publishes its edit. Existing shared assets stay live.
        prune_after_edit(name)
        raise
    return {'project': name, 'head': head, 'scene': scene, 'preview': None, 'kind': 'retake', 'version': VERSION,
            'timings': [], 'summary': f'Retake saved for Scene {scene}, frames {spec["in_frame"]+1}–{spec["out_frame"]}. Open Preview scene or EXPORT FILM.'}
