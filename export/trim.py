"""Non-destructive, frame-addressed export ranges for immutable scene takes."""
from __future__ import annotations

import json
from pathlib import Path
import re
import uuid

import torch

from .. import project, storage
from ..core.timeline import pcm_boundary, audio_latent_boundary, round_ratio, AUDIO_LATENT_FPS

FILENAME = 'export_trim.json'
MAX_BYTES = 4 * 1024 * 1024
MAX_TAKES = 10000


def _path(root):
    path = Path(root) / FILENAME
    if path.is_symlink() or path.resolve().parent != Path(root).resolve():
        raise ValueError('Export trim settings must be a regular file inside this project.')
    return path


def _range(first, stop, count):
    if (type(count) is not int or count < 1 or type(first) is not int or type(stop) is not int
            or not 0 <= first < stop <= count):
        raise ValueError('Export trim must keep at least one frame inside the visible scene.')
    return first, stop


def read_settings(root):
    path = _path(root)
    if not path.exists():
        return {'schema': 1, 'revision': None, 'takes': {}}
    try:
        if path.stat().st_size > MAX_BYTES:
            raise ValueError('settings exceed 4 MiB')
        data = json.loads(path.read_text(encoding='utf-8'))
        if (not isinstance(data, dict) or type(data.get('schema')) is not int or data['schema'] != 1
                or not isinstance(data.get('revision'), str)
                or not re.fullmatch(r'[0-9a-f]{32}', data['revision'])
                or not isinstance(data.get('takes'), dict) or len(data['takes']) > MAX_TAKES):
            raise ValueError('invalid settings schema')
        parent = (Path(root) / 'takes').relative_to(storage.output_root()).as_posix()
        for file, entry in data['takes'].items():
            if (not isinstance(file, str) or '\\' in file or Path(file).parent.as_posix() != parent
                    or not file.endswith('.safetensors') or not isinstance(entry, dict)
                    or not isinstance(entry.get('sha256'), str)
                    or not re.fullmatch(r'[0-9a-f]{64}', entry['sha256'])):
                raise ValueError('invalid saved take range')
            _range(entry.get('in_frame'), entry.get('out_frame'), entry.get('visible_frames'))
        return data
    except (OSError, UnicodeError, ValueError, TypeError) as exc:
        raise ValueError(f'Cannot read {FILENAME}: {exc}. Export was not started; restore this settings file from a backup.') from exc


def visible_window(meta):
    time = meta['timeline']
    padding = int(((meta.get('provenance') or {}).get('source_import') or {}).get('leading_pad_frames', 0))
    return max(time['start_frame'] + meta.get('context_frames', 0), padding), time['end_frame']


def scene_settings(root, ref, meta, saved=None):
    state = read_settings(root) if saved is None else saved
    file = ref['file'] if isinstance(ref, dict) else ref
    start, end = visible_window(meta)
    count = end - start
    entry = state['takes'].get(file)
    first, stop = 0, count
    if entry is not None:
        sha = ref.get('sha256') if isinstance(ref, dict) else None
        sha = sha or storage.digest(storage.resolve_file(file))
        if entry['sha256'] != sha or entry['visible_frames'] != count:
            raise ValueError('Saved export trim does not match this take. Reset its trim before exporting.')
        first, stop = _range(entry['in_frame'], entry['out_frame'], count)
    return {'revision': state['revision'], 'in_frame': first, 'out_frame': stop,
            'visible_frames': count, 'enabled': first != 0 or stop != count,
            'kept_frames': stop - first}


@project.exclusive_operation
def set_scene(body):
    """Publish export settings only; the active head and take bytes stay unchanged."""
    name = body['name']
    with project.commit_lock(name):
        head = project.read_head(name)
        if not head or head['revision'] != body.get('revision'):
            raise ValueError('The saved film changed. Reload the scene before trimming.')
        index = body.get('scene')
        if type(index) is not int or not 1 <= index <= head['cursor']:
            raise ValueError('Select a saved scene to trim for export.')
        ref, meta = project.scene_take(name, head, index)
        if body.get('take') != ref:
            raise ValueError('The saved take changed. Reload its preview before trimming.')
        _, meta, verified = storage.read_take(ref, streams=())
        start, end = visible_window(meta)
        count = end - start
        first, stop = _range(body.get('in_frame'), body.get('out_frame'), count)
        root = project.project_dir(name)
        state = read_settings(root)
        if 'trim_revision' not in body or body['trim_revision'] != state['revision']:
            raise ValueError('Export trims changed in another window. Reload the scene and apply again.')
        entries = dict(state['takes'])
        if first == 0 and stop == count:
            entries.pop(verified['file'], None)
        else:
            entries[verified['file']] = {'sha256': verified['sha256'], 'in_frame': first,
                'out_frame': stop, 'visible_frames': count}
        if entries != state['takes']:
            state = {'schema': 1, 'revision': uuid.uuid4().hex, 'takes': entries}
            text = json.dumps(state, ensure_ascii=False, allow_nan=False)
            if len(entries) > MAX_TAKES or len(text.encode('utf-8')) > MAX_BYTES:
                raise ValueError('Too many saved export trims in this project.')
            project.atomic_json(_path(root), state)
        return {'scene': index, 'revision': head['revision'], 'take': ref,
                'export_trim': scene_settings(root, verified, meta, state)}


def relink_ranges(root, relinked, *, shorten=False):
    """Carry trims of byte-identical successor payloads to their new take names.

    Caller holds the project commit lock. Existing entries stay for old chains.
    The replaced scene is deliberately absent: a newly generated take starts full.
    """
    state = read_settings(root)
    entries = dict(state['takes'])
    for old_ref, new_ref, old_meta, new_meta in relinked:
        entry = entries.get(old_ref['file'])
        if entry is None:
            continue
        scene_settings(root, old_ref, old_meta, state)
        start, end = visible_window(new_meta)
        count = end - start
        if not shorten and count != entry['visible_frames']:
            raise ValueError('Re-linked take changed the visible range; the film was not changed.')
        first, stop = _range(entry['in_frame'], min(entry['out_frame'], count), count)
        if first != 0 or stop != count:
            entries[new_ref['file']] = dict(entry, sha256=new_ref['sha256'], out_frame=stop, visible_frames=count)
    if entries != state['takes']:
        updated = dict(schema=1, revision=uuid.uuid4().hex, takes=entries)
        if len(entries) > MAX_TAKES or len(json.dumps(updated, ensure_ascii=False).encode()) > MAX_BYTES:
            raise ValueError('Too many saved export trims in this project.')
        project.atomic_json(_path(root), updated)


def plan(root, takes):
    """Kept intervals use absolute source frames and contiguous output frames."""
    state = read_settings(root)
    if not state['takes']:
        return None
    ranges, cursor, changed = [], 0, 0
    for index, (ref, meta) in enumerate(takes, 1):
        selected = scene_settings(root, ref, meta, state)
        start, end = visible_window(meta)
        first, stop = selected['in_frame'], selected['out_frame']
        count = stop - first
        changed += int(selected['enabled'])
        ranges.append({'scene': index, 'take': ref, 'in_frame': first, 'out_frame': stop,
                       'visible_frames': end - start, 'source_start': start + first,
                       'source_end': start + stop, 'output_start': cursor, 'output_end': cursor + count})
        cursor += count
    if not changed:
        return None     # only an inactive saved chain has edits; keep the ordinary export path
    return {'schema': 1, 'revision': state['revision'], 'fps': 24, 'ranges': ranges,
            'total_frames': cursor, 'trimmed_scenes': changed,
            'removed_frames': sum(r['visible_frames'] for r in ranges) - cursor}


def video_chunks(source, ranges):
    """Select pixels from the existing export timeline without decoding twice."""
    index, emitted, consumed = 0, 0, 0
    for start, images in source:
        if start != consumed:
            raise ValueError('Source video chunks are not consecutive.')
        consumed += len(images)
        while index < len(ranges):
            item = ranges[index]
            left, right = max(start, item['source_start']), min(consumed, item['source_end'])
            if left < right:
                if emitted != item['output_start'] + left - item['source_start']:
                    raise ValueError('Export trim video timeline has a gap.')
                yield emitted, images[left - start:right - start]
                emitted += right - left
            if consumed < item['source_end']:
                break
            index += 1
    if index != len(ranges) or emitted != ranges[-1]['output_end']:
        raise ValueError('Export trim exceeds the decoded video timeline.')


def audio(waveform, sample_rate, ranges):
    """Keep sample positions; align each piece to its new absolute PCM clock.

    At 32000 Hz a 24-FPS boundary is fractional. A cut changes its phase:
    at most two samples per kept piece are dropped/repeated at its end
    (one at 32000 Hz; round-to-even ties at 44100 Hz can need two).
    Nothing is resampled and rounding never accumulates across the film.
    """
    count = pcm_boundary(ranges[-1]['output_end'], sample_rate)
    output = torch.empty((*waveform.shape[:-1], count), device=waveform.device, dtype=waveform.dtype)
    corrections = []
    for item in ranges:
        first, stop = pcm_boundary(item['source_start'], sample_rate), pcm_boundary(item['source_end'], sample_rate)
        target_first, target_stop = pcm_boundary(item['output_start'], sample_rate), pcm_boundary(item['output_end'], sample_rate)
        if not 0 <= first < stop <= waveform.shape[-1]:
            raise ValueError('Export trim exceeds the decoded audio timeline.')
        piece = waveform[..., first:stop]
        wanted = target_stop - target_first
        delta = wanted - piece.shape[-1]
        if abs(delta) > 2:
            raise ValueError('Export trim audio clock differs by more than two samples.')
        copied = min(wanted, piece.shape[-1])
        output[..., target_first:target_first + copied] = piece[..., :copied]
        if delta > 0:
            output[..., target_first + copied:target_stop] = piece[..., -1:]
        corrections.append(delta)
    return output, corrections


def audio_seams(ranges, sample_rate):
    """Physical edited cuts, or original latent joins translated into kept PCM."""
    seams = []
    for left, right in zip(ranges, ranges[1:]):
        cut = pcm_boundary(right['output_start'], sample_rate)
        if left['source_end'] == right['source_start']:
            boundary = pcm_boundary(right['source_start'], sample_rate)
            native = round_ratio(audio_latent_boundary(right['source_start']) * sample_rate, AUDIO_LATENT_FPS)
            if native != boundary:
                owner = left if native < boundary else right
                cut = pcm_boundary(owner['output_start'], sample_rate) + native - pcm_boundary(owner['source_start'], sample_rate)
        seams.append(cut)
    return seams
