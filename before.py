"""Before N: scenes generated in front of Scene 1 (LongForge 7.7).

Ordinary continuation copies the *ending* of a saved scene into the *start* of
the next window and export removes that hidden start. Before N is the mirror:
the *beginning* of the scene after it (Scene 1, or Before k-1 for Before k) is
placed at the *end* of the new window, and export removes that hidden ending.
The join is continuous, so interpolation and RTX Frame Generation draw through
it like through any other scene join.

Storage
    Before takes are immutable safetensors files in ``befores/`` (never in
    ``takes/``), so Saved chains, Recover project and Seam Lab candidate lists of
    the numbered film are unchanged. Each take names its anchor (file + SHA-256)
    in ``meta['before']``.

Active film
    ``head['before'] = {'schema', 'story', 'take', 'cursor', 'anchor'}``.
    ``story`` holds every Before card (nearest to Scene 1 first). ``take`` is the
    outermost saved Before, ``cursor`` the number of saved Before scenes and
    ``anchor`` the Scene 1 take they continue. When Scene 1 changes, saved Before
    scenes leave the active film and become pending again (their files stay).
"""
from __future__ import annotations

import copy
import json
import logging
import math
import time
import uuid

import torch

from . import storage, project
from .core.timeline import H3Timeline, LATENT_TIMELINE_KEY, audio_latent_boundary, pcm_boundary, round_ratio, AUDIO_LATENT_FPS
from .runtime.direct_core import video_steps_for_pixel_frames, pixel_frames_for_video_steps

LOG = logging.getLogger('LongForge')
SCHEMA = 1
ACTION = 'GENERATE BEFORE'
MIN_FREE_STEPS = 5
MAX_STORY = 1000


def label(index):
    return f'Before {int(index)}'


def _file(ref):
    return ref.get('file') if isinstance(ref, dict) else ref


def same_ref(left, right):
    """Same immutable file. Both checksums are compared when both are known."""
    if not left or not right or _file(left) != _file(right):
        return False
    a = left.get('sha256') if isinstance(left, dict) else None
    b = right.get('sha256') if isinstance(right, dict) else None
    return a is None or b is None or a == b


# --------------------------------------------------------------------------- cards and head state

def parse_story(value):
    """Validate the Before card list sent by the editor (nearest to Scene 1 first)."""
    if value is None or value == '':
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (TypeError, ValueError):
            raise ValueError('Invalid Before scene data. Reload the workflow or reopen the project.') from None
    if not isinstance(value, list) or len(value) > MAX_STORY:
        raise ValueError('Before scene data must be a list')
    story = []
    for i, item in enumerate(value):
        if not isinstance(item, dict) or not isinstance(item.get('prompt'), str):
            raise ValueError(f'Invalid {label(i + 1)} card')
        if item.get('imported'):
            raise ValueError(f'{label(i + 1)} cannot be an imported source card')
        card = copy.deepcopy(item)
        card.setdefault('name', label(i + 1))
        story.append(card)
    return story


def validate_head_state(value):
    """Structural check used by project._validate_head. Returns an error or None."""
    if value is None:
        return None
    if not isinstance(value, dict) or value.get('schema') != SCHEMA:
        return 'invalid Before scene state'
    story = value.get('story')
    if not isinstance(story, list) or any(not isinstance(s, dict) or not isinstance(s.get('prompt'), str) for s in story):
        return 'invalid Before scene list'
    cursor = value.get('cursor')
    if type(cursor) is not int or not 0 <= cursor <= len(story):
        return 'invalid Before scene cursor'
    for key in ('take', 'anchor'):
        ref = value.get(key)
        if cursor and (not isinstance(ref, dict) or not isinstance(ref.get('file'), str) or not ref['file']):
            return f'missing Before scene {key}'
        if not cursor and ref is not None:
            return f'unexpected Before scene {key}'
    return None


def head_state(head):
    state = (head or {}).get('before')
    if not isinstance(state, dict):
        return {'schema': SCHEMA, 'story': [], 'take': None, 'cursor': 0, 'anchor': None}
    return {'schema': SCHEMA, 'story': copy.deepcopy(state.get('story') or []), 'take': state.get('take'),
            'cursor': int(state.get('cursor') or 0), 'anchor': state.get('anchor')}


def carry(current, new_head, scene_one=None, changed=False):
    """Keep Before cards in a rebuilt head; saved ones only while Scene 1 is the same file.

    ``changed`` forces pending (Scene 1 was regenerated). Otherwise ``scene_one``
    (the new film's Scene 1 reference) must equal the saved anchor; ``None``
    means the caller guarantees an unchanged Scene 1.
    """
    if (current or {}).get('review_before') and not changed:
        new_head['review_before'] = True
    state = (current or {}).get('before')
    if not isinstance(state, dict):
        return new_head
    out = head_state(current)
    if out['cursor'] and (changed or (scene_one is not None and not same_ref(out['anchor'], scene_one))):
        out.update(take=None, cursor=0, anchor=None)
    if out['story'] or out['cursor']:
        new_head['before'] = out
    else:
        new_head.pop('before', None)
    return new_head


def pending_reason(current, new_head):
    """Text for a run summary when saved Before scenes became pending."""
    old, new = head_state(current), head_state(new_head)
    if old['cursor'] and not new['cursor']:
        return (f"Scene 1 changed: {old['cursor']} saved Before scene(s) left the active film and are pending again "
                '(their files stay on disk). Run GENERATE BEFORE to make them again.')
    return None


# --------------------------------------------------------------------------- saved chain

def _before_dir(name):
    return storage.project_subdir(project.project_dir(name), storage.BEFORE_DIR)


def _check_location(name, ref, kind):
    path = storage.resolve_file(_file(ref))
    expected = _before_dir(name) if kind == 'before' else project.project_dir(name) / 'takes'
    if path.is_symlink() or path.parent != expected:
        raise ValueError('A Before scene points outside its project folder.')
    return path


def active_chain(name, head, verify=False):
    """Saved Before takes of the active film, nearest to Scene 1 first: [(ref, meta)].

    Header-only by default; ``verify`` re-hashes every Before file. Raises a
    clear ValueError when the saved Before chain does not continue Scene 1.
    """
    state = head_state(head)
    if not state['cursor']:
        return []
    scene_ref, _ = project.scene_take(name, head, 1)
    if not same_ref(state['anchor'], scene_ref):
        raise ValueError('The saved Before scenes belong to another Scene 1. Run GENERATE BEFORE again, '
                         'or restore the original Scene 1 with Saved chains.')
    result, ref, seen = [], state['take'], set()
    for index in range(state['cursor'], 0, -1):
        path = _check_location(name, ref, 'before')
        if str(path) in seen:
            raise ValueError('Cyclic Before scene chain')
        seen.add(str(path))
        if verify:
            _, meta, verified = storage.read_take(ref, streams=())
            ref = dict(ref, sha256=verified['sha256']) if isinstance(ref, dict) else verified
        else:
            meta = storage.read_take_header(ref)
        info = meta.get('before') or {}
        if info.get('index') != index:
            raise ValueError(f'Saved {label(index)} is out of order. Restore the project from Saved chains.')
        result.append(({'file': _file(ref), **({'sha256': ref['sha256']} if isinstance(ref, dict) and ref.get('sha256') else {})}, meta))
        ref = info['anchor']
    if not same_ref(ref, scene_ref):
        raise ValueError('Before 1 does not continue the active Scene 1. Run GENERATE BEFORE again.')
    result.reverse()
    return result


def continued_chain(name, head, verify=False):
    """Saved Before scenes a new run continues: none when they belong to another Scene 1.

    Such a state is pending by definition (make_job counts it as zero saved
    scenes), so generation starts again at Before 1 instead of failing.
    """
    state = head_state(head)
    if not state['cursor']:
        return []
    scene_ref, _ = project.scene_take(name, head, 1)
    if not same_ref(state['anchor'], scene_ref):
        return []
    return active_chain(name, head, verify)


def _standalone(meta):
    """A temporary HQ SELECTED take of a Before scene (normally removed right after its clip)."""
    return bool((meta.get('provenance') or {}).get('hq_standalone'))


def _anchor_offset(anchor_meta, anchor_frame):
    return int(anchor_frame) - int(anchor_meta['timeline']['start_frame'])


def verify_contents(befores, scene_one):
    """Check every pinned ending against the beginning it copies. Nothing is rewritten.

    PROTECTED and GUIDE keep an exact copy of the anchor video steps when the
    overlap came from the saved latent; HARD and SOFT keep exact audio tokens
    (SOFT: its hard core). LAST FRAME regenerates the hidden video by design and
    an ``encoded`` overlap (Scene 1 trimmed off the 17-frame grid) is a fresh
    VAE encoding; both are not compared bit for bit.
    """
    previous = scene_one
    for ref, meta in befores:
        info = meta['before']
        anchor_ref, anchor_meta = previous
        if not same_ref(info['anchor'], anchor_ref):
            raise ValueError(f"{label(info['index'])} does not continue the scene after it.")
        timeline = meta['timeline']
        K = int(info['overlap_frames'])
        offset = _anchor_offset(anchor_meta, info['anchor_frame'])
        anchor_frames = int(anchor_meta['timeline']['end_frame']) - int(anchor_meta['timeline']['start_frame'])
        if offset < 0 or offset + K > anchor_frames:
            raise ValueError(f"{label(info['index'])}: its overlap lies outside the scene after it.")
        tensors, _, _ = storage.read_take(ref, streams=('video', 'audio'))
        steps = video_steps_for_pixel_frames(K)
        tail_start = int(timeline['end_frame']) - K
        tokens = audio_latent_boundary(int(timeline['end_frame'])) - audio_latent_boundary(tail_start)
        compare_video = info['source'] == 'latent' and info['method'] in ('PROTECTED', 'GUIDE')
        head_video, head_audio = None, None
        if compare_video:
            head_video, head_audio, _ = storage.read_head_slices(anchor_ref, offset, K)
        elif info['audio_continuity'] != 'OFF':
            head_audio = read_audio_window(anchor_ref, anchor_meta, int(info['anchor_frame']), int(info['anchor_frame']) + K)
        if compare_video and not torch.equal(head_video.to(tensors['video'].dtype), tensors['video'][:, :, -steps:]):
            raise ValueError(f"{label(info['index'])}: its pinned ending differs from the scene after it. "
                             'This Before scene does not continue exactly; generate it again.')
        if info['audio_continuity'] != 'OFF':
            hard = tokens - int(info['soft_steps'])
            expected = head_audio.to(tensors['audio'].dtype)
            if expected.shape[-1] != tokens or not torch.equal(expected[..., -hard:], tensors['audio'][..., -hard:]):
                raise ValueError(f"{label(info['index'])}: its protected audio ending differs from the scene after it.")
        del tensors
        previous = (ref, meta)
    return True


def read_audio_window(reference, meta, start_frame, end_frame):
    """40 Hz audio tokens of absolute frames [start, end) of a saved take."""
    timeline = meta['timeline']
    origin = audio_latent_boundary(int(timeline['start_frame']))
    first = audio_latent_boundary(int(start_frame)) - origin
    stop = audio_latent_boundary(int(end_frame)) - origin
    if not int(timeline['start_frame']) <= int(start_frame) < int(end_frame) <= int(timeline['end_frame']):
        raise ValueError('Requested audio lies outside the saved scene')
    path = storage.resolve_file(_file(reference))
    sha = storage.digest(path)
    if isinstance(reference, dict) and reference.get('sha256') and reference['sha256'] != sha:
        raise ValueError(f'Take checksum mismatch: {path.name}')
    with storage.open_take(path) as handle:
        audio = handle.get_slice('audio')[:, :, :, first:stop].contiguous().clone()
    if audio.shape[-1] != stop - first or not bool(torch.isfinite(audio).all()):
        raise storage.DamagedTakeError(f'Saved scene audio is damaged: {path.name}')
    return audio


def visible_frames(meta):
    info = meta['before']
    t = meta['timeline']
    return int(t['end_frame']) - int(t['start_frame']) - int(info['overlap_frames'])


def scene_one_head(name, head):
    """Scene 1 reference/meta and where its exported picture starts (absolute frame)."""
    from .export.trim import scene_settings as trim_settings
    ref, meta = project.scene_take(name, head, 1)
    padding = int(((meta.get('provenance') or {}).get('source_import') or {}).get('leading_pad_frames', 0))
    trim = trim_settings(project.project_dir(name), ref, meta)
    start = int(meta['timeline']['start_frame']) + max(int(meta.get('context_frames', 0)), padding)
    return ref, meta, {'trim_in': int(trim['in_frame']), 'trim_out': int(trim['out_frame']), 'padding': padding,
                       'visible_start': start, 'first_kept': start + int(trim['in_frame']),
                       'kept_end': start + int(trim['out_frame'])}


def join_is_continuous(before_one_meta, scene_one_info):
    return int(before_one_meta['before']['anchor_frame']) == int(scene_one_info['first_kept'])


def film_frames(befores):
    return sum(visible_frames(meta) for _, meta in befores)


# --------------------------------------------------------------------------- head commits

def commit(name, expected, latent, label_text, index, story, record, info, scene_one_ref):
    """Save Before ``index`` (1-based) and make it the outermost saved Before scene.

    Saving Before k drops Before k+1… from the active film (they become pending).
    """
    with project.commit_lock(name):
        current = project.read_head(name)
        if not project.same_head(current, expected):
            raise RuntimeError('The project changed during generation. Current history was preserved; run again from its new head.')
        current_scene_one, _ = project.scene_take(name, current, 1)
        if not same_ref(current_scene_one, scene_one_ref):
            raise RuntimeError('Scene 1 changed during generation. Nothing was published; run GENERATE BEFORE again.')
        ref, meta = storage.save_take(latent, name, label_text, record, before=info)
        state = {'schema': SCHEMA, 'story': copy.deepcopy(story), 'take': ref, 'cursor': int(index),
                 'anchor': {'file': _file(scene_one_ref), 'sha256': scene_one_ref['sha256']}}
        head = dict(current, revision=uuid.uuid4().hex, before=state)
        project.write_head(name, head, 'generate before')
        return head, ref, meta


@project.exclusive_operation
def truncate(name, keep, revision=None):
    """Keep Before 1..keep in the active film (0 = no saved Before scene). Files stay on disk."""
    keep = int(keep)
    if keep < 0:
        raise ValueError('keep must be >= 0')
    with project.commit_lock(name):
        head = project.read_head(name)
        if not head:
            raise ValueError('No saved film to edit')
        if revision is not None and head['revision'] != revision:
            raise ValueError('The saved film changed in another window or run. Nothing was removed; '
                             'the editor now shows the current film. Select the Before scene and delete again.')
        state = head_state(head)
        if keep > state['cursor']:
            raise ValueError('Cannot keep more Before scenes than are saved')
        if keep == state['cursor']:
            return project.status(name)
        if keep:
            chain = active_chain(name, head)
            state.update(take=chain[keep - 1][0], cursor=keep)
        else:
            # Always possible, also when a saved Before file is damaged or missing.
            state.update(take=None, cursor=0, anchor=None)
        write = dict(head, revision=uuid.uuid4().hex, before=state)
        project.write_head(name, write, 'truncate before')
        return project.status(name)


# --------------------------------------------------------------------------- status for the editor

def status(name, head):
    state = head_state(head)
    broken, seconds = None, 0.0
    if state['cursor']:
        try:
            seconds = film_frames(active_chain(name, head)) / 24
        except (OSError, ValueError, KeyError, TypeError) as exc:
            broken = str(exc)
    return {'story': state['story'], 'cursor': state['cursor'], 'broken': broken, 'seconds': seconds}


def scene_status(name, index, revision=None, metadata_mode=None):
    from .preview import valid_preview, available_preview_paths
    head = project.read_head(name)
    if revision and head and revision != head['revision']:
        raise ValueError('Film changed. Refresh the project status and select the scene again.')
    state = head_state(head)
    index = int(index)
    if not head or not 1 <= index <= state['cursor']:
        return {'before': index, 'missing': True}
    try:
        chain = active_chain(name, head)
    except storage.DamagedTakeError as exc:
        return {'before': index, 'revision': head['revision'], 'damaged': True,
                'error': f'{exc} Use Delete on this Before scene, then generate it again.'}
    ref, meta = chain[index - 1]
    paths = available_preview_paths(ref, metadata_mode)
    provenance = meta.get('provenance') or {}
    end = -sum(visible_frames(m) for _, m in chain[:index - 1])
    start = end - visible_frames(meta)
    return {'before': index, 'revision': head['revision'], 'label': meta.get('label', ''),
            'start_seconds': start / 24, 'end_seconds': end / 24, 'prompt': provenance.get('prompt', ''),
            'diagnostics': provenance.get('diagnostics'), 'take': ref, 'visible_frames': visible_frames(meta),
            'overlap_frames': int(meta['before']['overlap_frames']), 'method': meta['before']['method'],
            'context_frames': 0, 'audio_reference_windows': [],
            'thumbnail': storage.media_reference(paths['thumbnail']) if paths['thumbnail'].is_file() else None,
            'preview': storage.media_reference(paths['preview']) if valid_preview(paths['preview']) else None}


def thumbnails(name, revision):
    from .preview import scene_thumbnail
    head = project.read_head(name)
    if (head or {}).get('revision') != revision:
        raise ValueError('Film changed. Refresh the project status before loading miniatures.')
    rows = []
    for index, (ref, _) in enumerate(active_chain(name, head) if head else [], 1):
        image = scene_thumbnail(ref)
        rows.append({'before': index, 'take': _file(ref), 'image': storage.media_reference(image) if image else None})
    return {'revision': revision, 'scenes': rows}


# --------------------------------------------------------------------------- saved Before chains (history)

def _scan(name):
    folder = _before_dir(name)
    metas, damaged = {}, []
    if not folder.is_dir():
        return metas, damaged
    for path in sorted(folder.glob('*.safetensors')):
        relative = path.relative_to(storage.output_root()).as_posix()
        try:
            if path.is_symlink() or path.resolve().parent != folder:
                raise ValueError('Saved Before file points outside its project folder. Nothing was deleted.')
            meta = storage.read_take_header(relative)
            if not isinstance(meta.get('before'), dict):
                raise ValueError('Not a Before scene take')
            metas[relative] = (meta, path.stat().st_mtime_ns)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            damaged.append({'file': relative, 'name': path.name, 'error': str(exc)})
    return metas, damaged


def _ancestry(file, metas, scene_one_file):
    """Before 1..file from scanned headers, or None when it does not reach that Scene 1."""
    out, seen, current = [], set(), file
    while current in metas and current not in seen:
        seen.add(current)
        out.append(current)
        current = _file(metas[current][0]['before']['anchor'])
    if current != scene_one_file:
        return None
    out.reverse()
    if [metas[f][0]['before']['index'] for f in out] != list(range(1, len(out) + 1)):
        return None
    return out


def saved_chains(name):
    """Before chains on disk that continue the active Scene 1 (newest first)."""
    head = project.read_head(name)
    if not head:
        return {'head': None, 'active_before': 0, 'chains': [], 'damaged': []}
    scene_ref, _ = project.scene_take(name, head, 1)
    metas, damaged = _scan(name)
    state = head_state(head)
    try:
        active = [_file(r) for r, _ in active_chain(name, head)] if state['cursor'] else []
    except (OSError, ValueError, KeyError, TypeError):
        # A damaged or foreign active Before chain must not hide the restorable ones.
        active = []
    anchors = {_file(m['before']['anchor']) for m, _ in metas.values() if not _standalone(m)}
    chains = []
    for file, (meta, _) in metas.items():
        if file in anchors or _standalone(meta):
            continue
        files = _ancestry(file, metas, _file(scene_ref))
        if not files:
            continue
        shared = 0
        for left, right in zip(files, active):
            if left != right:
                break
            shared += 1
        chains.append({'take': {'file': file}, 'befores': len(files), 'label': meta.get('label', ''),
                       'seconds': sum(visible_frames(metas[f][0]) for f in files) / 24,
                       'created_at': meta.get('created_at'), 'active': files == active, 'shared': shared,
                       'prompts': [{'before': i + 1, 'label': metas[f][0].get('label', label(i + 1)),
                                    'prompt': str((metas[f][0].get('provenance') or {}).get('prompt') or '')[:160]}
                                   for i, f in enumerate(files)][shared:][:6]})
    # Prefixes of a listed chain are reachable by deleting Before scenes; list tips only.
    chains.sort(key=lambda c: (not c['active'], -(c['created_at'] or 0)))
    return {'head': head, 'active_before': len(active), 'chains': chains, 'damaged': damaged}


@project.exclusive_operation
def restore(name, take, revision):
    """Make a saved Before chain of the active Scene 1 active. Nothing is generated or deleted."""
    with project.commit_lock(name):
        head = project.read_head(name)
        if not head or head['revision'] != revision:
            raise ValueError('The saved film changed. Reopen Saved chains and choose again.')
        scene_ref, scene_meta = project.scene_take(name, head, 1)
        metas, _ = _scan(name)
        with storage.fresh_digests():
            # Verified reference {file, sha256}: old heads may name the take by a plain string.
            _, scene_meta, scene_ref = storage.read_take(scene_ref, streams=())
        files = _ancestry(_file(take), metas, _file(scene_ref))
        if not files or _standalone(metas[files[-1]][0]):
            raise ValueError('This Before chain does not continue the active Scene 1.')
        from . import integrity
        known = integrity.checksums(name, head=head)
        chain = []
        with storage.fresh_digests():
            for file in files:
                _, meta, ref = storage.read_take(integrity.reference(take if file == _file(take) else file, known), streams=())
                chain.append((ref, meta))
            verify_contents(chain, (scene_ref, scene_meta))
        state = head_state(head)
        story = state['story']
        for index, (_, meta) in enumerate(chain):
            item = {'name': meta.get('label') or label(index + 1),
                    'prompt': (meta.get('provenance') or {}).get('prompt', '') or '',
                    'refmods': (meta.get('provenance') or {}).get('scene_refmods', {'mode': 'INHERIT'})}
            duration = (meta.get('provenance') or {}).get('scene_duration_seconds')
            if duration is not None:
                item['duration_seconds'] = duration
            if index < len(story):
                story[index] = item
            else:
                story.append(item)
        state.update(story=story, take=chain[-1][0], cursor=len(chain), anchor=scene_ref)
        head = dict(head, revision=uuid.uuid4().hex, before=state)
        head.pop('review_before', None)
        project.write_head(name, head, 'restore before chain')
        return project.status(name)


def restore_journal(name, recovered, scene_one, known):
    """Recover only the recorded branch. Never guess between multiple lead-ins."""
    from . import integrity
    entry = next((e for e in reversed(project.read_history(name))
                  if _file(e.get('take')) == _file(recovered['take'])), {})
    state = entry.get('before')
    if not state:
        if 'before' not in entry or entry.get('review_before'):
            metas, damaged = _scan(name)
            if damaged or any(_file(m['before']['anchor']) == _file(scene_one[0]) for m, _ in metas.values()):
                recovered['review_before'] = True
        return
    try:
        if (not isinstance(state, dict) or type(state.get('cursor')) is not int
                or not 1 <= state['cursor'] <= MAX_STORY or not same_ref(state.get('anchor'), scene_one[0])):
            raise ValueError('Invalid Before journal entry')
        branch = dict(state, schema=SCHEMA, story=[])
        branch['take'] = integrity.reference(branch['take'], known)
        with storage.fresh_digests():
            chain = active_chain(name, dict(recovered, before=branch), verify=True)
            integrity.verify_known(chain, known)
            verify_contents(chain, scene_one)
        for index, (_, meta) in enumerate(chain, 1):
            item = {'name': meta.get('label') or label(index), 'prompt': ''}
            project._restore_scene_provenance(item, meta.get('provenance') or {})
            branch['story'].append(item)
        if validate_head_state(branch):
            raise ValueError('Invalid recovered Before cards')
        recovered['before'] = branch
    except (KeyError, TypeError, ValueError, OSError) as exc:
        LOG.warning('Review Before versions in Saved chains: %s', exc)
        recovered['review_before'] = True


def orphan_groups(name, head, kept_scenes=()):
    """Before takes outside the active film for Clean unused.

    Returns (keep, leftovers, protected, chains, damaged). An old single Before
    take of the active film is ordinary cleanup, like an old single scene. Kept
    unless the user confirms them separately: two or more linked Before scenes,
    every Before take while the project has no active film, and Before takes of
    a saved numbered chain that this cleanup keeps (``kept_scenes``: its take
    files) -- they are restorable together with that chain. A leftover
    temporary HQ SELECTED take is always cleanup. Damaged files are never deleted.
    """
    metas, damaged = _scan(name)
    keep = set()
    if head and head_state(head)['cursor']:
        keep = {_file(r) for r, _ in active_chain(name, head)}
    kept_scenes = set(kept_scenes)
    orphans = sorted(f for f in metas if f not in keep)
    anchors = {_file(m['before']['anchor']) for m, _ in metas.values() if not _standalone(m)}
    protected, chains, leftovers = set(), [], []
    for tip in orphans:
        if tip in anchors or _standalone(metas[tip][0]):
            continue
        segment, current = [], tip
        while current in metas and current not in keep and current not in segment:
            segment.append(current)
            current = _file(metas[current][0]['before']['anchor'])
        if len(segment) >= 2 or not head or current in kept_scenes:
            protected.update(segment)
            chains.append({'take': {'file': tip}, 'takes': len(segment), 'label': metas[tip][0].get('label', ''),
                           'kind': 'before chain', 'anchor': current})
    for file in orphans:
        if file not in protected:
            leftovers.append(file)
    return keep, leftovers, sorted(protected), chains, damaged


# --------------------------------------------------------------------------- jobs

REMAKE_ACTIONS = ('REGENERATE SELECTED', 'VARY SELECTED')


def make_job(name, action, run_mode, story, before_story, before_scene, head):
    """Job fields for GENERATE BEFORE and for actions on a selected Before card."""
    before_story = parse_story(before_story)
    if not head:
        raise ValueError('Generate Scene 1 first. Before scenes continue backwards from a saved Scene 1.')
    state = head_state(head)
    saved = state['cursor']
    if saved:
        # A Before chain of another Scene 1 is pending, never continued.
        scene_ref, _ = project.scene_take(name, head, 1)
        if not same_ref(state['anchor'], scene_ref):
            saved = 0
    if len(before_story) < saved:
        raise ValueError('The editor has fewer Before cards than the saved film. Click “Open project” to load them.')
    if action == ACTION:
        if run_mode == 'ONE SCENE':
            indices = list(range(saved, min(saved + 1, len(before_story))))
        else:
            indices = list(range(saved, len(before_story)))
        selected = 0
    else:
        selected = int(before_scene)
        if action == 'REPLACE SELECTED':
            raise ValueError('REPLACE SELECTED is not available for Before scenes. Use REGENERATE SELECTED or VARY SELECTED: '
                             'earlier Before scenes then become pending and are generated again.')
        if not saved:
            raise ValueError('No Before scene is saved for the current Scene 1. Run GENERATE BEFORE first.')
        if not 1 <= selected <= saved:
            raise ValueError(f'Select a saved Before scene (Before 1–{saved}) for this action.')
        if action in REMAKE_ACTIONS:
            indices = [selected - 1] if run_mode == 'ONE SCENE' else list(range(selected - 1, len(before_story)))
        else:
            indices = []
    for index in indices:
        if not before_story[index]['prompt'].strip():
            raise ValueError(f'{label(index + 1)} is empty. Write its prompt before running.')
    return {'story': before_story, 'indices': indices, 'scene': selected, 'saved': saved}


def required_models(job, metadata_mode='RECOVERY'):
    if job['action'] in ('PREVIEW SELECTED',):
        from .preview import valid_preview, available_preview_paths
        chain = active_chain(job['name'], job['head'])
        ref, _ = chain[job['before']['scene'] - 1]
        # The same file preview() looks for: a preview cached for the other metadata mode does not count.
        return [] if valid_preview(available_preview_paths(ref, metadata_mode)['preview']) else ['video_vae', 'audio_vae']
    if job['before']['indices']:
        return ['model', 'clip', 'video_vae', 'audio_vae']
    return ['video_vae', 'audio_vae'] if job.get('export_when_done') else []


# --------------------------------------------------------------------------- overlap and window

def _tokens(start, frames):
    return audio_latent_boundary(int(start) + int(frames)) - audio_latent_boundary(int(start))


def _anchor_window(anchor_ref, anchor_meta, kind, scene_one_info=None):
    """Where the overlap starts in the anchor (absolute frame) and how many frames it may use."""
    timeline = anchor_meta['timeline']
    if kind == 'scene':
        start, end = scene_one_info['first_kept'], scene_one_info['kept_end']
        return {'ref': anchor_ref, 'meta': anchor_meta, 'kind': kind, 'frame': start,
                'offset': start - int(timeline['start_frame']), 'available': end - start,
                'trim_in': scene_one_info['trim_in']}
    start = int(timeline['start_frame'])
    # Like forward continuation, which may copy up to the whole previous window: the overlap may
    # reach into the anchor's own hidden ending (short scenes with a long overlap, e.g. 73F / 39F).
    return {'ref': anchor_ref, 'meta': anchor_meta, 'kind': kind, 'frame': start, 'offset': 0,
            'available': int(timeline['end_frame']) - start, 'trim_in': 0}


def draft_anchor(name, head, index):
    """The saved beginning a Before draft leads into, or None for a pending anchor."""
    if not head:
        return None
    if index == 0:
        ref, meta, trim = scene_one_head(name, head)
        return _anchor_window(ref, meta, 'scene', trim)
    chain = continued_chain(name, head)
    if index <= len(chain):
        ref, meta = chain[index - 1]
        return _anchor_window(ref, meta, 'before')
    return None


def _probe(anchor, frames):
    """Time-reversed head of the anchor for AUTO risk analysis (never sampled)."""
    offset = 17 * (anchor['offset'] // 17)
    total = int(anchor['meta']['timeline']['end_frame']) - int(anchor['meta']['timeline']['start_frame'])
    frames = min(int(frames), 5 + 17 * ((total - offset - 5) // 17))
    video, audio, _ = storage.read_head_slices(anchor['ref'], offset, frames)
    import comfy.nested_tensor
    return {'samples': comfy.nested_tensor.NestedTensor((video.flip(2), audio.flip(-1))),
            LATENT_TIMELINE_KEY: H3Timeline(0, frames, 0).as_dict()}


def choose_overlap(video, anchor):
    """Hidden ending length K and its report, mirroring scene_context()."""
    from . import continuity
    from .core.duration import duration_plan
    from .runtime.direct_core import resolve_context_frames
    mode = str(video.get('continuity_mode', continuity.MANUAL)).upper()
    plan_context = int(video['overlap_frames']) if video.get('duration_mode') == 'NEW SECONDS' else 0
    preliminary = duration_plan(video, plan_context)['frames']
    available = int(anchor['available'])
    soft = int(video['audio_soft_steps']) if video['audio_continuity'] == 'SOFT' else None
    if mode == continuity.MANUAL:
        context = resolve_context_frames(video['overlap_frames'], available, preliminary)
        report = continuity.manual_report(context, bool(video['preserve_audio']))
    else:
        pool = continuity.candidates(mode, available, preliminary)
        if soft is not None:
            pool = [k for k in pool if _tokens(anchor['frame'], k) > soft]
            if not pool:
                raise ValueError('AUTO continuity has no overlap with a hard core for this SOFT width. '
                                 'Use a longer scene/source overlap or SOFT 100 ms.')
        probe = _probe(anchor, max(pool))
        report = continuity.choose_overlap(probe, preliminary, mode, video['preserve_audio'], max_context_frames=max(pool))
        chosen = [k for k in pool if k <= report['selected_frames']]
        report.update(selected_frames=max(chosen) if chosen else min(pool), candidates=list(pool),
                      reason=report['reason'] + ' (analysed at the beginning of the next scene)')
        context = resolve_context_frames(report['selected_frames'], available, preliminary)
    if soft is not None and soft >= _tokens(anchor['frame'], context):
        raise ValueError(f"SOFT {soft * 25} ms needs a hard protected core, but {context}F has only "
                         f"{_tokens(anchor['frame'], context)} audio tokens here. Use 22F overlap or SOFT 100 ms.")
    return context, report


def window(video, context):
    from .core.duration import duration_plan
    duration = duration_plan(video, context)
    frames = duration['frames']
    if video_steps_for_pixel_frames(frames) - video_steps_for_pixel_frames(context) < MIN_FREE_STEPS:
        raise ValueError('The scene is too short for its pinned ending. Make it longer or use a shorter overlap.')
    return frames, duration


def phase_start(anchor_frame, frames, context):
    """Window start 0, 1 or 2: the ending lies on the 40 Hz phase of the frames it copies."""
    return (int(anchor_frame) - (int(frames) - int(context))) % 3


def preflight(job, video, name, head):
    """Check every queued Before window before the first sample (MANUAL exactly, AUTO optimistically)."""
    from . import continuity
    from .core.audio_transition import normalize_settings
    from .film_planner import scene_settings
    scene_ref, scene_meta, info = scene_one_head(name, head)
    chain = continued_chain(name, head)
    indices = job['before']['indices']
    if not indices:
        return
    first = indices[0]
    anchor = (_anchor_window(scene_ref, scene_meta, 'scene', info) if first == 0 else
              _anchor_window(chain[first - 1][0], chain[first - 1][1], 'before'))
    available, frame = anchor['available'], anchor['frame']
    for index in indices:
        scene = normalize_settings(scene_settings(video, job['before']['story'][index]))
        try:
            if str(scene.get('continuity_mode', continuity.MANUAL)).upper() == continuity.MANUAL:
                context = int(scene['overlap_frames'])
                if context > available:
                    what = 'Scene 1 keeps' if index == 0 else f'{label(index)} covers'
                    raise ValueError(f'{what} only {available} frames; a {context}F overlap does not fit. '
                                     'Use a shorter overlap or a longer scene.')
                frames, _ = window(scene, context)
                if frame is not None:
                    if scene['audio_continuity'] == 'SOFT' and scene['audio_soft_steps'] >= _tokens(frame, context):
                        raise ValueError(f"SOFT {scene['audio_soft_steps'] * 25} ms needs a longer overlap. Use 22F or SOFT 100 ms.")
                    frame = phase_start(frame, frames, context)
            else:
                context = min(continuity.candidates(scene['continuity_mode'], available,
                                                    window(scene, 5)[0]))
                frames, _ = window(scene, context)
                frame = None  # The sampler's source-dependent overlap may change the next phase.
        except ValueError as exc:
            raise ValueError(f'{label(index + 1)} cannot continue backwards: {exc} '
                             'No scene was generated by this run; change the settings or durations first.') from exc
        available = frames


# --------------------------------------------------------------------------- conditioning and target

def _drop_keyframes(conditioning, first_hidden):
    output = []
    for embedding, metadata in conditioning:
        md = dict(metadata)
        if 'minimax_keyframes' in md:
            md['minimax_keyframes'] = [k for k in (md['minimax_keyframes'] or [])
                                       if float(k.get('resolved_frame_index', k.get('frame_index', 0))) < first_hidden]
        output.append([embedding, md])
    return output


def _add_keyframes(conditioning, keyframes):
    output = []
    for embedding, metadata in conditioning:
        md = dict(metadata)
        md['minimax_keyframes'] = list(md.get('minimax_keyframes') or []) + [dict(k) for k in keyframes]
        output.append([embedding, md])
    return output


def build_target(conditioning, target, *, frames, context, start, head_video, head_audio, method, audio_mode,
                 soft_steps=4, image=None, video_vae=None):
    """Pin, guide or image-anchor the hidden ending of a Before window.

    Returns (conditioning, sampler_target, protected_target). ``protected_target``
    is the authoritative copy whose mask==0 values are restored after sampling
    (``None`` means the sampler target itself).
    """
    import comfy.nested_tensor
    from comfy.ldm.minimax.model import FRAME_RESCALE
    from .runtime.direct_core import (_extract_h3_av_streams, _mask_streams, _require_h3_av_mask_support,
                                      _align_target_audio_to_timeline)
    from .runtime.h3_mask_compat import ensure_h3_denoise_mask_velocity_compat
    from .core.audio_transition import ramp_values
    _require_h3_av_mask_support()
    ensure_h3_denoise_mask_velocity_compat()
    video, audio = _extract_h3_av_streams(target, 'Before target')
    if pixel_frames_for_video_steps(video.shape[2]) != int(frames):
        raise ValueError('Before window length differs from its plan')
    timeline = H3Timeline(int(start), int(start) + int(frames), 0)
    audio, _ = _align_target_audio_to_timeline(audio, timeline)
    steps = video_steps_for_pixel_frames(context)
    first_hidden = int(frames) - int(context)
    tokens = _tokens(timeline.start_frame + first_hidden, context)
    if video.shape[2] - steps < MIN_FREE_STEPS:
        raise ValueError('The pinned ending leaves no room to generate this scene.')
    if head_video is not None and (tuple(head_video.shape[:3]) != (1, 24, steps)
                                   or tuple(head_video.shape[-2:]) != tuple(video.shape[-2:])):
        raise ValueError('The beginning of the next scene has another size than this scene. Use the film resolution.')
    if audio_mode != 'OFF' and (head_audio is None or tuple(head_audio.shape) != (1, 32, 2, tokens)):
        raise ValueError('The audio of the next scene does not fit this ending')
    video_mask, audio_mask = _mask_streams(target, video, audio)
    pinned_audio, pinned_audio_mask = audio.clone(), audio_mask.clone()
    if audio_mode != 'OFF':
        pinned_audio[..., -tokens:] = head_audio.to(device=audio.device, dtype=audio.dtype)
        pinned_audio_mask[..., -tokens:] = 0.0
        if audio_mode == 'SOFT':
            if soft_steps >= tokens:
                raise ValueError('Soft Before audio must leave a hard protected core')
            ramp = list(reversed(ramp_values(int(soft_steps))))
            pinned_audio_mask[..., -tokens:-tokens + int(soft_steps)] = torch.tensor(
                ramp, device=pinned_audio_mask.device, dtype=pinned_audio_mask.dtype)
    conditioning = _drop_keyframes(conditioning, first_hidden)

    def latent(v, a, vm, am):
        out = dict(target)
        out['samples'] = comfy.nested_tensor.NestedTensor((v, a))
        out['noise_mask'] = comfy.nested_tensor.NestedTensor((vm, am))
        out[LATENT_TIMELINE_KEY] = timeline.as_dict()
        return out

    if method == 'LAST FRAME':
        if image is None or video_vae is None:
            raise ValueError('LAST FRAME needs the first picture of the next scene and the video VAE')
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3AddGuide
        from .native import values
        sampler_target = latent(video.clone(), pinned_audio, video_mask, pinned_audio_mask)
        conditioning = values(MiniMaxH3AddGuide.execute(positive=conditioning, latent=sampler_target,
                                                        vae=video_vae, image=image, frame_idx=first_hidden))[0]
        return conditioning, sampler_target, None
    pinned_video, pinned_video_mask = video.clone(), video_mask.clone()
    pinned_video[:, :, -steps:] = head_video.to(device=video.device, dtype=video.dtype)
    pinned_video_mask[:, :, -steps:] = 0.0
    protected = latent(pinned_video, pinned_audio, pinned_video_mask, pinned_audio_mask)
    if method == 'PROTECTED':
        return conditioning, protected, None
    if method != 'GUIDE':
        raise ValueError(f'Unknown continuation method {method!r}')
    from .runtime.tail_guide import require_guides
    require_guides()
    keyframes = [{'resolved_frame_index': first_hidden, 'latent': head_video.clone()}]
    guided_video, guided_mask = video.clone(), video_mask.clone()
    guided_video[:, :, -steps:] = 0.0
    guided_mask[:, :, -steps:] = 1.0
    guided_audio, guided_audio_mask = pinned_audio, pinned_audio_mask
    if audio_mode == 'HARD':
        # The audio guide starts on the 40 Hz token where the hidden ending begins.
        first_token = audio_latent_boundary(timeline.start_frame + first_hidden) - audio_latent_boundary(timeline.start_frame)
        keyframes.append({'resolved_frame_index': first_token / FRAME_RESCALE, 'audio_latent': head_audio.clone()})
        guided_audio, guided_audio_mask = pinned_audio.clone(), pinned_audio_mask.clone()
        guided_audio[..., -tokens:] = 0.0
        guided_audio_mask[..., -tokens:] = 1.0
    conditioning = _add_keyframes(conditioning, keyframes)
    return conditioning, latent(guided_video, guided_audio, guided_mask, guided_audio_mask), protected


def anchor_head(anchor, context, video_vae, method, audio_mode, frame_cache=None):
    """Video steps, audio tokens and (LAST FRAME) the picture where the overlap starts."""
    from .export.media_io import _decode_video
    offset = int(anchor['offset'])
    exact = offset % 17 == 0
    head_video = head_audio = image = None
    if audio_mode != 'OFF':
        head_audio = read_audio_window(anchor['ref'], anchor['meta'], anchor['frame'], anchor['frame'] + context)
    if exact and method != 'LAST FRAME':
        head_video, _, _ = storage.read_head_slices(anchor['ref'], offset, context)
    if not exact or method == 'LAST FRAME':
        if video_vae is None:
            raise ValueError('Connect the video VAE: the beginning of the next scene must be decoded for this Before scene.')
        key = (_file(anchor['ref']), offset, context)
        images = (frame_cache or {}).get(key)
        if images is None:
            from .runtime.memory import dynamic_vram_enabled, prepare_decode, decode_with_oom_retry
            meta = anchor['meta']
            count = int(meta['timeline']['end_frame']) - int(meta['timeline']['start_frame'])
            latent_video = storage.read_decode_video(anchor['ref'], base=True)
            if dynamic_vram_enabled():
                prepare_decode()
            decoded = decode_with_oom_retry(lambda: _decode_video(video_vae, latent_video, count, 1))
            images = decoded[offset:offset + context, ..., :3].to(dtype=torch.float32).clamp(0, 1).contiguous().clone()
            del decoded, latent_video
            if frame_cache is not None:
                frame_cache.clear()
                frame_cache[key] = images
        if method == 'LAST FRAME':
            image = images[:1].clone()
        if not exact and method != 'LAST FRAME':
            encoded = video_vae.encode(images)
            if encoded.ndim != 5 or tuple(encoded.shape[:3]) != (1, 24, video_steps_for_pixel_frames(context)):
                raise ValueError('The video VAE returned an incompatible encoding of the next scene beginning')
            head_video = encoded.detach().to(device='cpu').contiguous().clone()
    return head_video, head_audio, image, 'latent' if exact else 'encoded'


def _strip_follow_audio(media, refs):
    """Follow-scenes audio and video start at Scene 1; Before scenes do not receive them.

    This includes a Follow soundtrack whose video slot was replaced by a direct input.
    Labels keep the original numbering (Before drafts use it) and are remapped here.
    """
    from .references import prepare_media, reference_slots, GROUPS, _ordinal_counts
    from .audio_timeline import is_track
    from .video_timeline import is_track as is_video_track
    if not media:
        return media, refs, False
    full = prepare_media(media, validate_audio=False)
    tracks = [key for key, value in full['ref_audios'].items() if is_track(value)]
    videos = [key for key, value in full['ref_videos'].items() if is_video_track(value)]
    sounds = [key for key, value in full['ref_video_audios'].items() if is_track(value)]
    if not tracks and not videos and not sounds:
        return media, refs, False
    active = dict(full)
    active.update({group: (dict(full[group]) if refs else {}) for group in GROUPS})
    for key in tracks:
        active['ref_audios'].pop(key, None)
    for key in videos:
        active['ref_videos'].pop(key, None)
        active['ref_video_audios'].pop('ref_video_audio_' + key.rsplit('_', 1)[-1], None)
    for key in sounds:
        active['ref_video_audios'].pop(key, None)
    before_slots, after = reference_slots(full), reference_slots(active)
    active['_inactive_targets'] = sorted(set(before_slots) - set(after))
    active['_marker_remap'] = {marker: after.get(target, '') for target, marker in before_slots.items()}
    active['_ordinal_counts'] = _ordinal_counts(before_slots if refs else {})
    return prepare_media(active), True, True


def _seed(job, settings, index, anchor_meta, saved_meta):
    from .engine import _meta_seed
    widget = int(settings['seed']) % (2**64)
    first = job['before']['indices'][0]
    if job['action'] in REMAKE_ACTIONS and index == first:
        saved = _meta_seed(saved_meta)
        bump = 1 if job['action'] == 'VARY SELECTED' else 0
        if saved is not None:
            return (saved + bump) % (2**64)
        return (widget + bump) % (2**64)
    if not settings.get('increment_seed'):
        return widget
    previous = _meta_seed(anchor_meta)
    # Scene N+1 uses seed + 1; Before scenes walk the other way.
    if previous is not None:
        return (previous - 1) % (2**64)
    return (widget - index - 1) % (2**64)


def _refmod_plan(refmod_support, config, card, index, pipeline, allow_audio):
    try:
        # A Before scene is never the first scene of the film for policy purposes.
        return refmod_support.plan(config, card, 1, pipeline, allow_audio)
    except ValueError as exc:
        raise ValueError(str(exc).replace('Scene 2', label(index + 1), 1)) from exc


# --------------------------------------------------------------------------- generation

def run(job, video, settings, model=None, clip=None, video_vae=None, audio_vae=None, media=None, preview=True,
        crf=18, runner=None, notify=None, status=None, graph_snapshot=None, metadata_mode='RECOVERY',
        hq_settings=None, refiner_model=None, api_prompt=None, render_node_id=None, refmods=None,
        api_workflow=None, _report=None, **_unused):
    """Generate the queued Before scenes, nearest to Scene 1 first. Each one is saved immediately."""
    import comfy.model_management as mm
    from . import hq, cache, recovery, refmods as refmod_support
    from .core.audio_transition import normalize_settings
    from .film_planner import scene_settings
    from .native import NativeRunner
    from .preview import preview_scene
    from .runtime.memory import cleanup_dynamic_vram
    from .runtime.prefix_guard import restore_protected_prefix
    from .version import VERSION
    runner = runner or NativeRunner()
    name, head = job['name'], job['head']
    plan = job['before']
    story, indices = plan['story'], plan['indices']
    warnings, timings = [], []

    def phase(text, index=None):
        if _report:
            _report.phase(text, None if index is None else index + 1)
        if status:
            status(text, None if index is None else label(index + 1))

    if not indices:
        state = head_state(head)
        return {'project': name, 'head': head, 'preview': None, 'timings': [], 'version': VERSION, 'kind': 'idle',
                'summary': (f"All {state['cursor']} Before scene(s) are saved; nothing was generated. "
                            'Add one with + Before, or select a Before card and use REGENERATE SELECTED / VARY SELECTED.')
                if story else 'There is no Before scene to generate. Click + Before and write its prompt.'}
    hq_mode = str((hq_settings or {}).get('mode', 'OFF')).upper()
    if hq_mode == 'UPSCALE + REFINE' and refiner_model is None:
        raise ValueError('UPSCALE + REFINE needs the clean refiner model input. Connect the refiner branch '
                         '(06 Sage → optional 13a Refiner LoRA → 13b Refiner VEDA) to Render & Export → refiner_model.')
    video = normalize_settings(video)
    if float(settings.get('cfg', 1)) != 1.0:
        warnings.append('H3 normally uses CFG 1. Other values can change audio/video timing.')
    if float(settings.get('denoise', 1)) != 1.0:
        warnings.append('Denoise below 1 can desync audio from video on continuation.')
    if int(video.get('audio_history_frames', 0)) and video['preserve_audio']:
        warnings.append('Extra audio history is not used by Before scenes; the protected audio ending is.')
    preflight(job, video, name, head)
    if _report:
        _report.note_warnings(warnings)
    refmod_config = refmod_support.settings(**{k: v for k, v in (refmods or {}).items() if k in refmod_support.FIELDS})
    refmod_plans = {i: _refmod_plan(refmod_support, refmod_config, story[i], i, video['pipeline'],
                                    (media or {}).get('use_reference_audio', True)) for i in indices}
    refmod_session = refmod_support.Session()
    refmod_session.validate(refmod_plans.values())
    scene_ref, scene_meta, scene_info = scene_one_head(name, head)
    # Full checksum of Scene 1 and of the saved Before scenes this run continues.
    _, scene_meta, scene_ref = storage.read_take(scene_ref, streams=())
    saved = continued_chain(name, head, verify=True)
    if saved:
        verify_contents(saved, (scene_ref, scene_meta))
    saved_video = (scene_meta.get('provenance') or {}).get('video') or {}
    if saved_video.get('width') and (int(video['width']), int(video['height'])) != (int(saved_video['width']), int(saved_video['height'])):
        raise ValueError(f"Resolution changed after reload: project is {saved_video['width']}×{saved_video['height']}, "
                         f"node is {video['width']}×{video['height']}. Open project (settings restore) or set the same size.")
    requested_video = dict(video)
    first = indices[0]
    anchor_ref, anchor_meta = (scene_ref, scene_meta) if first == 0 else saved[first - 1]
    frame_cache = {}
    for position, index in enumerate(indices):
        mm.throw_exception_if_processing_interrupted()
        scene_warnings_from = len(warnings)
        if not project.same_head(project.read_head(name), head):
            raise RuntimeError('The project changed before this scene started. Open the project again and run '
                               'from its current scene. No sampling was started.')
        started = time.perf_counter()
        if position:
            cleanup_dynamic_vram()
        phase('Reading the beginning of the next scene', index)
        card = story[index]
        scene_video = normalize_settings(scene_settings(requested_video, card))
        kind = 'scene' if index == 0 else 'before'
        anchor = _anchor_window(anchor_ref, anchor_meta, kind, scene_info)
        context, continuity_report = choose_overlap(scene_video, anchor)
        frames, duration = window(scene_video, context)
        start = phase_start(anchor['frame'], frames, context)
        method = scene_video.get('continuation_method', 'PROTECTED')
        audio_mode = scene_video['audio_continuity']
        head_video, head_audio, image, source = anchor_head(anchor, context, video_vae, method, audio_mode, frame_cache)
        delivery_tail = None
        if (anchor_meta.get('delivery') or {}).get('enabled') and source == 'latent' and method != 'LAST FRAME':
            delivery_tail, _, _ = storage.read_head_slices(anchor_ref, anchor['offset'], context, delivery=True)
        scene_hq = hq.validate_chain(hq_settings, scene_video['width'], scene_video['height'], scene_meta)
        t_read = time.perf_counter()
        saved_meta = saved[index][1] if index < len(saved) else None
        seed = _seed(job, settings, index, anchor_meta, saved_meta)
        refs = scene_video['reference_policy'] == 'EVERY SCENE'
        scene_media, refs, stripped = _strip_follow_audio(media, refs) if scene_video['pipeline'] == 'REF2VA' else (media, refs, False)
        if stripped:
            warnings.append(f'{label(index + 1)}: follow-scenes audio starts at Scene 1 and is not used before it.')
        refmod_plan = refmod_plans[index]
        if refmod_plan['entries'] or refmod_support.PROMPT_ALIAS.search(card['prompt']):
            scene_media = dict(scene_media or {}, _refmods=refmod_plan, _refmod_session=refmod_session)
        condition_video = dict(scene_video, frames=frames, last_frame_usage='LAST SCENE', _has_source=True,
                               _is_last_scene=False, _effective_overlap_frames=context)
        phase('Preparing prompt and references', index)
        conditioning, target = runner.condition(clip, video_vae, audio_vae, card['prompt'], condition_video, scene_media, refs)
        conditioning, target, protected = build_target(
            conditioning, target, frames=frames, context=context, start=start, head_video=head_video,
            head_audio=head_audio, method=method, audio_mode=audio_mode, soft_steps=scene_video['audio_soft_steps'],
            image=image, video_vae=video_vae)
        del head_video, head_audio, image
        snapshot = None
        if recovery.enabled(metadata_mode):
            snapshot = recovery.scene_snapshot(graph_snapshot, job, 0, dict(scene_video, frames=frames), settings,
                                               seed, scene_hq, project_values={
                                                   'action': ACTION, 'before_data': json.dumps(story, ensure_ascii=False),
                                                   'before_scene': index + 1, 'selected_scene': 1})
        cleanup_dynamic_vram()
        t_cond = time.perf_counter()
        phase('Generating Before scene', index)
        scene_model = refmod_support.prepare_model(model, refmod_plan)
        dynamic_refs = bool(refmod_plan['entries'] and refmod_plan.get('controls', {}).get('step_enabled'))
        cache_token = f"{name}:before{index + 1}:{seed}:{time.monotonic_ns()}"
        cache_preflight = cache.prepare_run(scene_model, cache_token, settings, prompt=api_prompt,
                                            render_node_id=render_node_id, workflow=api_workflow,
                                            block_reason='RefMod Step Curve changes conditioning during sampling.' if dynamic_refs else None)
        try:
            LOG.info('[LongForge %s] %s · starting sampler (%s configured steps)', VERSION, label(index + 1),
                     settings.get('steps', '?'))
            sampled = runner.sample(scene_model, conditioning, target, settings, seed)
        except BaseException:
            cache.finish_run(scene_model, aborted=True)
            raise
        cache_report = cache.finish_run(scene_model)
        inactive = cache_report if cache_report and not cache_report.get('active') else (
            cache_preflight if cache_preflight and not cache_preflight.get('active') else None)
        if inactive:
            text = f"Native Cache bypassed: {inactive.get('reason')}"
            if text not in warnings:
                warnings.append(text)
        t_sample = time.perf_counter()
        result, guard = restore_protected_prefix(protected if protected is not None else target, sampled)
        result.pop('noise_mask', None)
        phase('Upscaling scene' if scene_hq['mode'] == 'UPSCALE' else
              'Upscaling and refining scene' if scene_hq['mode'] != 'OFF' else 'Keeping native delivery', index)
        delivery, hq_report = hq.finish_video(result, conditioning, scene_hq, settings, seed, runner, refiner_model,
                                              video_vae=video_vae, scene_video=condition_video, media=scene_media,
                                              pinned_tail=delivery_tail)
        if delivery is not None:
            result[storage.DELIVERY_VIDEO_KEY] = delivery
        t_hq = time.perf_counter()
        phase('Saving Before scene', index)
        info = {'schema': 1, 'index': index + 1,
                'anchor': {'file': _file(anchor_ref), 'sha256': anchor_ref['sha256']},
                'anchor_kind': kind, 'anchor_frame': int(anchor['frame']), 'overlap_frames': int(context),
                'source': source, 'method': method, 'audio_continuity': audio_mode,
                'soft_steps': int(scene_video['audio_soft_steps']) if audio_mode == 'SOFT' else 0,
                'trim_in_frame': int(anchor['trim_in'])}
        diagnostics = {'before': index + 1, 'duration': duration, 'continuation_method': method,
                       'actual_seed': seed, 'continuity': continuity_report,
                       'effective_overlap_frames': context, 'configured_overlap_frames': int(scene_video['overlap_frames']),
                       'effective_audio_history_frames': 0, 'audio_history_suppressed': False,
                       'audio_continuity': audio_mode, 'overlap_source': source,
                       'audio_transition': ({'schema': 1, 'mode': 'SOFT', 'soft_steps': int(scene_video['audio_soft_steps']),
                                             'position': 'start of hidden ending'} if audio_mode == 'SOFT' else None),
                       'prefix_guard': guard, 'hq': hq_report, 'refmods': refmod_plan}
        if cache_report:
            diagnostics['native_cache'] = cache_report
        record = {'prompt': card['prompt'], 'video': requested_video, 'sampling': dict(settings, actual_seed=seed),
                  'hq': scene_hq, 'hq_report': hq_report, 'prefix_guard': guard,
                  'effective_audio_history_frames': 0, 'diagnostics': diagnostics, 'longforge_version': VERSION,
                  'refmod_settings': refmod_config,
                  'refmods': dict(refmod_plan, entries=[{k: v for k, v in e.items() if k != 'metadata'}
                                                        for e in refmod_plan['entries']]),
                  'scene_refmods': card.get('refmods', {'mode': 'INHERIT'})}
        from .semantic_bridge import describe as describe_semantic_bridge
        semantic = describe_semantic_bridge(clip)
        if semantic:
            record['semantic_bridge'] = semantic
        if 'duration_seconds' in card:
            record['scene_duration_seconds'] = float(card['duration_seconds'])
        if cache_report:
            record['native_cache'] = cache_report
        if snapshot:
            record['recovery'] = snapshot
        row = {'scene': None, 'before': index + 1, 'seed': seed, 'source_read_seconds': t_read - started,
               'conditioning_seconds': t_cond - t_read, 'sampling_seconds': t_sample - t_cond,
               'hq_seconds': t_hq - t_sample, 'hq_report': hq_report, 'continuity': continuity_report,
               'diagnostics': diagnostics, 'warnings': list(warnings[scene_warnings_from:])}
        if cache_report:
            row['native_cache'] = cache_report
        if _report:
            record['night_run'] = _report.take_metadata(dict(row, scene=index + 1, total_seconds=t_hq - started))
        head, new_ref, new_meta = commit(name, head, result, card.get('name') or label(index + 1), index + 1,
                                         story, record, info, scene_ref)
        t_save = time.perf_counter()
        row['save_seconds'] = t_save - t_hq
        if _report:
            _report.scene_saved(head, dict(row, scene=index + 1, total_seconds=t_save - started))
        del conditioning, target, sampled, scene_model, protected, delivery
        preview_path, preview_error = None, None
        if preview:
            phase('Preparing scene preview', index)
            try:
                from .runtime.memory import prepare_decode, decode_with_oom_retry
                prepare_decode()
                preview_path = str(decode_with_oom_retry(lambda: preview_scene(
                    result, video_vae, audio_vae, new_ref, 0, metadata_mode=metadata_mode, meta=new_meta,
                    tail=context)))
            except mm.InterruptProcessingException:
                raise
            except Exception as exc:
                preview_error = f'{type(exc).__name__}: {exc}'
                LOG.warning('Before scene saved; preview failed: %s', preview_error)
        end = time.perf_counter()
        row['preview_seconds'] = end - t_save
        if preview_error:
            row['preview_error'] = preview_error
        if _report:
            _report.scene_saved(head, dict(row, scene=index + 1, total_seconds=end - started))
        timings.append(row)
        LOG.info('[LongForge %s] %s · source %.2fs · conditioning %.2fs · sampler %.2fs · HQ %.2fs · save %.2fs',
                 VERSION, label(index + 1), row['source_read_seconds'], row['conditioning_seconds'],
                 row['sampling_seconds'], row['hq_seconds'], row['save_seconds'])
        if notify:
            notify(head, row, preview_path)
        anchor_ref, anchor_meta = new_ref, new_meta
        del result
    state = head_state(head)
    chain = active_chain(name, head)
    before_seconds = film_frames(chain) / 24
    summary = (f"Saved {label(state['cursor'])} ({state['cursor']}/{len(story)} Before) · "
               f"{before_seconds:.2f}s before Scene 1")
    if job['action'] == 'VARY SELECTED':
        # The varied scene is the first one of this run; ALL PENDING continues with other seeds.
        summary += f" · seed {timings[0]['seed']} (previous + 1)"
    elif job['action'] == 'REGENERATE SELECTED':
        summary += f" · seed {timings[0]['seed']} (same)"
    selected = timings[-1].get('continuity') or {}
    summary += f" · overlap {int(selected.get('selected_frames', 0))}F {timings[-1]['diagnostics']['continuation_method']}"
    if any(row['diagnostics']['overlap_source'] == 'encoded' for row in timings):
        summary += ' · Scene 1 trim start re-encoded'
    if timings[-1].get('preview_error'):
        summary += ' · preview failed; scene is saved'
    if warnings:
        summary += ' · ' + warnings[-1]
    return {'project': name, 'head': head, 'preview': None, 'timings': timings, 'summary': summary,
            'warnings': warnings, 'version': VERSION, 'kind': 'before'}


def preview(job, video_vae, audio_vae, crf=18, metadata_mode='RECOVERY', status=None):
    """PREVIEW SELECTED on a Before card: decode only that scene (its hidden ending removed)."""
    from .preview import valid_preview, available_preview_paths, preview_scene
    from .version import VERSION
    index = job['before']['scene']
    chain = active_chain(job['name'], job['head'])
    if not 1 <= index <= len(chain):
        raise ValueError('Select a saved Before scene to preview')
    if status:
        status('Preparing scene preview', label(index))
    ref, meta = chain[index - 1]
    path = available_preview_paths(ref, metadata_mode)['preview']
    if not valid_preview(path):
        latent, meta, ref = storage.load_output_latent(ref)
        path = preview_scene(latent, video_vae, audio_vae, ref, 0, crf, meta, metadata_mode,
                             tail=int(meta['before']['overlap_frames']))
    return {'project': job['name'], 'head': job['head'], 'preview': str(path), 'timings': [], 'kind': 'preview',
            'scene': None, 'before': index, 'version': VERSION, 'summary': f"Preview {label(index)} · {meta.get('label', '')}"}


# --------------------------------------------------------------------------- export

def export_plan(project_dir, takes, befores, leading=0):
    """Film-order Before parts and the state of the “Before 1 → Scene 1” join."""
    from .export.trim import scene_settings as trim_settings
    scene_ref, scene_meta = takes[0]
    trim = trim_settings(project_dir, scene_ref, scene_meta)
    start = int(scene_meta['timeline']['start_frame']) + max(int(scene_meta.get('context_frames', 0)), int(leading))
    first_kept = start + int(trim['in_frame'])
    parts, offset = [], 0
    ordered = list(reversed(befores))          # Before N ... Before 1
    for i, (ref, meta) in enumerate(ordered):
        info, timeline = meta['before'], meta['timeline']
        frames = int(timeline['end_frame']) - int(timeline['start_frame'])
        parts.append({'index': int(info['index']), 'ref': ref, 'meta': meta, 'start': int(timeline['start_frame']),
                      'frames': frames, 'overlap': int(info['overlap_frames']), 'visible': frames - int(info['overlap_frames']),
                      'offset': offset, 'method': info['method'], 'audio': info['audio_continuity'],
                      'soft': int(info['soft_steps'])})
        if i + 1 < len(ordered):
            following = ordered[i + 1][1]['timeline']
            if int(info['anchor_frame']) != int(following['start_frame']):
                raise ValueError(f"{label(info['index'])} does not start its overlap at the beginning of the scene after it.")
            offset += int(timeline['end_frame']) - int(info['overlap_frames']) - int(info['anchor_frame'])
            if offset % 3:
                raise ValueError('Before scene audio phases disagree. Regenerate the Before scenes.')
    continuous = join_is_continuous(befores[0][1], {'first_kept': first_kept})
    return {'parts': parts, 'frames': sum(p['visible'] for p in parts), 'continuous': continuous,
            'scene_one_first_frame': first_kept, 'scenes': len(parts)}


def _join_label(parts, i):
    left = parts[i]
    right = label(parts[i + 1]['index']) if i + 1 < len(parts) else 'Scene 1'
    return f"{label(left['index'])} → {right}"


def choose_reverse_cut(left, visible, right, mode, allowed=True):
    """Mirror of choose_stream_cut: show r frames of the left hidden ending, skip r right frames."""
    from .export.video_seam import VIDEO_AUTO_V2, MAX_REWIND, _score
    baseline = _score(left[:visible], right, 0)
    if not math.isfinite(baseline):
        # An edited range may contain a single frame, too short for a motion score.
        return 0, {'mode': mode, 'decision': 'native', 'native_score': None, 'selected_score': None, 'rewind': 0}
    report = {'mode': mode, 'decision': 'native', 'native_score': baseline, 'selected_score': baseline, 'rewind': 0}
    if not allowed or mode != VIDEO_AUTO_V2:
        return 0, report
    best_r, best_score = 0, baseline
    for rewind in range(1, MAX_REWIND + 1):
        if visible + rewind > int(left.shape[0]) or rewind + 1 >= int(right.shape[0]):
            continue
        score = _score(left[:visible + rewind], right, rewind)
        if score < best_score:
            best_r, best_score = rewind, score
    improvement = baseline - best_score
    if best_r and improvement >= 0.002 and improvement / max(baseline, 1e-9) >= 0.10:
        report.update(decision='rewind', selected_score=best_score, rewind=best_r)
        return best_r, report
    return 0, report


def film_chunks(plan, video_vae, repair_video, reports, status, forward):
    """Exported Before frames, then the ordinary film stream shifted by their length."""
    import comfy.model_management
    from .export.media_io import _decode_video
    from .export.video_seam import VIDEO_AUTO_V2, VIDEO_NATIVE, MAX_REWIND
    parts = plan['parts']
    mode = VIDEO_AUTO_V2 if repair_video else VIDEO_NATIVE
    emitted, pending, dimensions = 0, None, None

    def flush(right, i):
        nonlocal emitted
        images, part, skip = pending
        last = i + 1 == len(parts)
        allowed = part['method'] != 'LAST FRAME' and (not last or plan['continuous']) and right is not None
        if right is None:
            rewind, report = 0, {'mode': mode, 'decision': 'native', 'rewind': 0}
        else:
            rewind, report = choose_reverse_cut(images, part['visible'], right, mode, allowed)
        if last and not plan['continuous']:
            report.update(decision='cut', note='Scene 1 trim start changed after Before 1 was generated')
        report.update(join_label=_join_label(parts, i), join_from_before=part['index'], join_to_scene=None,
                      join_to_before=parts[i + 1]['index'] if not last else None, context_frames=part['overlap'],
                      direction='before', continuation_method=part['method'])
        if reports is not None:
            reports.append(report)
        chunk = images[skip:part['visible'] + rewind]
        position = emitted
        emitted += len(chunk)
        return (position, chunk), rewind

    for i, part in enumerate(parts):
        comfy.model_management.throw_exception_if_processing_interrupted()
        if status:
            status(f"Decoding {label(part['index'])}", label(part['index']))
        images = _decode_video(video_vae, storage.read_decode_video(part['ref']), part['frames'], i + 1)
        if dimensions is None:
            dimensions = tuple(images.shape[1:3])
        elif tuple(images.shape[1:3]) != dimensions:
            raise ValueError('Cannot export different frame sizes in one film; resize explicitly first')
        skip = 0
        if pending is not None:
            item, skip = flush(images, i - 1)
            yield item
        pending = (images, part, skip)
        del images
    # Before 1 → Scene 1: buffer the first frames of the ordinary film for the seam choice.
    head, buffered = [], 0
    iterator = iter(forward)
    for item in iterator:
        head.append(item)
        buffered += len(item[1])
        if buffered >= MAX_REWIND + 2:
            break
    right = None
    if head:
        frames = [images for _, images in head]
        if tuple(frames[0].shape[1:3]) != dimensions:
            raise ValueError('Cannot export different frame sizes in one film; resize explicitly first')
        right = frames[0] if len(frames) == 1 else torch.cat([f[:MAX_REWIND + 2] for f in frames])[:MAX_REWIND + 2]
    item, rewind = flush(right, len(parts) - 1)
    yield item
    pending = None
    offset = plan['frames']

    def forward_items():
        yield from head
        yield from iterator

    drop = rewind
    for start, images in forward_items():
        if drop:
            cut = min(drop, len(images))
            images, start, drop = images[cut:], start + cut, drop - cut
            if not len(images):
                continue
        if start + offset != emitted:
            raise ValueError('Before export timeline has a gap')
        yield emitted, images
        emitted += len(images)


def audio_part(plan, audio_vae):
    """One continuous decode of every Before scene through the hidden ending of Before 1."""
    from .export.audio_fusion import decode_continuous_audio
    parts = plan['parts']
    origin = audio_latent_boundary(parts[0]['start'])
    last = parts[-1]
    end_frame = last['offset'] + last['start'] + last['frames']
    total = audio_latent_boundary(end_frame) - origin
    buffer, cursor, splices = None, origin, []
    for i, part in enumerate(parts):
        tensors, _, _ = storage.read_take(part['ref'], streams=('audio',))
        audio = tensors['audio']
        first = audio_latent_boundary(part['offset'] + part['start'])
        if buffer is None:
            buffer = torch.empty((*audio.shape[:-1], total), dtype=audio.dtype)
        if i + 1 < len(parts):
            tail_start = part['offset'] + part['start'] + part['frames'] - part['overlap']
            stop = audio_latent_boundary(tail_start) + (part['soft'] if part['audio'] == 'SOFT' else 0)
            splices.append({'token': stop, 'frame': tail_start})
        else:
            stop = audio_latent_boundary(end_frame)
        if not first <= cursor < stop <= first + audio.shape[-1]:
            raise ValueError('Before scene audio timeline has a gap')
        buffer[..., cursor - origin:stop - origin] = audio[..., cursor - first:stop - first].to(buffer.dtype)
        cursor = stop
        del tensors, audio
    decoded = decode_continuous_audio(audio_vae, buffer, end_frame - parts[0]['start'], start_frame=parts[0]['start'])
    cut_frame = last['offset'] + last['start'] + last['frames'] - last['overlap']
    return decoded['waveform'], int(decoded['sample_rate']), {'start': parts[0]['start'], 'cut_frame': cut_frame,
                                                             'splices': splices}


def combine_audio(plan, before_wave, sr, layout, forward_wave, forward_frames, repair=True, crossfade_ms=40):
    """Prepend the Before audio to the film audio: a short crossfade inside the shared overlap.

    The hidden ending of Before 1 carries the same protected audio as the first
    kept frames of Scene 1, so the two decodes agree there; a 40 ms equal-gain
    ramp hides the different decoder context. A cut join gets no crossfade.
    Returns (waveform, unrepaired waveform, seam reports).
    """
    from .export.audio_fusion import apply_audio_fusion, AUDIO_AUTO_V2, AUDIO_LATENT_ONLY
    P = int(plan['frames'])
    base = pcm_boundary(layout['start'], sr)
    cut = pcm_boundary(layout['cut_frame'], sr) - base
    left_len = pcm_boundary(P, sr)
    if abs(cut - left_len) > 2:
        raise ValueError('Before audio clock disagrees with its frames')
    left = before_wave[..., :min(cut, left_len)]
    if left.shape[-1] < left_len:
        left = torch.cat([left, left[..., -1:].expand(*left.shape[:-1], left_len - left.shape[-1])], -1)
    tail = before_wave[..., cut:]
    output = torch.cat([left, forward_wave.to(left.dtype)], -1)
    wanted = pcm_boundary(P + int(forward_frames), sr)
    delta = wanted - output.shape[-1]
    if abs(delta) > 2:
        raise ValueError('Before audio duration disagrees with the film timeline')
    output = torch.nn.functional.pad(output, (0, delta)) if delta > 0 else output[..., :wanted]
    if plan['continuous']:
        last = plan['parts'][-1]
        # SOFT: Before 1 owns the regenerated start of its hidden ending (mirror of a
        # forward child owning the end of its hidden head); then the shared hard core.
        own = round_ratio(int(last['soft']) * sr, AUDIO_LATENT_FPS) if last['audio'] == 'SOFT' else 0
        own = min(own, int(tail.shape[-1]), int(forward_wave.shape[-1]))
        if own:
            output[..., left_len:left_len + own] = tail[..., :own].to(output.dtype)
        length = min(round(sr * crossfade_ms / 1000), int(tail.shape[-1]) - own, int(forward_wave.shape[-1]) - own)
        if length > 1:
            ramp = torch.linspace(0, 1, length, dtype=output.dtype)
            ramp = ramp.square() * (3 - 2 * ramp)
            first = left_len + own
            output[..., first:first + length] = (tail[..., own:own + length].to(output.dtype) * (1 - ramp)
                                                 + output[..., first:first + length] * ramp)
    raw = output.clone()
    frames, samples = [], []
    visible = 0
    for part, splice in zip(plan['parts'], layout['splices']):
        visible += part['visible']
        frames.append(visible)
        samples.append(round_ratio(splice['token'] * sr, AUDIO_LATENT_FPS) - base)
    frames.append(P)
    samples.append(left_len)
    repaired, reports = apply_audio_fusion(output, sr, frames, AUDIO_AUTO_V2 if repair else AUDIO_LATENT_ONLY,
                                           seam_samples=samples)
    for i, report in enumerate(reports):
        report.update(join_label=_join_label(plan['parts'], i), join_from_scene=None, join_to_scene=None,
                      join_from_before=plan['parts'][i]['index'], direction='before',
                      cut=not plan['continuous'] and i == len(reports) - 1,
                      crossfade_ms=crossfade_ms if plan['continuous'] and i == len(reports) - 1 else 0)
    return repaired, raw, reports


def recommendations(audio_seams, video_seams):
    """Review hints for Before joins, labelled “Before k → …” instead of a scene number."""
    from .export.streaming import _seam_recommendations
    output = []
    for audio in audio_seams:
        for item in _seam_recommendations([audio], []):
            output.append(dict(item, join_label=audio.get('join_label'),
                               action=item['action'].replace('Review the join before this scene', 'Review this Before join')))
    for video in video_seams:
        for item in _seam_recommendations([], [video]):
            output.append(dict(item, join_label=video.get('join_label'),
                               action=item['action'].replace('Review the join before this scene', 'Review this Before join')))
    return output


# --------------------------------------------------------------------------- Seam Lab

def seam_joins(name, head):
    """Seam Lab catalogue rows for Before joins (scene = -k: Before k → next scene)."""
    if not head_state(head)['cursor']:
        return []
    chain = active_chain(name, head)
    rows, position = [], 0
    for k, (ref, meta) in enumerate(chain, 1):
        rows.append({'scene': -k, 'label': f"{label(k)} → {label(k - 1) if k > 1 else 'Scene 1'}",
                     'boundary_frame': -position, 'take': ref, 'take_id': meta['take_id'], 'candidates': []})
        position += visible_frames(meta)
    return rows


def seam_film(name, head, video_vae, audio_vae, repair_audio=True, repair_video=False, fade_edges=True, status=None):
    """Before scenes plus the kept beginning of Scene 1, exactly as export joins them.

    Returns (chunks, waveform, sample_rate, joins, total_frames). Only Scene 1 is
    decoded from the numbered film; later scenes cannot reach a Before join.
    """
    from .export.media_io import _decode_video
    from .export.audio_fusion import decode_continuous_audio, _fade_edges
    takes = storage.chain(head['take'])
    befores = active_chain(name, head, verify=True)
    verify_contents(befores, takes[0])
    scene_ref, scene_meta = takes[0]
    padding = int(((scene_meta.get('provenance') or {}).get('source_import') or {}).get('leading_pad_frames', 0))
    plan = export_plan(project.project_dir(name), takes, befores, padding)
    _, _, info = scene_one_head(name, head)
    timeline = scene_meta['timeline']
    origin, first, stop = int(timeline['start_frame']), int(info['first_kept']), int(info['kept_end'])
    if len(takes) > 1:
        # The rest of Scene 1 is shown until the join to Scene 2 (its overlap is cut from Scene 2).
        stop = min(stop, int(timeline['end_frame']))

    def forward():
        images = _decode_video(video_vae, storage.read_decode_video(scene_ref), int(timeline['end_frame']) - origin, 1)
        yield 0, images[first - origin:stop - origin]

    video_reports = []
    chunks = film_chunks(plan, video_vae, repair_video, video_reports, status, forward())
    before_wave, sr, layout = audio_part(plan, audio_vae)
    tensors, _, _ = storage.read_take(scene_ref, streams=('audio',))
    decoded = decode_continuous_audio(audio_vae, tensors['audio'], stop - origin, start_frame=origin,
                                      trim_start_frames=first - origin)
    if int(decoded['sample_rate']) != sr:
        raise ValueError('Before and film audio use different sample rates')
    waveform, _, seams = combine_audio(plan, before_wave, sr, layout, decoded['waveform'], stop - first, repair_audio)
    if fade_edges:
        waveform = _fade_edges(waveform, sr)
    joins, position = [], 0
    for i, part in enumerate(plan['parts']):
        position += part['visible']
        joins.append({'scene': -part['index'], 'label': _join_label(plan['parts'], i), 'boundary': position,
                      'take': part['ref'], 'audio': seams[i], 'method': part['method'],
                      'audio_continuity': part['audio'], 'soft_steps': part['soft'],
                      'video_index': i})
    return chunks, waveform, sr, joins, plan['frames'] + stop - first, video_reports, plan


# --------------------------------------------------------------------------- Scene 1 shortened

def relink_scene_one(name, head, scene_one, written, reason):
    """Copy Before headers for a shorter Scene 1, and verify their original AV."""
    import re
    import tempfile
    import os
    from pathlib import Path
    from .replace_scene import _write_with_metadata

    state = head_state(head)
    if not state['cursor']:
        return None
    chain = active_chain(name, head)
    relinked, anchor = [], scene_one
    folder = _before_dir(name)
    with storage.fresh_digests():
        for ref, meta in chain:
            new_meta = copy.deepcopy(meta)
            new_meta['before']['anchor'] = {'file': anchor[0]['file'], 'sha256': anchor[0]['sha256']}
            new_meta['relinked'] = {'previous_take': {'file': _file(ref), 'sha256': ref.get('sha256')},
                                    'reason': reason}
            text = re.sub(r'[^\w-]+', '_', str(meta.get('label', '')), flags=re.UNICODE).strip('_')[:40] or 'take'
            take_id = time.strftime('%Y%m%d_%H%M%S') + '__' + text + '__' + uuid.uuid4().hex[:16]
            new_meta['take_id'] = take_id
            new_meta['created_at'] = time.time()
            fd, temp = tempfile.mkstemp(prefix='.pending-', dir=folder)
            os.close(fd)
            final = folder / f'{take_id}.safetensors'
            try:
                _write_with_metadata(storage.resolve_file(ref), temp, new_meta)
                sha = storage.digest(temp)
                storage.publish_once(temp, final)
                written.append(final)
            finally:
                Path(temp).unlink(missing_ok=True)
            new_ref = {'file': final.relative_to(storage.output_root()).as_posix(), 'sha256': sha}
            storage.read_take_header(new_ref)
            relinked.append((new_ref, new_meta))
            anchor = (new_ref, new_meta)
        verify_contents(relinked, scene_one)
    return dict(state, take=anchor[0], cursor=len(relinked), anchor=scene_one[0])


def keep_after_scene_one_cut(name, previous_head, head):
    """Keep saved Before takes when Continue here preserved their Scene 1 anchor."""
    if not head_state(previous_head)['cursor'] or head_state(head)['cursor']:
        return head
    written, published = [], False
    try:
        scene_ref, _ = project.scene_take(name, head, 1)
        _, scene_meta, scene_ref = storage.read_take(scene_ref, streams=())
        state = relink_scene_one(name, previous_head, (scene_ref, scene_meta), written, 'Scene 1 shortened with Continue here')
        with project.commit_lock(name):
            current = project.read_head(name)
            if not project.same_head(current, head):
                return current
            current = dict(current, revision=uuid.uuid4().hex, before=state)
            project.write_head(name, current, 'keep before scenes')
            published = True
            return current
    except (OSError, ValueError, KeyError, TypeError) as exc:
        LOG.warning('Scene 1 was shortened; saved Before scenes stay pending: %s', exc)
        return head
    finally:
        if not published:
            for path in written:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
