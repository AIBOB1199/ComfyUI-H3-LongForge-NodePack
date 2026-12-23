"""Small active-head pointer; ordinary generation never enumerates history."""
from __future__ import annotations
from contextlib import contextmanager
from functools import wraps
import stat
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import re
import tempfile
import errno
import threading
import time
import uuid
import weakref
from . import storage

_thread_lock = threading.RLock()
_operation_locks = weakref.WeakValueDictionary()
_commit_locks = weakref.WeakValueDictionary()

class BrokenHeadError(ValueError):
    pass


class DamagedHeadError(BrokenHeadError):
    """head.json exists but cannot be parsed or has an invalid structure."""


HISTORY_FILE = 'head_history.json'
HISTORY_LIMIT = 200
DAMAGED_HEAD = ('The project pointer head.json is damaged ({detail}). Saved scene files were not changed. '
                'Click Recover project to rebuild the film from the last valid head or the longest saved chain, '
                'or choose a chain in Saved chains.')


def _file(ref):
    return ref.get('file') if isinstance(ref, dict) else ref

@contextmanager
def operation_lock(name):
    """Hold a separate, nonblocking project operation guard; close on every exit."""
    key = str(project_dir(name)).casefold()
    with _thread_lock:
        lock = _operation_locks.get(key)
        if lock is None:
            lock = threading.Lock()
            _operation_locks[key] = lock
    busy = 'This project is busy. Wait for its render/export to finish, or stop it before editing saved history.'
    if not lock.acquire(blocking=False):
        raise ValueError(busy)
    try:
        guard = _guard_file(name).with_suffix('.run.guard')
        with open(guard, 'a+b') as handle:
            handle.seek(0, 2)
            if not handle.tell():
                handle.write(b'\0'); handle.flush()
            handle.seek(0)
            try:
                if os.name == 'nt':
                    import msvcrt
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise ValueError(busy) from exc
            try:
                yield
            finally:
                handle.seek(0)
                if os.name == 'nt':
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        lock.release()

def exclusive_operation(function):
    @wraps(function)
    def wrapped(first, *args, **kwargs):
        name = first['name'] if isinstance(first, dict) else first
        with operation_lock(name):
            return function(first, *args, **kwargs)
    return wrapped


def _guard_file(name):
    registry = storage.store_root() / '.write_guards'
    registry.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(str(project_dir(name)).casefold().encode()).hexdigest()
    return registry / (digest + '.guard')


def remove_path(path, retries=10):
    """Delete a path without traversing symlinks or Windows junctions."""
    import sys      # local: the standalone Windows cleanup test runs this function alone
    path = Path(path)

    def retry_readonly(function, filename, error):
        # rmtree does not descend into junctions (Python 3.8+). Never chmod a
        # link here either: chmod would change the linked target's permissions.
        # ``error`` is the exception (onexc, 3.12+) or an exc_info tuple (onerror).
        exc = error if isinstance(error, BaseException) else error[1]
        info = os.lstat(filename)
        if (not isinstance(exc, PermissionError)
                or function not in (os.unlink, os.rmdir)
                or stat.S_ISLNK(info.st_mode)
                or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise exc
        os.chmod(filename, info.st_mode | stat.S_IWRITE)
        function(filename)

    for attempt in range(retries):
        try:
            try:
                info = path.lstat()
            except FileNotFoundError:
                return True
            linked = bool(getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)
            if linked and stat.S_ISDIR(info.st_mode):
                # A junction is a directory to pathlib, but its contents belong
                # to another location. Remove only the directory entry.
                path.rmdir()
            elif not stat.S_ISDIR(info.st_mode) or path.is_symlink():
                try:
                    if not path.is_symlink() and not linked:
                        path.chmod(0o666)
                except OSError:
                    pass
                path.unlink()
            else:
                if sys.version_info >= (3, 12):
                    shutil.rmtree(path, onexc=retry_readonly)
                else:       # onerror is deprecated from 3.12 on
                    shutil.rmtree(path, onerror=retry_readonly)
            if not os.path.lexists(path):
                return True
        except OSError:
            pass
        time.sleep(0.08 * (attempt + 1))
    return not os.path.lexists(path)


def project_dir(name):
    name = str(name).strip()
    if not re.fullmatch(r'[\w-][\w .-]{0,79}', name) or name.endswith(('.', ' ')):
        raise ValueError('Project name: letters, numbers, spaces, - or _; no path separators')
    if name.split('.')[0].upper() in {'CON', 'PRN', 'AUX', 'NUL', *(f'COM{i}' for i in range(1, 10)), *(f'LPT{i}' for i in range(1, 10))}:
        raise ValueError('Reserved Windows project name')
    root = storage.store_root().resolve()
    dest = (root / name).resolve()
    if dest.parent != root:
        raise ValueError('Project path escapes storage')
    return dest


def _take_exists(head):
    try:
        ref = (head or {}).get('take')
        file = ref['file'] if isinstance(ref, dict) else ref
        return storage.resolve_file(file).is_file()
    except (OSError, TypeError, ValueError, KeyError):
        return False


def _validate_head(head):
    if not isinstance(head, dict):
        return 'not a JSON object'
    if head.get('schema') != 1:
        return 'unsupported schema'
    if type(head.get('cursor')) is not int or head['cursor'] < 1:
        return 'invalid scene cursor'
    file = _file(head.get('take'))
    if not isinstance(file, str) or not file:
        return 'missing active take'
    if head.get('story') is not None and not isinstance(head.get('story'), list):
        return 'invalid scene list'
    if not isinstance(head.get('revision'), str) or not head['revision']:
        return 'invalid revision'
    if type(head.get('end_frame')) is not int or head['end_frame'] < 5:
        return 'invalid film end'
    if head.get('story') is not None and any(
            not isinstance(scene, dict) or not isinstance(scene.get('prompt'), str) for scene in head['story']):
        return 'invalid saved scenes'
    from .before import validate_head_state
    return validate_head_state(head.get('before'))


def read_head(name):
    path = project_dir(name) / 'head.json'
    if not path.is_file():
        return None
    try:
        head = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise DamagedHeadError(DAMAGED_HEAD.format(detail=type(exc).__name__)) from exc
    problem = _validate_head(head)
    if problem:
        raise DamagedHeadError(DAMAGED_HEAD.format(detail=problem))
    try:
        exists = stat.S_ISREG(storage.resolve_file(_file(head['take'])).stat().st_mode)
    except (FileNotFoundError, ValueError):
        exists = False
    if not exists:
        raise BrokenHeadError('The active take is missing. Head/history were preserved. Restore the missing file, '
                              'use Recover project, or choose another chain in Saved chains.')
    return head


def read_history(name):
    """Recent active-film pointers, newest last. Optional; damage is ignored."""
    try:
        data = json.loads((project_dir(name) / HISTORY_FILE).read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, ValueError, RecursionError):
        return []
    entries = data.get('entries') if isinstance(data, dict) else None
    return [e for e in entries if isinstance(e, dict)] if isinstance(entries, list) else []


def _record_history(name, reason, head):
    entry = {'at': time.time(), 'reason': str(reason), 'revision': (head or {}).get('revision'),
             'take': ({'file': _file(head['take']), **({'sha256': head['take']['sha256']}
                      if isinstance(head['take'], dict) and head['take'].get('sha256') else {})} if head else None),
             'cursor': (head or {}).get('cursor', 0), 'end_frame': (head or {}).get('end_frame'),
             'label': (head or {}).get('label', '')}
    # Record exact Before selection, including an explicit empty selection.
    # Rebuild prompts from immutable takes rather than repeating the whole script.
    state = (head or {}).get('before') or {}
    if (head or {}).get('review_before'):
        entry['review_before'] = True
    entry['before'] = {key: state.get(key) for key in ('take', 'anchor', 'cursor')} if state.get('cursor') else None
    try:
        entries = (read_history(name) + [entry])[-HISTORY_LIMIT:]
        atomic_json(project_dir(name) / HISTORY_FILE, {'schema': 1, 'entries': entries})
    except (OSError, ValueError, TypeError):
        logging.getLogger('LongForge').warning('Could not update %s; the active film is unchanged', HISTORY_FILE)


def write_head(name, head, reason):
    """Publish head.json atomically, then journal it for later recovery."""
    atomic_json(project_dir(name) / 'head.json', head)
    _record_history(name, reason, head)


def drop_head(name, reason):
    root = project_dir(name)
    (root / 'head.json').unlink(missing_ok=True)
    _record_history(name, reason, None)


def has_saved_takes(name):
    """Used only for a project without a head, never on the continuation hot path."""
    return next((project_dir(name) / 'takes').glob('*.safetensors'), None) is not None


def atomic_json(path, value):
    path = Path(path)
    fd, temp = tempfile.mkstemp(prefix='.pending-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as f:
            json.dump(value, f, ensure_ascii=False, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        # Windows may briefly deny replacement while a reader/antivirus is active.
        for attempt in range(4):
            try:
                os.replace(temp, path)
                break
            except PermissionError:
                if attempt == 3:
                    raise
                time.sleep(0.05 * (attempt + 1))
        _fsync_directory(path.parent)
    finally:
        Path(temp).unlink(missing_ok=True)


def _fsync_directory(folder):
    """Persist the rename itself on POSIX after a power loss (best effort)."""
    if os.name == 'nt':
        return
    try:
        fd = os.open(folder, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _project_thread_lock(name):
    """One in-process lock per project. 6.5 held a single global lock for the
    whole body, so verifying one project's chains blocked commits of others."""
    key = str(project_dir(name)).casefold()
    with _thread_lock:
        lock = _commit_locks.get(key)
        if lock is None:
            lock = threading.RLock()
            _commit_locks[key] = lock
    return lock


@contextmanager
def commit_lock(name):
    # Closed before returning from one storage operation, never held during sampling.
    with _project_thread_lock(name):
        guard = _guard_file(name)
        with open(guard, 'a+b') as f:
            f.seek(0, 2)
            if f.tell() == 0:
                f.write(b'\0')
                f.flush()
            f.seek(0)
            if os.name == 'nt':
                import msvcrt
                while True:
                    try:
                        msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
                        break
                    except OSError as exc:
                        if exc.errno != errno.EDEADLK:
                            raise
                        time.sleep(0.05)
            else:
                import fcntl
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                f.seek(0)
                if os.name == 'nt':
                    msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def same_head(left, right):
    return (left or {}).get('revision') == (right or {}).get('revision')


def commit(name, expected, latent, label, cursor, story, provenance, story_hash, *, shorten_parent=None, trim_source=None):
    with commit_lock(name):
        current = read_head(name)
        if not same_head(current, expected):
            raise RuntimeError('The project changed during generation. Current history was preserved; run again from its new head.')
        from .before import carry, relink_scene_one
        root = project_dir(name)
        shortened, before_state = None, None
        staged = []
        try:
            if shorten_parent:
                from .seam_continuation import save_shortened
                short, short_meta, original_meta = save_shortened(name, shorten_parent)
                staged.append(storage.resolve_file(short))
                latent = dict(latent)
                latent[storage.PARENT_KEY] = short
                shortened = (shorten_parent, short, original_meta, short_meta)
                if int(cursor) == 2:
                    before_state = relink_scene_one(name, current, (short, short_meta), staged, 'Geiru Drop')
            ref, meta = storage.save_take(latent, name, label, provenance)
            if trim_source:
                from .export.trim import relink_ranges
                staged.append(storage.resolve_file(ref))
                relink_ranges(root, [(trim_source[0], ref, trim_source[1], meta)], shorten=True)
            if shortened:
                from .export.trim import relink_ranges
                staged.append(storage.resolve_file(ref))
                relink_ranges(root, [shortened], shorten=True)
        except BaseException:
            for path in reversed(staged):
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    logging.getLogger('LongForge').warning('Could not remove an unpublished take: %s', path.name)
            raise
        head = {'schema': 1, 'revision': uuid.uuid4().hex, 'take': ref, 'cursor': int(cursor),
                'end_frame': meta['timeline']['end_frame'], 'label': label, 'preview': None,
                'story_hash': story_hash, 'story': story}
        padding = int(((meta.get('provenance') or {}).get('source_import') or {}).get('leading_pad_frames',
                      source_padding(name, current) if current else 0))
        head.update(source_padding_frames=padding)
        # Before scenes continue Scene 1; remaking Scene 1 makes them pending again.
        carry(current, head, changed=int(cursor) == 1)
        if before_state:
            head['before'] = before_state
        parent = _file(shorten_parent or latent.get(storage.PARENT_KEY))
        reason = 'generate' if current is None or parent == _file(current.get('take')) else 'regenerate'
        # One authoritative atomic head/story snapshot. story.json is a copy.
        try:
            write_head(name, head, reason)
        except OSError:
            logging.getLogger('LongForge').error('Scene was saved but head.json could not be updated. '
                'The take was kept for Saved chains / Recover project: %s', ref['file'])
            raise
        if (current or {}).get('story_hash') != story_hash or not (root / 'story.json').is_file():
            try:
                atomic_json(root / 'story.json', story)
            except OSError:
                logging.getLogger('LongForge').warning('Scene and story saved in head.json; story.json copy could not be updated')
        try:
            write_run_settings(name, (provenance or {}).get('video'), (provenance or {}).get('sampling'),
                               (provenance or {}).get('hq'), (provenance or {}).get('refmod_settings'))
        except OSError:
            logging.getLogger('LongForge').warning('Could not write run_settings.json')
        return head


def attach_preview(name, head, relative):
    with commit_lock(name):
        current = read_head(name)
        if same_head(current, head):
            current['preview'] = relative
            atomic_json(project_dir(name) / 'head.json', current)
            return current
    return head


@exclusive_operation
def activate_take(name, revision, scene, candidate):
    """Explicit manual branch selection. Saved takes are never modified/deleted."""
    from .seam_lab import compatible_take
    from .export.streaming import assemble_audio
    import hashlib
    with commit_lock(name):
        current = read_head(name)
        if not current or current['revision'] != revision:
            raise ValueError('The saved film changed. Reopen Seam Lab before choosing a take.')
        ref, meta, _ = compatible_take(name, current, scene, candidate)
        active, _ = scene_take(name, current, scene)
        if ref['file'] == active['file']:
            return status(name)
        # Verify ancestry, checksums and protected audio before changing head.
        with storage.fresh_digests():
            takes = storage.chain(ref)
            from . import integrity
            integrity.verify_known(takes, integrity.checksums(name, head=current))
            if len(takes) != scene:
                raise ValueError('Candidate take chain has the wrong length.')
            audio, _ = assemble_audio(takes)
            del audio
            storage.verify_video_handover(takes)
        story = json.loads(json.dumps(current.get('story') or status(name)['story']))
        _restore_scene_provenance(story[scene-1], meta.get('provenance') or {})
        story_hash = hashlib.sha256(json.dumps(story, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        head = dict(current, revision=uuid.uuid4().hex, take=ref, cursor=scene,
                    end_frame=meta['timeline']['end_frame'], label=meta.get('label', ''),
                    preview=None, story=story, story_hash=story_hash)
        write_head(name, head, 'select take')
        try:
            atomic_json(project_dir(name) / 'story.json', story)
        except OSError:
            logging.getLogger('LongForge').warning('Selected take saved in head.json; story copy could not be updated')
        result = status(name)
        later = [c for c in saved_chains(name)['chains']
                 if not c['active'] and c['shared_scenes'] >= scene and c['scenes'] > scene]
        if later:
            best = max(later, key=lambda c: (c['scenes'], c.get('created_at') or 0))
            result['restorable_later_scenes'] = {'take': best['take'], 'scenes': best['scenes']}
        return result


def _read_story_copy(name):
    path = project_dir(name) / 'story.json'
    try:
        story = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None
    except (OSError, UnicodeDecodeError, ValueError, RecursionError):
        return None
    if isinstance(story, list) and all(isinstance(s, dict) and isinstance(s.get('prompt'), str) for s in story):
        return story
    return None


def status(name):
    project_dir(name)   # validates the name
    broken = None
    damaged = False
    try:
        head = read_head(name)
    except BrokenHeadError as exc:
        head, broken, damaged = None, str(exc), isinstance(exc, DamagedHeadError)
    story = head.get('story') if head else None
    if story is None:
        story = _read_story_copy(name)
    settings = read_run_settings(name)
    if head:
        try:
            last = storage.read_take_header(head['take'])
            saved = last.get('provenance') or {}
        except (OSError, ValueError) as exc:
            saved, broken = {}, f'The active scene file cannot be read: {exc}'
        if broken is None:
            try:
                # Header-only walk: an earlier damaged or missing scene also breaks the active film.
                _, first = scene_take(name, head, 1)
                if first.get('parent'):
                    raise ValueError('Saved scene count is shorter than the active chain.')
                check_head_fields(head, first, last, head['cursor'])
            except (OSError, ValueError, KeyError, TypeError) as exc:
                broken = (f'An earlier scene of the active film cannot be read: {exc} Use Recover project or '
                          'Saved chains; damaged files are kept.')
        if saved.get('video') and saved.get('sampling'):
            settings = {'video': saved['video'], 'sampling': saved['sampling'],
                        'hq': saved.get('hq', {'mode': 'OFF'}), 'refmods':saved.get('refmod_settings', {'enabled':False})}
    if settings and isinstance(settings.get('hq'), dict) and isinstance(settings.get('video'), dict):
        # Widgets get the Scale the user can keep (6.5 saved the effective one).
        try:
            from . import hq as hq_settings
            settings = dict(settings, hq=hq_settings.restorable(settings['hq'], settings['video']['width'],
                                                                settings['video']['height']))
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            pass
    legacy = head is None and has_saved_takes(name)
    from . import before as before_scenes
    before = before_scenes.status(name, head) if head and broken is None else (
        {'story': before_scenes.head_state(head)['story'], 'cursor': 0, 'broken': None} if head else None)
    return {'head': head, 'story': story, 'settings': settings, 'broken': broken, 'damaged_head': damaged,
            'legacy': legacy, 'recoverable': bool(legacy or (head and broken)),
            'can_recover': bool(head or legacy), 'before': before}


def _scan_takes(name):
    """Header-only scan of every saved take; damaged files are reported, never removed."""
    takes_dir = storage.project_subdir(project_dir(name), 'takes')
    metas, damaged = {}, []
    if not takes_dir.is_dir():
        return metas, damaged
    for path in sorted(takes_dir.glob('*.safetensors')):
        relative = path.relative_to(storage.output_root()).as_posix()
        try:
            if path.is_symlink() or path.resolve().parent != takes_dir:
                raise ValueError('Saved take file points outside its project take folder. Nothing was deleted.')
            metas[relative] = (storage.read_take_header(relative), path.stat().st_mtime_ns)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            damaged.append({'file': relative, 'name': path.name, 'error': str(exc)})
    return metas, damaged


def _ancestry(file, metas):
    """Scene-1..file chain from scanned headers, or None when incomplete."""
    out, seen, current = [], set(), file
    while current:
        if current in seen or current not in metas:
            return None
        seen.add(current); out.append(current)
        current = _file(metas[current][0].get('parent'))
    out.reverse()
    if int(metas[out[0]][0]['timeline']['start_frame']) != 0:
        return None
    return out


def _padding_of(meta):
    return int(((meta.get('provenance') or {}).get('source_import') or {}).get('leading_pad_frames', 0))


def saved_chains(name):
    """Every restorable saved chain (tips of take ancestry), read from headers only."""
    head = head_error = None
    try:
        head = read_head(name)
    except BrokenHeadError as exc:
        head_error = str(exc)
    metas, damaged = _scan_takes(name)
    parents = {_file(meta.get('parent')) for meta, _ in metas.values() if meta.get('parent')}
    active = (_ancestry(_file(head['take']), metas) if head else None) or []
    from . import integrity
    known = integrity.checksums(name, metas, head, include_before=False)
    last_active = {}
    for entry in read_history(name):
        file = _file(entry.get('take'))
        if file:
            last_active[file] = entry.get('at')
    chains, incomplete = [], []
    for file, (meta, mtime) in metas.items():
        if (meta.get('provenance') or {}).get('hq_standalone'):
            continue
        if file in parents:
            continue
        files = _ancestry(file, metas)
        if not files:
            incomplete.append({'take': {'file': file}, 'name': Path(file).name,
                               'error': 'An earlier scene of this chain is missing or damaged.'})
            continue
        shared = 0
        for left, right in zip(files, active):
            if left != right:
                break
            shared += 1
        first = metas[files[0]][0]
        padding = _padding_of(first)
        prompts = []
        for index, item in enumerate(files[shared:], start=shared + 1):
            text = str((metas[item][0].get('provenance') or {}).get('prompt') or '').strip()
            prompts.append({'scene': index, 'label': metas[item][0].get('label', f'Scene {index}'),
                            'prompt': text[:160]})
        chains.append({
            'take': {'file': file}, 'take_id': meta.get('take_id'), 'label': meta.get('label', ''),
            'scenes': len(files), 'end_seconds': (int(meta['timeline']['end_frame']) - padding) / 24,
            'created_at': meta.get('created_at'), 'modified_ns': mtime,
            'shared_scenes': shared, 'active': bool(active) and files == active,
            'extends_active': bool(active) and shared == len(active) and len(files) > len(active),
            'checksum_known': bool(known.get(file)), 'last_active_at': last_active.get(file), 'different_scenes': prompts[:12],
            'imported': bool(_padding_of(first) or (first.get('provenance') or {}).get('source_import')),
        })
    chains.sort(key=lambda c: (not c['active'], not c['extends_active'], -(c['created_at'] or 0)))
    return {'head': head, 'head_error': head_error, 'active_scenes': len(active), 'chains': chains,
            'incomplete': incomplete, 'damaged': damaged}


def _restore_scene_provenance(item, provenance):
    item['prompt'] = provenance.get('prompt', item.get('prompt', '')) or ''
    item['refmods'] = provenance.get('scene_refmods', {'mode': 'INHERIT'})
    duration = provenance.get('scene_duration_seconds')
    if duration is None:
        item.pop('duration_seconds', None)
    else:
        item['duration_seconds'] = duration


def _story_for_chain(takes, base_story):
    story = []
    for index, (_, meta) in enumerate(takes):
        provenance = meta.get('provenance') or {}
        item = {'name': meta.get('label') or f'Scene {index + 1}', 'prompt': provenance.get('prompt', '') or '',
                'refmods': provenance.get('scene_refmods', {'mode': 'INHERIT'})}
        _restore_scene_provenance(item, provenance)
        if index == 0 and provenance.get('source_import'):
            item.update(name='Imported video', imported=True,
                        prompt='Imported source video. Add continuation prompts in the following scenes.')
        story.append(item)
    if isinstance(base_story, list):
        story.extend(json.loads(json.dumps(base_story[len(takes):])))
    return story


def _head_facts(first, last, count):
    return dict(cursor=count, end_frame=last['timeline']['end_frame'],
                source_padding_frames=_padding_of(first))


def _head_mismatch(head, facts):
    # A missing pad is valid for older films. Explicit values must match.
    return [key for key, expected in facts.items()
            if (key in head or key != 'source_padding_frames')
            and (type(head.get(key)) is not int or head[key] != expected)]


def check_head_fields(head, first, last, count):
    facts = _head_facts(first, last, count)
    changes = _head_mismatch(head, facts)
    if changes:
        raise ValueError('Saved film metadata disagrees with its takes (' + ', '.join(changes)
                         + '). Use Recover project.')
    return facts


def _head_for_chain(takes, base_story):
    ref, meta = takes[-1]
    story = _story_for_chain(takes, base_story)
    return {'schema': 1, 'revision': uuid.uuid4().hex, 'take': ref, 'cursor': len(takes),
            'end_frame': meta['timeline']['end_frame'], 'label': meta.get('label', f'Scene {len(takes)}'),
            'preview': None, 'story': story,
            'story_hash': hashlib.sha256(json.dumps(story, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
            'source_padding_frames': _padding_of(takes[0][1])}


def _restore_pending(story, previous_cursor, restored):
    """Keep drafts after the old saved prefix, without replaying restored cards.

    Delete/remake leaves the former saved cards pending. Only an unchanged
    leading run of those cards is consumed by restoration. Any edited field
    (including duration, RefMods and name) keeps that card and all later drafts.
    """
    pending = list(story[previous_cursor:]) if isinstance(story, list) else []
    def normalized(card, index):
        return dict({'name': f'Scene {index + 1}', 'prompt': '', 'refmods': {'mode': 'INHERIT'}}, **card)
    index = previous_cursor
    while pending and index < len(restored) and isinstance(pending[0], dict):
        if normalized(pending[0], index) != normalized(restored[index], index):
            break
        pending.pop(0)
        index += 1
    return pending


def _verified_chain(name, take, known=None):
    from .export.streaming import assemble_audio
    path = storage.resolve_file(_file(take))
    if path.parent != project_dir(name) / 'takes':
        raise ValueError('The selected take belongs to another project.')
    reference = dict(take) if isinstance(take, dict) else {}
    reference['file'] = path.relative_to(storage.output_root()).as_posix()
    from . import integrity
    if known is None:
        known = integrity.checksums(name)
    reference = integrity.reference(reference, known)
    with storage.fresh_digests():   # recovery and cleanup re-read every file
        takes = storage.chain(reference)
        integrity.verify_known(takes, known)
        if any((meta.get('provenance') or {}).get('hq_standalone') for _,meta in takes):
            raise ValueError('This is a temporary standalone HQ clip, not a restorable film chain. Use HQ SAVED FILM for a full film.')
        if any(storage.resolve_file(ref).parent != path.parent for ref, _ in takes):
            raise ValueError('The saved chain contains a take from another project.')
        audio, _ = assemble_audio(takes)   # checksums, timeline and protected audio prefixes
        del audio
        storage.verify_video_handover(takes)   # protected base-video prefixes
        storage.verify_decode_sources(takes)
    return takes


def file_of_head(head):
    return _file((head or {}).get('take'))


def _preserve_damaged_head(name, kind='damaged'):
    path = project_dir(name) / 'head.json'
    if path.is_file():
        target = path.with_name(f'head.{kind}-{time.strftime("%Y%m%d_%H%M%S")}-{uuid.uuid4().hex[:6]}.json')
        try:
            shutil.copyfile(path, target)
        except OSError:
            logging.getLogger('LongForge').warning('Could not keep a copy of the damaged head.json')


@exclusive_operation
def restore_chain(name, take, revision=None):
    """Make an existing saved chain the active film. No take is generated, changed or deleted."""
    with commit_lock(name):
        damaged = False
        try:
            current = read_head(name)
        except BrokenHeadError as exc:
            current, damaged = None, isinstance(exc, DamagedHeadError)
        if current and current['revision'] != revision:
            raise ValueError('The saved film changed. Reopen Saved chains and choose again.')
        if current is None and revision is not None:
            # The list was read while a film was active; it has since been reset, truncated to
            # nothing or damaged. Restoring would silently undo that change.
            raise ValueError('The saved film changed (New film, Delete or a damaged head since this list was read). '
                             'Reopen Saved chains and choose again.')
        takes = _verified_chain(name, take)
        base = (current or {}).get('story') or _read_story_copy(name)
        previous_cursor = int(current['cursor']) if current else 0
        restored = _story_for_chain(takes, [])
        pending = _restore_pending(base, previous_cursor, restored)
        head = _head_for_chain(takes, restored + pending)
        from .before import carry
        carry(current, head, scene_one=takes[0][0])
        if damaged:
            _preserve_damaged_head(name)
        write_head(name, head, 'restore chain')
        try:
            atomic_json(project_dir(name) / 'story.json', head['story'])
        except OSError:
            logging.getLogger('LongForge').warning('Chain restored in head.json; story copy could not be updated')
        result = status(name)
        result['previous_cursor'] = previous_cursor
        return result


@exclusive_operation
def adopt_rc1(name, take=None):
    """Explicit recovery of a missing, broken or damaged head. Takes are never cleaned here.

    Order: an explicitly chosen chain, then the newest journalled active film whose
    chain verifies, then the longest verified saved chain (newest on a tie).
    """
    with commit_lock(name):
        damaged = False
        try:
            head = read_head(name)
        except BrokenHeadError as exc:
            head, damaged = None, isinstance(exc, DamagedHeadError)
        replaced = None
        if head:
            try:
                active = _verified_chain(name, head['take'])
            except (OSError, ValueError, KeyError, TypeError) as exc:
                # A damaged chain needs a different, verified tip.
                replaced = f'{exc}'
            else:
                facts = _head_facts(active[0][1], active[-1][1], len(active))
                if _head_mismatch(head, facts):
                    # Repair the pointer only. Keep the exact story, drafts, Before
                    # state and take references. Backup failure must abort the repair.
                    root = project_dir(name)
                    shutil.copyfile(root / 'head.json', root / f'head.replaced-{uuid.uuid4().hex}.json')
                    repaired = dict(head, **facts, revision=uuid.uuid4().hex)
                    write_head(name, repaired, 'recover film metadata')
                return status(name)
        metas, _ = _scan_takes(name)
        if not metas and not take:
            if replaced:
                raise ValueError('The active film is damaged and no other verified saved chain exists. Nothing was '
                                 'changed and damaged files were kept. ' + replaced)
            raise ValueError('This project has no readable saved takes to recover')
        candidates, known = [], {}
        if head:
            known[file_of_head(head)] = head['take']
        if take:
            candidates.append(take)
        for entry in reversed(read_history(name)):
            file = _file(entry.get('take'))
            if file and file not in known:
                known[file] = entry['take']
            if file and all(_file(ref) != file for ref in candidates):
                candidates.append(known[file])
        parents = {_file(meta.get('parent')) for meta, _ in metas.values() if meta.get('parent')}
        tips = sorted((f for f in metas if f not in parents),
                      key=lambda f: (int(metas[f][0]['timeline'].get('continuation_depth', 0)), metas[f][1], f),
                      reverse=True)
        # After journalled active versions, try longest chains, then valid prefixes.
        # Preserve known checksums: a damaged leaf must not be re-certified from disk.
        ordered = tips + sorted(metas, key=lambda f: (
            int(metas[f][0]['timeline'].get('continuation_depth', 0)), metas[f][1], f), reverse=True)
        for file in ordered:
            if all(_file(ref) != file for ref in candidates):
                candidates.append(known.get(file, {'file': file}))
        from . import integrity
        evidence = integrity.checksums(name, metas, head)
        takes, errors = None, []
        for reference in candidates:
            file = _file(reference)
            try:
                takes = _verified_chain(name, reference, evidence)
                break
            except (OSError, ValueError, KeyError, TypeError) as exc:
                errors.append(f'{Path(file).name}: {exc}')
                if take and file == _file(take):
                    raise ValueError(f'The selected chain cannot be recovered: {exc}') from exc
        if not takes:
            raise ValueError('No saved chain could be verified. Nothing was changed. ' + '; '.join(errors[:3]))
        base_story = (head or {}).get('story') or _read_story_copy(name)
        if replaced and file_of_head(head) == _file(takes[-1][0]):
            raise ValueError('The active film is damaged and no other verified saved chain exists. Nothing was changed. '
                             + replaced)
        recovered = _head_for_chain(takes, base_story)
        from .before import carry
        carry(head, recovered, scene_one=takes[0][0])
        if head is None:
            from .before import restore_journal
            restore_journal(name, recovered, takes[0], evidence)
        if damaged or replaced:
            _preserve_damaged_head(name, 'replaced' if replaced else 'damaged')
        write_head(name, recovered, 'recover')
        head = recovered
        try:
            atomic_json(project_dir(name) / 'story.json', head['story'])
        except OSError:
            logging.getLogger('LongForge').warning('Head recovered; story copy could not be updated')
        return status(name)


def scene_take(name, head, index):
    """Resolve one active scene using headers only; never enumerate tensor files."""
    index = int(index)
    if not head or not 1 <= index <= head['cursor']:
        raise ValueError('Select a saved scene to preview')
    ref = head['take']
    seen = set()
    for cursor in range(head['cursor'], index - 1, -1):
        file = ref['file'] if isinstance(ref, dict) else ref
        path = storage.resolve_file(file)
        if path.parent != project_dir(name) / 'takes' or str(path) in seen:
            raise ValueError('Invalid active scene chain')
        seen.add(str(path))
        meta = storage.read_take_header(ref)
        if (meta.get('provenance') or {}).get('continuation_cut'):
            try:
                storage.decode_source_reference(ref)
            except (OSError,ValueError,TypeError,KeyError) as exc:
                raise storage.DamagedTakeError('Continuation decode context is missing or damaged. Use Saved chains to restore the original film.') from exc
        if cursor == index:
            return ref, meta
        ref = meta.get('parent')
        if not ref:
            raise ValueError('Saved scene chain is incomplete')


def source_padding(name, head):
    """Leading import context is absent from the visible film, including old heads."""
    if 'source_padding_frames' in head:
        return int(head['source_padding_frames'])
    _, first = scene_take(name, head, 1)
    return int(((first.get('provenance') or {}).get('source_import') or {}).get('leading_pad_frames', 0))


def scene_status(name, index, revision=None, metadata_mode=None):
    from .preview import valid_preview, available_preview_paths
    head = read_head(name)
    if revision and head and revision != head['revision']:
        raise ValueError('Film changed. Refresh the project status and select the scene again.')
    if not head or not 1 <= int(index) <= head.get('cursor', 0):
        return {'scene': int(index or 0), 'missing': True}
    try:
        ref, meta = scene_take(name, head, index)
    except storage.DamagedTakeError as exc:
        # A damaged scene is a recoverable project state, not a failed request.
        return {'scene': int(index), 'revision': head['revision'], 'damaged': True,
                'error': f'{exc} Use Recover project or Saved chains.'}
    paths = available_preview_paths(ref, metadata_mode)
    timeline = meta['timeline']
    provenance = meta.get('provenance') or {}
    padding = source_padding(name, head)
    start = max(padding, timeline['start_frame'] + meta.get('context_frames', 0))
    from .export.trim import scene_settings as trim_settings
    try:
        export_trim = trim_settings(project_dir(name), ref, meta)
        trim_error = None
    except (OSError, ValueError) as exc:
        export_trim, trim_error = None, str(exc)
    status = {'scene': int(index), 'revision': head['revision'], 'label': meta.get('label', ''),
            'start_seconds': (start - padding) / 24,
            'end_seconds': (timeline['end_frame'] - padding) / 24,
            'prompt': provenance.get('prompt', ''),
            'diagnostics': provenance.get('diagnostics'),
            'take': ref, 'visible_frames': timeline['end_frame']-start,
            'export_trim': export_trim, 'export_trim_error': trim_error,
            'context_frames': int(meta.get('context_frames',0)),
            'audio_reference_windows': provenance.get('audio_reference_windows', []),
            'thumbnail': storage.media_reference(paths['thumbnail']) if paths['thumbnail'].is_file() else None,
            'preview': storage.media_reference(paths['preview']) if valid_preview(paths['preview'], meta, ref) else None}
    from .retake import state as retake_state
    edit_state = retake_state(ref)
    status['retake_revision'] = edit_state['revision']
    status['retake_count'] = len(edit_state['edits'])
    status['retake_supported'] = not ((meta.get('delivery') or {}).get('enabled') or
                                      provenance.get('source_import') or provenance.get('continuation_cut'))
    if provenance.get('video_reference_windows'):
        # Only scenes made with a Follow scenes video carry this key; older answers are unchanged.
        status['video_reference_windows'] = provenance['video_reference_windows']
    return status


def scene_thumbnails(name, revision, start=0, limit=24):
    """Paginate the active chain using headers and existing preview media only."""
    from .preview import scene_thumbnail
    start, limit = int(start), int(limit)
    if start < 0 or not 1 <= limit <= 24:
        raise ValueError('Miniature page needs start >= 0 and limit from 1 to 24')
    head = read_head(name)
    actual = (head or {}).get('revision')
    if revision != actual:
        raise ValueError('Film changed. Refresh the project status before loading miniatures.')
    if not head:
        return {'revision': None, 'scenes': [], 'next': 0, 'done': True}
    stop = min(head['cursor'], start + limit)
    references = []
    if stop > start:
        ref = head['take']
        seen = set()
        for index in range(head['cursor'], start, -1):
            path = storage.resolve_file(_file(ref))
            if path.parent != project_dir(name) / 'takes' or str(path) in seen:
                raise ValueError('Invalid active scene chain')
            seen.add(str(path))
            meta = storage.read_take_header(ref)
            if index <= stop:
                references.append((index, ref))
            if index > start + 1:
                ref = meta.get('parent')
                if not ref:
                    raise ValueError('Saved scene chain is incomplete')
    rows, deadline = [], time.monotonic() + 2.0
    for index, ref in reversed(references):
        image = scene_thumbnail(ref)
        rows.append({'scene': index, 'take': _file(ref),
                     'image': storage.media_reference(image) if image else None})
        if time.monotonic() >= deadline:
            break
    if not same_head(head, read_head(name)):
        raise ValueError('Film changed. Refresh the project status before loading miniatures.')
    following = start + len(rows)
    return {'revision': actual, 'scenes': rows, 'next': following,
            'done': following >= head['cursor']}


def _token(files):
    return hashlib.sha256(json.dumps(sorted(files)).encode()).hexdigest()[:24]


def _take_dependencies(roots, metas):
    """Parents and all cut decoder sources needed to restore these roots."""
    kept, errors, pending = set(), [], list(roots)
    while pending:
        file = pending.pop()
        if not file or file in kept:
            continue
        kept.add(file)
        if file not in metas:
            errors.append({'file': file, 'name': Path(file).name,
                           'error': 'Missing saved dependency. Repair or recover before cleanup.'})
            continue
        meta = metas[file][0]
        if meta.get('parent'):
            pending.append(_file(meta['parent']))
        cut = (meta.get('provenance') or {}).get('continuation_cut')
        if cut:
            try:
                storage.decode_source_reference({'file': file})
                for key in ('source_take', 'decode_source_take'):
                    if cut.get(key):
                        pending.append(_file(cut[key]))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                errors.append({'file': file, 'name': Path(file).name, 'error': str(exc)})
    return kept, errors


def _hq_sources(roots, metas):
    """All existing HQ source generations, without recursion or repeated visits.

    HQ takes contain their own base AV tensors. Sources explicitly removed by
    a confirmed saved-chain cleanup are therefore not missing dependencies.
    """
    sources, visited, pending = set(), set(), list(roots)
    while pending:
        file = pending.pop()
        if file in visited or file not in metas:
            continue
        visited.add(file)
        source = _file((metas[file][0].get('provenance') or {}).get('hq_source'))
        if source in metas:
            sources.add(source)
            pending.append(source)
    return sources


def _hq_versions(active, metas):
    """HQ versions linked to the active film: its sources and, symmetrically, HQ takes made from it.

    A one-scene film has no multi-take chain to protect; its original (base -> HQ1 -> HQ2...)
    and an HQ version whose original was restored stay saved versions in either direction.
    Temporary HQ SELECTED takes are clips, never versions. Iterative and cycle-safe.
    """
    anchor = set(active) | _hq_sources(active, metas)
    related, known = set(anchor) - set(active), {}
    for file in metas:
        path, current = [], file
        while current in metas and current not in anchor and current not in known and current not in path:
            if (metas[current][0].get('provenance') or {}).get('hq_standalone'):
                break
            path.append(current)
            current = _file((metas[current][0].get('provenance') or {}).get('hq_source'))
        linked = current in anchor or known.get(current, False)
        for item in path:
            known[item] = linked
        if linked:
            related.update(path)
    return related


@exclusive_operation
def collect_orphans(name, apply=False, include_chains=False, confirm=None):
    """Classify takes outside the active film; optionally delete them with their previews.

    Single leftover scenes (an old regenerated or replaced scene) are removed by
    a normal cleanup. Saved chains -- two or more consecutive scenes outside the
    active film, any saved continuation of the active film (for example a scene
    saved just before an interrupted head update, or a scene removed with
    Delete), or every take when the project has no active film -- are kept
    unless include_chains is set together with the exact confirm token returned
    by the preview. Damaged files are reported and never deleted.
    """
    with commit_lock(name):
        head = read_head(name)
        # Validate before classifying/deleting anything. A previews junction must
        # never redirect cleanup into another project or an external directory.
        preview_dir = storage.project_subdir(project_dir(name), 'previews')
        metas, damaged = _scan_takes(name)
        active = []
        if head:
            active = _ancestry(_file(head['take']), metas)
            if not active:
                raise ValueError('The active film chain cannot be read completely. Nothing was deleted; '
                                 'use Recover project or Saved chains first.')
            check_head_fields(head, metas[active[0]][0], metas[active[-1]][0], len(active))
        keep, dependency_errors = _take_dependencies(active, metas)
        damaged.extend(dependency_errors)
        orphans = sorted(f for f in metas if f not in keep)
        parents = {_file(meta.get('parent')) for meta, _ in metas.values() if meta.get('parent')}
        # Keep every HQ generation linked to the active film (base -> HQ1 -> HQ2, also after
        # restoring the original), including one-scene films.
        hq_sources = _hq_versions(active, metas)
        # Bridge versions remain restorable even when only one old successor
        # lies outside the active film. These links are saved versions, rather
        # than decode dependencies, so confirmed chain cleanup may remove them.
        pending_versions, visited_versions = list(active), set()
        while pending_versions:
            file = pending_versions.pop()
            if file in visited_versions or file not in metas:
                continue
            visited_versions.add(file)
            meta = metas[file][0]
            bridge = (meta.get('provenance') or {}).get('bridge')
            source = _file(bridge.get('source_film')) if isinstance(bridge, dict) else None
            if source in metas:
                hq_sources.add(source)
                pending_versions.append(source)
            parent = _file(meta.get('parent'))
            if parent in metas:
                pending_versions.append(parent)
        protected, chains, visited = set(), [], set()
        for tip in orphans:
            if tip in parents:
                continue
            segment, current = [], tip
            while current and current in metas and current not in keep and current not in segment:
                segment.append(current)
                current = _file(metas[current][0].get('parent'))
            segment.reverse()
            visited.update(segment)
            continuation = bool(active) and _file(metas[segment[0]][0].get('parent')) == active[-1]
            incomplete = bool(current and (current not in metas or current in segment))
            has_cut = any((metas[f][0].get('provenance') or {}).get('continuation_cut') for f in segment)
            if incomplete:
                damaged.append({'file': tip, 'name': Path(tip).name,
                                'error': 'Incomplete saved ancestry. Repair or recover before cleanup.'})
            hq_original = any(f in hq_sources for f in segment)
            if not head or len(segment) >= 2 or continuation or has_cut or incomplete or hq_original:
                protected.update(segment)
                depth = lambda f: int(metas[f][0]['timeline'].get('continuation_depth', 0)) + 1
                chains.append({'take': {'file': tip}, 'takes': len(segment),
                               'first_scene': depth(segment[0]), 'last_scene': depth(segment[-1]),
                               'label': metas[tip][0].get('label', ''),
                               'kind': 'continuation' if continuation else 'chain'})
        # A cycle has no leaf and cannot be classified as an old single duplicate.
        # Incomplete ancestry is kept for manual recovery, including unheaded projects.
        unresolved = set(orphans) - visited
        for file in sorted(unresolved):
            damaged.append({'file': file, 'name': Path(file).name,
                            'error': 'Incomplete or cyclic saved ancestry. Kept; repair or recover before cleanup.'})
        dependencies, dependency_errors = _take_dependencies(protected, metas)
        damaged.extend(dependency_errors)
        protected.update(dependencies - keep)
        # Before scenes (7.7) live in befores/: an old single Before take is a leftover,
        # two or more linked ones form a saved chain kept unless confirmed separately.
        from . import before as before_scenes
        before_keep, before_leftovers, before_protected, before_chains, before_damaged = before_scenes.orphan_groups(
            name, head, kept_scenes=protected | ({active[0]} if active and head.get("review_before") else set()))
        # A restorable Before chain also needs its numbered anchor, even when
        # that Scene 1 is the only take in an older numbered film.
        anchors = {chain['anchor'] for chain in before_chains if chain['anchor'] in metas}
        dependencies, dependency_errors = _take_dependencies(anchors - keep - protected, metas)
        damaged.extend(dependency_errors)
        protected.update(dependencies - keep)
        leftovers = [f for f in orphans if f not in protected and f not in unresolved]
        keep = keep | before_keep
        orphans = orphans + sorted(set(before_leftovers) | set(before_protected))
        leftovers += before_leftovers
        protected.update(before_protected)
        chains.extend(before_chains)
        damaged.extend(before_damaged)
        from . import integrity
        known = integrity.checksums(name, metas, head)
        with storage.fresh_digests():
            errors, stale, _ = integrity.inspect_edits(name, metas, known, full=apply)
        damaged.extend(errors)
        if apply and errors:
            raise ValueError(errors[0]['error'] + ' No files deleted. Run Check project.')
        partial = []
        for folder in (project_dir(name), project_dir(name) / 'takes', project_dir(name) / storage.BEFORE_DIR):
            if folder.is_dir():
                partial.extend(p for p in folder.glob('.pending-*') if p.is_file())
        everything = leftovers + sorted(protected)
        cache_files = [str(p.name) for p in stale]
        tokens = {'confirm': _token(everything + cache_files), 'confirm_leftovers': _token(leftovers + cache_files),
                  'stale_previews': len(stale), 'stale_bytes': sum(p.stat().st_size for p in stale)}
        selected = everything if include_chains else leftovers
        if apply:
            if damaged:
                # Interrupted .pending-* staging files are never takes and never a
                # dependency, so they are safe to remove; saved takes are not.
                removed = sum(bool(remove_path(path)) for path in partial)
                if selected:
                    raise ValueError('Saved take metadata or dependencies are damaged. No saved take was deleted'
                                     + (f' (only {removed} interrupted partial file(s) were removed)' if removed else '')
                                     + '; repair or recover the reported files before cleanup.')
                return {'kept': len(keep), 'orphans': [Path(f).name for f in orphans],
                        'leftovers': [Path(f).name for f in leftovers], 'chains': chains,
                        'chain_takes': len(protected), 'damaged': damaged, 'partial_files': len(partial),
                        'deleted': bool(removed), 'include_chains': bool(include_chains),
                        'count': 0, 'no_active_film': head is None, **tokens}
            if head:
                # Header-only navigation is fast; destructive cleanup must also
                # verify bodies before removing a possible recovery candidate.
                _verified_chain(name, head['take'], known)
            with storage.fresh_digests():
                for file in keep | (protected if not include_chains else set()):
                    storage.read_take(integrity.reference(file, known), streams=())
                    if file in metas and (metas[file][0].get('provenance') or {}).get('continuation_cut'):
                        storage.decode_source_reference({'file': file}, verify=True)
            if include_chains and confirm != tokens['confirm']:
                raise ValueError('The unused takes changed since they were reviewed. Review Clean unused again; nothing was deleted.')
            if not include_chains and confirm is not None and confirm != tokens['confirm_leftovers']:
                raise ValueError('The unused takes changed since they were reviewed. Review Clean unused again; nothing was deleted.')
            for cached in stale:
                if not remove_path(cached):
                    raise ValueError('Close the old Retake preview and try again. No saved take was deleted.')
            removed_takes = 0
            for file in selected:
                path = storage.resolve_file(file)
                if not remove_path(path):
                    raise ValueError(f'Could not remove {path.name}. Removed {removed_takes} take(s). The active film is unchanged.')
                removed_takes += 1
                if preview_dir.is_dir():
                    for extra in preview_dir.glob(path.stem + '*'):
                        if extra.is_file() and not remove_path(extra):
                            raise ValueError(f'Removed {removed_takes} take(s). Could not remove preview {extra.name}. Close its player and retry.')
            for path in partial:
                remove_path(path)
            if (project_dir(name) / 'retakes').exists():
                from .retake import prune
                prune(project_dir(name))
        return {'kept': len(keep), 'orphans': [Path(f).name for f in orphans],
                'leftovers': [Path(f).name for f in leftovers], 'chains': chains,
                'chain_takes': len(protected), 'damaged': damaged, 'partial_files': len(partial),
                'deleted': bool(apply), 'include_chains': bool(include_chains),
                'count': len(selected), 'no_active_film': head is None, **tokens}


def write_run_settings(name, video=None, sampling=None, hq=None, refmods=None):
    """Persist generation settings so a reboot can restore the same run."""
    root = project_dir(name)
    root.mkdir(parents=True, exist_ok=True)
    path = root / 'run_settings.json'
    current = read_run_settings(name) or {}
    if video:
        clean = {k: v for k, v in dict(video).items() if not str(k).startswith('_')}
        current['video'] = clean
    if sampling:
        current['sampling'] = dict(sampling)
    if hq:
        current['hq'] = dict(hq)
    if refmods is not None:
        current['refmods'] = dict(refmods)
    current['schema'] = 1
    current['updated_at'] = time.time()
    atomic_json(path, current)
    return current


def read_run_settings(name):
    path = project_dir(name) / 'run_settings.json'
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


@exclusive_operation
def delete_film(name, *, reviewed=None):
    """Remove the whole project folder: takes, previews, exports, head."""
    root = project_dir(name)
    if not root.is_dir():
        raise ValueError('Project folder not found')
    with commit_lock(name):
        if reviewed is not None:
            from .integrity import require_confirmation
            require_confirmation(name, 'delete_film', reviewed)
        for child in list(root.iterdir()):
            if not remove_path(child):
                raise ValueError(f'Windows could not delete {child.name}. Close the scene preview and Explorer windows, then try again.')
        if not remove_path(root):
            raise ValueError('Windows still has the project folder open. Close the preview / Explorer and delete it again.')
    # Keep guard files stable so concurrent processes always lock the same inode.
    return {'deleted': True, 'name': name}


@exclusive_operation
def truncate_film(name, keep_cursor, revision=None):
    """Keep scenes 1..keep_cursor as the active film. 0 clears the head only.

    ``revision`` (sent by the editor) is the head the user looked at; a film
    changed meanwhile (another window, a finished render) is never cut by
    scene number alone.
    """
    keep_cursor = int(keep_cursor)
    if keep_cursor < 0:
        raise ValueError('keep_cursor must be >= 0')
    with commit_lock(name):
        head = read_head(name)
        if not head:
            raise ValueError('No saved film to edit')
        if revision is not None and head['revision'] != revision:
            raise ValueError('The saved film changed in another window or run. Nothing was deleted; '
                             'the editor now shows the current film. Select the scene and delete again.')
        if keep_cursor > head['cursor']:
            raise ValueError('Cannot keep more scenes than are saved')
        previous = head
        root = project_dir(name)
        story = head.get('story')
        if story is None:
            path = root / 'story.json'
            story = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else []
        if keep_cursor == 0:
            drop_head(name, 'truncate')
            return status(name)
        ref, meta = scene_take(name, head, keep_cursor)
        padding = source_padding(name, head)
        head = {
            'schema': 1,
            'revision': uuid.uuid4().hex,
            'take': ref if isinstance(ref, dict) else {'file': ref},
            'cursor': keep_cursor,
            'end_frame': meta['timeline']['end_frame'],
            'label': meta.get('label', f'Scene {keep_cursor}'),
            'preview': None,
            'story_hash': head.get('story_hash'),
            'story': story,
            'source_padding_frames': padding,
        }
        from .before import carry
        carry(previous, head)
        write_head(name, head, 'truncate')
        return status(name)


@exclusive_operation
def reset_film(name, *, reviewed=None):
    """Drop the active head so GENERATE NEXT starts scene 1. Takes stay until Clean unused / Delete film."""
    with commit_lock(name):
        if reviewed is not None:
            from .integrity import require_confirmation
            require_confirmation(name, 'reset_film', reviewed)
        try:
            read_head(name)
        except DamagedHeadError:
            _preserve_damaged_head(name)
        except BrokenHeadError:
            pass
        drop_head(name, 'reset')
        return status(name)
