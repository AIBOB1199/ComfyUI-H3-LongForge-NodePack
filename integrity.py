"""Integrity checks shared by recovery, branch selection and project maintenance."""
from collections import defaultdict
import re
from . import storage, project


def checksums(name, metas=None, head=None, *, include_before=True):
    """Collect independent evidence. A file's current digest cannot certify itself."""
    known = defaultdict(set)

    def add(ref):
        if (isinstance(ref, dict) and isinstance(ref.get('file'), str)
                and re.fullmatch('[a-f0-9]{64}', str(ref.get('sha256')))):
            known[ref['file']].add(ref['sha256'])

    def record(entry):
        add(entry.get('take'))
        state = entry.get('before')
        if isinstance(state, dict):
            add(state.get('take'))
            add(state.get('anchor'))

    if head is None:
        try:
            head = project.read_head(name)
        except project.BrokenHeadError:
            pass
    record(head or {})
    for entry in project.read_history(name):
        record(entry)
    if metas is None:
        metas, _ = project._scan_takes(name)
    for meta, _ in metas.values():
        add(meta.get('parent'))
        cut = (meta.get('provenance') or {}).get('continuation_cut') or {}
        add(cut.get('source_take'))
        add(cut.get('decode_source_take'))
    if include_before:
        from . import before
        for meta, _ in before._scan(name)[0].values():
            add(meta['before'].get('anchor'))
    return known


def reference(ref, known):
    file = project._file(ref)
    evidence = set(known.get(file, ()))
    if isinstance(ref, dict) and ref.get('sha256'):
        evidence.add(ref['sha256'])
    if len(evidence) > 1:
        raise ValueError(f'Conflicting saved checksums for {file}. Restore the original file.')
    return dict(file=file, sha256=evidence.pop()) if evidence else dict(file=file)


def verify_known(takes, known):
    for ref, _ in takes:
        reference(ref, known)


def inspect_edits(name, metas, known, full=False):
    """Collect all manifest failures before allowing even the first unlink."""
    from . import retake
    root = project.project_dir(name)
    folder = storage.project_subdir(root, 'retakes')
    preview = storage.project_subdir(root, 'previews')
    damaged, stale, versions = [], [], {}
    assets = set()
    if not folder.is_dir():
        return damaged, stale, 0
    for file, (meta, _) in metas.items():
        path = storage.resolve_file(file)
        try:
            manifest = folder / (path.stem + '.json')
            if not manifest.exists() and not manifest.is_symlink():
                continue
            ref = reference(file, known)
            if full:
                ref = storage.read_take(ref, streams=())[2]
            saved = retake.state(ref)
            versions[path.stem] = saved['revision'] if saved['edits'] else None
            for edit in saved['edits']:
                asset = folder / (edit['asset'] + '.npz')
                if asset in assets:
                    continue
                if asset.is_symlink() or not asset.is_file() or not asset.stat().st_size:
                    raise ValueError(f'Missing or empty Retake file {asset.name}. Restore it or undo the edit.')
                if full and storage.digest(asset) != edit['asset']:
                    raise ValueError(f'Retake checksum mismatch for {asset.name}.')
                assets.add(asset)
        except (OSError, ValueError, KeyError, TypeError, RecursionError) as exc:
            damaged.append({'file': file, 'name': path.name, 'error': f'Retake {path.stem}: {exc}'})
    if preview.is_dir() and not damaged:
        for path in preview.glob('*.retake-*'):
            m = re.fullmatch(r'(.+)\.retake-([a-f0-9]{32})(?:\.clean|\.recovery)?(?:\.first)?\.(?:mp4|jpg)', path.name)
            if (m and m[1] in versions and versions[m[1]] != m[2]
                    and not path.is_symlink() and path.is_file()):
                stale.append(path)
    return damaged, stale, len(assets)


@project.exclusive_operation
def check(name, full=False):
    """Read-only health report. No rebuilding, activation, deletion or model calls."""
    import shutil
    from . import before
    from .export import trim
    with project.commit_lock(name), storage.fresh_digests():
        errors, warnings = [], []
        try:
            head = project.read_head(name)
        except project.BrokenHeadError as exc:
            head = None
            errors.append(str(exc))
        metas, broken = project._scan_takes(name)
        earlier, bad = before._scan(name)
        errors.extend(f"{b['name']}: {b['error']}" for b in broken + bad)
        known = checksums(name, metas, head)
        if not head and (metas or earlier):
            warnings.append('No active film. Check Saved chains or Recover project.')
        if (head or {}).get('review_before'):
            warnings.append('Check the Before selection in Saved chains.')
        assets, stale, edits = inspect_edits(name, metas, known, full)
        errors.extend(row['error'] for row in assets)
        try:
            ranges = trim.read_settings(project.project_dir(name))
            for file in ranges['takes'].keys() & metas.keys():
                trim.scene_settings(project.project_dir(name), reference(file, known), metas[file][0], ranges)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            errors.append(str(exc))
        verified = set()
        duration = 0
        if head:
            try:
                first = project.scene_take(name, head, 1)
                chain = before.active_chain(name, head, verify=full)
                duration = (head['end_frame'] - head.get('source_padding_frames', 0) + before.film_frames(chain)) / 24
                if full:
                    active = project._verified_chain(name, head['take'], known)
                    integrity_before = list(chain)
                    verify_known(integrity_before, known)
                    before.verify_contents(chain, first)
                    verified.update(project._file(ref) for ref, _ in active + integrity_before)
            except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
                errors.append(str(exc))
        missing_hashes = 0
        for collection, key in ((metas, 'parent'), (earlier, 'anchor')):
            for file, (meta, _) in collection.items():
                try:
                    parent = (meta if key == 'parent' else meta['before']).get(key)
                    if parent and project._file(parent) not in metas and (key == 'parent' or project._file(parent) not in earlier):
                        raise ValueError('Missing parent or anchor.')
                    ref = reference(file, known)
                    if 'sha256' not in ref:
                        missing_hashes += 1
                    if full and file not in verified:
                        storage.read_take(ref, streams=())
                        if (meta.get('provenance') or {}).get('continuation_cut'):
                            storage.decode_source_reference(ref, verify=True)
                except (ValueError, KeyError, TypeError, OSError) as exc:
                    errors.append(f'{file}: {exc}')
        if missing_hashes:
            warnings.append(f'{missing_hashes} take(s) have no historical checksum. Original bytes cannot be confirmed.')
        parents = {project._file(m['parent']) for m, _ in metas.values() if m.get('parent')}
        candidates = sum(1 for f, (m, _) in metas.items()
                         if f not in parents and not (m.get('provenance') or {}).get('hq_standalone')
                         and project._ancestry(f, metas))
        root = project.project_dir(name)
        return dict(seconds=duration, chains=candidates, full=full, scenes=(head or {}).get('cursor', 0), before=before.head_state(head)['cursor'],
                    takes=len(metas), before_takes=len(earlier), edits=edits,
                    free=shutil.disk_usage(root if root.is_dir() else storage.output_root()).free,
                    stale_bytes=sum(p.stat().st_size for p in stale), errors=errors, warnings=warnings)


def snapshot(name, action, revision):
    """Bind the confirmation to the reviewed project, even when the head is absent."""
    import hashlib
    import stat
    if action not in ('delete_film', 'reset_film'):
        raise ValueError('Unknown project action.')
    try:
        head = project.read_head(name)
        broken = False
    except project.BrokenHeadError:
        head, broken = None, True
    if revision != (head or {}).get('revision'):
        raise ValueError('The project changed. Click Open project before confirming.')
    root = project.project_dir(name)
    rows = []
    if root.is_dir():
        # Do not recurse through links or Windows junctions.
        for folder in [root] + [root / item for item in ('takes', storage.BEFORE_DIR, 'retakes', 'exports')]:
            if not folder.exists():
                continue
            info = folder.lstat()
            if (not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                raise ValueError('Invalid project folder.')
            for p in folder.iterdir():
                st = p.lstat()
                if stat.S_ISDIR(st.st_mode):
                    continue
                rows.append((str(p.relative_to(root)), st.st_size, st.st_ino, st.st_mtime_ns, st.st_ctime_ns))
    token = hashlib.sha256(storage._json([name, action, revision, sorted(rows)]).encode()).hexdigest()
    return dict(token=token, broken=broken, scenes=(head or {}).get('cursor', 0),
                before=((head or {}).get('before') or {}).get('cursor', 0),
                takes=sum(row[0].endswith('.safetensors') for row in rows),
                exports=sum(row[0].lower().endswith(('.mp4', '.mkv', '.webm')) for row in rows))


@project.exclusive_operation
def review_action(name, action, revision):
    with project.commit_lock(name):
        return snapshot(name, action, revision)


def require_confirmation(name, action, reviewed):
    if not isinstance(reviewed, dict) or 'revision' not in reviewed or not reviewed.get('token'):
        raise ValueError('Review the saved film before confirming. Refresh LongForge with Ctrl+F5.')
    if snapshot(name, action, reviewed['revision'])['token'] != reviewed['token']:
        raise ValueError('Project files changed after review. Nothing was removed. Review again.')
