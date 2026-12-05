"""Prepare every output before publishing; lock paths and roll back failures."""
from contextlib import ExitStack
import json
import os
import shutil
from pathlib import Path
import tempfile


def _check_payload_size(tensors):
    from .refmods import MAX_FILE_BYTES
    if sum(t.numel() * t.element_size() for t in tensors) > MAX_FILE_BYTES:
        raise ValueError('RefMod output exceeds the supported 512 MiB file size. Reduce its token budget or save separate files.')


def publish(outputs, overwrite=False, _locked=False):
    from filelock import FileLock
    from safetensors.torch import save_file
    paths = [Path(path).resolve() for path, _, _ in outputs]
    if len({os.path.normcase(str(p)) for p in paths}) != len(paths):
        raise ValueError('Two RefMod outputs resolve to the same filename.')
    staged, backups, committed, retained = [], {}, [], set()
    try:
        for path, tensors, header in outputs:
            _check_payload_size(tensors.values())
            path = Path(path).resolve()
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, temporary = tempfile.mkstemp(prefix='.lf-refmod-', suffix='.tmp', dir=path.parent)
            os.close(fd)
            staged.append((path, Path(temporary)))
            save_file(tensors, temporary, metadata=header)
            from .refmods import MAX_FILE_BYTES
            if Path(temporary).stat().st_size > MAX_FILE_BYTES:
                raise ValueError('RefMod output exceeds the supported 512 MiB file size. Reduce its token budget or save separate files.')
        with ExitStack() as stack:
            if not _locked:
                for path in sorted(paths):
                    stack.enter_context(FileLock(str(path) + '.lock', timeout=30))
            if not overwrite and any(p.exists() for p in paths):
                raise ValueError('This RefMod name already exists. Choose a new name or explicitly enable overwrite.')
            for path in paths:
                if path.exists():
                    fd, backup = tempfile.mkstemp(prefix='.lf-previous-', suffix='.tmp', dir=path.parent)
                    os.close(fd)
                    backup = Path(backup)
                    backups[path] = backup
                    shutil.copyfile(path, backup)
            try:
                for path, temporary in staged:
                    if overwrite:
                        os.replace(temporary, path)
                    else:
                        from .storage import publish_once
                        publish_once(temporary, path)
                    committed.append(path)
            except BaseException as publication_error:
                failures = []
                for path in reversed(committed):
                    try:
                        if path in backups:
                            os.replace(backups[path], path)
                        else:
                            path.unlink(missing_ok=True)
                    except OSError as exc:
                        if path in backups:
                            retained.add(backups[path])
                        failures.append(f'{path.name}: {exc}')
                if failures:
                    copies = ', '.join(str(path) for path in sorted(retained))
                    raise OSError('RefMod publication failed and rollback was incomplete. '
                                  f'Original copies were kept at: {copies}. ' + '; '.join(failures)) from publication_error
                raise
    finally:
        for _, temporary in staged:
            temporary.unlink(missing_ok=True)
        for backup in backups.values():
            if backup not in retained:
                backup.unlink(missing_ok=True)
    return [str(path) for path in paths]


def mod_outputs(mods, name, subfolder='longforge', save_layout='BUNDLE'):
    from .refmod_runtime.common import mod_output_path
    from .refmods import ALIAS
    if not isinstance(name,str) or not ALIAS.fullmatch(name):
        raise ValueError('RefMod name must have 1–64 letters, numbers, _ or -.')
    unique = list({id(mod): mod for mod, _ in mods}.values())
    if not unique:
        raise ValueError('No active references to save.')
    if save_layout == 'BUNDLE' and len(unique) > 256:
        raise ValueError('A RefMod file supports up to 256 independent references. Reduce the selection or save separate files.')
    if save_layout not in ('BUNDLE', 'SEPARATE FILES'):
        raise ValueError('Save layout must be BUNDLE or SEPARATE FILES.')
    if save_layout == 'BUNDLE' and len(unique) > 1:
        _check_payload_size(mod.latent for mod in unique)
        metadata = {'_format_version': 5, 'kind': 'bundle', 'name': name,
                    'members': [mod.metadata() for mod in unique]}
        tensors = {f'ref_{i}': mod.latent.detach().cpu().contiguous().clone() for i, mod in enumerate(unique)}
        return [(mod_output_path(name, subfolder) + '.safetensors', tensors,
                 {'refmod_meta': json.dumps(metadata, ensure_ascii=False, allow_nan=False)})]
    result = []
    for i, mod in enumerate(unique):
        _check_payload_size([mod.latent])
        label = name if len(unique) == 1 else f'{name}_{i+1}'
        result.append((mod_output_path(label, subfolder) + '.safetensors',
            {'latent': mod.latent.detach().cpu().contiguous().clone()},
            {'refmod_meta': json.dumps(mod.metadata(), ensure_ascii=False, allow_nan=False)}))
    return result


def fix_config(mods, config):
    """Change only selected metadata, reading each live container once under lock."""
    from filelock import FileLock
    from safetensors import safe_open
    from .storage import fresh_digests, digest as _digest
    def digest(path):
        with fresh_digests():   # transactional rewrite: always read the live file
            return _digest(path)
    from .refmod_runtime.core import META_KEY
    grouped = {}
    for mod, _ in mods:
        if not mod.path:
            raise ValueError('Save new references before fixing their file settings.')
        grouped.setdefault(Path(mod.path + '.safetensors').resolve(), []).append(mod)
    if not grouped:
        raise ValueError('No references selected.')
    outputs = []
    with ExitStack() as stack:
        for path in sorted(grouped):
            stack.enter_context(FileLock(str(path) + '.lock', timeout=30))
        for path, selected in grouped.items():
            from .refmods import MAX_FILE_BYTES
            if path.stat().st_size > MAX_FILE_BYTES:
                raise ValueError('RefMod exceeds the supported 512 MiB file limit.')
            current_sha = digest(path)
            for mod in selected:
                if getattr(mod, '_source_sha256', current_sha) != current_sha:
                    raise ValueError('RefMod changed since loading. Reload before saving settings.')
            with safe_open(str(path), framework='pt', device='cpu') as file:
                header = dict(file.metadata() or {})
                raw = header.get(META_KEY, header.get('audio_refmod_meta'))
                if raw is None:
                    from .refmod_runtime.core import read_refmod_meta
                    metadata = read_refmod_meta(str(path.with_suffix('')))
                else:
                    metadata = json.loads(raw)
                tensors = {key: file.get_tensor(key).clone() for key in file.keys()}
            for mod in selected:
                index = mod.bundle_index
                if index >= 0:
                    refs = metadata.get('members', [])
                    if not 0 <= index < len(refs) or refs[index].get('name') != mod.name:
                        raise ValueError('Bundle changed since loading. Reload before saving settings.')
                    target, tensor_key = refs[index], f'ref_{index}'
                else:
                    if metadata.get('kind') == 'bundle' or metadata.get('name', mod.name) != mod.name:
                        raise ValueError('RefMod changed since loading.')
                    target, tensor_key = metadata, 'latent'
                # Without a stored hash, never replace settings of a changed latent.
                import torch
                if tensor_key not in tensors or not torch.equal(tensors[tensor_key], mod.latent.cpu()):
                    raise ValueError('Stored latent changed. Reload before saving settings.')
                target['refmod_config'] = json.dumps(config, allow_nan=False)
            header[META_KEY] = json.dumps(metadata, ensure_ascii=False, allow_nan=False)
            outputs.append((path, tensors, header))
        publish(outputs, overwrite=True, _locked=True)
        for path, selected in grouped.items():
            sha = digest(path)
            for mod in selected:
                mod.config = dict(config)
                mod._source_sha256 = sha
    return mods
