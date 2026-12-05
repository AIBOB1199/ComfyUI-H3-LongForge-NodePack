"""Optional, file-based H3 references with model-scoped sampling controls.

Interoperates with MiniMaxH3Mod's documented v4/v5 safetensors container.
The strength transform follows its spatial/temporal low-pass convention;
see THIRD_PARTY_NOTICES.md. A strength is not an attention multiplier.
"""
from __future__ import annotations
import json
import math
from pathlib import Path
import re

META_KEY = 'refmod_meta'
FIELDS = ['enabled', 'library_state', 'policy', 'max_total_tokens', 'reference_fps', 'advanced_settings']
LABELS = {'image': 'Picture', 'video': 'Video', 'audio': 'Audio'}
ALIAS = re.compile(r'[\w-]{1,64}\Z')
PROMPT_ALIAS = re.compile(r'\{refmod:([\w-]+)\}')
MAX_FILE_BYTES = 512 * 1024 * 1024


def roots():
    import folder_paths
    try:
        registered = [Path(p) for p in folder_paths.get_folder_paths('refmods')]
    except KeyError:
        registered = []
    default = Path(folder_paths.models_dir) / 'refmods'
    preferred = registered[0] if registered else default
    found = [preferred, Path(folder_paths.get_output_directory()) / 'refmods']
    for path in registered + [default, Path(folder_paths.models_dir) / 'audio_refmods', Path(folder_paths.models_dir) / 'mods']:
        if path not in found:
            found.append(path)
    return found


def resolve(key):
    if not isinstance(key, str) or ':' not in key or '\\' in key:
        raise ValueError('Select a RefMod from the library.')
    base, relative = key.split(':', 1)
    available = roots()
    index = 0 if base == 'models' else 1 if base == 'output' else int(base[4:]) if base.startswith('root') and base[4:].isdigit() else -1
    if not 0 <= index < len(available) or not relative or Path(relative).is_absolute():
        raise ValueError('Invalid RefMod library entry.')
    root = available[index].resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or path.suffix.lower() != '.safetensors' or not path.is_file():
        raise ValueError(f'RefMod is missing or outside the library: {key}')
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError(f'RefMod exceeds the 512 MiB file limit: {key}')
    return path


def _shape(kind, shape):
    if kind == 'audio':
        valid = len(shape) == 4 and tuple(shape[:3]) == (1, 32, 2) and shape[-1] > 0
        tokens = 2 * shape[-1] if valid else 0
    else:
        valid = (kind in ('image', 'video') and len(shape) == 5 and tuple(shape[:2]) == (1, 24)
                 and all(n > 0 for n in shape[2:]) and all(n % 2 == 0 for n in shape[-2:])
                 and (kind != 'image' or shape[2] == 1))
        tokens = shape[2] * (shape[3] // 2) * (shape[4] // 2) if valid else 0
    if not valid:
        raise ValueError(f'Invalid H3 {kind} RefMod shape {tuple(shape)}.')
    return tokens


def inspect_file(key, checksum=False):
    from safetensors import SafetensorError
    try:
        return _inspect_file(key, checksum)
    except SafetensorError as exc:
        raise ValueError(f'RefMod file is damaged or incomplete: {key}. Restore or recreate this file.') from exc


def _inspect_file(key, checksum=False):
    from safetensors import safe_open
    path = resolve(key)
    with safe_open(str(path), framework='pt', device='cpu') as f:
        header = f.metadata() or {}
        raw = header.get(META_KEY, header.get('audio_refmod_meta'))
        if raw is None:
            # Read-only support for original sidecar files.
            sidecar = path.with_suffix('.json')
            if not sidecar.is_file() or sidecar.is_symlink() or sidecar.stat().st_size > 1024 * 1024:
                raise ValueError('No RefMod metadata in this safetensors file.')
            raw = sidecar.read_text(encoding='utf-8')
        meta = json.loads(raw)
        if not isinstance(meta, dict):
            raise ValueError('Invalid RefMod metadata.')
        version = meta.get('_format_version', 1)
        if version not in (1, 2, 3, 4, 5):
            raise ValueError('Unsupported RefMod format version.')
        refs = meta.get('members') if meta.get('kind') == 'bundle' else [meta]
        if (not isinstance(refs, list) or not 1 <= len(refs) <= 256
                or meta.get('kind') == 'bundle' and version != 5):
            raise ValueError('Invalid v5 RefMod bundle.')
        members = []
        for i, ref in enumerate(refs):
            if not isinstance(ref, dict) or ref.get('kind') not in LABELS:
                raise ValueError('Invalid RefMod member kind.')
            tensor_key = f'ref_{i}' if meta.get('kind') == 'bundle' else 'latent'
            tensor = f.get_slice(tensor_key)
            shape = tensor.get_shape()
            if tensor.get_dtype() not in ('F16', 'BF16', 'F32'):
                raise ValueError('RefMod tensors must use fp16, bf16 or fp32.')
            tokens = _shape(ref['kind'], shape)
            members.append({'tensor': tensor_key, 'name': str(ref.get('name', path.stem))[:160],
                            'kind': ref['kind'], 'shape': shape, 'tokens': tokens,
                            'mode': str(ref.get('mode', 'encode')), 'member': i, 'metadata': dict(ref)})
    result = {'file': key, 'name': str(meta.get('name', path.stem))[:160], 'members': members,
              'tokens': sum(m['tokens'] for m in members)}
    if checksum:
        # Shared stat-keyed cache: a queue of N scenes no longer re-reads each
        # selected RefMod (up to 512 MiB) N+2 times before sampling.
        from .storage import digest
        result['sha256'] = digest(path)
    return result


def _file_stat_sig(path: Path) -> tuple[int, int, int]:
    st = path.stat()
    return (st.st_size, st.st_mtime_ns, st.st_ino)


def catalogue():
    from safetensors import SafetensorError
    files, errors = [], []
    for index, root in enumerate(roots()):
        base = ('models', 'output')[index] if index < 2 else f'root{index}'
        if not root.is_dir():
            continue
        for path in sorted(root.rglob('*.safetensors'))[:2000]:
            key = base + ':' + path.relative_to(root).as_posix()
            try:
                files.append(inspect_file(key))
            except (ValueError, OSError, KeyError, TypeError, IndexError, SafetensorError) as exc:
                errors.append({'file': key, 'error': str(exc)[:500]})
    return {'files': files, 'errors': errors}


def rows(value):
    from .refmod_controls import unit, integer
    from .reference_roles import normalized_role
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            raise ValueError('Invalid RefMod selection JSON.') from None
    if not isinstance(value, list) or len(value) > 8:
        raise ValueError('Select at most 8 RefMod files.')
    result, aliases = [], set()
    for row in value:
        if not isinstance(row, dict):
            raise ValueError('Invalid RefMod selection row.')
        if type(row.get('enabled', True)) is not bool:
            raise ValueError('RefMod enabled must be on or off.')
        strength = row.get('strength', 1.0)
        if type(strength) not in (int, float) or not math.isfinite(strength) or not 0 <= strength <= 1:
            raise ValueError('RefMod strength must be between 0 and 1.')
        alias = row.get('alias', '')
        if not isinstance(alias, str) or not ALIAS.fullmatch(alias) or alias in aliases:
            raise ValueError('Each RefMod needs a unique alias: letters, numbers, _ or -, up to 64 characters.')
        aliases.add(alias)
        components = row.get('components', 'ALL')
        if components not in ('ALL', 'VISUAL', 'AUDIO'):
            raise ValueError('RefMod components must be ALL, VISUAL or AUDIO.')
        axis = row.get('axis', -1.0)
        if type(axis) not in (int, float) or not math.isfinite(axis) or not -1 <= axis <= 1:
            raise ValueError('Axis value must be finite and between -1 and 1.')
        members = row.get('members')
        if members is not None and (not isinstance(members, list) or len(members) > 256 or
                any(type(n) is not int or not 0 <= n <= 255 for n in members) or len(set(members)) != len(members)):
            raise ValueError('Selected members must be unique indexes between 0 and 255.')
        result.append({'file': row.get('file'), 'alias': alias, 'strength': float(strength), 'components': components,
            'visual_strength': unit(row.get('visual_strength', 1.0), 'Visual strength'),
            'audio_strength': unit(row.get('audio_strength', 1.0), 'Audio strength'),
            'copies': integer(row.get('copies', 1), 'Copies', 1, 10), 'enabled': row.get('enabled', True) is not False,
            'alternate': row.get('alternate') or '', 'axis': float(axis), 'members': members, **normalized_role(row)})
    return result


def settings(enabled=False, library_state='[]', policy='EVERY SCENE', max_total_tokens=32768, reference_fps=24.0, advanced_settings='{}'):
    from .refmod_controls import controls
    if type(enabled) is not bool or policy not in ('FIRST SCENE', 'EVERY SCENE'):
        raise ValueError('Invalid RefMod enable/policy setting.')
    if type(max_total_tokens) is not int or not 0 <= max_total_tokens <= 1048576:
        raise ValueError('RefMod token budget must be 0–1048576; 0 disables the limit.')
    if type(reference_fps) not in (int, float) or not math.isfinite(reference_fps) or not 1 <= reference_fps <= 120:
        raise ValueError('RefMod playback FPS must be 1–120.')
    # Disabled settings intentionally do not inspect files or parse old rows.
    if enabled:
        rows(library_state)
    return dict(enabled=enabled, library_state=library_state, policy=policy,
                max_total_tokens=max_total_tokens, reference_fps=float(reference_fps),
                advanced_settings=json.dumps(controls(advanced_settings if enabled else '{}'), allow_nan=False))


def plan(config, scene, index, pipeline, allow_audio=True, checksum=True, validate_prompt=True):
    from .refmod_controls import controls, effective
    import random
    config = settings(**{k: v for k, v in (config or {}).items() if k in FIELDS})
    override = scene.get('refmods') or {'mode': 'INHERIT'}
    if not isinstance(override, dict) or override.get('mode', 'INHERIT') not in ('INHERIT', 'OFF', 'CUSTOM'):
        raise ValueError(f'Scene {index+1}: invalid RefMod mode.')
    mode = override.get('mode', 'INHERIT')
    selected = []
    if config['enabled'] and mode != 'OFF':
        if mode == 'CUSTOM':
            selected = rows(override.get('rows', []))
        elif index == 0 or config['policy'] == 'EVERY SCENE':
            selected = rows(config['library_state'])
    inactive_all = not config['enabled'] or mode == 'OFF' or (mode == 'INHERIT' and index > 0 and config['policy'] == 'FIRST SCENE')
    entries, names, inactive_aliases = [], set(), []
    all_aliases = set()
    for row in selected:
        if not row['enabled'] or row['strength'] == 0:
            inactive_aliases.extend([row['alias']] + [a for a in PROMPT_ALIAS.findall(scene.get('prompt', '')) if a.startswith(row['alias'] + '_')])
            names.update(inactive_aliases)
            continue
        file = row['file']
        axis_strength = 1.0
        if row['alternate']:
            axis_strength = abs(row['axis'])
            if axis_strength == 0:
                inactive_aliases.append(row['alias'])
                names.add(row['alias'])
                continue
            file = file if row['axis'] < 0 else row['alternate']
        info = inspect_file(file, checksum=checksum)
        members = [m for m in info['members'] if
                   (row['components'] == 'ALL' or (row['components'] == 'AUDIO') == (m['kind'] == 'audio'))
                   and (row['members'] is None or m['member'] in row['members'])]
        if not members:
            inactive_aliases.append(row['alias'])
            names.add(row['alias'])
        for j, member in enumerate(members):
            alias = row['alias'] if len(members) == 1 else f"{row['alias']}_{j+1}"
            if alias in names:
                raise ValueError('Expanded RefMod aliases collide. Rename the selection rows.')
            names.add(alias)
            all_aliases.add(alias)
            strength = row['strength'] * axis_strength * row['audio_strength' if member['kind'] == 'audio' else 'visual_strength']
            if strength <= 0 or not allow_audio and member['kind'] == 'audio':
                inactive_aliases.append(alias)
                continue
            for copy in range(row['copies']):
                entries.append(dict(member, file=file, alias=alias, origin_alias=alias, group_alias=row['alias'],
                                    strength=strength, sha256=info.get('sha256'), **{key:row[key] for key in ('role','group','label','keep','drop')}))
    control = effective(controls(config['advanced_settings']), entries)
    if control['scramble_seed'] >= 0 and len(entries) > 1:
        rng = random.Random(control['scramble_seed'])
        rng.shuffle(entries)
        if control['scramble_mode'] == 'subset':
            entries = entries[:control['scramble_keep']]
        elif control['scramble_mode'] == 'legacy_subset':
            entries = entries[:rng.randint(max(1, len(entries)//2), len(entries))]
    if control['curve_direction'] != 'constant' and control['curve_value'] == 0:
        dropped=[e for e in entries if (e['shape'][-1] if e['kind']=='audio' else e['shape'][2])<=1]
        inactive_aliases.extend(e['origin_alias'] for e in dropped)
        entries=[e for e in entries if (e['shape'][-1] if e['kind']=='audio' else e['shape'][2])>1]
    counts, actual = {}, set()
    for entry in entries:
        base = entry['origin_alias']
        counts[base] = counts.get(base, 0) + 1
        entry['alias'] = base if counts[base] == 1 else f'{base}__copy{counts[base]}'
        if entry['alias'] in actual:
            raise ValueError('Expanded copy aliases collide. Rename the selection rows.')
        actual.add(entry['alias'])
    inactive_aliases.extend(sorted(all_aliases - {e['origin_alias'] for e in entries}))
    names.update(actual)
    if control['retention'] == 0:
        inactive_all, entries = True, []
    tokens = sum(e['tokens'] for e in entries)
    if control['max_members'] and len(entries) > control['max_members']:
        raise ValueError(f'Scene {index+1}: {len(entries)} references exceed the selected count cap of {control["max_members"]}.')
    if config['max_total_tokens'] and tokens > config['max_total_tokens']:
        raise ValueError(f'Scene {index+1}: RefMods need {tokens} tokens, budget is {config["max_total_tokens"]}. Select fewer references or increase the budget explicitly.')
    if entries and pipeline != 'REF2VA':
        raise ValueError('Active RefMods need REF2VA and a matching REF2VA checkpoint. Disable RefMods to use FL2VA.')
    # File aliases address the selected active members without merging tensors.
    # Existing individual aliases take precedence in old, ambiguous configurations.
    group_aliases = {row['alias'] for row in selected} - names
    active_groups = {entry['group_alias'] for entry in entries}
    inactive_aliases.extend(sorted(group_aliases - active_groups))
    names.update(group_aliases)
    for alias in PROMPT_ALIAS.findall(scene.get('prompt', '')) if validate_prompt else ():
        if alias not in names and not inactive_all:
            examples = ', '.join('{refmod:' + name + '}' for name in sorted(names)[:12]) or 'none'
            raise ValueError(f'Scene {index+1}: {{refmod:{alias}}} has no active saved reference. '
                             f'Available aliases: {examples}. Use Check mapping for the complete list.')
    return {'entries': entries, 'tokens': tokens, 'reference_fps': config['reference_fps'], 'mode': mode,
            'inactive_all':inactive_all, 'inactive_aliases':inactive_aliases, 'controls':control,
            'group_aliases': sorted(group_aliases & active_groups)}


def prepare_prompt(prompt, prepared):
    return PROMPT_ALIAS.sub(lambda m:m[1].replace('_',' ').replace('-',' ')
                           if prepared.get('inactive_all') or m[1] in prepared.get('inactive_aliases',[]) else m[0],prompt)


def mapping(prepared, counts=None):
    counts = dict(counts or {})
    out = []
    for entry in prepared['entries']:
        kind = entry['kind']
        counts[kind] = counts.get(kind, 0) + 1
        out.append(dict(alias=entry['alias'], name=entry['name'], kind=kind,
                        marker=f'<{LABELS[kind]} {counts[kind]}>', tokens=entry['tokens'], **{key:entry.get(key, '') for key in ('role','group','label','keep','drop')}))
    return out


def group_mapping(prepared, counts=None):
    rows = mapping(prepared, counts)
    result = []
    for alias in prepared.get('group_aliases', []):
        markers = [row['marker'] for entry, row in zip(prepared['entries'], rows)
                   if entry.get('group_alias') == alias]
        result.append({'alias': alias, 'markers': markers})
    return result


def weaken(latent, strength):
    from .refmod_runtime.core import _blur_latent
    if strength == 1:
        return latent
    return strength * latent + (1 - strength) * _blur_latent(latent)


class Session:
    """Bounded CPU cache belonging to one render, including decoded Qwen views."""
    def __init__(self, limit=256 * 1024 * 1024):
        from collections import OrderedDict
        self.cache = OrderedDict()
        self.bytes = 0
        self.limit = limit
        # file -> (stat identity, sha256) of a full read made by this render.
        self.verified = {}

    def verify(self, file):
        """Hash the file before it is loaded, as 6.5-r9 did.

        One full read per file per render: a later scene of the same render
        reuses it while the file's stat identity is unchanged. The shared digest
        cache is not trusted here (r11), so a new render always re-reads.
        """
        from .storage import fresh_digests, _digest_key
        path = resolve(file)
        try:
            identity = _digest_key(path)
        except OSError:
            identity = None
        known = self.verified.get(file)
        if known is not None and identity is not None and known[0] == identity:
            return dict(known[1])
        with fresh_digests():
            info = inspect_file(file, checksum=True)
        try:
            unchanged = identity is not None and _digest_key(path) == identity
        except OSError:
            unchanged = False
        if unchanged:
            self.verified[file] = (identity, dict(info))
        return info

    def remember(self, key, value):
        size = sum(t.numel() * t.element_size() for t in value if hasattr(t, 'numel'))
        old = self.cache.pop(key, None)
        if old is not None:
            self.bytes -= old[1]
        while self.cache and self.bytes + size > self.limit:
            _, (_, old_size) = self.cache.popitem(last=False)
            self.bytes -= old_size
        if size <= self.limit:
            self.cache[key] = (value, size)
            self.bytes += size

    def validate(self, plans):
        import torch
        from safetensors import safe_open
        seen = set()
        for prepared in plans:
            for entry in prepared['entries']:
                key = (entry['file'], entry['tensor'], entry['sha256'])
                if key in seen:
                    continue
                seen.add(key)
                with safe_open(str(resolve(entry['file'])), framework='pt', device='cpu') as f:
                    z = f.get_tensor(entry['tensor'])
                    if list(z.shape) != entry['shape'] or not torch.isfinite(z).all():
                        raise ValueError(f'Invalid or non-finite RefMod: {entry["file"]}. No scene was generated.')
                    del z

    def prepare(self, prepared, vae):
        import torch
        from safetensors import safe_open
        from .refmod_runtime.core import H3RefMod
        from .refmod_runtime.nodes import _ref_blocks
        items, blocks = [], []
        verified = {}
        file_stats = {}
        control = prepared.get('controls') or {}
        curve = (control.get('curve_direction', 'constant'), control.get('curve_shape', 'linear'), control.get('curve_value', 1.0))
        retention = control.get('retention', 1.0)
        for entry in prepared['entries']:
            file = entry['file']
            path = resolve(file)
            if file not in verified:
                file_stats[file] = _file_stat_sig(path)
                verified[file] = self.verify(file)
            if entry.get('sha256') and verified[file]['sha256'] != entry['sha256']:
                raise ValueError(f'RefMod changed after preflight: {file}. Run again to use its current contents.')
            sha = entry.get('sha256') or verified[file]['sha256']
            key = (sha, entry['tensor'], entry['strength'], retention, curve, id(vae), prepared['reference_fps'])
            cached = self.cache.get(key)
            if cached:
                self.cache.move_to_end(key)
                latent, pixels, times = cached[0]
            else:
                with safe_open(str(path), framework='pt', device='cpu') as f:
                    latent = f.get_tensor(entry['tensor']).clone()
                if list(latent.shape) != entry['shape'] or not torch.isfinite(latent).all():
                    raise ValueError(f'Invalid or non-finite RefMod tensor: {file}')
                mod = H3RefMod.from_metadata(entry.get('metadata') or dict(kind=entry['kind']), latent)
                ref_blocks = _ref_blocks([(mod, entry['strength'])], retention, curve, seed=-1)
                if not ref_blocks:
                    continue
                latent = ref_blocks[0].get('latent', ref_blocks[0].get('audio_latent'))
                pixels, times = None, None
                if entry['kind'] != 'audio':
                    from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE
                    if vae is None or not isinstance(getattr(vae,'first_stage_model',None), MiniMaxH3VideoVAE):
                        raise ValueError('Visual RefMods need the H3 video VAE.')
                    pixels = vae.decode(latent)
                    if pixels.ndim == 5 and pixels.shape[0] == 1:
                        pixels = pixels[0]
                    if pixels.ndim != 4 or pixels.shape[-1] != 3 or min(pixels.shape[:3]) < 1 or not torch.isfinite(pixels).all():
                        raise ValueError('H3 RefMod VAE decode must return [frames,H,W,3].')
                    if entry['kind'] == 'image':
                        pixels = pixels[:1].detach().cpu().clone()
                    else:
                        times = [i/2 for i in range(math.ceil(pixels.shape[0]*2/prepared['reference_fps']))]
                        indices = [min(round(t*prepared['reference_fps']), pixels.shape[0]-1) for t in times]
                        pixels = pixels[indices].detach().cpu().clone()
                self.remember(key, (latent, pixels, times))
            kind = entry['kind']
            item = {'type': kind}
            if pixels is not None:
                item['data'] = pixels
            if times is not None:
                item['timestamps'] = times
            items.append(item)
            if kind == 'audio':
                block = {'kind': kind, 'ref_audio_t': latent.shape[-1], 'audio_latent': latent}
            else:
                block = {'kind': kind, 'latent_h': latent.shape[3], 'latent_w': latent.shape[4], 'latent': latent}
                if kind == 'video':
                    block.update(latent_t=latent.shape[2], ref_audio_t=0, audio_latent=None)
            # Namespace the marker: the separately installed original pack must
            # not remap our references a second time in its wrappers.
            block['longforge_refmod'] = True
            blocks.append(block)
        for file, info in verified.items():
            path = resolve(file)
            post_stat = _file_stat_sig(path)
            if post_stat[0] < 4 * 1024 * 1024 or post_stat != file_stats.get(file):
                from .storage import fresh_digests
                with fresh_digests():   # small files are always re-read (coarse timestamps)
                    changed = inspect_file(file, checksum=True)['sha256'] != info['sha256']
                if changed:
                    raise ValueError(f'RefMod changed while loading: {file}. Run again.')
        return items, blocks


def load_mods(prepared):
    """Load raw, selected members for inspection/repacking/config, without VAEs."""
    from safetensors import safe_open
    from .refmod_runtime.core import H3RefMod
    loaded, groups = {}, {}
    for entry in prepared['entries']:
        groups.setdefault(entry['file'], {})[entry['tensor']] = entry
    for file, entries in groups.items():
        path = resolve(file)
        pre_stat = _file_stat_sig(path)
        sha = next(iter(entries.values()))['sha256']
        from .storage import fresh_digests
        with fresh_digests():   # the bytes about to be loaded are re-read (r11)
            current_sha = inspect_file(file, checksum=True)['sha256']
        if sha and current_sha != sha:
            raise ValueError('RefMod changed since selection. Refresh and run again.')
        sha = sha or current_sha
        with safe_open(str(path), framework='pt', device='cpu') as handle:
            for tensor, entry in entries.items():
                latent = handle.get_tensor(tensor).clone()
                mod = H3RefMod.from_metadata(entry.get('metadata') or dict(kind=entry['kind']), latent,
                    str(path.with_suffix('')), entry['member'] if tensor.startswith('ref_') else -1)
                mod._source_sha256 = sha
                loaded[(file,tensor)] = mod
        post_stat = _file_stat_sig(path)
        if post_stat[0] < 4 * 1024 * 1024 or post_stat != pre_stat:
            from .storage import fresh_digests
            with fresh_digests():   # small files are always re-read (coarse timestamps)
                changed = inspect_file(file, checksum=True)['sha256'] != sha
            if changed:
                raise ValueError('RefMod changed while loading. Refresh and run again.')
    return [(loaded[(entry['file'],entry['tensor'])],entry['strength']) for entry in prepared['entries']]


def prepare_model(model, prepared):
    control = prepared.get('controls') or {}
    if not prepared.get('entries') or not control.get('step_enabled'):
        return model
    from .refmod_runtime.nodes import LongForgeH3RefModStepCurve
    return LongForgeH3RefModStepCurve().apply(model, override=False,
        curve_direction=control['step_direction'], curve_shape=control['step_shape'],
        curve_value=control['step_value'])[0]


class ClipView:
    def __init__(self, clip, items, prepared):
        self.clip, self.items, self.prepared = clip, items, prepared

    def __getattr__(self, name):
        return getattr(self.clip, name)

    def tokenize(self, prompt, **kwargs):
        native = list(kwargs.get('minimax_ref_items') or [])
        counts = {kind: sum(i['type'] == kind for i in native) for kind in LABELS}
        labels = {m['alias']: m['marker'] for m in mapping(self.prepared, counts)}
        labels.update({row['alias']: ', '.join(row['markers']) for row in group_mapping(self.prepared, counts)})
        self.prepared['reference_map'] = mapping(self.prepared, counts)
        prompt = PROMPT_ALIAS.sub(lambda m: labels[m[1]], prompt)
        kwargs['minimax_ref_items'] = native + self.items
        return self.clip.tokenize(prompt, **kwargs)


def attach(conditioning, blocks):
    out = []
    for embedding, metadata in conditioning:
        if 'minimax_token_tags' not in metadata:
            raise ValueError('RefMods require the native H3 CLIP or a projection returning minimax_token_tags.')
        copied = dict(metadata)
        copied['minimax_refs'] = list(metadata.get('minimax_refs') or []) + blocks
        out.append([embedding, copied])
    return out


def create(*args, **kwargs):
    from .refmod_studio import create as studio_create
    return studio_create(*args, **kwargs)
