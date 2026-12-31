"""Optional per-take recovery snapshots. Model/media bytes are never embedded."""
from __future__ import annotations
import copy
from .film_upscale import DEFAULTS as FILM_DEFAULTS
import json
import re
from pathlib import Path
from .core.audio_transition import VIDEO_FIELDS, normalize_settings, saved_video_settings

SCHEMA = 'longforge.recovery.v1'
FIELDS = {
    'LongForgeProject': ['project_name', 'action', 'run_mode', 'scene_data', 'selected_scene', 'run_stamp',
                         'export_when_done', 'before_data', 'before_scene', 'bridge_data', 'retake_data'],
    'LongForgeVideoSettings': VIDEO_FIELDS,
    'LongForgeSampling': ['steps', 'sampler', 'scheduler', 'denoise', 'cfg', 'seed', 'increment_seed', 'shift_video', 'shift_audio'],
    'LongForgeHQFinish': ['mode', 'model_name', 'scale', 'target_width', 'target_height', 'precision',
                          'temporal_chunking', 'refine_steps', 'refine_denoise', 'refine_sampler',
                          'refine_scheduler', 'refine_cfg', 'refine_memory', 'tile_size',
                          'refine_chunk_tokens', 'memory_budget_mb', 'reencode_endpoints',
                          'target_megapixels', 'refine_audio', *FILM_DEFAULTS],
}


PROJECT_DEFAULTS = {'export_when_done': False, 'before_data': '[]', 'before_scene': 0, 'bridge_data': '{}', 'retake_data': '{}'}


def enabled(mode='RECOVERY'):
    if mode not in ('RECOVERY', 'NONE'):
        raise ValueError('Video metadata must be RECOVERY or NONE')
    try:
        from comfy.cli_args import args
    except ImportError:
        return mode == 'RECOVERY'
    return mode == 'RECOVERY' and not bool(getattr(args, 'disable_metadata', False))


def capture(prompt=None, extra=None, render_id=None):
    value = {'prompt': prompt or {}, 'workflow': (extra or {}).get('workflow'), 'render_id': str(render_id)}
    text = json.dumps(value, ensure_ascii=False, allow_nan=False)
    if len(text.encode('utf-8')) > 16 * 1024 * 1024:
        raise ValueError('Recovery graph exceeds 16 MiB. Reduce the graph or select Video metadata = NONE.')
    return json.loads(text)


def scene_snapshot(graph, job, index, video, sampling, actual_seed, hq=None, project_values=None):
    if not graph:
        return None
    graph = copy.deepcopy(graph)
    api = graph.get('prompt') or {}
    connections = api.get(str(graph.get('render_id')), {}).get('inputs') or {}
    ids = {}
    for port, kind in [('job', 'LongForgeProject'), ('video_settings', 'LongForgeVideoSettings'),
                       ('sampling', 'LongForgeSampling'), ('hq_settings', 'LongForgeHQFinish')]:
        link = connections.get(port)
        if isinstance(link, list) and link:
            ids[kind] = str(link[0])
        else:
            matches = [str(key) for key, n in api.items() if n.get('class_type') == kind]
            if len(matches) == 1:
                ids[kind] = matches[0]
    values = {
        'LongForgeProject': {'project_name': job['name'], 'scene_data': json.dumps(job['story'], ensure_ascii=False),
                            'selected_scene': index + 1, 'action': 'GENERATE NEXT', 'run_mode': 'ONE SCENE', 'run_stamp': 0,
                            # A workflow restored from a scene never starts an automatic export or resumes a batch.
                            'export_when_done': False,
                            'before_data': json.dumps((job.get('before') or {}).get('story') or [], ensure_ascii=False),
                            'before_scene': 0, 'bridge_data': '{}', 'retake_data': '{}'},
        'LongForgeVideoSettings': {k: v for k, v in video.items() if k in FIELDS['LongForgeVideoSettings']},
        'LongForgeSampling': dict({k: v for k, v in sampling.items() if k in FIELDS['LongForgeSampling']}, seed=actual_seed),
        'LongForgeHQFinish': {k: v for k, v in (hq or {}).items() if k in FIELDS['LongForgeHQFinish']},
    }
    values['LongForgeVideoSettings'] = {k: v for k, v in normalize_settings(video).items() if k in VIDEO_FIELDS}
    for key in ('geiru_drop', 'sound_release'):
        values['LongForgeVideoSettings'].setdefault(key, False)
    values['LongForgeProject'].update(project_values or {})
    # Old graphs have no 7.3 fields. Restore valid defaults, never null widgets.
    values['LongForgeHQFinish'].setdefault('target_megapixels', 0.0)
    values['LongForgeHQFinish'].setdefault('refine_audio', 'FROZEN')
    for kind, node_id in ids.items():
        if node_id in api:
            api[node_id]['inputs'].update(values[kind])
            if kind == 'LongForgeVideoSettings':
                api[node_id]['inputs'].pop('preserve_audio', None)
    workflow = graph.get('workflow')
    if isinstance(workflow, dict):
        for node in workflow.get('nodes', []):
            kind = node.get('type')
            if kind not in values or str(node.get('id')) != ids.get(kind):
                continue
            fields = FIELDS[kind]
            saved = (saved_video_settings(node.get('widgets_values') or [], node.get('widgets_values_named'))
                     if kind == 'LongForgeVideoSettings' else dict(zip(fields, node.get('widgets_values') or [])))
            saved.update(node.get('widgets_values_named') or {})
            if kind == 'LongForgeHQFinish':
                for key, default in FILM_DEFAULTS.items():
                    saved.setdefault(key, default)
            saved.update(values[kind])
            node['widgets_values_named'] = {k: saved.get(k) for k in fields}
            node['widgets_values'] = [saved.get(k) for k in fields]
        workflow.setdefault('extra', {})['longforge_recovery'] = {'schema': SCHEMA, 'scene': index + 1}
    return {'schema': SCHEMA, 'scene': index + 1, 'actual_seed': actual_seed,
            'project_node': ids.get('LongForgeProject'), 'workflow': workflow, 'prompt': api}


def _card(provenance, label):
    item = {'name': label, 'prompt': provenance.get('prompt') or '',
            'refmods': provenance.get('scene_refmods', {'mode': 'INHERIT'})}
    if provenance.get('scene_duration_seconds') is not None:
        item['duration_seconds'] = provenance['scene_duration_seconds']
    return item


def relink_snapshot(snapshot, story, selected):
    """Refresh a moved scene's location while keeping model inputs and seed."""
    if not snapshot:
        return snapshot
    result = copy.deepcopy(snapshot)
    result['scene'] = selected
    result['relinked'] = True
    updates = dict(selected_scene=selected, scene_data=json.dumps(story, ensure_ascii=False),
                   bridge_data='{}', retake_data='{}', export_when_done=False)
    project_id = result.get('project_node')
    api = result.get('prompt') or {}
    if project_id in api:
        api[project_id]['inputs'].update(updates)
    workflow = result.get('workflow')
    if isinstance(workflow, dict):
        workflow.setdefault('extra', {})['longforge_recovery'] = {'schema': SCHEMA, 'scene': selected}
        for node in workflow.get('nodes', []):
            if str(node.get('id')) == project_id and node.get('type') == 'LongForgeProject':
                _update_project(node, updates)
    return result


def scene_number(meta):
    """Place in the numbered film, or None when the header does not record it."""
    depth = (meta.get('timeline') or {}).get('continuation_depth')
    return None if depth is None else int(depth) + 1


def stale_snapshot(reference, meta):
    """True when a numbered take still carries the snapshot of its place before a splice.

    Bridge and Replace before 8.0.6 moved takes without updating the snapshot.
    Continue here and Geiru Drop before 8.0.7 then copied it into a shortened
    take without the splice marker, so look at the full take it was cut from.
    """
    provenance = meta.get('provenance') or {}
    snapshot = provenance.get('recovery')
    if not snapshot or meta.get('before'):
        return False
    number = scene_number(meta)
    if number is None:
        return False
    if 'scene' in snapshot and snapshot['scene'] != number:
        return True
    if snapshot.get('relinked'):
        return False
    if meta.get('spliced'):
        return True
    if not provenance.get('continuation_cut'):
        return False
    from . import storage
    return bool(storage.read_take_header(storage.decode_source_reference(reference)).get('spliced'))


def current_snapshot(reference, meta, cards=None):
    """The take's snapshot for its place in the saved chain. The take is never rewritten."""
    snapshot = (meta.get('provenance') or {}).get('recovery')
    if not stale_snapshot(reference, meta):
        return snapshot
    if cards is None:
        from . import storage
        from .project import _story_for_chain
        cards = _story_for_chain(storage.chain(reference), None)
    return relink_snapshot(snapshot, cards, scene_number(meta))


def shortened_provenance(reference, meta):
    """Provenance for a shortened copy, with the scene number of its current place."""
    result = copy.deepcopy(meta.get('provenance') or {})
    if result.get('recovery'):
        result['recovery'] = current_snapshot(reference, meta)
    return result


def _update_project(node, updates):
    fields = FIELDS['LongForgeProject']
    named = dict(zip(fields, node.get('widgets_values') or []))
    named.update(node.get('widgets_values_named') or {})
    for key, default in PROJECT_DEFAULTS.items():
        if named.get(key) is None:
            named[key] = default
    named.update(updates)
    node['widgets_values_named'] = named
    node['widgets_values'] = [named.get(k) for k in fields]


def video_tags(takes, mode='RECOVERY', befores=None):
    if not enabled(mode):
        return {}
    befores = list(befores or [])   # nearest to Scene 1 first
    before_cards = [_card(m.get('provenance') or {}, m.get('label') or f'Before {i + 1}') for i, (_, m) in enumerate(befores)]
    scenes = []
    for _, meta in takes:
        provenance = meta.get('provenance') or {}
        scenes.append({'label': meta.get('label'), 'timeline': meta.get('timeline'),
                       'context_frames': meta.get('context_frames', 0), 'prompt': provenance.get('prompt'),
                       'video': provenance.get('video'), 'sampling': provenance.get('sampling'), 'hq': provenance.get('hq'),
                       'refmods': provenance.get('refmods'), 'refmod_settings':provenance.get('refmod_settings'),
                       'scene_refmods': provenance.get('scene_refmods', {'mode': 'INHERIT'}),
                       'scene_duration_seconds': provenance.get('scene_duration_seconds'),
                       'source_import': provenance.get('source_import'),
                       'recovery': provenance.get('recovery')})
    # Older releases copied the pre-splice snapshot into every moved take. A film
    # is a whole chain; a single preview reads the chain that leads to its scene.
    cards = None
    for (ref, meta), scene in zip(takes, scenes):
        if stale_snapshot(ref, meta):
            if cards is None and len(takes) > 1:
                from .project import _story_for_chain
                cards = _story_for_chain(takes, None)
            scene['recovery'] = current_snapshot(ref, meta, cards)
    payload = {'schema': SCHEMA, 'scenes': scenes}
    if befores:
        payload['befores'] = [{'label': m.get('label'), 'timeline': m.get('timeline'), 'before': m.get('before'),
                               'prompt': (m.get('provenance') or {}).get('prompt'),
                               'video': (m.get('provenance') or {}).get('video'),
                               'sampling': (m.get('provenance') or {}).get('sampling'),
                               'hq': (m.get('provenance') or {}).get('hq')} for _, m in befores]
    tags = {'longforge_recovery': json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}
    snapshot = (scenes[-1].get('recovery') or {}) if scenes else {}
    for name in ('workflow', 'prompt'):
        if snapshot.get(name):
            value = copy.deepcopy(snapshot[name])
            if len(scenes) > 1 or befores:
                restored = []
                for s in scenes:
                    item = {'name': s['label'], 'prompt': s['prompt'] or '', 'refmods': s['scene_refmods']}
                    if s['scene_duration_seconds'] is not None:
                        item['duration_seconds'] = s['scene_duration_seconds']
                    if s['source_import']:
                        item.update(imported=True, prompt='Imported source video. Add continuation prompts in the following scenes.')
                    restored.append(item)
                story = json.dumps(restored, ensure_ascii=False)
            else:
                story = None
            project_id = snapshot.get('project_node')
            updates = {'retake_data': '{}'}
            if story is not None:
                updates['scene_data'] = story
            if befores:
                updates.update(before_data=json.dumps(before_cards, ensure_ascii=False), before_scene=0)
            if name == 'workflow':
                for node in value.get('nodes', []):
                    if str(node.get('id')) == project_id and node.get('type') == 'LongForgeProject':
                        _update_project(node, updates)
            elif project_id in value:
                value[project_id]['inputs'].update(updates)
            tags[name] = json.dumps(value, ensure_ascii=False, separators=(',', ':'))
    return tags


def relinked_preview(path, number):
    """An old cached MP4 may predate the snapshot fix. Never rewrite the take."""
    import av
    try:
        with av.open(str(path), format='mp4') as clip:
            payload = json.loads(clip.metadata['longforge_recovery'])
            snapshot = payload['scenes'][0]['recovery']
            return snapshot['relinked'] is True and snapshot['scene'] == number
    except (OSError, ValueError, KeyError, TypeError, IndexError, RecursionError):
        return False


def write_tags(path, tags):
    def escape(value):
        return re.sub(r'([\\=;#\n])', r'\\\1', str(value))
    with Path(path).open('w', encoding='utf-8', newline='\n') as handle:
        handle.write(';FFMETADATA1\n')
        for key, value in tags.items():
            handle.write(f'{escape(key)}={escape(value)}\n')
