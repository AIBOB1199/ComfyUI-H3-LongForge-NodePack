"""Durable opt-in batch journal. Reports contain timings, not prompts or API keys."""
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import tempfile
import time
import uuid
from . import project, storage
from .version import VERSION

LOG = logging.getLogger('LongForge')
PENDING = 'pending_run.json'
BEFORE_ACTION = 'GENERATE BEFORE'
BEFORE_PENDING = 'pending_before_run.json'
MAX_BYTES = 8 * 1024 * 1024
ROW_FIELDS = ('scene', 'before', 'seed', 'source_read_seconds', 'conditioning_seconds',
              'sampling_seconds', 'hq_seconds', 'save_seconds', 'preview_seconds',
              'native_cache', 'veda', 'hq_veda', 'preview_error', 'total_seconds', 'recovered', 'warnings')
MAX_WARNINGS = 20
RESUMABLE = ('running', 'failed', 'interrupted', 'export_failed')


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def safe_error(error):
    text = str(error)
    key = os.environ.get('LONGFORGE_LLM_API_KEY')
    if key:
        text = text.replace(key, '<redacted>')
    return re.sub(r'\b(?:sk-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,})\b', '<redacted>', text)[:3000]


def _read(path):
    if path.resolve().parent != path.parent.resolve():
        raise ValueError('Run report file escapes its folder')
    try:
        with path.open('rb') as handle:
            raw = handle.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError('Run report is too large')
        result = json.loads(raw)
        return result if isinstance(result, dict) else None
    except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        return None


def _text(path, text):
    fd, temporary = tempfile.mkstemp(prefix='.pending-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        for attempt in range(4):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                if attempt == 3:
                    raise
                time.sleep(0.05 * (attempt + 1))
    finally:
        Path(temporary).unlink(missing_ok=True)


def _head(head, before=False):
    if not head:
        return None
    saved = {k: head[k] for k in ('revision', 'cursor', 'take')}
    if before:
        state = head.get('before') or {}
        saved['before'] = {'cursor': state.get('cursor', 0), 'take': state.get('take')}
    return saved


def _graph_signature(prompt, render_id, *, include_before=False, include_retake=False):
    """Hash generation dependencies, without persisting the graph or secrets."""
    if not isinstance(prompt, dict) or render_id is None:
        return None
    nodes = {str(k): v for k, v in prompt.items()}
    selected, seen = {}, set()
    def visit(key):
        key = str(key)
        if key in seen or key not in nodes:
            return
        seen.add(key)
        node = nodes[key]
        if not isinstance(node, dict):
            return
        values = dict(node.get('inputs') or {})
        if node.get('class_type') == 'LongForgeRender':
            # Encoding, interpolation and loop settings may be fixed after an
            # export failure without invalidating an already generated batch.
            generation = {'job','video_settings','sampling','hq_settings','model','refiner_model',
                          'clip','video_vae','audio_vae','media','refmods'}
            values = {k: v for k, v in values.items() if k in generation}
        for skip in ('run_stamp', 'seam_request'):
            values.pop(skip, None)
        # Scene selection in Project is already represented by the explicit
        # intent. GENERATE NEXT may move its selected editor card on progress.
        if node.get('class_type') == 'LongForgeProject':
            # Before cards (7.7) and the selected Before card do not change a forward batch.
            for skip in ('selected_scene', 'scene_data', 'bridge_data'):
                values.pop(skip, None)
            if not include_retake:
                values.pop('retake_data', None)
            if not include_before:
                for skip in ('before_data', 'before_scene'):
                    values.pop(skip, None)
        if node.get('class_type') == 'LongForgeHQFinish':
            values = {k: v for k, v in values.items() if not k.startswith('film_')}
        if node.get('class_type') == 'LongForgeVideoSettings':
            _omit_disabled_seam_options(values)
        selected[key] = dict(class_type=node.get('class_type'), inputs=values)
        for value in values.values():
            if isinstance(value, list) and len(value) == 2 and str(value[0]) in nodes and type(value[1]) is int:
                visit(value[0])
    visit(render_id)
    return hashlib.sha256(storage._json(selected).encode()).hexdigest()


def _omit_disabled_seam_options(video):
    for key in ('geiru_drop', 'sound_release'):
        if video.get(key) is False:
            del video[key]


def signature(job, args, *, include_before=False, include_retake=False):
    fields = ('video', 'settings', 'hq_settings', 'refmods')
    values = {key: args.get(key) for key in fields}
    if isinstance(values['hq_settings'], dict):
        values['hq_settings'] = {k: v for k, v in values['hq_settings'].items() if not k.startswith('film_')}
    if isinstance(values['video'], dict):
        values['video'] = dict(values['video'])
        _omit_disabled_seam_options(values['video'])
    intent = dict(action=job['action'], run_mode=job.get('run_mode', 'ALL PENDING'), story_hash=job['story_hash'],
                  selected_scene=job['selected_scene'] if job['action'] in ('REGENERATE SELECTED', 'VARY SELECTED', 'REPLACE SELECTED') else None)
    if job['action'] == BEFORE_ACTION:
        from .before import scene_one_head
        ref, _, trim = scene_one_head(job['name'], job['head'])
        intent.pop('story_hash')
        intent.update(before_story=job['before']['story'], anchor=ref,
                      visible_range=[trim['first_kept'], trim['kept_end']])
    values.update(intent=intent, graph=_graph_signature(args.get('api_prompt'), args.get('render_node_id'),
                                                       include_before=include_before, include_retake=include_retake))
    return hashlib.sha256(storage._json(values).encode()).hexdigest()


def _seconds(value):
    return float(value) if type(value) in (int, float) and math.isfinite(value) else 0.0


def describe(data):
    scene_kind = 'Before' if data.get('action') == BEFORE_ACTION else 'Scene'
    attempts = data.get('attempts') if isinstance(data.get('attempts'), list) else []
    lines = [f'LongForge {data.get("version", VERSION)} · run {data.get("id", "?")}',
             f'Project: {data.get("project", "?")}', f'Status: {data.get("status", "unknown")}',
             f'Action: {data.get("action", "?")} · {data.get("run_mode", "?")}',
             f'Started (UTC): {data.get("started_at", "?")}', f'Updated (UTC): {data.get("updated_at", "?")}',
             f'Attempts: {len(attempts)}', '']
    if isinstance(data.get('warnings'), list) and data['warnings']:
        lines += [f'Warning: {text}' for text in data['warnings'] if isinstance(text, str)] + ['']
    for row in data['scenes'] if isinstance(data.get('scenes'), list) else ():
        if not isinstance(row, dict):
            continue
        text = f'{scene_kind} {row.get("scene", "?")}: {_seconds(row.get("total_seconds")):.2f}s · seed {row.get("seed", "unknown")}'
        c = row.get('native_cache') if isinstance(row.get('native_cache'), dict) else None
        if c and c.get('active') is False and c.get('reason'):
            text += f' · cache {c.get("method", c.get("profile", "OUTPUT"))}: bypassed — {safe_error(c["reason"])[:300]}'
        elif c:
            text += f' · cache {c.get("method", c.get("profile", "OUTPUT"))}: active {c.get("active", False)}, reused {c.get("reused", 0)}/{c.get("calls", 0)}'
        else:
            text += ' · cache: off / no report'
        v = row.get('veda') if isinstance(row.get('veda'), dict) else {}
        state = 'observed' if v.get('observed') is True else ('not observed' if v.get('observed') is False else 'statistics unavailable')
        text += f' · VEDA: {state}' if v.get('detected') or v.get('observed') is True else ' · VEDA: not detected'
        if isinstance(v.get('attention_calls'), dict) and v['attention_calls']:
            text += ' (' + ', '.join(f'{k}={n}' for k, n in v['attention_calls'].items()) + ')'
        if type(v.get('attention_computed_percent')) in (int, float):
            text += f' · attention computed {_seconds(v["attention_computed_percent"]):.1f}% (not a wall-time speedup)'
        h = row.get('hq_veda') if isinstance(row.get('hq_veda'), dict) else None
        if h is not None:
            state = 'observed' if h.get('observed') is True else ('not observed' if h.get('observed') is False else 'statistics unavailable')
            text += f' · HQ refine VEDA: {state}' if h.get('detected') or h.get('observed') is True else ' · HQ refine VEDA: not detected'
        if row.get('preview_error'):
            text += f' · preview warning: {row["preview_error"]}'
        if row.get('recovered'):
            text += ' · recovered from committed take; save/preview time unavailable'
        lines.append(text)
        warnings = row.get('warnings')
        if isinstance(warnings, list):
            lines += [f'  Warning: {warning}' for warning in warnings if isinstance(warning, str)]
    for attempt in data['attempts'] if isinstance(data.get('attempts'), list) else ():
        if not isinstance(attempt, dict):
            continue
        if attempt.get('finished_at'):
            lines += ['', f'Attempt: {attempt.get("started_at", "?")} · {attempt.get("status", "unknown")} · '
                          f'{_seconds(attempt.get("seconds")):.2f}s']
        error = attempt.get('error')
        if isinstance(error, dict):
            kind = 'Before' if scene_kind == 'Before' else 'scene'
            where = f'{kind} {error.get("scene") or "—"}, {error.get("phase", "preflight")}'
            if attempt.get('status') == 'interrupted':
                lines += ['', f'Stopped by user at {where}. Saved scenes are kept; the next matching Run continues.']
            else:
                lines += ['', f'Error at {where}: {error.get("type", "Error")}: {error.get("message", "")}']
            label = 'stopped' if attempt.get('status') == 'interrupted' else 'failed'
            if type(error.get('scene_seconds')) in (int, float):
                lines.append(f'Time in {label} scene: {_seconds(error["scene_seconds"]):.2f}s')
            acceleration = error.get('acceleration') if isinstance(error.get('acceleration'), dict) else {}
            if isinstance(acceleration.get('native_cache'), dict):
                c = acceleration['native_cache']
                lines.append(f'{label.capitalize()} scene cache: reused {c.get("reused", 0)}/{c.get("calls", 0)}')
    if data.get('export_file'):
        lines += ['', f'Export: {data["export_file"]}', f'Export time: {_seconds(data.get("export_seconds")):.2f}s']
    lines += ['', f'Report: {data.get("text_file", "")}']
    return '\n'.join(lines) + '\n'


def _warnings(values):
    out = []
    for value in values or ():
        text = safe_error(value)[:500]
        if text and text not in out:
            out.append(text)
    return out[:MAX_WARNINGS]


def load_pending(path, warn=True):
    """The verified checkpoint, or None. A damaged checkpoint is ignored."""
    pending = _read(path)
    if pending:
        digest = pending.pop('digest', None)
        try:
            valid = digest == hashlib.sha256(storage._json(pending).encode()).hexdigest()
        except (TypeError, ValueError, RecursionError):
            valid = False
        if not valid:
            if warn:
                LOG.warning('Ignoring a damaged automatic-run checkpoint; saved takes are unchanged')
            pending = None
    return pending


def _reconcile(data, job, sig):
    """Recover the tiny commit/checkpoint gap after a crash or power loss."""
    if project.same_head(data.get('saved_head'), job['head']) or not job['head']:
        return
    signatures = (sig, data.get('legacy_signature') or sig)
    before = job['action'] == BEFORE_ACTION
    try:
        origin = data['original_start']
        if before:
            from .before import continued_chain, same_ref
            old = data['saved_head']
            chain = continued_chain(job['name'], job['head'])
            checkpoint = old['before']
            saved = checkpoint['cursor']
            if saved and (saved > len(chain) or not same_ref(chain[saved - 1][0], checkpoint['take'])):
                return
            if saved == len(chain):
                # Forward commits may change the revision while keeping this
                # batch's Scene 1 and its saved Before prefix intact.
                data['saved_head'] = _head(job['head'], before=True)
                return
        else:
            chain = storage.chain(job['head']['take'])
        if job['action'] == 'REPLACE SELECTED':
            if not 0 <= origin < len(chain):
                return
            ref, meta = chain[origin]
            marker = meta.get('provenance', {}).get('night_run') or {}
            old = data.get('saved_head') or {}
            last = chain[-1][1]
            if (marker.get('id') != data['id'] or marker.get('signature') not in signatures
                    or len(chain) != old.get('cursor')
                    or (origin < len(chain)-1 and (last.get('spliced') or {}).get('previous_take') != old.get('take'))):
                return
            data['scenes'] = [dict(marker.get('timing') or {}, scene=origin+1, recovered=True)]
            data['saved_head'] = _head(job['head'])
            return
        new = chain[origin:]
        if not new or not all((m.get('provenance', {}).get('night_run') or {}).get('id') == data['id']
                              and (m.get('provenance', {}).get('night_run') or {}).get('signature') in signatures
                              for _, m in new):
            return
        known = {row['scene']: row for row in data['scenes']}
        rows = []
        for scene, (_, meta) in enumerate(new, origin + 1):
            if scene in known:
                rows.append(known[scene])
            else:
                row = dict((meta['provenance']['night_run'].get('timing') or {}), scene=scene, recovered=True)
                if before:
                    row['before'] = scene
                rows.append(row)
        if len(rows) < len(data['scenes']):
            return
        data['scenes'] = rows
        data['saved_head'] = _head(job['head'], before)
    except (OSError, ValueError, TypeError, KeyError):
        return


def resumable(job, sig, pending):
    """(report data, saved scene count) for a matching unfinished batch, else None.

    Pure apart from reading saved take headers: used both before inputs are
    loaded (to skip the generation model for an export-only retry) and by
    RunReport, so the two decisions cannot disagree.
    """
    before = job['action'] == BEFORE_ACTION
    count = len(job['before']['story'] if before else job['story'])
    data = pending.get('report') if isinstance(pending, dict) and pending.get('signature') == sig else None
    if not (isinstance(data, dict) and data.get('schema') == 1 and re.fullmatch('[0-9a-f]{32}', str(data.get('id', '')))
            and data.get('status') in RESUMABLE
            and isinstance(data.get('scenes'), list) and isinstance(data.get('planned_indices'), list)
            and type(data.get('original_start')) is int and 0 <= data['original_start'] <= count
            and isinstance(data.get('attempts'), list) and isinstance(data.get('started_at'), str)
            and all(isinstance(r, dict) and type(r.get('scene')) is int for r in data['scenes'])
            and data.get('project') == job['name'] and data.get('action') == job['action']
            and (before or job.get('run_mode') == 'ALL PENDING' or job['action'] == 'REPLACE SELECTED')):
        return None
    _reconcile(data, job, sig)
    if not project.same_head(data.get('saved_head'), job['head']):
        return None
    planned = data['planned_indices']
    done = [row.get('scene', 0) - 1 for row in data['scenes'] if isinstance(row, dict)]
    start = data['original_start']
    if job['action'] == 'REPLACE SELECTED':
        expected = [start]
    else:
        end = min(count, start + 1) if before and job.get('run_mode') == 'ONE SCENE' else count
        expected = list(range(start, end))
    if planned != expected or done != planned[:len(done)]:
        return None
    if before and job['start_cursor'] != start + len(done):
        return None
    if before and done == planned and job['indices']:
        # A finished ONE SCENE step whose report was not closed (Stop during its
        # preview, or a crash between the take and the checkpoint). Later cards
        # are pending: this Run generates the next one under a new report.
        return None
    return data, len(done)


def _resume(job, args, sig, pending):
    if not pending:
        return None
    if pending.get('signature') == sig:
        return resumable(job, sig, pending)
    # RC1 included Project.retake_data even in ordinary forward and Before runs.
    legacy = signature(job, args, include_retake=True)
    if pending.get('signature') != legacy:
        if job['action'] == BEFORE_ACTION:
            return None
        # Early 7.7 included the Before editor inputs in its graph hash.
        legacy = signature(job, args, include_before=True)
    found = resumable(job, legacy, pending)
    if found:
        found[0]['legacy_signature'] = legacy
    return found


def export_only_retry(job, args):
    """True when Run will only export: every scene of a matching unfinished
    automatic batch is already saved. Any doubt answers False (load models)."""
    try:
        if (job['action'] == BEFORE_ACTION or not job.get('export_when_done') or not job.get('indices')
                or (job.get('run_mode') != 'ALL PENDING' and job['action'] != 'REPLACE SELECTED')):
            return False
        pending = load_pending(project.project_dir(job['name']) / PENDING, warn=False)
        found = _resume(job, args, signature(job, args), pending) if pending else None
        return bool(found) and found[1] == len(found[0]['planned_indices'])
    except (OSError, ValueError, TypeError, KeyError, RecursionError):
        return False


class RunReport:
    def __init__(self, job, args):
        self.root = project.project_dir(job['name'])
        self.folder = storage.project_subdir(self.root, 'reports')
        self.folder.mkdir(parents=True, exist_ok=True)
        self.before = job['action'] == BEFORE_ACTION
        self.pending_path = self.root / (BEFORE_PENDING if self.before else PENDING)
        self.clock = time.perf_counter()
        self.scene_clock = None
        self.latest_written = False
        self.sig = signature(job, args)
        pending = load_pending(self.pending_path)
        self.job = dict(job)
        found = _resume(job, args, self.sig, pending)
        self.resumed = found is not None
        if self.resumed:
            data, done = found
            planned = data['planned_indices']
            self.job.update(indices=planned[done:], start_cursor=data['original_start'] + done,
                            seed_start_cursor=data['original_start'])
            if self.before:
                self.job['before'] = dict(job['before'], indices=self.job['indices'])
        else:
            run_id = uuid.uuid4().hex
            data = dict(schema=1, version=VERSION, id=run_id, project=job['name'], action=job['action'],
                        run_mode=job.get('run_mode', 'ALL PENDING'), started_at=now(), scenes=[], attempts=[],
                        original_start=job['start_cursor'], planned_indices=list(job['indices']),
                        saved_head=_head(job['head'], self.before))
        self.data = data
        # File locations are derived from a validated id, never a checkpoint path.
        stamp = re.sub('[^0-9]', '', data['started_at'])[:14]
        self.stem = f'run_{stamp}_{data["id"]}'
        self.json_file = self.folder / (self.stem + '.json')
        self.text_file = self.folder / (self.stem + '.txt')
        self.data.pop('export_started', None)
        self.data.update(status='running', phase='Preparing run', current_scene=None,
                         text_file=str(self.text_file), json_file=str(self.json_file))
        self.data['attempts'].append({'started_at': now(), 'resumed': self.resumed})
        self.flush()
        if self.resumed:
            LOG.info('LongForge resumes run %s · next scene %s · %s already saved', data['id'],
                     (self.job['indices'][0] + 1) if self.job['indices'] else 'export', len(data['scenes']))

    def note_warnings(self, values):
        """Run-level warnings found before the first scene (settings, refiner)."""
        merged = _warnings(list(self.data.get('warnings') or []) + list(values or []))
        if merged != self.data.get('warnings'):
            self.data['warnings'] = merged
            self.flush()

    def flush(self):
        self.data['updated_at'] = now()
        pending = {'schema': 1, 'signature': self.sig, 'report': self.data}
        pending['digest'] = hashlib.sha256(storage._json(pending).encode()).hexdigest()
        project.atomic_json(self.pending_path, pending)
        project.atomic_json(self.json_file, self.data)
        _text(self.text_file, describe(self.data))
        if not self.latest_written:
            project.atomic_json(self.folder / 'latest.json', {'file': self.json_file.name})
            self.latest_written = True

    def phase(self, label, scene):
        if scene is not None and scene != self.data.get('current_scene'):
            self.scene_clock = time.perf_counter()
        self.data.update(phase=str(label), current_scene=scene)
        self.flush()

    def take_metadata(self, row):
        return {'id': self.data['id'], 'signature': self.sig, 'timing': self.row(row)}

    def row(self, value):
        def clean(key, item):
            if key == 'preview_error':
                return safe_error(item)
            if key == 'warnings':
                return _warnings(item)
            return item
        return {k: clean(k, value[k]) for k in ROW_FIELDS if k in value}

    def scene_saved(self, head, row):
        row = self.row(row)
        existing = [x for x in self.data['scenes'] if x['scene'] != row['scene']]
        self.data.update(saved_head=_head(head, self.before), scenes=sorted(existing + [row], key=lambda x: x['scene']))
        self.flush()

    def complete(self, result, export_seconds=None):
        status = 'complete' if result.get('export_file') else 'waiting_for_scenes'
        self.data.update(status=status, current_scene=None, phase='Finished')
        if result.get('export_file'):
            self.data.update(export_file=result['export_file'], export_seconds=export_seconds or 0)
            self.data['export_profile'] = (result.get('qa') or {}).get('profile')
            if result.get('upscaled_file'):
                self.data.update(original_export_file=result['original_export_file'],
                                 film_upscale=result['film_upscale'])
        self.data['attempts'][-1].update(finished_at=now(), seconds=time.perf_counter() - self.clock, status=status)
        self.flush()
        self.pending_path.unlink(missing_ok=True)
        result['run_report'] = self.data
        result['summary'] += f' · report: {self.text_file.name}'
        LOG.info('LongForge run %s · %s · report %s', self.data['id'], status, self.text_file)

    def failure(self, error):
        interrupted = type(error).__name__ in ('InterruptProcessingException', 'KeyboardInterrupt')
        status = 'interrupted' if interrupted else ('export_failed' if self.data.get('export_started') else 'failed')
        self.data['status'] = status
        details = dict(scene=self.data.get('current_scene'), phase=self.data['phase'],
                       type=type(error).__name__,
                       message='Stopped by user' if interrupted else (safe_error(error) or type(error).__name__))
        if details['scene'] is not None and self.scene_clock is not None:
            details['scene_seconds'] = time.perf_counter() - self.scene_clock
        if self.data.get('failed_acceleration'):
            details['acceleration'] = self.data.pop('failed_acceleration')
        self.data['attempts'][-1].update(finished_at=now(), seconds=time.perf_counter() - self.clock,
                                        status=status, error=details)
        self.flush()
        if interrupted:
            LOG.info('LongForge run %s · stopped by user · scene %s · %s · saved scenes kept · report %s',
                     self.data['id'], details['scene'], details['phase'], self.text_file)
        else:
            LOG.error('LongForge run %s · %s · scene %s · %s: %s · report %s',
                      self.data['id'], status, details['scene'], details['phase'], details['message'], self.text_file)


def latest(name):
    folder = storage.project_subdir(project.project_dir(name), 'reports')
    pointer = _read(folder / 'latest.json')
    filename = (pointer or {}).get('file', '')
    if not isinstance(filename, str) or not re.fullmatch(r'run_[0-9]{14}_[0-9a-f]{32}\.json', filename):
        return None
    value = _read(folder / filename)
    if value:
        return {'report': value, 'text': describe(value)}
    return None
