"""Reviewed film drafts; no sampling or project writes. Model drafts get only reported, mechanical repairs."""
from __future__ import annotations

import difflib
import heapq
import json
import logging
import math
import re

from .core.duration import duration_plan
from .prompt_writer import HEADINGS, parse_context, build_system_prompt, build_instruction, review_draft, strip_thinking
from .version import VERSION

LOG = logging.getLogger('LongForge.planner')
MAX_SCENES = 16
MAX_DRAFT = 360000


def frame_budgets(count: int, seconds: float, has_source: bool = False, min_first: int = 5) -> list[int]:
    """Round the entire new segment once, then balance valid visible spans."""
    if type(count) is not int or not 1 <= count <= MAX_SCENES or type(has_source) is not bool:
        raise ValueError('Film plan needs 1–16 new scenes.')
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or not .1 <= seconds <= 3600:
        raise ValueError('New scenes duration must be 0.1–3600 seconds.')
    offset = 0 if has_source else 5
    if type(min_first) is not int or min_first < 5 or (min_first-5)%17:
        raise ValueError('Invalid first scene frame minimum.')
    minimum_units = count if has_source else count - 1 + (min_first-5)//17
    units = max(minimum_units, math.floor((seconds * 24 - offset) / 17 + .5))
    values = [17] * count if has_source else [min_first] + [17] * (count - 1)
    heap = [(value, i) for i, value in enumerate(values)]
    heapq.heapify(heap)
    for _ in range(units - minimum_units):
        value, i = heapq.heappop(heap)
        values[i] = value + 17
        heapq.heappush(heap, (value + 17, i))
    return values


def scene_settings(settings: dict, scene: dict) -> dict:
    """Old cards follow global settings; planned cards use their visible seconds."""
    result = dict(settings)
    if 'duration_seconds' in scene:
        seconds = scene['duration_seconds']
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or not .1 <= seconds <= 3600:
            raise ValueError('Scene duration must be 0.1–3600 seconds. Edit the Film Planner card or its saved scene data.')
        result.update(duration_mode='NEW SECONDS', new_seconds=float(seconds))
    return result


def parse_request(raw: str | dict) -> dict:
    try:
        data = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, ValueError) as exc:
        raise ValueError('Invalid film-plan request. Open Scenario from description again.') from exc
    if not isinstance(data, dict) or data.get('kind') != 'film_plan':
        raise ValueError('Invalid film-plan request.')
    if type(data.get('request_id')) is not int or data['request_id'] < 1:
        raise ValueError('Invalid film-plan request id.')
    idea = data.get('idea')
    if not isinstance(idea, str) or not idea.strip() or len(idea) > 12000:
        raise ValueError('Write a film idea, up to 12000 characters.')
    offset = data.get('saved_scenes', 0)
    if type(offset) is not int or offset < 0:
        raise ValueError('Invalid saved-scene count.')
    budgets = frame_budgets(data.get('count'), data.get('seconds'), bool(offset))
    contexts = data.get('contexts')
    if not isinstance(contexts, list) or len(contexts) != len(budgets):
        raise ValueError('Scene context count differs from the requested film plan.')
    if not offset and len(contexts)>1:
        if not isinstance(contexts[1], dict):
            raise ValueError('Invalid scene context.')
        required = contexts[1].get('required_source_frames',contexts[1].get('context_frames',22))
        if type(required) is not int or not 5<=required<=1000000:
            raise ValueError('Invalid required continuation context.')
        minimum = 5+17*max(0,(required-5+16)//17)
        budgets = frame_budgets(data['count'],data['seconds'],False,minimum)
    parsed = []
    for i, (context, budget) in enumerate(zip(contexts, budgets)):
        if not isinstance(context, dict):
            raise ValueError('Invalid scene context.')
        previous=context.get('previous_prompt','')
        if not isinstance(previous,str):
            raise ValueError('Invalid previous scene prompt.')
        context = dict(context, request_id=data['request_id'], brief=idea,
                       scene_index=offset+i+1, previous_prompt=previous[:10000])
        if i == 0 and not offset:
            context['frames'] = budget
        else:
            overlap = context.get('context_frames', 22)
            if type(overlap) is not int or overlap < 5 or (overlap-5) % 17:
                raise ValueError('Invalid planned context length.')
            context['frames'] = overlap + budget
        # The plan is one continuous shot per card unless the idea requests otherwise.
        context['shots'] = 0
        parsed.append(parse_context(json.dumps(context, ensure_ascii=False)))
    if len({c['pipeline'] for c in parsed}) != 1:
        raise ValueError('All scenario cards must use the same pipeline.')
    return dict(data, idea=idea.strip(), budgets=budgets, contexts=parsed,
                actual_seconds=sum(budgets)/24)


def check_project(context: dict) -> None:
    from . import project
    head = project.read_head(context.get('project', ''))
    if (head or {}).get('revision') != context.get('head_revision') or (head or {}).get('cursor', 0) != context['saved_scenes']:
        raise ValueError('The saved film changed. Open the project and generate a new scenario.')


# --- model response formats ---------------------------------------------------
# The model writes plain-text cards ("=== CARD n ===", "name: …", then the H3
# "field_name: text" lines). Long multi-line prompts inside JSON strings were
# the most frequent failure of small quantised models (a missing comma voids
# the whole plan). One JSON object is still accepted, and the UI/validation
# exchange keeps the canonical JSON {"scenes":[{"name","prompt",…}]}.
# A card line: "=== CARD 2 ===", also "### CARD 2", "**CARD 2**", "CARD 2:" or "CARD 2 — Sea view".
CARD_LINE = re.compile(r'(?im)^[ \t>*#_]*(?:={2,}[ \t]*)?CARD[ \t#]*(\d+)[ \t*_]*(?:={2,}[ \t*_]*)?'
                       r'(?:[:\-–—][ \t]*(?P<title>[^\n=]*?))?[ \t*_=]*$')
NAME_LINE = re.compile(r'(?i)\A[ \t]*(?:\*\*)?(?:scene[ _]?)?(?:name|title)(?:\*\*)?[ \t]*:[ \t]*(.*?)[ \t]*(?:\n|\Z)')
FIELD_LINE = re.compile(r'(?im)^([ \t]*(?:\*\*)?)([A-Za-z][A-Za-z0-9_]*)((?:\*\*)?[ \t]*:)')
# Timestamps in a card. In H3 prompts "At MM:SS.mmm" marks ONLY the cut that starts
# [Shot 2+] ("[Shot 2] At 00:03.500, the camera cuts to ..."); [Shot 1] has no time.
# A time is a cut when it directly follows a [Shot N] tag or the same clause says
# "cuts to" / "[Shot"; it is then written exactly as MM:SS.mmm. Any other time is an
# action time inside a shot: it is rephrased ("at about the 2.5-second mark") so H3 does
# not read it as a cut. Wall-clock times, aspect ratios and values far outside the
# film window ("At 14:30", "16:9", "3:00 pm") are never touched.
TIME_TOKEN = re.compile(
    r'(?P<shot>\[Shot\s+\d+\][\s,;:.\-–—]*)?\b(?P<at>At)\s+(?:'
    r'(?P<m>\d{1,2}):(?P<s>\d{1,2})(?:[.,](?P<f>\d{1,3}))?(?!\d)(?P<u1>\s*(?:s|sec|secs|seconds)\b)?'
    r'|(?P<sec>\d{1,3})(?:[.,](?P<sf>\d{1,3}))?\s*(?:s|sec|secs|seconds)\b)', re.I)
_CLOCK_OR_RATIO_AFTER = re.compile(
    r"\s*(?:am\b|pm\b|a\.m\.|p\.m\.|o'?clock\b|hours?\b|h\b|aspect\b|ratio\b|format\b|framing\b|widescreen\b|"
    r"frame\b|frames\b|fps\b)", re.I)
_CUT_IN_CLAUSE = re.compile(
    r'[^\n.;]{0,80}?(?:\b(?:cuts?|cutting)\s+(?:back\s+|away\s+)?(?:to|in|out|away)\b|'
    r'\b(?:hard|smash|match|jump)\s+cut\b|\[Shot\b)', re.I)
# Only an exact zero start ("At 00:00.000", "At 0s") is removed from [Shot 1]; the token
# must end there, so "At 00:00.500" or "At 00:01.000" is never cut in half (r8).
ZERO_SHOT1_AT = re.compile(
    r'(\[Shot\s+1\][\s,;:.\-–—]*)\bAt\s+0{1,2}:0{1,2}(?:[.,]0{1,3})?(?![.,]?\d)(?:\s*(?:s|sec|secs|seconds)\b)?[\s,;:.\-–—]*'
    r'|(\[Shot\s+1\][\s,;:.\-–—]*)\bAt\s+0(?:[.,]0{1,3})?(?![.,]?\d)\s*(?:s|sec|secs|seconds)\b[\s,;:.\-–—]*', re.I)
SHOT_TAG = re.compile(r'\[Shot\s+(\d+)\]', re.I)
MAX_RETRY_CONTEXT = 24000


def _unique_json_fields(pairs: list[tuple[str, object]]) -> dict:
    data = {}
    for key, value in pairs:
        if key in data:
            label = key[:80]
            raise ValueError(f'Duplicate JSON field: {label}.')
        data[key] = value
    return data


def _parse_json_response(text: str) -> tuple[object, bool]:
    """Read one JSON document, allowing plain prose/fences/thinking blocks around it.

    Never select between multiple plans, repair JSON, search inside a broken
    first object, or strip anything inside a prompt string. Brackets outside
    the document are rejected conservatively, including incomplete next plans.
    """
    try:
        return json.loads(text, object_pairs_hook=_unique_json_fields), False
    except json.JSONDecodeError:
        start = text.find('{')
        if start < 0 or any(char in text[:start] for char in '{}[]'):
            raise ValueError('Return one complete scenario JSON object.') from None
        data, end = json.JSONDecoder(object_pairs_hook=_unique_json_fields).raw_decode(text, start)
        if any(char in text[end:] for char in '{}[]'):
            raise ValueError('The response contains additional JSON structures. Keep one scenario.')
        return data, True


def _text_cards(text: str) -> dict[int, dict] | None:
    """Plain-text cards keyed by card number, or None when no card line exists."""
    marks = list(CARD_LINE.finditer(text))
    if not marks:
        return None
    cards = {}
    for i, mark in enumerate(marks):
        number = int(mark[1])
        body = text[mark.end():marks[i + 1].start() if i + 1 < len(marks) else len(text)]
        body = re.sub(r'^\s*```[a-z]*\s*|\s*```\s*$', '', body.strip(), flags=re.I).strip()
        if number in cards:
            raise ValueError(f'CARD {number} appears more than once. Keep one text per card.')
        name = (mark['title'] or '').strip().strip('*').strip() or None
        match = NAME_LINE.match(body)
        if match:
            name, body = match[1].strip().strip('*').strip() or name, body[match.end():].strip()
        cards[number] = {'name': name, 'prompt': body}
    return cards


def _parse_model_response(raw: str) -> tuple[object, bool]:
    """Return (scenario, format_recovered). Text cards first, then one JSON object."""
    cleaned = strip_thinking(raw)
    text = cleaned.strip()
    thought_stripped = cleaned != raw.strip()
    cards = _text_cards(text)
    if cards is not None:
        prose = text[:CARD_LINE.search(text).start()].strip()
        scenes = [dict(cards[n], number=n) for n in sorted(cards)]
        return {'scenes': scenes, 'format': 'text'}, bool(thought_stripped or prose)
    data, recovered = _parse_json_response(text)
    return data, bool(recovered or thought_stripped)


def _near_miss(name: str, candidates: list[str]) -> str | None:
    close = [c for c in candidates if difflib.SequenceMatcher(None, name.lower(), c).ratio() >= 0.85]
    return close[0] if len(close) == 1 else None


def _repair_field_names(prompt: str, pipeline: str) -> tuple[str, list[str]]:
    """Rename a misspelt required H3 field when exactly one missing field matches it."""
    required = HEADINGS[pipeline]
    permitted = set(required) | {'frame_alignment'}
    matches = list(FIELD_LINE.finditer(prompt))
    observed = {m[2].lower() for m in matches}
    missing = [h for h in required if h not in observed]
    repairs, renamed = [], {}
    for m in matches:
        name = m[2].lower()
        if name in permitted or name in renamed or '_' not in name:
            continue
        target = _near_miss(name, missing)
        if target:
            renamed[name] = target
            missing.remove(target)
            repairs.append(f'{m[2]} → {target}')
    if not renamed:
        return prompt, []
    def rename(match):
        target = renamed.get(match[2].lower())
        return match[1] + target + match[3] if target else match[0]
    return FIELD_LINE.sub(rename, prompt), repairs


def _json_type(value) -> str:
    if value is None:
        return 'null'
    if isinstance(value, bool):
        return 'a boolean'
    if isinstance(value, (int, float)):
        return 'a number'
    return 'a list' if isinstance(value, list) else 'an object' if isinstance(value, dict) else type(value).__name__


def _fields_text(fields: dict, pipeline: str) -> tuple[str, list[str]]:
    """Lenient JSON-object → H3 text, so an invalid card stays editable as text."""
    fields = {str(k): v for k, v in fields.items()}
    if pipeline == 'REF2VA' and 'detailed_description' not in fields and 'integrated_multimodal_description' in fields:
        fields['detailed_description'] = fields.pop('integrated_multimodal_description')
    repairs = []
    missing = [h for h in HEADINGS[pipeline] if h not in fields]
    for key in list(fields):
        if key in HEADINGS[pipeline] or key == 'frame_alignment':
            continue
        target = _near_miss(key, missing)
        if target:
            fields[target] = fields.pop(key)
            missing.remove(target)
            repairs.append(f'{key} → {target}')
    text = lambda v: v.strip() if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    def field(name):
        # An H3 field must be text. null / {} / [] / numbers / booleans are not a scene
        # description: the field is left empty so validation rejects the card and the
        # retry is told why (r8; r7 accepted json.dumps(value) such as "{}").
        value = fields[name]
        if isinstance(value, str):
            return value.strip()
        repairs.append(f'{name} was {_json_type(value)}, not text (left empty)')
        return ''
    parts = []
    alignment = fields.get('frame_alignment')
    if pipeline == 'FL2VA' and alignment not in (None, ''):
        if isinstance(alignment, str):
            parts.append(alignment.strip())
        else:
            repairs.append(f'frame_alignment was {_json_type(alignment)}, not text (dropped)')
    parts += [f'{name}: {field(name)}' for name in HEADINGS[pipeline] if name in fields]
    parts += [f'{name}: {text(value)}' for name, value in fields.items()
              if name not in HEADINGS[pipeline] and name != 'frame_alignment']
    return '\n\n'.join(parts), repairs


def _card_windows(context: dict, film_end: int) -> list[tuple[int, int]]:
    """(film start frame, frames) of each planned card's generated window.

    Only the real film position is a film-time origin. Other sums (visible
    durations, whole windows) coincide with the end of the previous card and
    would turn a cut written at the very end of a card into an invented cut
    earlier in it; such a time stays invalid and the card is retried.
    """
    windows, end = [], int(film_end)
    for i, scene_context in enumerate(context['contexts']):
        overlap = 0 if (i == 0 and not context['saved_scenes']) else int(scene_context.get('context_frames', 22))
        start = max(0, end - overlap)
        windows.append((start, int(scene_context['frames'])))
        end = start + int(scene_context['frames'])
    return windows


def _seconds_words(seconds: float) -> str:
    value = f'{round(seconds, 3):.3f}'.rstrip('0').rstrip('.')
    return f'the {value}-second mark'


def _normalize_shots(prompt: str, pipeline: str, window: tuple | None) -> tuple[str, list[str]]:
    """Shot numbers and times are local to each card (see TIME_TOKEN)."""
    body_name = 'detailed_description' if pipeline == 'REF2VA' else 'integrated_multimodal_description'
    body = re.search(rf'(?ims)^\s*{body_name}\s*:(.*?)(?=^\s*overall_soundscape\s*:|\Z)', prompt)
    if not body:
        return prompt, []
    start, end = body.span(1)
    text, repairs = body[1], []
    numbers = [int(n) for n in SHOT_TAG.findall(text)]
    if numbers and numbers[0] > 1 and numbers == list(range(numbers[0], numbers[0] + len(numbers))):
        counter = iter(range(1, len(numbers) + 1))
        text = SHOT_TAG.sub(lambda m: f'[Shot {next(counter)}]', text)
        repairs.append(f'shots {numbers[0]}–{numbers[-1]} renumbered from 1')
    trimmed = ZERO_SHOT1_AT.sub(lambda m: m[1] or m[2], text)
    if trimmed != text:
        text = trimmed
        repairs.append('start time removed from [Shot 1]')
    frames = window[1] / 24 if window else None
    origins = [window[0] / 24] if window and window[0] > 0 else []
    # Times beyond the latest possible film-time position are clocks or quantities.
    # Without a known window only cut-linked times are normalised, below ten minutes.
    limit = (max(origins, default=0) + frames) if window else 600
    tokens = []
    for m in TIME_TOKEN.finditer(text):
        if m['m'] is not None:
            if int(m['s']) >= 60:
                continue
            value = int(m['m']) * 60 + int(m['s']) + int((m['f'] or '0').ljust(3, '0')) / 1000
        else:
            value = int(m['sec']) + int((m['sf'] or '0').ljust(3, '0')) / 1000
        after = text[m.end():]
        if value <= 0 or value > limit or _CLOCK_OR_RATIO_AFTER.match(after):
            continue
        # A time right after [Shot 2+] starts that shot (a cut). [Shot 1] has no cut, so a
        # nonzero time after it is an action time unless the clause itself says it cuts (r8).
        shot = int(SHOT_TAG.search(m['shot'])[1]) if m['shot'] else 0
        cut = shot > 1 or bool(_CUT_IN_CLAUSE.match(after))
        if cut or window:
            tokens.append((m, value, cut))
    shift = 0.0
    if window and tokens and any(v >= frames for _, v, _ in tokens):
        shift = next((o for o in origins if all(o < v < o + frames for _, v, _ in tokens)), 0.0)
    out, last, changed_cut, actions = [], 0, False, 0
    for m, value, cut in tokens:
        local = round(value - shift, 3)
        at = m['at']
        if cut:
            replacement = f"{m['shot'] or ''}{at} {_clock(local)}"
            changed_cut = changed_cut or f"{m['shot'] or ''}{at} {_clock(value)}" != m[0]
        else:
            # "At about the 2-second mark" keeps the sentence intact ("she turns at about …")
            # and is no longer "At <number>", so neither H3 nor the validator reads a cut.
            replacement = f"{m['shot'] or ''}{at} about {_seconds_words(local)}"
            actions += 1
        out.append(text[last:m.start()] + replacement)
        last = m.end()
    text = ''.join(out) + text[last:]
    if changed_cut:
        repairs.append('cut times written as MM:SS.mmm')
    if actions:
        repairs.append(f'{actions} action time(s) inside a shot rephrased (H3 reads "At MM:SS.mmm" as a cut)')
    if shift:
        repairs.append(f'film-time cuts converted to card time (−{shift:.3f}s)')
    return prompt[:start] + text + prompt[end:], repairs


def canonical_plan(raw: str, context: dict, film_end: int | None = None,
                   repair: bool = True) -> tuple[dict, bool, dict[int, list[str]]]:
    """Model response → canonical {"scenes":[{"name","prompt"}]} with reported mechanical repairs.

    Durations written by the model are ignored: software assigns them from the
    requested total (the editable cards keep the user's own changes).
    """
    if len(raw) > MAX_DRAFT:
        raise ValueError('The scenario is too long.')
    data, recovered = _parse_model_response(raw)
    if not isinstance(data, dict) or not isinstance(data.get('scenes'), list):
        raise ValueError(f"Expected {context['count']} scene cards.")
    scenes = data['scenes']
    if data.get('format') == 'text':
        numbers = [card['number'] for card in scenes]
        if numbers != list(range(1, context['count'] + 1)):
            raise ValueError(f"Expected exactly CARD 1–{context['count']}, found: "
                             + (', '.join(map(str, numbers)) or 'none') + '.')
    elif len(scenes) != context['count']:
        raise ValueError(f"Expected a JSON object with exactly {context['count']} scene cards.")
    pipeline = context['contexts'][0]['pipeline']
    windows = _card_windows(context, film_end) if film_end is not None else [None] * len(scenes)
    result, repairs = [], {}
    for i, card in enumerate(scenes):
        if not isinstance(card, dict):
            raise ValueError(f"Scene {context['saved_scenes']+i+1}: invalid card.")
        prompt, notes = card.get('prompt'), []
        if isinstance(prompt, dict):
            prompt, notes = _fields_text(prompt, pipeline)
        elif isinstance(prompt, str):
            prompt = strip_thinking(prompt)
            if repair:
                prompt, notes = _repair_field_names(prompt, pipeline)
        else:
            prompt = ''
        if repair:
            prompt, shot_notes = _normalize_shots(prompt, pipeline, windows[i])
            notes += shot_notes
        if notes:
            repairs[i] = notes
        name = card.get('name')
        result.append({'name': name.strip() if isinstance(name, str) and name.strip() else
                       f"Scene {context['saved_scenes']+i+1}", 'prompt': prompt})
    return {'scenes': result}, recovered, repairs


def review_plan(draft: str | dict, context: dict) -> dict:
    """Validate all cards atomically, converting numbered saved labels to aliases.

    ``card_errors`` maps card positions (0-based) to their problems so a retry
    can rewrite only the rejected cards.
    """
    raw = draft if isinstance(draft, str) else json.dumps(draft, ensure_ascii=False)
    errors, scenes, recovered, card_errors = [], [], False, {}
    try:
        if len(raw) > MAX_DRAFT:
            raise ValueError('The scenario is too long.')
        data, recovered = _parse_model_response(raw)
        if isinstance(data, dict) and data.get('format') == 'text':
            data, _, _ = canonical_plan(raw, context, repair=False)   # edited text cards: no automatic repairs
        if not isinstance(data, dict) or not isinstance(data.get('scenes'), list) or len(data['scenes']) != context['count']:
            raise ValueError(f"Expected a JSON object with exactly {context['count']} scene cards.")
        for i, (card, scene_context, budget) in enumerate(zip(data['scenes'], context['contexts'], context['budgets'])):
            label = f"Scene {context['saved_scenes']+i+1}"
            problems = card_errors.setdefault(i, [])
            if not isinstance(card, dict):
                problems.append('invalid card.')
                continue
            name = card.get('name', label)
            if not isinstance(name, str) or not name.strip() or len(name) > 160:
                problems.append('use a name up to 160 characters.')
                continue
            seconds = card.get('duration_seconds', budget/24)
            if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or not .1 <= seconds <= 3600:
                problems.append('duration must be 0.1–3600 seconds.')
                continue
            first = context['saved_scenes']+i == 0
            overlap = 0 if first else scene_context.get('context_frames', 22)
            timing = duration_plan({'duration_mode':'NEW SECONDS', 'new_seconds':seconds}, overlap)
            effective = timing['visible_frames']
            # Raw/card edits can shorten the originally requested budget.
            # Validate timestamps against the edited window that will render.
            review = review_draft(card.get('prompt'), dict(scene_context, frames=timing['frames']))
            if not review['valid']:
                problems.append(review['message'])
            if i+1<len(context['contexts']):
                required=context['contexts'][i+1].get('required_source_frames',context['contexts'][i+1].get('context_frames',22))
                if overlap+effective<required:
                    problems.append(f'increase its duration to retain {required} context frames for the next scene.')
            prompt = review['draft']
            # Replace whole labels only (Picture 1 must not alter Picture 10).
            aliases = scene_context.get('saved_aliases', [])
            if not isinstance(aliases, list):
                raise ValueError('Invalid saved reference aliases.')
            for alias in aliases:
                if not isinstance(alias, dict) or alias.get('marker') not in scene_context['available_markers'] or not isinstance(alias.get('alias'), str):
                    raise ValueError('Invalid saved reference alias.')
                prompt = re.sub(re.escape(alias['marker']), lambda _m: '{refmod:'+alias['alias']+'}', prompt)
            scenes.append({'name':name.strip(), 'prompt':prompt, 'duration_seconds':effective/24})
        card_errors = {i: p for i, p in card_errors.items() if p}
        errors += [f"Scene {context['saved_scenes']+i+1}: " + ' '.join(p) for i, p in sorted(card_errors.items())]
    except (TypeError, ValueError, KeyError, RecursionError) as exc:
        errors.append(str(exc))
        card_errors = {}
    return {'valid':not errors, 'message':'Scenario passed validation.' if not errors else '\n'.join(errors),
            'scenes':scenes if not errors else [], 'draft':raw, 'actual_seconds':sum(s['duration_seconds'] for s in scenes) if not errors else None,
            'format_recovered':recovered, 'card_errors': {str(i): ' '.join(p) for i, p in card_errors.items()}}


def _clock(seconds: float) -> str:
    minutes, rest = divmod(round(seconds, 3), 60)
    return f'{int(minutes):02d}:{rest:06.3f}'


def _correction_cards(raw: str, wanted: set[int], context: dict) -> tuple[dict[int, dict], list[int]]:
    """Cards of a targeted correction. Accepted cards a model repeats are ignored;
    a single requested card may come without its "=== CARD n ===" line."""
    text = strip_thinking(raw).strip()
    cards = _text_cards(text)
    if cards is None:
        try:
            data, _ = _parse_json_response(text)
        except (ValueError, RecursionError):
            data = None
        scenes = data.get('scenes') if isinstance(data, dict) else None
        if isinstance(scenes, list) and len(scenes) == context['count']:
            cards = {i + 1: c for i, c in enumerate(scenes) if isinstance(c, dict)}
        elif isinstance(scenes, list) and len(scenes) == len(wanted):
            cards = {n: c for n, c in zip(sorted(wanted), scenes) if isinstance(c, dict)}
        elif len(wanted) == 1:
            body = re.sub(r'^\s*```[a-z]*\s*|\s*```\s*$', '', text, flags=re.I).strip()
            body = re.sub(r'(?i)\A[ \t>*#_]*card[ \t#]*\d+[ \t*:=-]*\n+', '', body).strip()
            match = NAME_LINE.match(body)
            name, body = (match[1].strip(), body[match.end():].strip()) if match else (None, body)
            required = HEADINGS[context['contexts'][0]['pipeline']]
            if any(re.search(rf'(?im)^[ \t*]*{h}[ \t*]*:', body) for h in required):
                cards = {next(iter(wanted)): {'name': name, 'prompt': body}}
    cards = {n: c for n, c in (cards or {}).items() if isinstance(c.get('prompt'), (str, dict))}
    found = {n: c for n, c in cards.items() if n in wanted}
    if not found:
        raise ValueError('The correction contained none of the requested cards.')
    for card in found.values():
        name = card.get('name')
        card['name'] = name.strip() if isinstance(name, str) and name.strip() else None
        if isinstance(card['prompt'], dict):
            card['prompt'], _ = _fields_text(card['prompt'], context['contexts'][0]['pipeline'])
    return found, sorted(set(cards) - wanted)


MAX_NEIGHBOUR_TEXT = 6000


def _accepted_neighbours(plan: dict, retry_cards: list[int]) -> str:
    """Accepted cards next to the rejected ones, as continuity reference for the retry.

    A targeted retry is a fresh request without conversation history; without these
    texts the model rewrites CARD n without knowing what the accepted CARD n−1 said
    (names, objects, sound) (r8). The header does not match CARD_LINE, so an echoed
    reference block is never read as a card.
    """
    retry = set(retry_cards)
    wanted = sorted({j for i in retry_cards for j in (i - 1, i + 1)
                     if 0 <= j < len(plan['scenes']) and j not in retry})
    if not wanted:
        return ''
    blocks, budget = [], MAX_RETRY_CONTEXT // 2
    for j in wanted:
        scene = plan['scenes'][j]
        role = 'before' if j + 1 in retry else 'after'
        body = f"name: {scene['name']}\n{scene['prompt']}"[:min(MAX_NEIGHBOUR_TEXT, budget)]
        if not body:
            break
        budget -= len(body)
        blocks.append(f'--- accepted scene {j+1}, comes {role} a rewritten card (reference only; do not rewrite or output it) ---\n{body}')
    return ('\nAccepted neighbouring cards. Keep the rewritten cards consistent with them '
            '(characters, names, objects, place, action and sound continue across the cut):\n'
            + '\n'.join(blocks) + '\n--- end of accepted cards ---')


def _card_block(number: int, card: dict) -> str:
    return f"=== CARD {number} ===\nname: {card['name']}\n{card['prompt']}"


def generate(raw_context: str, settings: dict, vae=None) -> tuple[str, dict]:
    from . import assistant, project
    from comfy import model_management as mm
    context = parse_request(raw_context)
    check_project(context)
    from .assistant_policy import selected_context, system_prompt, gather
    context['contexts'] = [selected_context(item, settings) for item in context['contexts']]
    head = project.read_head(context.get('project', ''))
    film_end = int((head or {}).get('end_frame', 0)) if context['saved_scenes'] else 0
    per_card = max(1400, int(settings['max_length']))
    maximum = min(32768, 512 + context['count'] * per_card)
    images, labels = gather(context['contexts'][0], settings, vae, assistant.gather_images)
    for idx, c in enumerate(context['contexts']):
        c['vision_inspected'] = labels if idx == 0 else []
    pipeline = context['contexts'][0]['pipeline']
    system = system_prompt(pipeline, context['contexts'][0], settings, build_system_prompt)
    anchored = pipeline == 'FL2VA' and any(c['frame_guidance'] != 'none' for c in context['contexts'])
    fields = ((['frame_alignment'] if anchored else []) + list(HEADINGS[pipeline]))
    system += ('\nSCENARIO RESPONSE FORMAT: The H3 guides define the contents of each card, not the '
               'outer response format. Write ALL requested cards as plain text. Start every card with '
               'its own line "=== CARD n ===", then "name: <short scene name>", then each H3 field on '
               'a new line as "field_name: text" in the required order. Copy the field names exactly. '
               'No JSON, no Markdown, no explanation before or after the cards. '
               '[Shot 1] has no time. A later shot starts "[Shot k] At MM:SS.mmm, the camera cuts to ..."; "At MM:SS.mmm" is used ONLY for these cuts, never for an action inside a shot (describe action timing in words). Shot numbers restart at [Shot 1] and times are local to each card.\n'
               'A card boundary is not an internal cut. Every card begins immediately with its opening '
               'view, including continuation cards. Use one continuous shot unless the idea requests '
               'internal cuts. Opening view: "[Shot 1] A close-up frames the subject as the action '
               'continues." Internal cut: "[Shot 1] A wide shot establishes the action. [Shot 2] '
               'At 00:03.500, the camera cuts to a close-up." These are format examples only: use '
               'the actual scene content and a cut time inside its own window. Never start a card '
               'with "[Shot 1] At <nonzero time>, the camera cuts ...".\n')
    description_field = 'detailed_description' if pipeline == 'REF2VA' else 'integrated_multimodal_description'
    def field_hint(name):
        if name == 'frame_alignment':
            return '<only if this card has image anchors>'
        if name == description_field:
            return '[Shot 1] <opening composition and continuous action; add later shots only for requested internal cuts>'
        return '<English text>'
    def layout(cards):
        return '\n'.join(
            f"=== CARD {i+1} ===\nname: <scene name>\n"
            + '\n'.join(f'{name}: {field_hint(name)}'
                        for name in fields if name != 'frame_alignment' or context['contexts'][i]['frame_guidance'] != 'none')
            for i in cards)
    if context['saved_scenes']:
        story_position = (
            f"STORY POSITION: scenes 1-{context['saved_scenes']} of the film are already saved. CARD 1 continues "
            f"directly from scene {context['saved_scenes']} (its prompt is given with CARD 1); do not restart the story "
            "or repeat what already happened. Continue the scenario from the point the saved scenes reached. ")
    else:
        story_position = (
            "STORY POSITION: the film has NO scenes yet. CARD 1 is the OPENING scene: it starts the story at the very "
            "beginning of the scenario below, with a clear establishing view (place, time of day, characters, mood, camera) "
            "and the scenario's first beat. It must not say that anything continues or refers to an earlier scene. "
            "CARD 2 onwards continue the story in order. ")
    story_position += (
        "Follow the scenario's own events, order, characters and wording; do not invent a different plot, new main "
        "characters or an ending it does not state. Spread the scenario over the cards in chronological order, one "
        "natural story beat per card: do not squeeze the whole scenario into one card" + ("" if context['saved_scenes'] else " and do not skip its beginning") + ". "
        "Every card but the last ends on an open moment (action in progress) so the next card can continue it. ")

    def common(retry_cards=None):
        opening = (f"Plan exactly {context['count']} consecutive LongForge scenes from this idea:\n" if retry_cards is None else
                   f"Correct only {', '.join(f'CARD {i+1}' for i in retry_cards)} of a scenario of {context['count']} "
                   "consecutive LongForge scenes. The scenario idea:\n")
        return (opening + f"{context['idea']}\n"
                f"Requested NEW visible duration {context['seconds']}s; native grid estimate {context['actual_seconds']:.3f}s.\n"
                + story_position +
                "Keep character appearance, clothing, setting, causal events, camera and sound consistent. Each card is a complete English H3 prompt with all required fields. "
                "Describe concrete actions, camera motion and sound. Dialogue stays in the requested language. No invented music or dialogue. "
                "Cards after the opening one must not repeat the opening action or hard-reset audio, camera or subject. Audio is never inspected. ")
    sections = []
    for i, c in enumerate(context['contexts']):
        card_instruction = build_instruction(dict(c, card_number=i+1), card_text=True)
        if i == 0 and images:
            card_instruction = card_instruction.replace('you cannot see the image pixels', 'you can inspect only the attached labelled image pixels')
        section = (f'\nCARD {i+1}, visible new duration {context["budgets"][i]/24:.3f}s, local window {c["frames"]/24:.3f}s:\n'
                   + card_instruction + '\nSource roles: ' + (assistant.role_instructions(c) or 'none'))
        if i:
            section += '\nUse the preceding card you wrote as the previous scene; continue its action and sound.'
        sections.append(section)
    image_note = ('\nAttached images belong to the first planned card only: ' + '; '.join(labels) + '\n') if images else ''

    def request_for(cards, retry=False):
        # The full request covers every card; a targeted retry carries the layout and
        # instructions of the rejected cards only, so it never asks for "exactly N cards"
        # while also saying "rewrite only CARD k" (r8).
        return (common(list(cards) if retry else None) + 'Return ONLY the cards in this layout, replacing every <…> placeholder with the actual scene content:\n'
                + layout(cards) + '\n'
                "Do not add duration fields; software assigns them. No Markdown or commentary.\n"
                + image_note + ''.join(sections[i] for i in cards))

    user = request_for(range(context['count'])) + (
        f'\nFINAL OUTPUT: exactly {context["count"]} cards, CARD 1 to CARD {context["count"]}, '
        'each starting with its "=== CARD n ===" line. No output outside the cards.\n')
    rejected, repairs, plan, recovered = [], {}, None, False
    temperature = float(settings['temperature'])
    backend = settings['backend']
    with assistant.local_model_session():
        for attempt in range(2):
            mm.throw_exception_if_processing_interrupted()
            check_project(context)
            seed = (context['request_id']+attempt) & 0x7fffffff
            retry_cards = sorted(int(i) for i in (review.get('card_errors') or {})) if attempt and plan else []
            if attempt and retry_cards:
                # Rewrite only the rejected cards; validated cards are kept as they are.
                prompt_user = (request_for(retry_cards, retry=True) + '\nYOUR PREVIOUS SCENARIO WAS CHECKED. Rewrite ONLY '
                               + ', '.join(f'CARD {i+1}' for i in retry_cards)
                               + '; every other card is accepted and must not be repeated. Output only the '
                               'rewritten cards, each under its own "=== CARD n ===" line.\nErrors:\n'
                               + '\n'.join(f"CARD {i+1}: {review['card_errors'][str(i)]}"
                                           + ''.join(f' ({n}.)' for n in repairs.get(i, []) if 'not text' in n)
                                           for i in retry_cards)
                               + '\nCut rules: either one continuous shot (only [Shot 1] or no tag, no "At" times), or '
                               '[Shot 1]…[Shot N] with exactly N−1 cuts, each written "[Shot k] At MM:SS.mmm, the camera cuts to ...". '
                               'Never write "At MM:SS.mmm" for an action inside a shot. '
                               'Do not delete or move a genuine timed cut merely to fix shot numbering. If a rejected card starts '
                               'with "[Shot 1] At <nonzero time>, the camera cuts ...", describe the '
                               'opening [Shot 1] before it, then give the cut the next shot number '
                               'and keep its time if it lies inside this card\'s window. If the text meant the opening view instead, '
                               'describe that view immediately without a cut or timestamp. '
                               + ' '.join(f'CARD {i+1} cut times must be strictly greater than 00:00.000 and '
                                          f'strictly less than {_clock(context["contexts"][i]["frames"] / 24)} (its own window).' for i in retry_cards)
                               + _accepted_neighbours(plan, retry_cards)
                               + '\nPrevious text of these cards:\n'
                               + '\n'.join(_card_block(i+1, plan['scenes'][i]) for i in retry_cards)[:MAX_RETRY_CONTEXT]
                               + '\nFINAL OUTPUT: only ' + ', '.join(f'CARD {i+1}' for i in retry_cards)
                               + ', each starting with its "=== CARD n ===" line. No other card, no output outside these cards.\n')
                limit = min(maximum, 512 + len(retry_cards) * per_card)
            elif attempt:
                prompt_user = (user + '\nYOUR PREVIOUS RESPONSE COULD NOT BE READ. Errors:\n' + review['message']
                               + '\nWrite all cards again in the required plain-text card layout. Start of the '
                               'previous response:\n' + str(draft)[:MAX_RETRY_CONTEXT])
                limit = maximum
            else:
                prompt_user, limit = user, maximum
            # A retry asks for an exact correction: sample it more conservatively.
            attempt_temperature = min(temperature, 0.2) if attempt else temperature
            LOG.info('LongForge %s · scenario draft · %s · attempt %d/2 · max tokens %d (%d per card)%s',
                         VERSION, backend, attempt + 1, limit, per_card,
                         f' · cards {", ".join(str(i+1) for i in retry_cards)} only · creativity {attempt_temperature:g}' if retry_cards
                         else (f' · creativity {attempt_temperature:g}' if attempt else ''))
            args = (system, prompt_user, images, limit, attempt_temperature, seed)
            if backend == 'NATIVE':
                draft = assistant.native_generate(settings.get('text_model'), *args)
            elif backend in ('SERVER','OLLAMA'):
                draft = assistant.server_generate(backend, settings['server_url'], settings['server_model'], *args)
            else:
                draft = assistant.local_generate(backend, settings['local_model'], settings.get('mmproj','NONE'), *args)
            try:
                if retry_cards:
                    wanted = {i+1 for i in retry_cards}
                    partial, ignored = _correction_cards(draft, wanted, context)
                    if ignored:
                        LOG.info('LongForge %s · scenario correction · repeated accepted card(s) %s ignored',
                                     VERSION, ', '.join(map(str, ignored)))
                    def card(n):
                        if n not in partial:
                            return plan['scenes'][n-1]
                        return {'name': partial[n]['name'] or plan['scenes'][n-1]['name'], 'prompt': partial[n]['prompt']}
                    merged = '\n'.join(_card_block(n, card(n)) for n in range(1, context['count']+1))
                    new_plan, _, new_repairs = canonical_plan(merged, context, film_end)
                    for i in retry_cards:
                        repairs.pop(i, None)
                    repairs.update({i: notes for i, notes in new_repairs.items() if i in retry_cards})
                    for i, scene in enumerate(plan['scenes']):
                        if i not in retry_cards:
                            new_plan['scenes'][i] = scene      # accepted text stays byte-identical
                    plan = new_plan
                else:
                    plan, recovered, repairs = canonical_plan(draft, context, film_end)
                review = review_plan(json.dumps(plan, ensure_ascii=False), context)
            except (TypeError, ValueError, KeyError, RecursionError) as exc:
                if not retry_cards:
                    plan = None
                review = {'valid': False, 'message': str(exc), 'scenes': [], 'card_errors': {}} if plan is None else \
                    dict(review_plan(json.dumps(plan, ensure_ascii=False), context),
                         message=f'{exc} The previous cards were kept.')
            if review['valid']:
                notes = '; '.join(f"card {i+1}: {', '.join(n)}" for i, n in sorted(repairs.items()))
                if recovered or notes:
                    LOG.info('LongForge %s · scenario draft accepted%s%s · %d cards', VERSION,
                                 ' · surrounding prose/fences ignored' if recovered else '',
                                 f' · repaired {notes}' if notes else '', len(review['scenes']))
                break
            rejected.append(review['message'])
            LOG.info('LongForge %s · scenario draft rejected: %s%s', VERSION,
                         review['message'][:600], ' · retrying' if attempt == 0 else ' · editable draft returned')
    check_project(context)
    output = json.dumps(plan, ensure_ascii=False, indent=2) if plan is not None else draft
    context['review'] = dict(review, attempts=attempt+1, rejected=rejected,
                             repairs={str(i): n for i, n in sorted(repairs.items())},
                             vision_inspected=labels, audio_inspected=False, backend=backend)
    context['review']['draft'] = output
    if repairs:
        context['review']['message'] += '\nAutomatic corrections (check them): ' + '; '.join(
            f"card {i+1}: {', '.join(n)}" for i, n in sorted(repairs.items()))
    return output, context
