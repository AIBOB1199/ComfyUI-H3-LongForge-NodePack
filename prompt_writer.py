"""Optional, local draft writer. It never changes a film or its saved prompts."""
from __future__ import annotations

import json
import re
from pathlib import Path


RESOURCE_DIR = Path(__file__).with_name('prompt_guides')
# 32 saved members can each have a 160-character name and an expanded alias.
# Keep the complete valid map; the previous 6000-character limit rejected it.
MAX_REFERENCE_MAP = 6000000
MAX_REFERENCE_LABELS = 8 * 256 * 10 + 15
HEADINGS = {
    'FL2VA': ('integrated_multimodal_description', 'overall_soundscape', 'non_diegetic_music'),
    'REF2VA': ('subject_definitions', 'summary', 'retention_analysis', 'detailed_description',
               'overall_soundscape', 'non_diegetic_music'),
}
MARKER = re.compile(r'<(Picture|Video|Audio)\s+(\d+)>', re.I)
LABEL = re.compile(
    r'<\s*(Picture|Video|Audio)\s*#?\s*(\d+)\s*>'
    # A sentence end ("Picture 3." / "Picture 3: ...") is still a label;
    # decimals and times ("Video 2.5 s", "Audio 1:30") are not.
    r'|(?<![\w])(?<!motion\s)(Picture|Video|Audio)\s*#\s*(\d+)\b(?![\w-]|[.:]\w)'
    r'|(?<![\w])(?<!Motion\s)(?<!motion\s)(?-i:(Picture|Video|Audio))\s*(\d+)\b(?![\w-]|[.:]\w)',
    re.I,
)
THINK_BLOCK = re.compile(r'<think\b[^>]*>.*?</think\s*>', re.I | re.S)
NEGATED_REF = re.compile(
    r'(?i)\b(?:no|not|never|without|none|n/a|absent|zero|lacks?|neither|nor)\b[^.\n;:]{0,48}\Z'
)
GUIDANCE = {'none': 'T2VA', 'first': 'I2VA', 'last': 'L2VA', 'both': 'FL2VA'}
KEYFRAME_INTENT = re.compile(
    r'(?i)\b(?:key[ -]?frame|first[ -]?frame|last[ -]?frame|starting frame|ending frame)\b'
    r'|(?:перв\w*|последн\w*|ключев\w*)\s+кадр\w*'
)


def strip_thinking(text):
    """Remove reasoning <think>...</think> blocks emitted by thinking models."""
    if not isinstance(text, str):
        return text
    cleaned = THINK_BLOCK.sub('', text)
    if '</think>' in cleaned.lower():
        cleaned = re.split(r'</think\s*>', cleaned, flags=re.I)[-1]
    return cleaned.strip()


def _extract_labels(text: str) -> set[tuple[str, str]]:
    found = set()
    for match in LABEL.finditer(text):
        family = match.group(1) or match.group(3) or match.group(5)
        number = match.group(2) or match.group(4) or match.group(6)
        if family and number:
            found.add((family.lower(), number))
    return found


class DraftValidationError(ValueError):
    """An editable model draft, not a failed ComfyUI execution."""

    def __init__(self, message, draft, unavailable=(), allowed=()):
        super().__init__(message)
        self.review = {'valid': False, 'message': message, 'draft': draft,
                       'unavailable': list(unavailable), 'allowed': list(allowed)}


def review_draft(draft, context):
    try:
        text = validate_draft(draft, context)
        return {'valid': True, 'message': 'Draft passed validation.', 'draft': text,
                'unavailable': [], 'allowed': context['available_markers']}
    except DraftValidationError as exc:
        return exc.review


def render_prompt_fields(fields, context):
    """Turn model-authored JSON sections into the existing H3 text format."""
    if not isinstance(fields, dict):
        return fields
    fields = dict(fields)
    mode = context['pipeline']
    if mode == 'REF2VA' and 'detailed_description' not in fields and 'integrated_multimodal_description' in fields:
        fields['detailed_description'] = fields.pop('integrated_multimodal_description')
    headings = HEADINGS[mode]
    optional = {'frame_alignment'} if mode == 'FL2VA' else set()
    unknown = set(fields) - set(headings) - optional
    missing = [name for name in headings if name not in fields]
    problems = []
    if missing:
        problems.append('Missing fields: ' + ', '.join(missing) + '.')
    if unknown:
        problems.append('Unknown fields: ' + ', '.join(sorted(unknown)) + '.')
    if any(not isinstance(value, str) for value in fields.values()):
        problems.append('Every H3 field must contain text.')
    if problems:
        raise DraftValidationError(' '.join(problems), json.dumps(fields, ensure_ascii=False))
    body = '\n\n'.join(name + ': ' + fields[name].strip() for name in headings)
    alignment = fields.get('frame_alignment', '').strip()
    return (alignment + '\n\n' if alignment else '') + body


def parse_context(raw):
    try:
        data = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError('Invalid prompt-draft request. Click Generate draft again.') from exc
    if not isinstance(data, dict) or type(data.get('request_id')) is not int or data['request_id'] < 1:
        raise ValueError('Invalid prompt-draft request. Click Generate draft again.')
    data.pop('geiru_drop_frames', None)  # Derived from the verified take and Video settings below.
    if data.get('pipeline') not in HEADINGS:
        raise ValueError('Choose FL2VA or REF2VA in Video & Continuity.')
    if not isinstance(data.get('brief'), str) or not data['brief'].strip():
        raise ValueError('Write a short scene idea in the prompt editor first.')
    for key in ('scene_index', 'frames'):
        if type(data.get(key)) is not int or data[key] < 1:
            raise ValueError(f'Invalid {key} in prompt-draft request.')
    if not isinstance(data.get('previous_prompt', ''), str):
        raise ValueError('Invalid previous scene prompt.')
    direction = data.get('direction', 'scene')
    if direction not in ('scene', 'before') or not isinstance(data.get('next_prompt', ''), str):
        raise ValueError('Invalid prompt-draft direction or next scene prompt.')
    allowed = data.get('available_markers', [])
    if not isinstance(allowed, list) or len(allowed) > MAX_REFERENCE_LABELS or any(not isinstance(x, str) or
            not MARKER.fullmatch(x) for x in allowed):
        raise ValueError('Invalid reference labels in prompt-draft request.')
    if not isinstance(data.get('reference_map',''), str) or len(data.get('reference_map','')) > MAX_REFERENCE_MAP:
        raise ValueError('Invalid saved reference map in prompt-draft request.')
    if any(len(data.get(k, '')) > limit for k, limit in
           (('brief', 12000), ('previous_prompt', 10000), ('next_prompt', 10000))):
        raise ValueError('Prompt-draft input is too long. Shorten the brief or adjacent scene prompt.')
    if data['pipeline'] == 'FL2VA':
        guidance = data.get('frame_guidance')
        if guidance is None:  # Workflows created before the frame-guidance field.
            guidance = 'first' if allowed else 'none'
        if guidance not in GUIDANCE or len(allowed) != (2 if guidance == 'both' else 0 if guidance == 'none' else 1):
            raise ValueError('Frame guidance and available reference labels disagree. Reload the workflow.')
        data['frame_guidance'] = guidance
    if type(data.get('shots', 0)) is not int or not 0 <= data.get('shots', 0) <= 16:
        raise ValueError('Shot count must be 0–16')
    timing_input = data.get('timing_input')
    if direction == 'before' and (not isinstance(timing_input, dict) or timing_input.get('before') is not True
            or timing_input.get('project') != data.get('project') or timing_input.get('index') != data['scene_index'] - 1):
        raise ValueError('Invalid Before draft anchor. Click Generate draft again.')
    if 'timing_input' in data:
        from .engine import draft_timing
        if direction == 'scene' and isinstance(timing_input, dict) and timing_input.get('before'):
            raise ValueError('Invalid numbered scene draft timing.')
        timing = draft_timing(timing_input)
        if data['frames'] != timing['frames']:
            raise ValueError('The scene duration changed. Generate a new draft.')
        if timing.get('geiru_drop_frames'):
            data['geiru_drop_frames'] = timing['geiru_drop_frames']
        if direction == 'before':
            if data.get('next_window') != timing['next_window']:
                raise ValueError('The next scene range changed. Generate a new draft.')
            if isinstance(timing['next_prompt'], str) and timing['next_prompt'].strip():
                data['next_prompt'] = timing['next_prompt'][:10000]
    if not isinstance(data.get('shot_briefs', ''), str) or len(data.get('shot_briefs', '')) > 4000:
        raise ValueError('Shot briefs must be text, up to 4000 characters')
    roles = data.get('roles', [])
    if not isinstance(roles, list) or len(roles) > MAX_REFERENCE_LABELS:
        raise ValueError('Invalid reference roles')
    from .reference_roles import normalized_role
    for role in roles:
        if not isinstance(role, dict) or not isinstance(role.get('marker'), str) or not MARKER.fullmatch(role['marker']):
            raise ValueError('Invalid role reference marker')
        normalized_role(role)
    return data


def current_task_rules(mode, context=None):
    configuration = ''
    if context and mode == 'FL2VA':
        case = GUIDANCE[context['frame_guidance']]
        configuration = (f"\nCURRENT TASK: LongForge pipeline FL2VA uses the guide's {case} CASE for this "
                         f"scene. Available image anchors: {', '.join(context['available_markers']) or 'NONE'}. "
                         "Only the currently connected, enabled images count as anchors. "
                         "If there are no anchors, begin directly with integrated_multimodal_description: "
                         "and never mention Picture 1, Picture 2, source frames, or reference alignment.\n")
    elif context and mode == 'REF2VA' and context['available_markers']:
        configuration = ('\nCURRENT TASK: A picture in the Reference Library is a generation reference by '
                         'default, not an exact first frame or keyframe. Use [reference generation] for an '
                         'identity/style reference. Use [keyframe completion] only if the user explicitly '
                         'requests a source image as a concrete first, last, or intermediate frame. '
                         + ('Inspect only the attached labelled source pictures. Do not infer unseen sources. ' if context.get('vision_inspected') else
                         'The text writer cannot see the source pixels, so do not infer their contents. ')
                         + 'Define and analyze <Subject N> only for '
                         'content transferred from an actual source, not for a new setting requested in '
                         'the user brief. Describe that new setting in detailed_description.\n')
    elif context and not context['available_markers']:
        configuration = ('\nCURRENT TASK: No reference media are available. Do not invent any source '
                         'image, video, audio, label, or alignment instruction.\n')
    return configuration


def build_system_prompt(mode, context=None):
    base = (RESOURCE_DIR / 'VIDEO_PROMPT_WRITING_GUIDE_base_en.md').read_text(encoding='utf-8')
    ref = (RESOURCE_DIR / 'VIDEO_PROMPT_WRITING_GUIDE_ref_en.md').read_text(encoding='utf-8') if mode == 'REF2VA' else ''
    return (f"You write English MiniMax H3 {mode} video prompts. Use the supplied writing guides as "
            "style and format instructions. Follow the CURRENT LONGFORGE TASK RULES in the user request "
            "when a generic guide example describes another model or direct source copying.\n\n"
            f"BASE GUIDE:\n{base}\n\n" + (f"REFERENCE GUIDE:\n{ref}\n\n" if ref else '') + current_task_rules(mode, context))


def build_instruction(data, *, json_field: bool = False, card_text: bool = False):
    mode = data['pipeline']
    markers = ', '.join(data['available_markers']) or 'none'
    duration = data['frames'] / 24
    before = data.get('direction') == 'before'
    estimate = ('Timing based on the next scene is estimated conservatively. ' if before else
                'AUTO context for an unsaved predecessor is estimated conservatively. ')
    timing_rule = (estimate +
                   'Use this shortest possible scene window for shot timestamps; the final window may be longer.\n'
                   if data.get('timing_estimated') else '')
    if card_text and data.get('card_number', 1) > 1:
        missing_previous = '(the preceding card of this scenario)'
    elif data.get('scene_index', 1) == 1:
        missing_previous = '(first scene; no predecessor)'
    elif data.get('previous_prompt_omitted'):
        missing_previous = '(omitted by the user)'
    else:
        missing_previous = '(previous prompt not provided; this is a continuation scene)'
    previous = data.get('previous_prompt', '').strip() or missing_previous
    adjacent = f'Previous scene prompt, for continuity only:\n{previous}'
    scene_label = f"Scene {data['scene_index']}"
    continuity_rule = 'A previously generated scene continues through protected AV latent.\n'
    frame_rule = timing_rule
    # Scene 1 has no predecessor: it opens the film, so the "no new beginning" rule
    # for continuations must not apply to it.
    opening = data.get('scene_index', 1) == 1
    if before:
        scene_label = f"Before {data['scene_index']}"
        next_label = 'Scene 1' if data['scene_index'] == 1 else f"Before {data['scene_index'] - 1}"
        next_prompt = data.get('next_prompt', '').strip() or '(next scene prompt unavailable or omitted)'
        adjacent = f'Prompt for {next_label}, which follows this scene. Use its opening for continuity:\n{next_prompt}'
        continuity_rule = 'The hidden end of this window aligns to the beginning of the next scene.\n'
        position_rule = (
            f'Write the events immediately BEFORE {next_label}, in normal chronological order. '
            'Build toward its opening, ending on the action, framing and sound that can hand off into it. '
            'Use the opening context images, when attached, to infer the initial state of the next scene. '
            'Keep the user idea and describe only this Before scene; leave the next scene’s events for its own prompt.\n')
    elif opening:
        position_rule = (
            "This is the OPENING scene of the film; no earlier scene exists. Start the story at the very "
            "beginning of the user's scenario: open with a clear establishing view of the place, time of day, "
            "subject(s), mood and camera, then play the scenario's first story beat. Never write that the scene "
            "continues, resumes or follows an earlier scene. Do not jump ahead to later events of the scenario. "
            "End on an open moment (action still in progress) that the next scene can pick up, unless the "
            "scenario says the film ends here.\n")
    else:
        position_rule = (
            "Do not describe a new beginning, repeated first action, hard reset of audio/camera/subject, "
            "or repeat first-scene reference tags on a continuation where they are absent.\n")
    if mode == 'FL2VA':
        case = GUIDANCE[data['frame_guidance']]
        frame_rule += (f"This scene is {case} in the supplied BASE GUIDE: "
                      f"{len(data['available_markers'])} active image anchor(s). "
                      "FL2VA is the pipeline name, not proof of two reference images. "
                      + ("No image is attached: use the T2VA example and begin directly with "
                         "integrated_multimodal_description:. Do NOT write a picture-alignment header, "
                         "Picture 1/2, or descriptions of a reference image. " if case == 'T2VA' else '') + "\n")
    no_reference_rule = ("No media references are attached. Do not mention reference images, "
                         "videos, audio, source frames, or numbered Picture/Video/Audio labels.\n"
                         if not data['available_markers'] else '')
    ref_rule = ''
    if mode == 'REF2VA':
        pictures = [label for label in data['available_markers'] if label.lower().startswith('<picture')]
        ref_rule = ("A Reference Library image is an appearance/style source, not an exact starting "
                    "frame unless the user's idea explicitly asks to use it as a first/last/keyframe. "
                    "Do not label identity-guided generation [keyframe completion] or claim the "
                    "shot begins in the source image's pose or background. Describe only features "
                    "given in the idea; you cannot see the image pixels. New places, actions, "
                    "clothing and lighting from the idea are target-scene content, not preserved "
                    "source subjects. Do not assign them <Subject N> or fully_preserved just for "
                    "appearing in the target scene.\n" if pictures else '')
        if not data['available_markers']:
            ref_rule += ("There is no source media: omit reference-generation and keyframe-completion "
                         "task labels, and never imply a source exists.\n")
    # The supplied generic reference-writing guide covers signal copying and
    # video editing too. H3's REF2VA here only synthesizes guided AV; it cannot
    # copy a source soundtrack 1:1. These task rules explicitly narrow it.
    if card_text:
        task = (f'Compose the English MiniMax H3 {mode} prompt for this ONE scene card '
                f'(CARD {data.get("card_number", 1)} of the scenario).\n')
        output_rule = ('Write this card under its own "=== CARD n ===" line: first "name: <short scene name>", '
                       'then each H3 field on a new line as "field_name: text", in the required order. '
                       'Copy the field names exactly. No JSON, no Markdown, no commentary. '
                       'Shot numbers restart at [Shot 1] in every card; [Shot 1] has no time, and "At MM:SS.mmm" '
                       'marks only the cut that starts a later [Shot k], local to this card\'s own window, never film '
                       'time and never an action inside a shot. ')
    elif json_field:
        task = (f'Compose the English MiniMax H3 {mode} prompt for this ONE scene card, '
                'to store in its JSON "prompt" object, with one text value per H3 field.\n')
        output_rule = ('Store the English H3 sections in this card\'s JSON "prompt" object. '
                       'Each section is a named text field. The complete response is '
                       'ONE scenario JSON object containing ALL requested cards; no text outside it. ')
    else:
        task = f"Write a DRAFT English MiniMax H3 {mode} prompt for ONE LongForge scene.\n"
        output_rule = "Return ONLY the finished prompt in English. No Markdown fences or preface. "
    anchored = mode == 'FL2VA' and data['frame_guidance'] != 'none'
    if card_text and anchored:
        alignment_rule = ('For this anchored FL2VA card, write the guide\'s image-alignment instruction as '
                          '"frame_alignment: ..." directly after the name line, before the three core fields. '
                          'Use only this card\'s active anchors and local duration.\n')
    elif json_field and anchored:
        alignment_rule = ('For this anchored FL2VA card, also put the guide\'s image-alignment instruction '
                          'in the "frame_alignment" text field inside "prompt". It will be placed before '
                          'the three core fields. Use only this card\'s active anchors and local duration.\n')
    else:
        alignment_rule = ''
    return (task +
            "CURRENT LONGFORGE TASK RULES (override incompatible guide examples):\n"
            f"Pipeline: {mode}. {scene_label}; its generated window is {duration:.2f}s "
            f"({data['frames']} frames at 24 FPS). Timings in this prompt are LOCAL to this scene.\n"
            "If the user idea requests another duration, fit the action into the configured window; "
            "do not assert a different end timestamp.\n"
            f"{frame_rule}{no_reference_rule}{ref_rule}"
            f"Available reference labels in this scene: {markers}. Use no other <Picture N>, <Video N> or <Audio N> labels.\n"
            f"Saved reference alias map (names only; no visual/audio inspection): {data.get('reference_map','') or 'none'}. Use the corresponding numbered labels when the brief names these references.\n"
            "Never claim a reference audio track is copied, fully reused, or replaces the generated soundtrack: "
            f"H3 synthesizes its own audio from guidance. {continuity_rule}"
            f"{position_rule}"
            "If you were not given the actual pixels or samples of a reference, do not invent their contents. "
            "Use descriptions in the user brief only. Do not fabricate dialogue, music, or a cut unless requested.\n"
            f"{adjacent}\n\n"
            + ("User's idea: the scenario idea given at the top (preserve its intent for this card).\n\n" if card_text else
               f"User's idea for this scene (preserve intent):\n{data['brief'].strip()}\n\n")
            + f"{output_rule}"
            "For FL2VA use exactly integrated_multimodal_description, overall_soundscape, non_diegetic_music. "
            "For REF2VA use exactly subject_definitions, summary, retention_analysis, detailed_description, "
            "overall_soundscape, non_diegetic_music, in that order.\n" + alignment_rule)


def validate_draft(draft, context):
    draft = render_prompt_fields(draft, context)
    if not isinstance(draft, str):
        raise DraftValidationError('The text model did not return a text prompt.', '')
    draft = strip_thinking(draft)
    draft = re.sub(r'^```(?:text|markdown)?\s*|\s*```$', '', draft, flags=re.I).strip()
    # Recognize Markdown fields before checking their names. Otherwise an
    # unknown heading is mistaken for the preceding field's body.
    markdown_names = set()
    def normalize_heading(match):
        name = match['name'].strip().lower()
        markdown_names.add(name)
        return name + ': '
    names = r'[a-z][a-z0-9_]*?'
    draft = re.sub(rf'(?im)^[ \t]*(?:#{{1,6}}[ \t]+|\*\*|__)(?P<name>{names})'
                   r'[ \t]*(?::[ \t]*(?:\*\*|__)?|(?:\*\*|__)[ \t]*:)[ \t]*',
                   normalize_heading, draft)
    draft = re.sub(r'(?im)^[ \t]*#{1,6}[ \t]+(?P<name>[^:\n]+?)'
                   r'(?:[ \t]*:[ \t]*|[ \t]+#+[ \t]*$|[ \t]*$)',
                   normalize_heading, draft)
    if context['pipeline'] == 'REF2VA' and not re.search(r'(?im)^\s*detailed_description\s*:', draft):
        draft = re.sub(r'(?im)^(\s*)integrated_multimodal_description\s*:',
                       r'\1detailed_description:', draft, count=1)
    if not draft or len(draft) > 20000:
        raise DraftValidationError('The text model returned an empty or excessively long draft.', draft[:20000])
    headings = HEADINGS[context['pipeline']]
    header_names = '|'.join(re.escape(name) for name in sorted(markdown_names))
    header_pattern = r'(?!(?:speaker|voice|person|character|subject|shot|actor|track)_\d+\b)[a-z][a-z0-9_]*_[a-z0-9_]+|summary'
    if header_names:
        header_pattern += '|' + header_names
    header_matches = list(re.finditer(rf'(?im)^[ \t]*({header_pattern})[ \t]*:', draft))
    observed = [m[1].lower() for m in header_matches]
    positions, missing = [], []
    problems = []
    for heading in headings:
        occurrences = [m for m in header_matches if m[1].lower() == heading]
        if not occurrences:
            missing.append(heading)
        elif len(occurrences) > 1:
            problems.append(f'Duplicate field: {heading}.')
        if occurrences:
            positions.append(occurrences[0].start())
    permitted = set(headings) | {'frame_alignment'}
    foreign = sorted(set(observed) - permitted)
    if foreign:
        problems.append('Unexpected fields: ' + ', '.join(foreign) + '.')
    if observed.count('frame_alignment') > 1:
        problems.append('Duplicate field: frame_alignment.')
    if 'frame_alignment' in observed and observed[0] != 'frame_alignment':
        problems.append('frame_alignment must precede the H3 prompt fields.')
    for i, match in enumerate(header_matches):
        end = header_matches[i+1].start() if i+1 < len(header_matches) else len(draft)
        if match[1].lower() in permitted and not draft[match.end():end].strip():
            problems.append(f'Empty field: {match[1]}. Use N/A when appropriate.')
    found = _extract_labels(draft)
    allowed = {(family.lower(), number) for family, number in MARKER.findall(' '.join(context['available_markers']))}
    unavailable = [f'<{family.title()} {number}>' for family, number in sorted(found - allowed)]
    if missing:
        problems.append('Missing fields: ' + ', '.join(missing) + '.')
    if positions != sorted(positions):
        problems.append('The H3 prompt fields are out of order.')
    body_name = 'detailed_description' if context['pipeline'] == 'REF2VA' else 'integrated_multimodal_description'
    body = re.search(rf'(?ims)^\s*{body_name}\s*:(.*?)(?=^\s*overall_soundscape\s*:|\Z)', draft)
    if body and not body[1].strip():
        problems.append('The main scene description is empty.')
    if unavailable:
        problems.append('Unavailable reference labels: ' + ', '.join(unavailable) +
                        '. Allowed: ' + (', '.join(context['available_markers']) or 'none') + '.')
    if context['pipeline'] == 'REF2VA' and not KEYFRAME_INTENT.search(context['brief']):
        if re.search(r'(?i)\[\s*[^\]]*keyframe completion[^\]]*\]', draft):
            problems.append('The draft incorrectly treats a reference image as a keyframe.')
    if not allowed:
        ref_mentions = list(re.finditer(
            r'(?i)\b(?:reference\s+(?:image|picture|video|audio|frame|media|clip)s?'
            r'|(?:image|picture|video|audio|frame)\s+reference|reference\s+alignment)\b',
            draft,
        ))
        if any(not NEGATED_REF.search(draft[max(0, m.start() - 60):m.start()]) for m in ref_mentions):
            problems.append('The draft invented reference media for a scene without references.')
    if re.search(r'\b(fully_copy|partially_copy|reused\s+1:1|complete\s+final\s+audio\s+track)\b', draft, re.I):
        problems.append('The draft incorrectly claims direct soundtrack copying.')
    shots = context.get('shots', 0)
    description = body[1] if body else ''
    shot_numbers = [int(n) for n in re.findall(r'\[Shot\s+(\d+)\]', description, re.I)]
    expected_shots = shots or len(shot_numbers)
    if (shots or shot_numbers) and shot_numbers != list(range(1, expected_shots+1)):
        problems.append(f'Expected consecutive Shot 1–{expected_shots} exactly once in the description.')
    tokens = re.finditer(r'\bAt\s+([+\-]?\d[^\s,;)\]]*)', description, re.I)
    cuts, malformed = [], False
    scene_seconds = context['frames'] / 24
    for candidate in tokens:
        token = candidate[1].rstrip('.')
        # Quantities ("At 24 frames per second"), aspect ratios ("at 16:9")
        # and explicit clock times ("At 3:00 PM", "at 14:30") are not cut timestamps.
        if ':' not in token:
            continue
        if re.fullmatch(r'\d+(?:\.\d+)?:\d', token):
            continue
        if re.fullmatch(r'\d{1,2}:\d{2}', token):
            tail = description[candidate.end():]
            if re.match(r'\s*(?:am|pm|aspect|ratio|format|framing)\b', tail, re.I):
                continue
            first_num, second_num = (int(part) for part in token.split(':'))
            if first_num >= 1 and second_num <= 59 and scene_seconds < 60 and not re.match(r'[\s,]*(?:cut\s+to\b|\[Shot\b)', tail, re.I):
                continue
            if 10 <= first_num <= 23 and second_num <= 59 and scene_seconds < 600:
                continue
        match = re.fullmatch(r'(\d{2}):(\d{2})\.(\d{3})', token)
        if not match or int(match[2]) > 59:
            malformed = True
        else:
            cuts.append(int(match[1])*60 + int(match[2]) + int(match[3])/1000)
    if malformed:
        problems.append('Shot cut timestamps must use MM:SS.mmm with seconds from 00 to 59.')
    if any(t <= 0 or t >= scene_seconds for t in cuts):
        problems.append(f'Shot cut timestamps must be greater than zero and less than {scene_seconds:.3f}s '
                        '(the scene window).')
    if cuts != sorted(set(cuts)):
        problems.append('Shot cut timestamps must increase strictly; duplicate times are not allowed.')
    if not malformed and expected_shots and len(cuts) != expected_shots-1:
        problems.append(f'Found {len(cuts)} cut timestamp(s) for {expected_shots} shot(s); '
                        f'expected {expected_shots-1}. [Shot 1] describes the opening view without a cut '
                        'time; each later shot needs one. If a timed cut is intended, describe the '
                        'opening [Shot 1] first and use the next shot number for the cut.')
    if context['pipeline'] == 'REF2VA':
        definitions = re.split(r'(?im)^\s*summary\s*:', draft, maxsplit=1)
        if len(definitions) == 2:
            declared = set(re.findall(r'<Subject\s+(\d+)>', definitions[0], re.I))
            used = set(re.findall(r'<Subject\s+(\d+)>', definitions[1], re.I))
            if used - declared: problems.append('The draft uses an undeclared Subject number.')
    if problems:
        raise DraftValidationError(' '.join(problems), draft, unavailable, context['available_markers'])
    return draft


def generate_draft(clip, raw_context, max_length=1600, temperature=0.45):
    context = parse_context(raw_context)
    instruction = build_instruction(context)
    from .assistant import native_generate
    seed = int(context['request_id']) & 0x7fffffff
    system = build_system_prompt(context['pipeline'], context)
    rejected = []
    for attempt in range(2):
        output = native_generate(clip, system, instruction, [], int(max_length), float(temperature),
                                 (seed + attempt) & 0x7fffffff)
        review = review_draft(output, context)
        if review['valid']:
            break
        rejected.append(review)
        if attempt == 0:
            instruction += ('\n\nCORRECT YOUR PREVIOUS DRAFT. Validation errors: ' + review['message'] +
                            '\nReturn all required fields in order, using only the allowed reference labels. '
                            'Preserve the user idea. Previous rejected draft:\n' + review['draft'][:10000])
    context['review'] = dict(review, attempts=attempt + 1, rejected=rejected)
    return review['draft'], context
