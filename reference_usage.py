"""Read-only explanations using the same slot map and timing as the renderer.

No tensors, model inputs or files are changed. Source ranges use H3's absolute
24 FPS clock, before export Trim/Before assembly; audio endpoints are rounded
by the same sample_boundary function as Follow scenes.
"""
import json
from .media_loader import _bundle_layout, parse_items
from .audio_timeline import RATE, sample_boundary


def describe_usage(request, mapped):
    context = request.get('native_media') or {}
    pipeline = request.get('pipeline', 'REF2VA')
    index = int(request.get('index', 0))
    before = request.get('before') is True
    allow_audio = request.get('allow_audio', True)
    policy = context.get('reference_policy', 'EVERY SCENE')
    before_index = int((request.get('timing') or {}).get('index', index))
    label = f'Before {before_index + 1}' if before else f'Scene {index + 1}'
    lines = [f'Selected card: {label} · {pipeline}',
             f'Reference policy: {policy} · Reference audio: {"ON" if allow_audio else "OFF"}',
             'Snapshot: check again after changing references or settings.',
             'This check describes this card, not a different target of GENERATE NEXT / REGENERATE LAST / BRIDGE.']
    if not context.get('enabled', False):
        return lines + ['Ordinary references inactive: References node is disabled or disconnected.']
    if pipeline == 'FL2VA':
        return lines + [f'Frame guidance: {context.get("frame_guidance", "none")}. Active: ' +
                        (', '.join(mapped.get('native_markers', [])) or 'none'),
                        'Media bundle and ordinary audio inputs inactive: they require REF2VA.']
    slots = mapped.get('native_slots') or {}
    active_slots = mapped.get('native_render_slots', slots)
    if context.get('bundle_enabled') is False:
        lines.append('Media bundle inactive — Media node is disabled or disconnected. Direct inputs are checked separately.')
    _, _, layout = _bundle_layout(context.get('media_state', '[]'), allow_audio)
    active = iter(zip(parse_items(context.get('media_state', '[]')), layout))
    direct = {}
    for group, prefix, maximum in [('ref_images', 'image', 9), ('ref_videos', 'video', 3),
                                    ('ref_video_audios', 'video', 3), ('ref_audios', 'audio', 3)]:
        for port in context.get(group, []):
            slot = f'{prefix}{port + 1}' + ('_audio' if group == 'ref_video_audios' else '')
            direct[slot] = f'{group} input {port + 1}'
    static = index == 0 or policy == 'EVERY SCENE'
    timing = mapped.get('timing') or {}
    if timing.get('estimated'):
        lines.append('Future scene timing is estimated; AUTO and changed earlier cards can change the range.')
    for raw in json.loads(context.get('media_state') or '[]'):
        if raw.get('enabled', True) is False:
            lines.append(f'{raw.get("file", "Reference")}: inactive — disabled in Media.')
            continue
        item, keys = next(active)
        file = item['file']
        follow = item['audio_timing'] == 'follow'
        locked = item['audio_timing'] == 'lock'
        bgm = item['audio_timing'] == 'bgm'
        if locked:
            if context.get('bundle_enabled') is False:
                lines.append(f'{file}: inactive — Media disabled or disconnected.')
                continue
            if before:
                lines.append(f'{file}: inactive — Lock track (1:1) is not used by Before.')
                continue
            from .core.timeline import audio_latent_boundary
            lines.append(f'{file}: LOCKED AUDIO (1:1) · frozen in H3 audio latent (noise_mask = 0)')
            if 'window_start_frame' in timing:
                start_s = item['trim']['start']
                f0 = audio_latent_boundary(timing['window_start_frame']) * 800 + sample_boundary(0, start_s, item['offset_frames'])
                f1 = audio_latent_boundary(timing['window_end_frame']) * 800 + sample_boundary(0, start_s, item['offset_frames'])
                lines.append(f'  Locked range: {f0 / 32000:.2f}–{f1 / 32000:.2f} s ({f0}–{f1} samples @ 32 kHz).')
            continue
        if bgm:
            if context.get('bundle_enabled') is False:
                lines.append(f'{file}: inactive — Media disabled or disconnected.')
                continue
            if before:
                lines.append(f'{file}: inactive — Background mix (1:1) is not used by Before.')
                continue
            lines.append(f'{file}: BACKGROUND MIX (1:1 · Export only) · clean 48 kHz music mixed with H3 VAE + auto-ducking')
            if 'window_start_frame' in timing:
                start_s = item['trim']['start']
                first = timing['window_start_frame'] + timing.get('context_frames', 0)
                origin = start_s + item['offset_frames'] / 24
                lines.append(f"  Music range: {origin + first/24:.3f}–{origin + timing['window_end_frame']/24:.3f} s at 48 kHz.")
            continue
        if follow and before:
            lines.append(f'{file}: inactive — Follow scenes is not used by Before.')
            continue
        if not static and not follow:
            lines.append(f'{file}: inactive — FIRST SCENE applies only to Scene 1, not this card.')
            continue
        video_lines, ended = [], False
        if item['kind'] == 'video' and follow and any(k.startswith('video') and not k.endswith('_audio') and k not in direct
                                                      for k in keys):
            ended = _follow_video_lines(video_lines, item, timing)
        parts = []
        for key in keys:
            if ended and key.startswith('video'):
                parts.append(f'{key}: inactive for this card — source ended')
            elif key in direct:
                parts.append(f'{key}: replaced by direct {direct[key]}')
            else:
                parts.append(f'{slots[key]} active' if key in slots else
                             f'{key}: active — prompt label omitted to avoid a Before/RefMod audio collision'
                             if key in active_slots else f'{key}: inactive')
        if not parts:
            parts.append('inactive — Reference audio is OFF' if not allow_audio else 'no active marker')
        lines.append(f'{file}: ' + ' · '.join(parts))
        if item['kind'] == 'video':
            trim = item['trim']
            lines.extend(['  ' + line.lstrip() for line in video_lines] or [f'  Video source: [{trim["start"]}, {str(trim["end"]) + " s" if trim["end"] else "file end"}) · sampled at 24 FPS.'])
            mode = item.get('audio_mode', 'paired')
            if mode == 'off':
                lines.append('  Video sound inactive — No audio selected.')
            elif not allow_audio:
                lines.append('  Video sound inactive — Reference audio is OFF.')
            elif not any(k.startswith('audio') or k.endswith('_audio') for k in keys):
                lines.append('  Video has no audio stream; no Audio label is reserved.')
        audio_keys = [k for k in keys if (k.startswith('audio') or k.endswith('_audio')) and k in active_slots and k not in direct]
        if item['kind'] == 'video' and follow:
            video_replaced = any(k.startswith('video') and not k.endswith('_audio') and k in direct for k in keys)
            if any(k.endswith('_audio') for k in audio_keys) and not ended and not video_replaced:
                lines.append('  Paired soundtrack follows the same source range and length as the video.')
            if video_replaced and any(k.endswith('_audio') for k in audio_keys):
                lines.append('  Its video is replaced by a direct input; the paired soundtrack follows the film like Follow audio.')
            else:
                audio_keys = [k for k in audio_keys if not k.endswith('_audio')]
        if not audio_keys:
            continue
        start, end = item['trim']['start'], item['trim']['end']
        if follow:
            if 'window_start_frame' not in timing:
                lines.append('  Follow scenes: range unavailable for this card.')
                continue
            first_frame = timing['window_start_frame'] + timing['protected_audio_frames']
            last_frame = timing['window_end_frame']
            first = sample_boundary(first_frame, start, item['offset_frames'])
            stop = sample_boundary(last_frame, start, item['offset_frames'])
            lines.append(f'  Follow scenes: source [{first / RATE:.6f}, {stop / RATE:.6f}) s · advances with film position.')
            lines.append(f'  32 kHz samples [{first}, {stop}); protected prefix {timing["protected_audio_frames"]}F is excluded.')
            lines.append(f'  Source limit: {str(end) + " s" if end else "file end"}; any part beyond it becomes silence.')
        else:
            lines.append(f'  Reference clip: source [{start}, {str(end) + " s" if end else "file end"}) · repeats whenever this reference is used.')
            lines.append('  Clip limit: 16 seconds; it does not advance automatically between scenes.')
    for slot, port in direct.items():
        marker = slots.get(slot)
        reason = 'Reference audio is OFF' if ('audio' in slot and not allow_audio) else 'FIRST SCENE / current card policy'
        state = marker + ' active' if marker else ('active — prompt label omitted to avoid a Before/RefMod audio collision'
            if slot in active_slots else 'inactive — ' + reason)
        lines.append(f'Direct {port}: {state}. Source trim/timing is set by the upstream node.')
    lines.append('Follow uses the generation timeline before export Trim; Before does not shift its source clock.')
    lines.append('Reference clip and Follow guide H3. Lock and Background mix use the saved source at AUTO export.')
    return lines


def _follow_video_lines(lines, item, timing):
    """Source range of a following video for this card; True when it has ended."""
    from .media_loader import resolve_media
    from .video_timeline import aligned_window, source_time, source_duration
    if 'window_start_frame' not in timing:
        lines.append('  Follow scenes video: range unavailable for this card.')
        return False
    context = int(timing.get('context_frames', 0))
    window_start, last_frame = timing['window_start_frame'], timing['window_end_frame']
    try:
        duration = source_duration(resolve_media(item['file']))
    except (OSError, ValueError):
        duration = None
    first_frame, stop_frame, state = aligned_window(window_start, window_start + context, last_frame,
                                                    item['trim'], item['offset_frames'], duration)
    first = source_time(first_frame, item['trim']['start'], item['offset_frames'])
    stop = source_time(stop_frame, item['trim']['start'], item['offset_frames'])
    if state == 'ended':
        lines.append(f'Follow scenes video has ended: the source ends at {float(stop):.2f} s, before this card\'s new frames. '
                     'No video reference (or its soundtrack) is sent; Check mapping labels above may shift.')
        return True
    lines.append(f'  Follow scenes video: source [{float(first):.3f}, {float(stop):.3f}) s · '
                 f'{stop_frame - first_frame} frame(s), an H3 reference length · advances with film position.')
    if state == 'shortened':
        lines.append('  The source ends inside this card; the clip runs from the new frames up to the source end '
                     '(H3 reference lengths can leave out up to 16 final source frames).')
    reach = window_start + context - first_frame
    if context and reach > 0:
        lines.append(f'  It starts {reach}F before the new frames, inside the {context}F overlap: H3 accepts reference '
                     'videos only in lengths 5 + 17k, so the clip reaches back instead of dropping new frames.')
    elif context and reach == 0:
        lines.append(f'  Overlap frames {context}F come from the saved scene and are excluded.')
    if reach < 0:
        lines.append(f'  This card has more new frames than the longest H3 reference ({stop_frame - first_frame}F, '
                     f'about 15 s): the clip covers its last {stop_frame - first_frame}F, the first {-reach}F get no video reference.')
    return False
