"""Readable aliases for native H3 slots. No external library or disk cache needed."""
import re
import math
from fractions import Fraction

GROUPS = ('ref_images', 'ref_videos', 'ref_video_audios', 'ref_audios')


BUNDLE_GROUPS = (
    ('pictures', 'ref_images', 'ref_image_', 9),
    ('videos', 'ref_videos', 'ref_video_', 3),
    ('video_audios', 'ref_video_audios', 'ref_video_audio_', 3),
    ('audios', 'ref_audios', 'ref_audio_', 3),
)


def prepare_media(values, validate_audio=True):
    """Accept Fantastic H3_REFS without importing or copying its implementation."""
    output = dict(values)
    bundle = output.pop('reference_bundle', None)
    if bundle is not None and not isinstance(bundle, dict):
        raise ValueError('reference_bundle must be an H3_REFS bundle from a compatible media loader')
    if bundle and bundle.get('locked_audio') is not None:
        output['_locked_audio'] = bundle['locked_audio']
    if bundle and bundle.get('bgm_audio') is not None:
        output['_bgm_audio'] = bundle['bgm_audio']
    for source, group, prefix, limit in BUNDLE_GROUPS:
        items = (bundle or {}).get(source) or []
        if not isinstance(items, (list, tuple)) or len(items) > limit:
            raise ValueError(f'Reference bundle {source}: expected at most {limit} items')
        merged = {prefix + str(i): item for i, item in enumerate(items) if item is not None}
        direct = output.get(group) or {}
        if not isinstance(direct, dict):
            raise ValueError(f'{group}: expected a reference slot dictionary')
        for key in direct:
            if not isinstance(key, str) or not key.startswith(prefix) or not key[len(prefix):].isdigit() or not 0 <= int(key[len(prefix):]) < limit:
                raise ValueError(f'{group}: invalid reference slot {key!r}')
        merged.update({key: item for key, item in direct.items() if item is not None})
        # Numeric order is important after overriding sparse bundle slots.
        output[group] = dict(sorted(merged.items(), key=lambda pair: int(pair[0].rsplit('_', 1)[-1])))
    audio_enabled = output.setdefault('use_reference_audio', True)
    if type(audio_enabled) is not bool:
        raise ValueError('Reference audio must be enabled or disabled')
    if not audio_enabled:
        output['ref_audios'] = {}
        output['ref_video_audios'] = {}
    elif validate_audio:
        import torch
        for group in ('ref_audios', 'ref_video_audios'):
            for key, audio in output[group].items():
                wave = audio.get('waveform') if isinstance(audio, dict) else None
                if not torch.is_tensor(wave) or wave.ndim != 3 or wave.shape[0] != 1 or wave.shape[1] not in (1, 2) or wave.shape[-1] == 0:
                    raise ValueError(f'{key}: expected non-empty AUDIO [1, channels, samples] with 1 or 2 channels. Check the loader or turn Reference audio off.')
                if not wave.is_floating_point() or not torch.isfinite(wave).all():
                    raise ValueError(f'{key}: AUDIO samples must be finite floating-point values')
                if type(audio.get('sample_rate')) not in (int, float) or not math.isfinite(audio['sample_rate']) or audio['sample_rate'] <= 0 or audio['sample_rate'] != int(audio['sample_rate']):
                    raise ValueError(f'{key}: invalid audio sample rate')
    return output


def reference_slots(refs):
    # Keep native dictionary order, including sparse ports. Native ignores None values.
    slots = {}
    for group, family, marker in [('ref_images', 'image', 'Picture'), ('ref_videos', 'video', 'Video')]:
        number = 0
        for key, value in refs[group].items():
            if value is not None:
                number += 1
                # Autogrow ports are zero-based; human-friendly image1 means first port.
                port = int(key.rsplit('_', 1)[-1]) + 1
                slots[f'{family}{port}'] = f'<{marker} {number}>'
    audio_number = 0
    for key, value in refs['ref_videos'].items():
        if value is not None:
            suffix = key.rsplit('_', 1)[-1]
            if refs['ref_video_audios'].get('ref_video_audio_' + suffix) is not None:
                audio_number += 1
                slots[f'video{int(suffix)+1}_audio'] = f'<Audio {audio_number}>'
    for key, value in refs['ref_audios'].items():
        if value is not None:
            audio_number += 1
            slots[f'audio{int(key.rsplit("_", 1)[-1])+1}'] = f'<Audio {audio_number}>'
    return slots


def compile_references(prompt, media, emit_markers=True):
    refs = {group: dict(media.get(group) or {}) for group in GROUPS}
    if not media.get('use_reference_audio', True):
        refs['ref_audios'] = {}
        refs['ref_video_audios'] = {}
    slots = reference_slots(refs)
    aliases = {}
    for line in str(media.get('aliases', '')).splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if '=' not in line:
            raise ValueError('Reference alias format: hero=image1')
        alias, target = (part.strip() for part in line.split('=', 1))
        if not re.fullmatch(r'[\w-]+', alias) or alias in aliases:
            raise ValueError(f'Invalid or duplicate reference alias: {alias}')
        aliases[alias] = target

    def replace(match):
        alias = match.group(1)
        if alias not in aliases:
            return match.group(0)  # Braces unrelated to our aliases stay untouched.
        target = aliases[alias]
        if not media.get('use_reference_audio', True) and (target.startswith('audio') or target.endswith('_audio')):
            return alias.replace('_', ' ')
        if target in media.get('_inactive_targets', ()):
            return alias.replace('_', ' ')
        if emit_markers and target not in slots:
            raise ValueError(f'Reference {{{alias}}} points to unconnected {target}')
        return slots[target] if emit_markers else alias.replace('_', ' ')

    remap = media.get('_marker_remap', {})
    prompt = re.sub(r'<(Picture|Video|Audio)\s+(\d+)>', lambda m: remap.get(f'<{m[1]} {m[2]}>', m[0]), prompt)
    text = re.sub(r'\{([\w-]+)\}', replace, prompt)
    if not media.get('use_reference_audio', True):
        text = re.sub(r'<Audio\s+\d+>', '', text)
    if (media.get('_locked_audio') is not None or media.get('_bgm_audio') is not None) and not refs['ref_audios'] and not refs['ref_video_audios']:
        text = re.sub(r'<Audio\s+\d+>', '', text)
    if not emit_markers:
        text = re.sub(r'<(Picture|Video|Audio)\s+\d+>', '', text)
    text = re.sub(r'[ \t]{2,}', ' ', text)
    return text, refs


def _ordinal_counts(slots):
    return {kind: sum(m.startswith('<' + label + ' ') for m in slots.values())
            for kind, label in [('image', 'Picture'), ('video', 'Video'), ('audio', 'Audio')]}


def _matched_audio(audio, frames):
    """A soundtrack exactly as long as its reference video (rounded to whole samples)."""
    import torch
    wave = audio['waveform']
    target = round(Fraction(int(frames) * int(audio['sample_rate']), 24))
    if wave.shape[-1] > target:
        wave = wave[..., :target]
    elif wave.shape[-1] < target:
        wave = torch.nn.functional.pad(wave, (0, target - wave.shape[-1]))
    return dict(audio, waveform=wave)


def scene_audio_references(media, include_static, pipeline, start_frame, end_frame, *, protected_audio_frames=0,
                           protected_video_frames=None):
    """Resolve moving audio and video windows independently of static reference policy.

    Follow audio reads [start + protected audio, end). A following video covers the
    scene's new frames [start + protected video, end), sized to an H3 reference
    length (video_timeline.aligned_window); its paired soundtrack has exactly the
    same range and length. Past the end of the source the video and its soundtrack
    are omitted for this scene. A paired soundtrack whose video was replaced by a
    direct input follows the film like Follow audio. Video windows are returned
    inside the media under ``_video_windows``.

    Prompt labels are remapped from the numbering Check mapping shows for this card
    (reference policy applied, every Follow source present) to what H3 receives;
    ``_ordinal_counts`` keeps that numbering so saved-RefMod labels can be remapped too.
    """
    from .audio_timeline import is_track, read_window
    from . import video_timeline
    full = prepare_media(media or {}, validate_audio=False)
    tracks = {key: value for key, value in full['ref_audios'].items() if is_track(value)}
    videos = {key: value for key, value in full['ref_videos'].items() if video_timeline.is_track(value)}
    paired = {'ref_video_audio_' + key.rsplit('_', 1)[-1] for key in videos}
    orphans = {key: value for key, value in full['ref_video_audios'].items() if is_track(value) and key not in paired}
    if not tracks and not videos and not orphans:
        return media, include_static, []
    if pipeline != 'REF2VA':
        kind = 'video' if videos else 'audio'
        raise ValueError(f'Follow scenes {kind} needs REF2VA. Select REF2VA, or disable this {kind} item'
                         + ('.' if videos else ' / Reference audio.'))
    protected_audio_frames = int(protected_audio_frames)
    if (tracks or orphans) and not 0 <= protected_audio_frames < end_frame - start_frame:
        raise ValueError("Protected audio must leave a non-empty reference window")
    protected_video_frames = protected_audio_frames if protected_video_frames is None else int(protected_video_frames)
    if videos and not 0 <= protected_video_frames < end_frame - start_frame:
        raise ValueError("Protected video must leave a non-empty reference window")
    active = dict(full)
    if not include_static:
        # FIRST SCENE after Scene 1: only Follow sources remain (their videos are not static).
        active.update({group: {} for group in GROUPS})
        active['ref_audios'] = dict(tracks)
        active['ref_videos'] = dict(videos)
        active['ref_video_audios'] = {k: v for k, v in full['ref_video_audios'].items() if k in paired}
    else:
        active.update({group: dict(full[group]) for group in GROUPS})
    planned = reference_slots(active)     # the labels Check mapping offers for this card
    windows, video_windows = [], []
    video_start = start_frame + protected_video_frames
    for key, value in videos.items():
        suffix = key.rsplit('_', 1)[-1]
        frames, window = video_timeline.read_window(value, video_start, end_frame, window_start=start_frame)
        window.update(generation_start_frame=int(start_frame), protected_video_frames=protected_video_frames,
                      slot='video' + str(int(suffix) + 1))
        sound_key = 'ref_video_audio_' + suffix
        if frames is None:
            active['ref_videos'].pop(key, None)
            active['ref_video_audios'].pop(sound_key, None)
        else:
            active['ref_videos'][key] = frames
            sound = active['ref_video_audios'].get(sound_key)
            if is_track(sound):
                audio, audio_window = read_window(sound, window['start_frame'], window['end_frame'])
                audio = _matched_audio(audio, frames.shape[0])
                active['ref_video_audios'][sound_key] = audio
                window['audio'] = {'start_sample': audio_window['start_sample'],
                                   'end_sample': audio_window['start_sample'] + int(audio['waveform'].shape[-1]),
                                   'padded_samples': audio_window['padded_samples']}
        video_windows.append(window)
    reference_start = start_frame + protected_audio_frames
    for group, found, slot in [('ref_audios', tracks, lambda k: 'audio' + str(int(k.rsplit('_', 1)[-1]) + 1)),
                               ('ref_video_audios', orphans if include_static else {},
                                lambda k: 'video' + str(int(k.rsplit('_', 1)[-1]) + 1) + '_audio')]:
        for key, value in found.items():
            active[group][key], window = read_window(value, reference_start, end_frame)
            window.update(generation_start_frame=int(start_frame), protected_audio_frames=protected_audio_frames,
                          timing="new_audio" if protected_audio_frames else "full_window", slot=slot(key))
            windows.append(window)
    full_slots, after = reference_slots(full), reference_slots(active)
    active['_inactive_targets'] = sorted(set(full_slots) - set(after))
    # Labels this card does not offer are removed; offered labels follow their source.
    remap = {marker: '' for marker in full_slots.values()}
    remap.update({marker: after.get(target, '') for target, marker in planned.items()})
    active['_marker_remap'] = remap
    active['_ordinal_counts'] = _ordinal_counts(planned)
    if video_windows:
        active['_video_windows'] = video_windows
    return prepare_media(active), True, windows
