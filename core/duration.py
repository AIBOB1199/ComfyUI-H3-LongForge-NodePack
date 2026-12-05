"""Visible duration and context are separate, on the exact native H3 grid."""
import math

def duration_plan(settings, context=0):
    mode = settings.get('duration_mode', 'WINDOW FRAMES')
    if mode not in ('WINDOW FRAMES', 'NEW SECONDS'):
        raise ValueError('Unknown duration mode')
    context = int(context)
    if context and (context < 5 or (context - 5) % 17):
        raise ValueError('Context must follow 5 + 17*k')
    if mode == 'WINDOW FRAMES':
        frames = int(settings['frames'])
    else:
        seconds = settings.get('new_seconds', 5.0)
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or not .1 <= seconds <= 3600:
            raise ValueError('New duration must be finite and between 0.1 and 3600 seconds')
        if context:
            frames = context + max(1, math.floor(seconds * 24 / 17 + .5)) * 17
        else:
            frames = 5 + max(0, math.floor((seconds * 24 - 5) / 17 + .5)) * 17
    if frames < 5 or (frames - 5) % 17 or frames <= context:
        raise ValueError('Scene window must follow 5 + 17*k and add visible frames')
    return {'frames': frames, 'context_frames': context,
            'visible_frames': frames - context, 'visible_seconds': (frames - context) / 24,
            'window_seconds': frames / 24, 'duration_mode': mode}
