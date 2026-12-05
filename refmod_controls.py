"""Validated, serializable controls shared by the library and scene engine."""
import json
import math

DEFAULTS = {
    'retention': 1.0, 'curve_direction': 'constant', 'curve_shape': 'linear', 'curve_value': 1.0,
    'step_enabled': False, 'step_direction': 'constant', 'step_shape': 'linear', 'step_value': 1.0,
    'override': False, 'scramble_seed': -1, 'scramble_mode': 'shuffle', 'scramble_keep': 1,
    'append_description': False, 'max_members': 0, 'graph_preset': '',
}


def unit(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f'{label} must be finite and between 0 and 1.')
    return float(value)


def integer(value, label, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f'{label} must be an integer between {low} and {high}.')
    return value


def controls(value='{}'):
    from .refmod_runtime.core import CURVE_DIRECTIONS, CURVE_SHAPES
    try:
        value = json.loads(value) if isinstance(value, str) else value
    except ValueError:
        raise ValueError('Invalid advanced RefMod settings JSON.') from None
    if not isinstance(value, dict):
        raise ValueError('Advanced RefMod settings must be an object.')
    result = {**DEFAULTS, **{key: value[key] for key in DEFAULTS if key in value}}
    for key in ('retention', 'curve_value', 'step_value'):
        result[key] = unit(result[key], key)
    for key in ('step_enabled', 'override', 'append_description'):
        if type(result[key]) is not bool:
            raise ValueError(f'{key} must be on or off.')
    for key in ('curve_direction', 'step_direction'):
        if result[key] not in CURVE_DIRECTIONS:
            raise ValueError(f'Unknown RefMod curve direction: {result[key]}.')
    for key in ('curve_shape', 'step_shape'):
        if result[key] not in CURVE_SHAPES:
            raise ValueError(f'Unknown RefMod curve shape: {result[key]}.')
    integer(result['scramble_seed'], 'Scramble seed', -1, 0x7fffffffffffffff)
    integer(result['scramble_keep'], 'Scramble keep', 1, 20480)
    integer(result['max_members'], 'Reference count cap', 0, 20480)
    if result['scramble_mode'] not in ('shuffle', 'subset', 'legacy_subset'):
        raise ValueError('Scramble mode must be shuffle, subset or legacy_subset.')
    preset=result['graph_preset']
    if not isinstance(preset,str) or len(preset)>64 or any(not(c.isalnum() or c in '-_') for c in preset):
        raise ValueError('Use a curve preset name without a path or extension.')
    if preset:
        from .refmod_runtime.nodes import _load_graph_preset
        curve=_load_graph_preset(preset)
        if curve is None:raise ValueError('Saved curve preset is missing or invalid.')
        result['curve_direction'],result['curve_shape'],result['curve_value']=curve
    return result


def effective(settings, entries):
    """Same first-config override policy as the original Apply/Step Curve."""
    from .refmod_runtime.nodes import _saved_curve
    result = dict(settings)
    if result['override']:
        for entry in entries:
            raw = entry.get('metadata', {}).get('refmod_config', {})
            try:
                config = json.loads(raw) if isinstance(raw, str) else raw
            except (TypeError, ValueError):
                continue
            curve = _saved_curve(config, 'curve')
            if curve is not None:
                result['curve_direction'], result['curve_shape'], result['curve_value'] = curve
                try:
                    result['retention'] = unit(config.get('retention', result['retention']), 'Saved retention')
                except ValueError:
                    pass
                break
        for entry in entries:
            raw = entry.get('metadata', {}).get('refmod_config', {})
            try:
                config = json.loads(raw) if isinstance(raw, str) else raw
            except (TypeError, ValueError):
                continue
            curve = _saved_curve(config, 'step_curve')
            if curve is not None:
                result['step_direction'], result['step_shape'], result['step_value'] = curve
                break
    return result
