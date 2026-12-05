"""Prompt-assistant annotations; they never alter the reference tensors."""
ROLES = ('Generic', 'Character', 'Place', 'Style', 'Pose', 'Custom')

def normalized_role(value):
    role = value.get('role', 'Generic')
    if role not in ROLES:
        raise ValueError('Unknown reference role')
    result = {'role': role}
    for key, limit in (('group', 64), ('label', 160), ('keep', 1000), ('drop', 1000)):
        text = value.get(key, '')
        if not isinstance(text, str) or len(text) > limit:
            raise ValueError(f'Reference {key} must be text, up to {limit} characters')
        result[key] = text.strip()
    return result
