"""Semantic Bridge: an optional small adapter applied to MiniMax H3 text conditioning.

Compatible with the public Semantic Bridge adapter format (MiniMax H3 Semantic
Bridge, T8 and BUNNY Action Logic): a 5120 -> H -> H -> 5120 MLP with SiLU,
stored as ``fc1/fc2/fc3`` weights and biases in a ``.safetensors`` file.

For every conditioning token ``x`` the MLP reads the RMS-normalized token, its
output is rescaled to the RMS of ``x`` and blended in:
``x + strength * (projected - x)``.

LongForge applies it through a CLIP wrapper, so every pass that encodes a prompt
(new scenes, Before, BRIDGE, REPLACE, Retake and HQ refine) gets the same change.
The arithmetic runs in float32 and the input tensor is rounded once, at the end.
Adapters are user-supplied model files and are never shipped with LongForge.
"""
from __future__ import annotations

import hashlib
import math
import os
import threading

FOLDER = 'semantic_bridge'
DIM = 5120
TEXT_TAG = 1
SCOPES = ('ALL TOKENS', 'TEXT ONLY')
MIN_STRENGTH, MAX_STRENGTH, DEFAULT_STRENGTH = 0.0, 0.5, 0.10
MISSING = 'NO ADAPTER FOUND'
CHUNK_TOKENS = 2048
MAX_HIDDEN = 65536
MAX_FILE_BYTES = 2 * 1024 ** 3
REQUIRED = ('fc1.weight', 'fc1.bias', 'fc2.weight', 'fc2.bias', 'fc3.weight', 'fc3.bias')

_LOCK = threading.Lock()
_CACHE: dict[tuple, dict] = {}


def register_folder():
    """Use ComfyUI/models/semantic_bridge, shared with other Semantic Bridge packs."""
    import folder_paths
    entry = folder_paths.folder_names_and_paths.get(FOLDER)
    if entry is None:
        folder_paths.folder_names_and_paths[FOLDER] = (
            [os.path.join(folder_paths.models_dir, FOLDER)], {'.safetensors'})
    elif '.safetensors' not in entry[1]:
        # Another pack registered the folder with an empty extension filter (= any file).
        if entry[1]:
            entry[1].add('.safetensors')


def choices():
    try:
        import folder_paths
        register_folder()
        names = folder_paths.get_filename_list(FOLDER)
    except Exception:
        names = []
    names = sorted({str(n).replace('\\', '/') for n in names if str(n).lower().endswith('.safetensors')},
                   key=str.lower)
    return names or [MISSING]


def validate_filename(adapter):
    """Validate portable syntax, leaving availability to execution for lazy CLIP consumers."""
    if adapter == MISSING:
        return True
    if not isinstance(adapter, str) or not adapter:
        return 'Semantic Bridge adapter must be a .safetensors filename.'
    name = adapter.replace('\\', '/')
    if (not name.lower().endswith('.safetensors') or
            any(part in ('', '.', '..') or ':' in part or '\x00' in part for part in name.split('/'))):
        return 'Semantic Bridge adapter must be a relative .safetensors filename in models/semantic_bridge.'
    return True


def validate_choice(adapter):
    """Message for a missing adapter; True when the file is listed in the folder."""
    problem = validate_filename(adapter)
    if problem is not True:
        return problem
    adapter = adapter.replace('\\', '/')  # workflows saved on Windows
    if adapter == MISSING:
        return (f'No Semantic Bridge adapter in ComfyUI/models/{FOLDER}. Download one into that folder and refresh, '
                'or bypass 02a · Semantic Bridge (Ctrl+B).')
    if adapter in choices():
        return True
    return (f'Semantic Bridge adapter "{adapter}" was not found in ComfyUI/models/{FOLDER}. '
            'Download the adapter into that folder and refresh, or bypass 02a · Semantic Bridge (Ctrl+B).')


def _path(adapter):
    import folder_paths
    problem = validate_choice(adapter)
    if problem is not True:
        raise ValueError(problem)
    adapter = adapter.replace('\\', '/')
    path = folder_paths.get_full_path(FOLDER, adapter)
    if not path or not os.path.isfile(path):
        raise ValueError(f'Semantic Bridge adapter "{adapter}" is no longer readable. Refresh the node list.')
    return path


def _validate(weights):
    import torch
    missing = [key for key in REQUIRED if key not in weights]
    if missing:
        raise ValueError('Not a Semantic Bridge adapter: missing ' + ', '.join(missing) + '.')
    for key in REQUIRED:
        value = weights[key]
        if not torch.is_tensor(value) or not value.is_floating_point():
            raise ValueError(f'Semantic Bridge tensor {key} must be floating point.')
    w1, w2, w3 = (weights[f'fc{i}.weight'] for i in (1, 2, 3))
    if w1.ndim != 2 or w2.ndim != 2 or w3.ndim != 2:
        raise ValueError('Semantic Bridge layers must be 2-D linear weights.')
    hidden = w1.shape[0]
    expected = {'fc1.weight': (hidden, DIM), 'fc1.bias': (hidden,), 'fc2.weight': (hidden, hidden),
                'fc2.bias': (hidden,), 'fc3.weight': (DIM, hidden), 'fc3.bias': (DIM,)}
    if not 1 <= hidden <= MAX_HIDDEN:
        raise ValueError(f'Semantic Bridge hidden width {hidden} is outside 1..{MAX_HIDDEN}.')
    for key, shape in expected.items():
        if tuple(weights[key].shape) != shape:
            raise ValueError(f'Semantic Bridge expects H3 width {DIM}: {key} is {tuple(weights[key].shape)}, '
                             f'expected {shape}. This adapter is for another text encoder.')
    tensors = {key: weights[key].detach().to('cpu', torch.float32).contiguous() for key in REQUIRED}
    if not all(bool(torch.isfinite(value).all()) for value in tensors.values()):
        raise ValueError('Semantic Bridge adapter contains NaN or infinite weights.')
    return tensors, int(hidden)


def load(adapter):
    """Validated float32 CPU weights, cached by path, size and modification time."""
    from safetensors.torch import load as load_bytes
    path = _path(adapter)
    adapter = adapter.replace('\\', '/')
    stat = os.stat(path)
    if stat.st_size > MAX_FILE_BYTES:
        raise ValueError('Semantic Bridge adapter is larger than 2 GiB; this is not a bridge file.')
    key = (os.path.realpath(path), stat.st_size, stat.st_mtime_ns)
    with _LOCK:
        cached = _CACHE.get(key)
        if cached is not None:
            return cached
        with open(path, 'rb') as handle:
            data = handle.read(MAX_FILE_BYTES + 1)
        if len(data) > MAX_FILE_BYTES:
            raise ValueError('Semantic Bridge adapter is larger than 2 GiB; this is not a bridge file.')
        try:
            loaded = load_bytes(data)
        except Exception as exc:
            raise ValueError(f'Semantic Bridge adapter "{adapter}" is not a readable .safetensors file: {exc}') from None
        # The hash and the weights come from the same bytes.
        weights, hidden = _validate(loaded)
        bridge = {'weights': weights, 'hidden': hidden, 'adapter': adapter, 'sha256': hashlib.sha256(data).hexdigest()}
        del data, loaded
        for old in [k for k in _CACHE if k[0] == key[0]]:
            del _CACHE[old]
        while len(_CACHE) >= 2:
            del _CACHE[next(iter(_CACHE))]
        _CACHE[key] = bridge
        return bridge


def check_settings(strength, scope):
    if type(strength) not in (int, float) or not math.isfinite(strength) or not MIN_STRENGTH <= strength <= MAX_STRENGTH:
        raise ValueError(f'Semantic Bridge strength must be between {MIN_STRENGTH} and {MAX_STRENGTH}.')
    if scope not in SCOPES:
        raise ValueError('Semantic Bridge token scope must be ALL TOKENS or TEXT ONLY.')
    return float(strength), scope


def _device():
    try:
        import comfy.model_management as mm
        return mm.get_torch_device()
    except Exception:
        import torch
        return torch.device('cpu')


def _project(weights, x):
    import torch.nn.functional as F
    y = F.silu(F.linear(x, weights['fc1.weight'], weights['fc1.bias']))
    y = F.silu(F.linear(y, weights['fc2.weight'], weights['fc2.bias']))
    return F.linear(y, weights['fc3.weight'], weights['fc3.bias'])


def _text_mask(tags, batch, tokens):
    import torch
    if tags is None:
        raise ValueError('TEXT ONLY needs the native H3 text encoder (minimax_token_tags). Use ALL TOKENS.')
    tags = torch.as_tensor(tags)
    if tags.ndim == 1:
        tags = tags.unsqueeze(0)
    if tags.ndim != 2 or tags.shape[-1] != tokens or tags.shape[0] not in (1, batch):
        raise ValueError(f'H3 token tags {tuple(tags.shape)} do not match the conditioning ({batch}, {tokens}).')
    return tags.expand(batch, tokens) == TEXT_TAG


def apply(conditioning, bridge, strength, scope='ALL TOKENS'):
    """Return a new conditioning list; metadata is copied, never extended."""
    import torch
    strength, scope = check_settings(strength, scope)
    if strength == 0.0:
        return conditioning
    device = _device()
    weights = {k: v.to(device) for k, v in bridge['weights'].items()}
    result = []
    for item in conditioning:
        if not isinstance(item, (list, tuple)) or len(item) != 2 or not isinstance(item[1], dict):
            raise ValueError('Semantic Bridge received an unexpected CONDITIONING structure.')
        embedding, metadata = item
        if not torch.is_tensor(embedding) or embedding.ndim != 3 or embedding.shape[-1] != DIM:
            shape = tuple(embedding.shape) if torch.is_tensor(embedding) else type(embedding).__name__
            raise ValueError(f'Semantic Bridge needs MiniMax H3 conditioning [B, T, {DIM}], got {shape}. '
                             'Connect 02a between the H3 text encoder and Render.')
        batch, tokens, _ = embedding.shape
        mask = _text_mask(metadata.get('minimax_token_tags'), batch, tokens) if scope == 'TEXT ONLY' else None
        output = torch.empty(embedding.shape, dtype=embedding.dtype, device=embedding.device)
        with torch.inference_mode():
            for start in range(0, tokens, CHUNK_TOKENS):
                stop = min(tokens, start + CHUNK_TOKENS)
                x = embedding[:, start:stop].to(device=device, dtype=torch.float32)
                mean_square = x.square().mean(dim=-1, keepdim=True)
                projected = _project(weights, x / (mean_square + 1e-6).sqrt())
                # Match the published per-token magnitude formula: normalization
                # uses 1e-6, but BOTH magnitude RMS terms use 1e-8.
                target_rms = (mean_square + 1e-8).sqrt()
                projected = projected * (target_rms / projected.square().mean(dim=-1, keepdim=True).add(1e-8).sqrt())
                delta = (projected - x) * strength
                if mask is not None:
                    delta = delta * mask[:, start:stop].to(device).unsqueeze(-1)
                output[:, start:stop] = (x + delta).to(device=embedding.device, dtype=embedding.dtype)
        if not bool(torch.isfinite(output).all()) and bool(torch.isfinite(embedding).all()):
            raise ValueError('Semantic Bridge produced non-finite conditioning. Lower Strength or check the adapter.')
        result.append([output, dict(metadata)])
    return result


class SemanticBridgeClip:
    """CLIP view whose prompt encodes pass through the Semantic Bridge.

    Reads and writes of any other attribute go to the wrapped CLIP, so code that
    adjusts the encoder (for example a clone with a different layer) still
    changes the real one.
    """
    _OWN = frozenset(('clip', '_bridge', '_strength', '_scope', 'longforge_semantic_bridge_info'))

    def __init__(self, clip, bridge, strength, scope):
        strength, scope = check_settings(strength, scope)
        object.__setattr__(self, 'clip', clip)
        object.__setattr__(self, '_bridge', bridge)
        object.__setattr__(self, '_strength', strength)
        object.__setattr__(self, '_scope', scope)
        object.__setattr__(self, 'longforge_semantic_bridge_info', {
            'adapter': bridge['adapter'], 'sha256': bridge['sha256'][:16], 'hidden': bridge['hidden'],
            'strength': strength, 'token_scope': scope})

    def __getattr__(self, name):
        if name in self._OWN:
            raise AttributeError(name)
        return getattr(self.clip, name)

    def __setattr__(self, name, value):
        if name in self._OWN:
            object.__setattr__(self, name, value)
        else:
            setattr(self.clip, name, value)

    def encode_from_tokens_scheduled(self, *args, **kwargs):
        return apply(self.clip.encode_from_tokens_scheduled(*args, **kwargs), self._bridge, self._strength, self._scope)

    def clone(self):
        return SemanticBridgeClip(self.clip.clone(), self._bridge, self._strength, self._scope)


def wrap(clip, adapter, strength=DEFAULT_STRENGTH, scope='ALL TOKENS'):
    if clip is None:
        raise ValueError('Connect 02 · Text Encoder to 02a · Semantic Bridge.')
    if isinstance(clip, SemanticBridgeClip):
        raise ValueError('Semantic Bridge is already applied to this text encoder. Use one 02a node.')
    strength, scope = check_settings(strength, scope)
    return SemanticBridgeClip(clip, load(adapter), strength, scope)


def describe(clip):
    """Settings for the take record, or None when the bridge is not active."""
    info = getattr(clip, 'longforge_semantic_bridge_info', None) if clip is not None else None
    if type(info) is not dict or not info.get('strength'):
        return None
    return dict(info)
