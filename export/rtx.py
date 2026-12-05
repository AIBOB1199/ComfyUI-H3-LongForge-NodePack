"""Streaming bridge to installed NVIDIA VFX nodes. No SDK or effects are bundled."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import inspect
import json
from pathlib import Path

CLASSES = {'upscale': 'RTXVideoSuperResolution',
           'frames': 'RTXVideoFrameGeneration', 'hdr': 'RTXTrueHDR'}
HDR_TRANSFER = {'HDR': 'arib-std-b67', 'HDR PQ': 'smpte2084'}
MAX_CONFIG = 16384
# CPU float32 image batches. Leave room for upstream decoding, queued stages,
# packing and the encoder. The NVIDIA nodes manage their own GPU staging.
MAX_BATCH_BYTES = 2 * 1024**3
FALLBACK_BATCH_BYTES = 96 * 1024**2
MAX_BATCH_FRAMES = 128


def config(value, enabled):
    """Decode the graph's snapshot, failing closed if an enabled slot is missing."""
    if any(type(v) is not bool for v in enabled.values()):
        raise ValueError('Use the RTX Export switches directly.')
    if not any(enabled.values()):
        return {}
    if not isinstance(value, str) or len(value) > MAX_CONFIG:
        raise ValueError('Invalid RTX export settings.')
    try:
        raw = json.loads(value)
    except (ValueError, RecursionError) as exc:
        raise ValueError('Invalid RTX export settings.') from exc
    if not isinstance(raw, dict):
        raise ValueError('Invalid RTX export settings.')
    if raw.get('error'):
        raise ValueError(str(raw['error'])[:500])
    wanted = {k for k in CLASSES if enabled[k]}
    if set(raw) != wanted or not all(isinstance(v, dict) for v in raw.values()):
        raise ValueError('RTX settings are missing. Connect the original NVIDIA nodes and reload ComfyUI.')
    return raw


def _number(value, low, high, *, integral=False):
    if type(value) not in ((int,) if integral else (int, float)) or not low <= value <= high:
        raise ValueError(f'RTX setting must be in {low}–{high}.')
    return value


def _options(raw, stage):
    if not isinstance(raw, Mapping):
        raise ValueError(f'Invalid RTX {stage} settings.')
    opts = dict(raw)
    # Convert ComfyUI's API widget keys to the original V3 execute arguments.
    key = {'upscale':'resize_type', 'frames':'generation_type'}.get(stage)
    if key:
        choice = opts.pop(key, None)
        if isinstance(choice, dict):
            nested = dict(choice)
        else:
            nested = {key:choice}
        for k in list(opts):
            if k.startswith(key + '.'):
                child = k[len(key)+1:]
                if child in nested:
                    raise ValueError(f'Duplicate RTX {key} input: {child}')
                nested[child] = opts.pop(k)
        mode = nested.get(key)
        accepted = ({'scale by multiplier':('scale',), 'target dimensions':('width','height')} if stage == 'upscale'
                    else {'frame rate multiplier':('multiplier',), 'specific timestep':('timestep',)})
        if not isinstance(mode, str) or mode not in accepted:
            raise ValueError(f'Unsupported RTX {key}: {mode!r}')
        if set(nested) != {key, *accepted[mode]}:
            raise ValueError(f'RTX {key} settings do not match the selected mode.')
        opts[key] = nested
        if mode == 'scale by multiplier':
            _number(nested.get('scale'), 1, 4)
        elif mode == 'target dimensions':
            for field in ('width','height'):
                _number(nested.get(field), 64, 8192, integral=True)
        elif mode == 'frame rate multiplier':
            _number(nested.get('multiplier'), 2, 16, integral=True)
        else:
            _number(nested.get('timestep'), .01, .99)
    if 'image_encoding' in opts and opts['image_encoding'] not in ('8-bit RGB','10-bit RGB (RGB10A2)'):
        raise ValueError('Unsupported RTX image encoding.')
    if 'images' in opts:
        raise ValueError('LongForge supplies RTX images during export.')
    if stage == 'upscale':
        if not isinstance(opts.get('quality'), str) or not opts['quality']:
            raise ValueError('Select an RTX Super Resolution quality mode.')
        if 'strength' in opts:
            _number(opts['strength'], 0, 1)
    if stage == 'frames':
        if opts.get('mode') not in ('LOW','MEDIUM','HIGH'):
            raise ValueError('Select an RTX Frame Generation quality mode.')
        if any(type(opts.get(k)) is not bool for k in ('automatic_shot_change_detection','shot_change')):
            raise ValueError('Invalid RTX shot detection setting.')
    if stage == 'hdr':
        if opts.get('output_colorspace') not in tuple(HDR_TRANSFER):
            raise ValueError('Select HDR (HLG) or HDR PQ on the NVIDIA node.')
        for name, low, high in (('contrast',0,200),('saturation',0,200),('middle_gray',10,100),('luminance',400,2000)):
            _number(opts.get(name), low, high, integral=True)
        if type(opts.get('debanding')) is not bool:
            raise ValueError('Invalid RTX HDR debanding setting.')
    return opts


@dataclass
class Plan:
    nodes: dict
    options: dict
    factor: int = 1
    transfer: str | None = None

    def report(self):
        return {'stages': list(self.nodes), 'interpolation_factor': self.factor,
                'transfer': self.transfer, 'settings': self.options}


def prepare(profile, registry=None, check_device=True):
    """Resolve original nodes and the final encode profile before decoding."""
    raw = profile.get('rtx')
    if not raw:
        return profile, None
    if not isinstance(raw, Mapping) or not set(raw) <= CLASSES.keys():
        raise ValueError('Invalid RTX export pipeline.')
    if registry is None:
        from nodes import NODE_CLASS_MAPPINGS
        registry = NODE_CLASS_MAPPINGS
    options, calls = {}, {}
    for stage, name in CLASSES.items():
        if stage not in raw:
            continue
        opts = _options(raw[stage], stage)
        cls = registry.get(name)
        execute = getattr(cls, 'execute', None)
        if not callable(execute):
            raise ValueError(f'{name} is unavailable. Install/update the original ComfyUI Nvidia VFX Nodes pack.')
        try:
            inspect.signature(execute).bind(images=None, **opts)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'{name} has an incompatible interface: {exc}. Check your NVIDIA VFX node version.') from exc
        options[stage], calls[stage] = opts, execute
    if check_device:
        from comfy import model_management as mm
        import torch
        device = mm.get_torch_device()
        if device.type != 'cuda' or getattr(torch.version, 'hip', None):
            raise ValueError('RTX export requires an NVIDIA CUDA device.')
    profile = dict(profile)
    factor, transfer = 1, None
    if 'frames' in options:
        if profile['interpolation_factor'] != 1:
            raise ValueError('Set Frame interpolation × to 1 in Export Settings when using RTX Frame Generation.')
        mode = options['frames']['generation_type']
        factor = mode.get('multiplier', 2)
    if 'hdr' in options:
        transfer = HDR_TRANSFER[options['hdr']['output_colorspace']]
        profile['bit_depth'] = '10'
        if profile['codec'] == 'H264':
            profile['codec'] = 'HEVC'
    return profile, Plan(calls, options, factor, transfer)


def _available_ram():
    try:
        import psutil
        available = int(psutil.virtual_memory().available)
    except (ImportError, OSError, ValueError):
        return None
    # A container can report the host's RAM through psutil.
    cgroup = Path('/sys/fs/cgroup')
    try:
        limit = (cgroup/'memory.max').read_text().strip()
        if limit != 'max':
            available = min(available, int(limit) - int((cgroup/'memory.current').read_text()))
    except (OSError, ValueError):
        pass
    return max(0, available)


def _batch_budget():
    available = _available_ram()
    return min(MAX_BATCH_BYTES, FALLBACK_BATCH_BYTES if available is None else max(1, available // 16))


def _limit(h, w, budget):
    return min(MAX_BATCH_FRAMES, max(1, budget // (h*w*3*4)))


def _upscale_hw(shape, opts):
    h, w = map(int, shape[1:3])
    if opts['quality'].startswith(('DENOISE_', 'DEBLUR_')):
        return h, w
    mode = opts['resize_type']
    if mode['resize_type'] == 'scale by multiplier':
        h, w = int(h*mode['scale']), int(w*mode['scale'])
    else:
        h, w = mode['height'], mode['width']
    result = tuple(max(8, round(dim/8)*8) for dim in (h,w))
    if max(result) > 8192 or min(result) < 64:
        raise ValueError('RTX Super Resolution output is outside 64–8192 pixels per side.')
    return result


def _apply(plan, stage, frames, count, shape, torch, interrupt):
    interrupt()
    result = plan.nodes[stage](images=frames.detach().to(device='cpu', dtype=torch.float32),
                               **plan.options[stage])
    outputs = getattr(result, 'result', None)
    image = outputs[0] if outputs else None
    if not torch.is_tensor(image) or tuple(image.shape) != (count,*shape,3):
        raise RuntimeError(f'NVIDIA {stage} returned unexpected frames; check the installed node version.')
    if image.device.type != 'cpu' or not image.is_floating_point():
        raise RuntimeError(f'NVIDIA {stage} returned invalid pixels.')
    for start in range(0, count, 4):
        if not bool(torch.isfinite(image[start:start+4]).all().item()):
            raise RuntimeError(f'NVIDIA {stage} returned invalid pixels.')
    return image


def _rebatch(source, frame_limit, torch, interrupt):
    """Combine short upstream chunks without keeping views of whole decoded takes."""
    parts = []
    hw = size = None
    position = emitted = pending = 0
    for start, batch in source:
        interrupt()
        if start != position:
            raise ValueError('RTX input is not a continuous frame stream.')
        if not len(batch):
            continue
        current = tuple(map(int, batch.shape[1:3]))
        if hw is None:
            hw = current
            size = frame_limit(*hw)
        elif current != hw:
            raise ValueError('RTX input resolution changed mid-export.')
        position += len(batch)
        offset = 0
        while offset < len(batch):
            count = min(size-pending, len(batch)-offset)
            part = batch[offset:offset+count,...,:3]
            offset += count
            if not pending and count == size:
                yield emitted, part
                emitted += count
            else:
                parts.append(part.detach().to(device='cpu', dtype=torch.float32, copy=True))
                pending += count
                if pending == size:
                    output = torch.cat(parts,dim=0)
                    parts.clear()
                    pending = 0
                    yield emitted, output
                    emitted += len(output)
                    del output
            del part
        del batch
    if pending:
        output = parts[0] if len(parts) == 1 else torch.cat(parts,dim=0)
        parts.clear()
        yield emitted, output


def _pointwise(source, plan, stage, torch, interrupt, budget):
    def geometry(h, w):
        return _upscale_hw((0,h,w,3), plan.options[stage]) if stage == 'upscale' else (h,w)

    def frame_limit(h, w):
        out_h, out_w = geometry(h,w)
        return min(_limit(h,w,budget),_limit(out_h,out_w,budget))

    for position, batch in _rebatch(source,frame_limit,torch,interrupt):
        hw = geometry(*batch.shape[1:3])
        yield position, _apply(plan,stage,batch,len(batch),hw,torch,interrupt)


def _interpolate(source, plan, cut_frames, loop, torch, interrupt, budget):
    """Use the previous frame across chunk boundaries; hold at real edit cuts."""
    factor = plan.factor
    cuts = sorted(set(cut_frames))
    previous = first = None
    position = emitted = 0

    def generated(pair, h, w):
        return _apply(plan, 'frames', pair, (len(pair)-1)*factor+1, (h,w), torch, interrupt)[:-1]

    def frame_limit(h, w):
        # Each RTX call returns (input_count-1)*factor+1 frames.
        return max(1, (_limit(h,w,budget) - 1) // factor)

    for start, batch in _rebatch(source,frame_limit,torch,interrupt):
        h, w = map(int,batch.shape[1:3])
        if loop and first is None:
            first = batch[:1,...,:3].clone()
        end = start+len(batch)
        edges = [start] + [cut for cut in cuts if start < cut < end] + [end]
        for a,b in zip(edges,edges[1:]):
            if a in cuts and previous is not None:
                yield emitted, previous.repeat(factor,1,1,1)
                emitted += factor
                previous = None
            part = batch[a-start:b-start]
            if previous is not None:
                part = torch.cat((previous,part),dim=0)
            if len(part) > 1:
                output = generated(part,h,w)
                yield emitted, output
                emitted += len(output)
                del output
            previous = part[-1:].clone()
        position = end
    if previous is not None:
        if loop and position > 1:
            output = generated(torch.cat((previous,first),dim=0),*previous.shape[1:3])
        else:
            output = previous.repeat(factor,1,1,1)
        yield emitted, output
        emitted += len(output)
    if emitted != position*factor:
        raise RuntimeError('RTX interpolation did not preserve duration.')


def chunks(source, plan, cut_frames=(), loop=False):
    import torch
    from comfy import model_management as mm
    interrupt = mm.throw_exception_if_processing_interrupted
    from contextlib import ExitStack
    budget = _batch_budget()
    with ExitStack() as stack:
        for stage in plan.nodes:
            if stage == 'frames':
                source = _interpolate(source,plan,cut_frames,loop,torch,interrupt,budget)
            else:
                source = _pointwise(source,plan,stage,torch,interrupt,budget)
            stack.callback(source.close)
        # Do not hold a thread-local inference context while yielding to the exporter.
        while True:
            try:
                with torch.inference_mode():
                    part = next(source)
            except StopIteration:
                break
            yield part
            del part
