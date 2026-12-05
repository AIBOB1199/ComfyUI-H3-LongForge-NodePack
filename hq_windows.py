"""Branch-local spatial diffusion and phase-safe temporal refinement windows.

Planning is a heuristic, not an OOM guarantee. Every overlapping window uses
slices of one full-scene noise field. Audio is frozen and restored exactly.
"""
import math
import torch

def starts(total, window, overlap, alignment=2):
    if total < 1 or window < alignment or overlap < 0 or overlap >= window:
        raise ValueError('Invalid tile geometry')
    if total <= window: return [0]
    stride = (window - overlap) // alignment * alignment
    if not stride: raise ValueError('Tile stride is too small')
    values = list(range(0, total, stride))
    return [v for v in values if v == 0 or v < total - overlap]

def temporal_windows(total, chunk):
    if total < 2 or total % 5 != 2: raise ValueError('H3 refinement requires 5*k+2 tokens')
    chunk = 2 + max(2, (int(chunk) - 2) // 5) * 5
    if total <= chunk: return [(0, total)]
    stride = chunk - 7
    windows, start = [], 0
    while start < total:
        end = min(total, start + chunk)
        windows.append((start, end))
        if end == total: break
        start += stride
    return windows

def plan(video, settings, model=None, conditioning=()):
    h, w, t = int(video.shape[-2]), int(video.shape[-1]), int(video.shape[2])
    mode = settings.get('refine_memory', 'FULL')
    if mode not in ('FULL', 'AUTO', 'TILED'): raise ValueError('Unknown refinement memory mode')
    if mode == 'FULL': return {'mode': mode, 'tile': max(h, w), 'overlap': 0, 'chunk': t, 'windows': [(0, t)]}
    cap = int(settings.get('memory_budget_mb', 0))
    if cap < 0: raise ValueError('Memory budget must be non-negative')
    if cap:
        budget = cap * 1024**2
    else:
        import comfy.model_management as mm
        budget = int(mm.get_free_memory(mm.get_torch_device()) * .65)
    # Reserve full-scene buffers and actual reference/text rows before choosing
    # a local attention area. Model streaming/residency is managed by ComfyUI.
    reserve = video.numel() * (video.element_size() * 6 + 8)
    refs = sum(int(e.get('latent', e.get('audio_latent')).numel()) for _, md in conditioning
               for e in md.get('minimax_refs', []) if torch.is_tensor(e.get('latent', e.get('audio_latent'))))
    reserve += refs * 4
    usable = max(0, budget - reserve)
    manual = int(settings.get('tile_size', 768)) // 16
    chunk = int(settings.get('refine_chunk_tokens', 22))
    if mode == 'AUTO':
        # Attention workspace allowance is deliberately conservative and grows
        # linearly with target rows; backend kernels can use additional memory.
        rows = max(1, usable // (96 * 1024))
        manual = max(32, min(128, int(math.sqrt(rows / min(t, chunk))) * 2))
        manual = manual // 2 * 2
    if usable < 32 * 32 * min(t, 12) // 4 * 96 * 1024:
        raise MemoryError('HQ budget cannot fit the minimum 512px tile. Reduce output size/references or raise the memory budget.')
    tile = max(32, manual // 2 * 2)
    return {'mode': mode, 'tile': tile, 'overlap': min(8, tile - 2), 'chunk': chunk,
            'windows': temporal_windows(t, chunk), 'budget_mb': budget // 1024**2,
            'estimate_only': True}

class SpatialForward:
    """Wrap native apply_model; retain audio schedule/mask scaling semantics."""
    def __init__(self, tile, overlap, previous=None):
        self.tile, self.overlap, self.previous = int(tile), int(overlap), previous

    def __call__(self, function, args):
        import comfy.utils as u
        import comfy.model_management as mm
        c = args['c']
        if 'minimax_payload' not in c or len(c.get('latent_shapes', [])) != 2:
            raise ValueError('Tiled HQ requires native packed H3 AV conditioning')
        if c.get('control') is not None: raise ValueError('Spatial ControlNet is not supported by tiled H3 HQ')
        video, audio = u.unpack_latents(args['input'], c['latent_shapes'])
        h, w = video.shape[-2:]
        if max(h, w) <= self.tile:
            return self.previous(function, args) if self.previous else function(args['input'], args['timestep'], **c)
        accumulator = torch.zeros_like(video, dtype=torch.float32)
        weights = torch.zeros((1, 1, 1, h, w), device=video.device, dtype=torch.float32)
        sound, count, frozen_sound = torch.zeros_like(audio, dtype=torch.float32), 0, None
        audio_mask = c.get('audio_denoise_mask')
        for y in starts(h, self.tile, self.overlap):
            for x in starts(w, self.tile, self.overlap):
                mm.throw_exception_if_processing_interrupted()
                y1, x1 = min(h, y + self.tile), min(w, x + self.tile)
                th, tw = y1 - y, x1 - x
                md = dict(c); payload = dict(c['minimax_payload']); guides = []
                for k in payload.get('keyframes', []):
                    k = dict(k)
                    if torch.is_tensor(k.get('latent')):
                        z = k['latent']
                        if z.ndim == 4: z = z.unsqueeze(2)
                        if tuple(z.shape[-2:]) != (h, w): raise ValueError('HQ keyframe grid differs from the delivery grid')
                        k['latent'] = z[..., y:y1, x:x1].clone()
                    guides.append(k)
                payload['keyframes'] = guides
                payload['cond_video_latents'] = [k['latent'] for k in guides if k.get('latent') is not None] + [r['latent'] for r in payload.get('refs', []) if r.get('latent') is not None]
                payload.pop('layout', None)  # Native H3 builds a local tile layout.
                md['minimax_payload'] = payload
                md['transformer_options'] = dict(md.get('transformer_options', {}))
                if md.get('denoise_mask') is not None:
                    mask = md['denoise_mask']
                    if mask.shape == args['input'].shape:
                        mask, am = u.unpack_latents(mask, c['latent_shapes']); md['audio_denoise_mask'] = am; audio_mask = am
                    md['denoise_mask'] = mask[..., y:y1, x:x1].clone()
                packed, shape = u.pack_latents([video[..., y:y1, x:x1], audio])
                md['latent_shapes'] = shape
                tile_args = dict(args, input=packed, c=md)
                prediction = self.previous(function, tile_args) if self.previous else function(packed, args['timestep'], **md)
                v, a = u.unpack_latents(prediction, shape)
                fy = torch.minimum(torch.arange(1, th + 1, device=video.device), torch.arange(th, 0, -1, device=video.device)).float()
                fx = torch.minimum(torch.arange(1, tw + 1, device=video.device), torch.arange(tw, 0, -1, device=video.device)).float()
                weight = (fy[:, None] * fx[None, :])[None, None, None]
                accumulator[..., y:y1, x:x1] += v.float() * weight
                weights[..., y:y1, x:x1] += weight
                sound += a.float(); count += 1
                if frozen_sound is None: frozen_sound = a.clone()
        if not bool((weights > 0).all()): raise RuntimeError('HQ tile plan left uncovered pixels')
        audio_out = (sound / count).to(audio.dtype)
        if audio_mask is not None:
            audio_out = torch.where(audio_mask.to(audio.device) == 0, frozen_sound, audio_out)
        return u.pack_latents([(accumulator / weights).to(video.dtype), audio_out])[0]

def local_conditioning(conditioning, start, end):
    from .runtime.direct_core import pixel_frames_for_video_steps
    from comfy.ldm.minimax.model import FRAME_RESCALE
    f0, f1 = pixel_frames_for_video_steps(start) if start else 0, pixel_frames_for_video_steps(end)
    out = []
    for embedding, metadata in conditioning:
        md = dict(metadata); keys = []
        for original in md.get('minimax_keyframes', []):
            origin = float(original['resolved_frame_index'])
            video, audio = original.get('latent'), original.get('audio_latent')
            if video is not None:
                if video.ndim == 4: video = video.unsqueeze(2)
                for i in range(video.shape[2]):
                    pos = origin + (pixel_frames_for_video_steps(i) if i else 0)
                    if f0 <= pos < f1:
                        k = dict(original); k.pop('audio_latent', None)
                        k.update(resolved_frame_index=pos - f0, latent=video[:, :, i:i+1].clone()); keys.append(k)
            if audio is not None:
                a = max(0, math.ceil((f0 - origin) * FRAME_RESCALE)); b = min(audio.shape[-1], math.floor((f1 - origin) * FRAME_RESCALE))
                if b > a:
                    k = dict(original); k.pop('latent', None)
                    k.update(resolved_frame_index=origin + a / FRAME_RESCALE - f0, audio_latent=audio[..., a:b].clone()); keys.append(k)
        if 'minimax_keyframes' in md: md['minimax_keyframes'] = keys
        out.append([embedding, md])
    return out

class FixedNoise:
    def __init__(self, seed, video, audio): self.seed, self.video, self.audio = int(seed), video, audio
    def generate_noise(self, target):
        import comfy.nested_tensor
        return comfy.nested_tensor.NestedTensor((self.video.clone(), self.audio.clone()))

def refine(runner, model, conditioning, target, sampling, seed, settings):
    import comfy.nested_tensor
    from comfy_extras.nodes_custom_sampler import Noise_RandomNoise
    from .runtime.direct_core import pixel_frames_for_video_steps
    from .core.timeline import LATENT_TIMELINE_KEY, H3Timeline, audio_latent_boundary
    from .runtime.prefix_guard import restore_protected_prefix
    video, audio = list(target['samples'].unbind()); vm, am = list(target['noise_mask'].unbind())
    layout = plan(video, settings, model, conditioning)
    if layout['mode'] == 'FULL':
        sampled = runner.sample(model, conditioning, target, sampling, seed)
        return restore_protected_prefix(target, sampled)[0], layout
    branch = model.clone()
    previous = branch.model_options.get('model_function_wrapper')
    branch.set_model_unet_function_wrapper(SpatialForward(layout['tile'], layout['overlap'], previous))
    noise_video, noise_audio = list(Noise_RandomNoise(seed).generate_noise(target).unbind())
    timeline = target.get(LATENT_TIMELINE_KEY)
    origin = int((timeline or {}).get('start_frame', 0)); global_audio_start = audio_latent_boundary(origin)
    accumulator = torch.zeros(video.shape, device='cpu', dtype=torch.float32); weights = torch.zeros((1, 1, video.shape[2], 1, 1), device='cpu', dtype=torch.float32)
    for start, end in layout['windows']:
        import comfy.model_management as mm
        mm.throw_exception_if_processing_interrupted()
        f0 = pixel_frames_for_video_steps(start) if start else 0; f1 = pixel_frames_for_video_steps(end)
        a0, a1 = audio_latent_boundary(origin + f0) - global_audio_start, audio_latent_boundary(origin + f1) - global_audio_start
        sub = {'samples': comfy.nested_tensor.NestedTensor((video[:, :, start:end].clone(), audio[..., a0:a1].clone())),
               'noise_mask': comfy.nested_tensor.NestedTensor((vm[:, :, start:end].clone(), am[..., a0:a1].clone())),
               LATENT_TIMELINE_KEY: H3Timeline(origin + f0, origin + f1).as_dict()}
        cond = local_conditioning(conditioning, start, end)
        fixed = FixedNoise(seed, noise_video[:, :, start:end], noise_audio[..., a0:a1])
        sampled = runner.sample(branch, cond, sub, sampling, seed, noise_override=fixed)
        restored = restore_protected_prefix(sub, sampled)[0]
        part = list(restored['samples'].unbind())[0].detach().cpu()
        weight = torch.minimum(torch.arange(1, end-start+1), torch.arange(end-start, 0, -1)).float().reshape(1,1,-1,1,1)
        accumulator[:, :, start:end] += part.float() * weight; weights[:, :, start:end] += weight
    if not bool((weights > 0).all()): raise RuntimeError('HQ temporal plan left uncovered tokens')
    output = dict(target, samples=comfy.nested_tensor.NestedTensor(((accumulator / weights).to(device=video.device, dtype=video.dtype), audio.clone())))
    return restore_protected_prefix(target, output)[0], layout
