"""Universal RefMod Studio: extraction, inspection, repacking and configuration."""
import math
from pathlib import Path


def _sources(kind, images, audio, reference_bundle, folder_refs=None):
    import torch
    visuals, sounds = [], []
    if reference_bundle is not None:
        if images is not None or audio is not None:
            raise ValueError('Use reference_bundle or direct images/audio, not both. Folder references may be combined with either.')
        if not isinstance(reference_bundle, dict):
            raise ValueError('Connect an H3_REFS source bundle.')
        from .audio_timeline import is_track
        from .video_timeline import is_track as is_video_track
        if any(is_track(value) or is_video_track(value) for group in ('videos', 'video_audios', 'audios')
               for value in reference_bundle.get(group, []) or []):
            raise ValueError('Follow scenes media is read scene by scene during generation. In Media, set it to '
                             'Reference clip / Clip to use it in RefMod Studio.')
        if kind in ('IMAGES', 'MIXED'):
            visuals.extend(('image', value) for value in reference_bundle.get('pictures', []))
        if kind in ('VIDEO', 'MIXED'):
            visuals.extend(('video', value) for value in reference_bundle.get('videos', []))
        if kind in ('AUDIO', 'MIXED'):
            sounds.extend(reference_bundle.get('audios', []))
            if kind == 'MIXED':
                sounds.extend(value for value in reference_bundle.get('video_audios', []) if value is not None)
    else:
        if images is not None and kind != 'AUDIO':
            batches = list(images) if isinstance(images, (list, tuple)) else (
                [images[i:i+1] for i in range(len(images))] if kind == 'IMAGES' else [images])
            visuals.extend(('image' if len(value) == 1 else 'video', value) for value in batches)
        if audio is not None and kind in ('AUDIO', 'MIXED'):
            sounds.extend(audio if isinstance(audio, list) else [audio])
    if folder_refs is not None and kind != 'AUDIO':
        visuals.extend(('image' if len(value) == 1 else 'video', value) for value in folder_refs)
    if not visuals and not sounds:
        raise ValueError('Enable at least one source of the selected kind, or connect media directly.')
    if len(visuals) + len(sounds) > 256:
        raise ValueError('Studio supports up to 256 source references per action.')
    for _, frames in visuals:
        if (not torch.is_tensor(frames) or frames.ndim != 4 or frames.shape[-1] not in (3, 4)
                or min(frames.shape[:3]) < 1 or not frames.is_floating_point() or not torch.isfinite(frames).all()):
            raise ValueError('Visual sources must be finite IMAGE [frames,H,W,3].')
    return visuals, sounds


def create(name, kind, mode, video_vae=None, audio_vae=None, images=None, audio=None, mask=None,
           max_edge=768, max_frames=73, max_seconds=10.0, pool_size=16, latent_frames=7,
           max_total_tokens=32768, description='', reference_bundle=None, layout='INDEPENDENT',
           refinement_steps=0, background_retention=0.0, motion_only=False, multiplier=1,
           budget_policy='ERROR', resize_basis='LONG EDGE', subfolder='longforge', overwrite=False,
           save_layout='BUNDLE', concept_type='generic', preset='manual', folder_refs=None, mask_list=None,
           pool_width=0, **unused):
    import torch
    import comfy.model_management as mm
    from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE
    from .refmod_runtime import core, common
    from .refmod_runtime.nodes import _mask_latent, _resize_mask
    from .refmod_runtime.audio import make_audio_mod
    from .refmod_controls import integer, unit
    from .refmod_files import mod_outputs, publish
    from . import refmods
    if not isinstance(name, str) or not refmods.ALIAS.fullmatch(name) or name.upper() in {
            'CON', 'PRN', 'AUX', 'NUL', *(f'COM{i}' for i in range(1,10)), *(f'LPT{i}' for i in range(1,10))}:
        raise ValueError('RefMod name: 1–64 letters, numbers, _ or -; no reserved Windows names.')
    if kind not in ('IMAGES', 'VIDEO', 'AUDIO', 'MIXED') or mode not in ('FULL', 'COMPRESSED'):
        raise ValueError('Unknown RefMod source kind or mode.')
    if layout not in ('INDEPENDENT', 'STACK', 'MERGE') or resize_basis not in ('LONG EDGE', 'SHORT EDGE'):
        raise ValueError('Unknown RefMod layout or resolution basis.')
    integer(refinement_steps, 'Refinement steps', 0, 2000)
    integer(multiplier, 'Multiplier', 1, 10)
    integer(max_total_tokens, 'Extraction token budget', 0, 2147483647)
    integer(max_frames, 'Source frame cap', 1, 2147483647)
    integer(latent_frames, 'Latent frame cap', 1, 2147483647)
    if type(overwrite) is not bool or type(motion_only) is not bool:
        raise ValueError('Overwrite and motion-only must be on or off.')
    background_retention = unit(background_retention, 'Background retention')
    if budget_policy not in ('ERROR', 'TRUNCATE'):
        raise ValueError('Budget policy must be ERROR or TRUNCATE.')
    if type(max_seconds) not in (int,float) or not math.isfinite(max_seconds) or not 0.025 <= max_seconds <= 600:
        raise ValueError('Audio duration must be 0.025–600 seconds.')
    if not 32 <= max_edge <= 2048 or max_edge % 32 or pool_size < 2 or pool_size % 2:
        raise ValueError('Use a 32-pixel resolution grid and an even pool size.')
    pool_width = pool_width or pool_size
    if pool_width < 2 or pool_width % 2:
        raise ValueError('Pool width must be even, or 0 to follow pool size.')
    notes = []
    if preset == 'identity_encode':
        mode, max_edge, refinement_steps, motion_only = 'FULL', 1024, 0, False
        layout = 'STACK' if layout == 'MERGE' else layout
    elif preset == 'style_experimental':
        mode, pool_size, pool_width, refinement_steps, motion_only = 'COMPRESSED', 8, 8, 150, False
        layout = 'STACK' if layout == 'MERGE' else layout
    elif preset == 'motion_sequence':
        mode, pool_size, pool_width, motion_only = 'COMPRESSED', 16, 16, False
        layout = 'STACK' if layout == 'MERGE' else layout
    elif preset != 'manual':
        raise ValueError('Unknown extraction preset.')
    if mode == 'FULL':
        if layout == 'MERGE':
            raise ValueError('MERGE requires COMPRESSED. Use STACK or INDEPENDENT with FULL.')
        if refinement_steps or motion_only:
            notes.append('FULL ignores refinement and motion-only.')
        refinement_steps, motion_only = 0, False
    visuals, sounds = _sources(kind, images, audio, reference_bundle, folder_refs)
    if visuals and (video_vae is None or not isinstance(getattr(video_vae, 'first_stage_model', None), MiniMaxH3VideoVAE)):
        raise ValueError('Visual extraction requires the MiniMax H3 video VAE.')
    if sounds and audio_vae is None:
        raise ValueError('Audio extraction requires the MiniMax H3 audio VAE.')
    if mask is not None and mask_list is not None:
        raise ValueError('Use mask or mask_list, not both.')
    masks = []
    if mask_list is not None:
        masks = list(mask_list)
    elif mask is not None:
        if mask.ndim == 2:
            masks = [mask.unsqueeze(0)]
        elif len(visuals) == 1:
            masks = [mask]
        else:
            masks = [mask[i:i+1] for i in range(len(mask))]
    if masks and len(masks) not in (1, len(visuals)):
        raise ValueError('Use one mask for every source, or one mask per visual reference.')
    canvas, grid, encoded, candidates = None, None, [], []
    for i, (source_kind, frames) in enumerate(visuals):
        mm.throw_exception_if_processing_interrupted()
        frames = frames[..., :3]
        original_count = len(frames)
        source_mask = masks[0 if len(masks) == 1 else i] if masks else None
        if source_mask is not None:
            if (not torch.is_tensor(source_mask) or source_mask.ndim not in (2,3)
                    or not torch.isfinite(source_mask).all()):
                raise ValueError('Masks must be finite [H,W] or [frames,H,W].')
            source_mask = source_mask.unsqueeze(0) if source_mask.ndim == 2 else source_mask
            if len(source_mask) not in (1, original_count):
                raise ValueError('Mask count must be 1 or match the source frames.')
        if source_kind == 'video':
            count = common.snap_to_causal_grid(min(original_count, max_frames))
            indices = torch.linspace(0, original_count-1, count).round().long()
            frames = frames[indices]
            if source_mask is not None and len(source_mask) > 1:
                source_mask = source_mask[indices]
        if motion_only and len(frames) > 1:
            frames = (frames[1:] - frames[:-1]).abs()
            peak = frames.max()
            if peak > 1e-6:
                frames = frames / peak
            if source_mask is not None and len(source_mask) > 1:
                source_mask = source_mask[1:]
            count = common.snap_to_causal_grid(len(frames))
            indices = torch.linspace(0, len(frames)-1, count).round().long()
            frames = frames[indices]
            if source_mask is not None and len(source_mask) > 1:
                source_mask = source_mask[indices]
        h, w = frames.shape[1:3]
        if resize_basis == 'LONG EDGE':
            cap = max(32, round(max_edge * min(h,w)/max(h,w)/32)*32)
        else:
            cap = max_edge
        if mode == 'FULL' and layout == 'STACK' and canvas is None:
            scale = min(1.0, cap/min(h,w))
            canvas = (max(32,round(w*scale/32)*32), max(32,round(h*scale/32)*32))
        frames = common.resize_ref(frames, cap, canvas)
        frames = common.ensure_min_size(frames)
        # Estimate retained tokens before the expensive encode. Independent
        # refs keep their own aspect; stack/merge use the first source's grid.
        lh, lw = frames.shape[1]//16, frames.shape[2]//16
        lt = 1 if len(frames) == 1 else 2 + 5*((len(frames)-5)//17)
        if mode == 'COMPRESSED':
            source_grid = core.aspect_grid(min(pool_size, lh), min(pool_width, lw), lh/lw)
            if grid is None:
                grid = source_grid
            gh, gw = source_grid if layout == 'INDEPENDENT' else grid
            ct = min(lt, latent_frames)
        else:
            gh, gw, ct = lh, lw, lt
        estimated = ct*(gh//2)*(gw//2)*multiplier
        if budget_policy == 'ERROR' and max_total_tokens and estimated > max_total_tokens:
            raise ValueError(f'Extraction needs about {estimated} tokens for source {i+1}; budget is {max_total_tokens}. Nothing was saved.')
        z = video_vae.encode(frames).detach().cpu()
        refmods._shape('image' if z.shape[2] == 1 else 'video', list(z.shape))
        if source_mask is not None:
            # STACK cover-crops images to a common canvas. Apply the same
            # geometry to masks so they still cover the selected subject.
            mask_pixels = _resize_mask(source_mask.float(), *frames.shape[1:3],
                                      crop='center' if canvas is not None else 'disabled')
            z = _mask_latent(z, mask_pixels, background_retention, seed_key=f'{name}:{i}')
        # Only joint MERGE refinement needs all full-resolution source latents.
        # Independent/stacked compressed members must release each source here.
        if layout == 'MERGE':
            encoded.append(z)
        small = core.pool_latent(z, min(z.shape[2],latent_frames), gh, gw) if mode == 'COMPRESSED' else z
        if mode == 'COMPRESSED' and layout != 'MERGE' and refinement_steps:
            small = core.optimize_latent(small, z, steps=refinement_steps, progress_every=100)
        candidates.append(small)
    if layout == 'MERGE' and candidates:
        gh, gw = grid
        ct = max(value.shape[2] for value in candidates)
        start = torch.stack([core.pool_latent(value, ct, gh, gw) for value in candidates]).mean(0)
        candidates = [core.optimize_latent_multi(start, encoded, steps=refinement_steps, progress_every=100)]
    elif layout == 'STACK' and candidates:
        candidates = [torch.cat(candidates, dim=2)]
    mods = []
    for i, value in enumerate(candidates):
        if multiplier > 1:
            value = value.repeat(1,1,multiplier,1,1)
        label = name if len(candidates) == 1 and not sounds else f'{name}_visual_{i+1}'
        mods.append((core.H3RefMod(label, 'image' if value.shape[2] == 1 else 'video', value,
            mode='encode' if mode == 'FULL' else 'training', source=kind.lower(),
            pool='x'.join(map(str,value.shape[2:])), optimize_steps=refinement_steps,
            description=str(description)[:4000], concept_type=concept_type,
            tags=[layout.lower()] + (['motion_only'] if motion_only else [])), 1.0))
    for i, sound in enumerate(sounds):
        mm.throw_exception_if_processing_interrupted()
        mods.append((make_audio_mod(audio_vae, sound,
            name if not mods and len(sounds) == 1 else f'{name}_audio_{i+1}', max_seconds=max_seconds,
            max_tokens=max_total_tokens, budget_policy=budget_policy.lower(),
            description=str(description)[:4000], concept_type=concept_type), 1.0))
    total = sum(mod.token_count for mod,_ in mods)
    if max_total_tokens and total > max_total_tokens:
        if budget_policy == 'ERROR':
            raise ValueError(f'Encoded references need {total} tokens, exceeding the budget. Nothing was saved.')
        remaining, fitted = max_total_tokens, []
        for mod, strength in mods:
            if remaining < (2 if mod.kind == 'audio' else (mod.latent_h//2)*(mod.latent_w//2)):
                notes.append(f'TRUNCATE dropped {mod.name}.')
                continue
            value = mod.latent[..., :remaining//2] if mod.kind == 'audio' else core.fit_token_budget(mod.latent, remaining, mod.name)
            if value.shape != mod.latent.shape:
                notes.append(f'TRUNCATE shortened {mod.name}.')
            mod.latent = value.contiguous().clone()
            mod.latent_t = value.shape[-1] if mod.kind == 'audio' else value.shape[2]
            fitted.append((mod, strength))
            remaining -= mod.token_count
        mods = fitted
    if not mods:
        raise ValueError('No references remain under the chosen budget.')
    outputs = mod_outputs(mods, name, subfolder, save_layout)
    saved = publish(outputs, overwrite=overwrite)
    results = [refmods.inspect_file(key_for_path(path), checksum=True) for path in saved]
    result = dict(results[0], saved_files=[item['file'] for item in results], notes=notes)
    result['tokens'] = sum(item['tokens'] for item in results)
    return result


def key_for_path(path):
    from .refmods import roots
    path = Path(path).resolve()
    for index, root in enumerate(roots()):
        root = root.resolve()
        if path.is_relative_to(root):
            return (('models','output')[index] if index < 2 else f'root{index}') + ':' + path.relative_to(root).as_posix()
    raise ValueError('RefMod output is outside the registered libraries.')


def run(operation='CREATE', selected_refmods=None, mods=None, preview='off', preview_index=0,
        preview_strength=0.5, visual_preview='first_frame', advanced_settings='{}',
        save_curve_preset=False, **kwargs):
    import json
    import torch
    from .refmod_controls import controls
    from .refmod_runtime import nodes, core, bundle
    from .refmod_runtime.debug_grid import render_debug_grid, pil_to_tensor
    from . import refmods
    image = torch.zeros(1,64,64,3)
    sound = {'waveform':torch.zeros(1,2,1), 'sample_rate':32000}
    settings = controls(selected_refmods.get('advanced_settings', '{}') if selected_refmods else advanced_settings)
    if operation == 'CREATE':
        result = create(**kwargs)
        selected = []
        for key in result['saved_files']:
            path = str(refmods.resolve(key).with_suffix(''))
            metadata = core.read_refmod_meta(path)
            selected.extend(bundle.load_bundle(path) if metadata.get('kind') == 'bundle' else [(core.H3RefMod.load(path),1.0)])
        return result['file'], json.dumps(result, ensure_ascii=False, indent=2), selected, image, sound
    if operation == 'CURVE GRAPH':
        preset_name = kwargs.get('name', '')
        if save_curve_preset and (not isinstance(preset_name, str) or not refmods.ALIAS.fullmatch(preset_name) or preset_name.upper() in {
                'CON', 'PRN', 'AUX', 'NUL', *(f'COM{i}' for i in range(1,10)), *(f'LPT{i}' for i in range(1,10))}):
            raise ValueError('Curve preset name: 1–64 letters, numbers, _ or -; no reserved Windows names.')
        spec = (settings['curve_direction'], settings['curve_shape'], settings['curve_value'])
        graph = render_debug_grid(spec, preset_name)
        path = nodes._save_graph_preset(preset_name, spec, graph) if save_curve_preset else ''
        return path, json.dumps({'curve':spec, 'saved_preset':path},indent=2), [], pil_to_tensor(graph), sound
    if mods is not None and selected_refmods is not None:
        raise ValueError('Connect selected_refmods or mods, not both.')
    if mods is None:
        prepared = refmods.plan(selected_refmods or {}, {}, 0, 'REF2VA')
        mods = refmods.load_mods(prepared)
    if not mods:
        raise ValueError('Enable RefMod Library and select files, or connect an advanced loader.')
    if operation == 'INSPECT':
        from .refmod_controls import integer
        integer(preview_index, 'Preview index', 0, 20479)
        vae = None
        if preview != 'off':
            if preview_index >= len(mods):
                raise ValueError('Preview index is outside the selected references.')
            vae = kwargs.get('audio_vae' if mods[preview_index][0].kind == 'audio' else 'video_vae')
        report, image, sound, refmap = nodes.LongForgeH3RefModInspect().inspect(mods,preview_index,preview,preview_strength,vae,visual_preview)
        return '', report + '\n\n' + refmap, mods, image, sound
    if operation == 'FIX CONFIG':
        from .refmod_files import fix_config
        fix_config(mods, {'retention':settings['retention'],
            'curve':[settings['curve_direction'],settings['curve_shape'],settings['curve_value']],
            'step_curve':[settings['step_direction'],settings['step_shape'],settings['step_value']]})
        return '', 'Saved settings in selected members. Latents and other members were preserved.', mods, image, sound
    if operation == 'REPACK':
        from .refmod_files import mod_outputs, publish
        paths = publish(mod_outputs(mods,kwargs['name'],kwargs.get('subfolder','longforge'),kwargs.get('save_layout','BUNDLE')),kwargs.get('overwrite',False))
        # Runtime objects must point at the newly published files. FIX CONFIG
        # uses their path, bundle index and checksum for transactional writes.
        reloaded = []
        for path in paths:
            stem = str(Path(path).with_suffix(''))
            metadata = core.read_refmod_meta(stem)
            reloaded.extend(bundle.load_bundle(stem) if metadata.get('kind') == 'bundle'
                            else [(core.H3RefMod.load(stem), 1.0)])
        unique, seen = [], set()
        for mod, _ in mods:
            if id(mod) not in seen:
                seen.add(id(mod)); unique.append(id(mod))
        if len(reloaded) != len(unique):
            raise ValueError('Published RefMod member count differs from the selected references.')
        by_object = dict(zip(unique, (mod for mod, _ in reloaded)))
        published_mods = [(by_object[id(mod)], strength) for mod, strength in mods]
        return key_for_path(paths[0]), json.dumps({'saved_files':[key_for_path(path) for path in paths]},indent=2),published_mods,image,sound
    raise ValueError('Unknown Studio operation.')
