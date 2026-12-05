"""Direct calls to native Comfy nodes; no expanded graph."""


def values(result):
    return result.result if hasattr(result, 'result') else result


class NativeRunner:
    def condition(self, clip, video_vae, audio_vae, prompt, video, media, use_references):
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo, MiniMaxH3ReferenceToVideo
        from .references import compile_references, prepare_media, reference_slots
        import re
        media = media or {}
        refmod_plan = media.get('_refmods') or {}
        # Literal <Picture/Video/Audio N> labels follow the numbering Check mapping showed.
        # When a Follow source has ended (or a policy removed a source), ordinary and
        # saved-RefMod labels are renumbered here in one pass, before RefMod labels are
        # protected, so an old ordinary label never turns into a saved RefMod.
        remap = dict(media.get('_marker_remap') or {})
        if refmod_plan.get('entries') and use_references and video['pipeline'] == 'REF2VA':
            from .refmods import mapping as refmod_mapping
            current = reference_slots(prepare_media(media))
            now = {kind: sum(m.startswith('<' + label + ' ') for m in current.values())
                   for kind, label in [('image', 'Picture'), ('video', 'Video'), ('audio', 'Audio')]}
            planned = media.get('_ordinal_counts') or now
            for old, new in zip(refmod_mapping(refmod_plan, planned), refmod_mapping(refmod_plan, now)):
                remap[old['marker']] = new['marker']
        if remap:
            prompt = re.sub(r'<(Picture|Video|Audio)\s+(\d+)>', lambda m: remap.get(f'<{m[1]} {m[2]}>', m[0]), prompt)
            media = {key: value for key, value in media.items() if key != '_marker_remap'}
        if refmod_plan:
            from .refmods import prepare_prompt
            prompt = prepare_prompt(prompt, refmod_plan)
            if refmod_plan.get('controls', {}).get('append_description'):
                notes = []
                seen = set()
                for entry in refmod_plan.get('entries', []):
                    description = str(entry.get('metadata', {}).get('description', '')).strip()
                    if description and entry['origin_alias'] not in seen:
                        seen.add(entry['origin_alias'])
                        notes.append(f'{{refmod:{entry["origin_alias"]}}}: {description}')
                if notes:
                    prompt += '\nReference notes:\n' + '\n'.join(notes)
        blocks = []
        protected_markers = {}
        if refmod_plan.get('entries'):
            from .refmods import Session, ClipView, mapping
            session = media.get('_refmod_session') or Session()
            items, blocks = session.prepare(refmod_plan, video_vae)
            clip = ClipView(clip, items, refmod_plan)
            slots = reference_slots(prepare_media(media)) if use_references else {}
            counts = {kind:sum(m.startswith('<'+label+' ') for m in slots.values())
                      for kind,label in [('image','Picture'),('video','Video'),('audio','Audio')]}
            # Ordinary FIRST SCENE/follow-audio remapping must not strip the
            # current scene's independently numbered saved-reference labels.
            for i, entry in enumerate(mapping(refmod_plan,counts)):
                token = f'\u0001LONGFORGE_REFMOD_{i}\u0002'
                if entry['marker'] in prompt:
                    prompt = prompt.replace(entry['marker'],token)
                    protected_markers[token] = entry['marker']
        kwargs = dict(clip=clip, vae=video_vae, prompt=prompt, width=video['width'], height=video['height'], length=video['frames'])
        if video['pipeline'] == 'REF2VA':
            kwargs['audio_vae'] = audio_vae
            kwargs['ref_image_size'] = video['ref_image_size']
            if use_references:
                media = prepare_media(media)
                kwargs['prompt'], refs = compile_references(prompt, media)
                kwargs.update(refs)
            else:
                # Keep scene prose but do not emit ordinal references with absent slots.
                kwargs['prompt'], _ = compile_references(prompt, media, emit_markers=False)
            for token, marker in protected_markers.items():
                kwargs['prompt'] = kwargs['prompt'].replace(token,marker)
            conditioning, target = values(MiniMaxH3ReferenceToVideo.execute(**kwargs))
            if blocks:
                from .refmods import attach
                conditioning = attach(conditioning, blocks)
            if media.get('_continuation_frame') is not None:
                from comfy_extras.nodes_minimax_h3 import MiniMaxH3AddGuide
                conditioning = values(MiniMaxH3AddGuide.execute(
                    positive=conditioning, latent=target, vae=video_vae,
                    image=media['_continuation_frame'],
                    frame_idx=int(video['_effective_overlap_frames']) - 1))[0]
            return conditioning, target
        if media:
            kwargs['prompt'], _ = compile_references(prompt, media, emit_markers=False)
        if media.get('_continuation_frame') is not None:
            kwargs['first_frame'] = media['_continuation_frame']
        elif not video.get('_has_source', False) and media.get('first_frame') is not None:
            kwargs['first_frame'] = media['first_frame']
        use_last = video.get('last_frame_usage', 'LAST SCENE') == 'EVERY SCENE' or video.get('_is_last_scene', True)
        if use_last and media.get('last_frame') is not None:
            kwargs['last_frame'] = media['last_frame']
        conditioning, target = values(MiniMaxH3ImageToVideo.execute(**kwargs))
        if media.get('_continuation_frame') is not None:
            moved = []
            for embedding, metadata in conditioning:
                keys = [dict(k, resolved_frame_index=int(video['_effective_overlap_frames']) - 1)
                        if k.get('resolved_frame_index') == 0 else dict(k)
                        for k in metadata.get('minimax_keyframes', [])]
                moved.append([embedding, dict(metadata, minimax_keyframes=keys)])
            conditioning = moved
        return conditioning, target

    def sample(self, model, conditioning, target, settings, seed, noise_override=None):
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3SigmaShift
        from comfy_extras.nodes_custom_sampler import BasicScheduler, KSamplerSelect, RandomNoise, BasicGuider, CFGGuider, SamplerCustomAdvanced
        shifted = values(MiniMaxH3SigmaShift.execute(model, settings['shift_video'], settings['shift_audio']))[0]
        sigmas = values(BasicScheduler.execute(shifted, settings['scheduler'], settings['steps'], settings['denoise']))[0]
        sampler = values(KSamplerSelect.execute(settings['sampler']))[0]
        noise = noise_override or values(RandomNoise.execute(seed))[0]
        if settings['cfg'] == 1.0:
            guider = values(BasicGuider.execute(shifted, conditioning))[0]
        else:
            import nodes
            negative = nodes.ConditioningZeroOut().zero_out(conditioning)[0]
            guider = values(CFGGuider.execute(shifted, conditioning, negative, settings['cfg']))[0]
        return values(SamplerCustomAdvanced.execute(noise, guider, sampler, sigmas, target))[0]
