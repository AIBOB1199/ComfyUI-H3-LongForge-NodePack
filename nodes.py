from __future__ import annotations
import json
import math
import os
from comfy_api.latest import io, ui
from . import engine, storage, hq, film_upscale
from .core.audio_transition import normalize_settings

JOB = io.Custom('LONGFORGE_JOB')
VIDEO = io.Custom('LONGFORGE_VIDEO_SETTINGS')
SAMPLING = io.Custom('LONGFORGE_SAMPLING')
MEDIA = io.Custom('LONGFORGE_MEDIA')
REFMODS = io.Custom('LONGFORGE_REFMODS')
HQ = io.Custom('LONGFORGE_HQ_SETTINGS')
SOURCE = io.Custom('LONGFORGE_SOURCE_VIDEO')
EXPORT = io.Custom('LONGFORGE_EXPORT_SETTINGS')
RTX = io.Custom('LONGFORGE_RTX_SETTINGS')
CATEGORY = 'LongForge Unified'
DEFAULT_STORY = [
    {'name': 'Scene 1', 'prompt': 'VIDEO: A wooden boat moves slowly across a quiet lake at sunrise. One continuous tracking shot.\nSOUND: Gentle water and distant birds.\nMUSIC: N/A'},
    {'name': 'Scene 2', 'prompt': 'VIDEO: The same boat continues past reeds along the shore. Maintain the camera movement and morning light.\nSOUND: Continue water and birds seamlessly.\nMUSIC: N/A'},
]
ACTIONS = ['GENERATE NEXT', 'GENERATE BEFORE', 'REGENERATE LAST', 'REGENERATE SELECTED', 'VARY SELECTED', 'REPLACE SELECTED', 'HQ SELECTED', 'HQ SAVED FILM', 'PREVIEW SELECTED', 'EXPORT FILM', 'SEAM LAB', 'IMPORT VIDEO', 'BRIDGE', 'RETAKE MOMENT']


class Project(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id='LongForgeProject', display_name='LongForge • Project & Scenes', category=CATEGORY,
            inputs=[io.String.Input('project_name', display_name='Project name', default='LongFilm'),
                    io.Combo.Input('action', display_name='Action', options=ACTIONS, default='GENERATE NEXT',
                                   tooltip='GENERATE NEXT continues the film forwards. GENERATE BEFORE makes the Before cards in front of Scene 1, '
                                           'nearest first (Before 1, then Before 2). SELECTED actions use the selected card, a Before card too; '
                                           'REPLACE SELECTED works on numbered scenes only. BRIDGE inserts a new fragment between '
                                           'the selected saved scene and a later saved scene. Any intervening scenes are replaced; '
                                           'the earlier film stays in Saved chains. Write a separate Bridge prompt, then export manually.'),
                    io.Combo.Input('run_mode', display_name='Scenes per run', options=['ONE SCENE', 'ALL PENDING'], default='ONE SCENE',
                                   tooltip='ONE SCENE generates one next scene per Run. ALL PENDING generates all remaining scenes in order, saving each one. '
                                           'With GENERATE BEFORE: ONE SCENE makes the nearest unsaved Before card, ALL PENDING every pending one, from Scene 1 backwards. '
                                           'BRIDGE always generates one connecting scene.'),
                    io.String.Input('scene_data', default=json.dumps(DEFAULT_STORY), multiline=True),
                    io.Int.Input('selected_scene', default=1, min=1, max=1000000),
                    io.Int.Input('run_stamp', default=0, min=0, max=2147483647),
                    io.Boolean.Input('export_when_done', default=False, display_name='Export when done', optional=True,
                        tooltip='After all scene cards are saved, export with the current Export settings. ALL PENDING '
                                'also resumes an interrupted matching batch, including REGENERATE / VARY. '
                                'REPLACE SELECTED also supports export after one replacement in a fully saved film. '
                                'A failed scene prevents export. A durable run report is saved in the project. '
                                'GENERATE BEFORE has its own resumable queue and exports the whole saved film when all Before cards are saved. '
                                'GENERATE NEXT and REGENERATE LAST still act on numbered scenes when a Before card is selected. '
                                'BRIDGE requires a separate EXPORT FILM run.'),
                    io.String.Input('before_data', default='[]', multiline=True, optional=True, advanced=True,
                                    tooltip='Before scene cards, nearest first: Before 1 is right before Scene 1, Before 2 before Before 1. Filled by the scene editor.'),
                    io.Int.Input('before_scene', default=0, min=0, max=1000000, optional=True, advanced=True,
                                 tooltip='Selected Before card for SELECTED actions; 0 = a numbered scene is selected.'),
                    io.String.Input('bridge_data', default='{}', multiline=True, optional=True, advanced=True,
                                    tooltip='Bridge panel request with a saved-head revision, right scene number and prompt. '
                                            'Select the left numbered scene in Scene Studio. Bridge uses PROTECTED edges '
                                            'and the configured overlap, with duration aligned to the shared audio grid. '
                                            'Use EXPORT FILM after the bridge is saved.'),
                    io.String.Input('retake_data', default='{}', multiline=True, optional=True, advanced=True,
                                    tooltip='Choose RETAKE MOMENT, open the saved scene preview, then use Generate retake in the Retake panel.')],
            outputs=[JOB.Output('job')], not_idempotent=True,
            description='One scene editor. Generate next continues the saved head automatically; export uses the same graph.')

    @classmethod
    def execute(cls, project_name, action, run_mode, scene_data, selected_scene=1, run_stamp=0, export_when_done=False,
                before_data='[]', before_scene=0, bridge_data='{}', retake_data='{}'):
        if action not in ACTIONS or run_mode not in ['ONE SCENE', 'ALL PENDING']:
            raise ValueError('Unknown project action')
        try:
            story = json.loads(scene_data)
        except (TypeError, ValueError):
            raise ValueError('Invalid scene editor data. Restore the workflow or reopen the project.') from None
        if not isinstance(story, list):
            raise ValueError('Scene data must be a list')
        for i, item in enumerate(story):
            if not isinstance(item, dict) or not isinstance(item.get('prompt'), str):
                raise ValueError(f'Invalid scene {i+1}')
            item.setdefault('name', f'Scene {i+1}')
        return io.NodeOutput(engine.make_job(project_name, action, run_mode, story, selected_scene, export_when_done,
                                             before_story=before_data, before_scene=int(before_scene or 0),
                                             bridge_data=bridge_data, retake_data=retake_data))


class PromptAssistant(io.ComfyNode):
    """Optional scene draft writer; a normal film Run takes the empty fast path."""

    @classmethod
    def define_schema(cls):
        from .assistant import model_choices, projection_choices
        return io.Schema(node_id='LongForgePromptAssistant', display_name='LongForge • Prompt Assistant', category=CATEGORY,
            inputs=[io.Clip.Input('text_model', optional=True, lazy=True,
                                  tooltip='Generation-capable model supported by ComfyUI TextGenerate, for example Gemma 4. H3 conditioning CLIP is not a text generator.'),
                    io.String.Input('request', default='{}', multiline=True, advanced=True,
                                    tooltip='Temporary scene request filled by Generate draft in Project & Scenes.'),
                    io.Int.Input('max_length', display_name='Max output tokens', default=1600, min=256, max=4096),
                    io.Float.Input('temperature', display_name='Creativity', default=0.45, min=0.01, max=1.5, step=0.05),
                    io.Combo.Input('backend', options=['NATIVE','LOCAL','TRANSFORMERS','GGUF','OLLAMA','SERVER'], default='NATIVE'),
                    io.Combo.Input('local_model', display_name='Local model · models/llm', options=model_choices(), default='SELECT MODEL'),
                    io.Combo.Input('mmproj', display_name='GGUF vision projection', options=projection_choices(), default='NONE'),
                    io.String.Input('server_url', display_name='Server base URL', default='http://127.0.0.1:11434',
                                    tooltip='Ollama defaults to local port 11434. SERVER defaults to http://127.0.0.1:8080/v1. '
                                            'Other base URLs must be approved in LONGFORGE_LLM_OLLAMA_URLS or LONGFORGE_LLM_SERVER_URLS '
                                            'on the ComfyUI host. Remote URLs require public HTTPS. Redirects are disabled.'),
                    io.String.Input('server_model', display_name='Server model name', default=''),
                    io.Boolean.Input('vision', display_name='Let assistant see pictures', default=False),
                    io.Int.Input('max_images', display_name='Image budget', default=8, min=1, max=12),
                    io.Int.Input('tail_frames', display_name='Continuity frames', default=4, min=0, max=4,
                                 tooltip='With Vision and Include continuity frames: inspect up to this many tail frames of the preceding saved scene, '
                                         'or the first kept frames of the following saved scene for Before. 0 disables these frames.'),
                    io.Int.Input('shots', display_name='Shots · 0 = follow brief', default=0, min=0, max=8),
                    io.String.Input('shot_briefs', display_name='Shot ideas · one per line', default='', multiline=True),
                    io.Vae.Input('video_vae', optional=True, lazy=True),
                    io.Combo.Input('instruction_mode',display_name='Writing instructions',options=['BUILTIN','CUSTOM','CUSTOM + BUILTIN'],default='BUILTIN',optional=True),
                    io.String.Input('custom_instructions',display_name='Custom instructions',default='',multiline=True,optional=True),
                    io.Boolean.Input('context_story',display_name='Include adjacent prompt',default=True,optional=True,
                                     tooltip='Use the preceding scene prompt for an ordinary draft; for Before, use the following saved scene or planned card. Bridge prompts are manual.'),
                    io.Boolean.Input('context_references',display_name='Include reference pictures',default=True,optional=True),
                    io.Boolean.Input('context_tail',display_name='Include continuity frames',default=True,optional=True),
                    io.Boolean.Input('unload_after_draft', display_name='Unload assistant after writing', default=True, optional=True,
                                     tooltip='NATIVE: release the assistant text model after the complete draft or film plan, including retries.')],
            outputs=[io.String.Output('draft')], is_output_node=True, not_idempotent=True,
            description='Optional prompt writer: ComfyUI text model, local GGUF/Transformers, Ollama or compatible API. Results require Apply.')

    @classmethod
    def check_lazy_status(cls, request='{}', text_model=None, **kwargs):
        try:
            data = json.loads(request)
            if not isinstance(data, dict) or data.get('request_id') is None:
                return []
        except (TypeError, ValueError):
            return []
        need = ['text_model'] if data.get('kind') != 'context_preview' and kwargs.get('backend', 'NATIVE') == 'NATIVE' and text_model is None else []
        if kwargs.get('vision') and (kwargs.get('context_references', True) or kwargs.get('context_tail', True)) and 'video_vae' in kwargs and kwargs.get('video_vae') is None: need.append('video_vae')
        return need

    @classmethod
    def execute(cls, request='{}', max_length=1600, temperature=0.45, text_model=None, backend='NATIVE',
                local_model='SELECT MODEL', mmproj='NONE', server_url='http://127.0.0.1:11434', server_model='',
                vision=False, max_images=8, tail_frames=4, shots=0, shot_briefs='', video_vae=None, instruction_mode='BUILTIN',custom_instructions='',
                context_story=True,context_references=True,context_tail=True, unload_after_draft=True):
        try:
            data = json.loads(request)
            active = isinstance(data, dict) and data.get('request_id') is not None
        except (TypeError, ValueError):
            active = False
        if not active:
            return io.NodeOutput('', ui={'longforge_draft': []})
        if backend == 'LOCAL': backend='GGUF' if str(local_model).lower().endswith('.gguf') else 'TRANSFORMERS'
        if backend not in ('NATIVE','TRANSFORMERS','GGUF','OLLAMA','SERVER') or type(vision) is not bool:
            raise ValueError('Invalid assistant backend or vision setting')
        if not 1 <= max_images <= 12 or not 0 <= tail_frames <= 4 or not 0 <= shots <= 8:
            raise ValueError('Invalid assistant image/shot limits')
        data['shot_briefs'] = str(shot_briefs)[:4000]
        assistant_settings = dict(backend=backend, local_model=local_model, mmproj=mmproj,
            server_url=server_url, server_model=server_model, vision=vision, max_images=max_images, tail_frames=tail_frames,
            shots=shots, text_model=text_model, max_length=max_length, temperature=temperature,
            instruction_mode=instruction_mode,custom_instructions=custom_instructions,context_story=context_story,context_references=context_references,context_tail=context_tail)
        from .assistant_policy import validate
        validate(assistant_settings)
        if data.get('kind')=='context_preview':
            from .assistant import prepare_draft_context,image_url
            context,system,user,images,labels=prepare_draft_context(json.dumps(data),assistant_settings,video_vae)
            return io.NodeOutput('',ui={'longforge_context':[dict(request_id=context['request_id'],project_node_id=str(context.get('project_node_id','')),scene_index=context['scene_index'],system=system,user=user,labels=labels,images=[image_url(i) for i in images],audio_inspected=False,backend=backend,instruction_mode=instruction_mode)]})
        from .assistant import native_model_session
        with native_model_session(text_model if backend == 'NATIVE' and unload_after_draft else None):
            return cls._write_request(data, assistant_settings, video_vae)

    @classmethod
    def _write_request(cls, data, assistant_settings, video_vae):
        if data.get('kind') == 'film_plan':
            from .film_planner import generate
            draft, context = generate(json.dumps(data), assistant_settings, video_vae)
            return io.NodeOutput('', ui={'longforge_film_plan':[{
                'draft':draft, 'request_id':context['request_id'],
                'project_node_id':str(context.get('project_node_id','')), 'review':context['review'],
            }]})
        from .assistant import generate
        draft, context = generate(json.dumps(data), assistant_settings, video_vae)
        return io.NodeOutput(draft if context['review']['valid'] else '', ui={'longforge_draft': [{
            'draft': draft, 'request_id': context['request_id'],
            'project_node_id': str(context.get('project_node_id', '')),
            'scene_index': context['scene_index'],
            'review': context['review'],
        }]})


class VideoSettings(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id='LongForgeVideoSettings', display_name='LongForge • Video & Continuity', category=CATEGORY,
            inputs=[io.Combo.Input('pipeline', display_name='Pipeline', options=['FL2VA', 'REF2VA'], default='FL2VA'),
                    io.Int.Input('width', display_name='Width', default=736, min=32, max=16384, step=32),
                    io.Int.Input('height', display_name='Height', default=416, min=32, max=16384, step=32),
                    io.Int.Input('frames', display_name='Scene frames', default=158, min=5, max=1000000, step=17, tooltip='Exact H3 grid: 5 + 17*k. No trained-duration cap is imposed.'),
                    io.Int.Input('overlap_frames', display_name='Overlap · frames', default=22, min=5, max=999996, step=17,
                                 tooltip='Used exactly in MANUAL mode. 22F is recommended. 5F is the phase-safe minimum but has a higher risk of visible motion or generated-audio resets at scene joins. '
                                         'Before scenes use the same overlap at their end: the first frames of the scene after them. '
                                         'BRIDGE always uses this value for its left edge, including AUTO; the right edge uses the saved right-scene overlap.'),
                    io.Combo.Input('continuity_mode', display_name='Continuity mode',
                                   options=['MANUAL', 'AUTO BALANCED', 'AUTO SAFE'], default='MANUAL',
                                   tooltip='MANUAL uses Overlap exactly. AUTO BALANCED chooses 5/22/39F from the preceding native AV tail. AUTO SAFE chooses 22/39/56F when the scene length allows it. Every result stays on the H3 temporal grid. '
                                           'For a Before scene, AUTO looks at the beginning of the scene after it. BRIDGE uses the explicit Overlap value instead of AUTO.'),
                    io.Combo.Input('audio_continuity', display_name='Audio continuity', optional=True,
                                   options=['OFF', 'HARD', 'SOFT'], default='HARD',
                                   tooltip='HARD preserves the whole copied audio overlap with exact prefix protection. SOFT regenerates only its last 100/200 ms with a gradual native H3 mask. OFF leaves audio open. Evaluate SOFT on generated sound before publishing. '
                                           'Before scenes apply the same rule to the copied audio at their end; SOFT regenerates its first 100/200 ms there.'),
                    io.Int.Input('audio_history_frames', display_name='Extra audio history · frames', default=0, min=0, max=1000000, step=3, advanced=True, tooltip='0 = off. Extra audio context immediately before the protected overlap; it is not repeated in the film. Must fit before the overlap inside the previous scene. Multiples of 3 preserve the audio grid. Not used by Before scenes or BRIDGE.'),
                    io.Combo.Input('reference_policy', display_name='Reference policy', options=['FIRST SCENE', 'EVERY SCENE'], default='FIRST SCENE',
                                   tooltip='FIRST SCENE: only Scene 1 receives the references; later scenes and Before scenes take the look from the overlap. '
                                           'EVERY SCENE: every scene, Before scenes included, receives them.'),
                    io.Combo.Input('ref_image_size', display_name='Reference image size', options=['match', 'max'], default='match'),
                    io.Combo.Input('last_frame_usage', display_name='Last frame applies to', options=['LAST SCENE', 'EVERY SCENE'], default='LAST SCENE',
                                   tooltip='FL2VA only. first_frame anchors Scene 1. last_frame anchors the last scene currently listed, or every scene. '
                                           'Before scenes use neither image: their ending is the beginning of the scene after them.'),
                    io.Int.Input('audio_soft_steps', display_name='Soft audio · latent tokens', optional=True,
                                 default=4, min=4, max=8, step=4, advanced=True,
                                 tooltip='SOFT only: 4 = 100 ms, 8 = 200 ms at 40 Hz. These are audio latent tokens, not sampler steps. The soft tail is inside the copied overlap '
                                         '(for a Before scene, at the start of its hidden ending).'),
                    io.Combo.Input('duration_mode', display_name='Duration measures', options=['WINDOW FRAMES', 'NEW SECONDS'], default='WINDOW FRAMES',
                                   tooltip='WINDOW FRAMES includes hidden context; NEW SECONDS requests the visible new part. BRIDGE may round the final window again to preserve the saved right-side audio phase.'),
                    io.Float.Input('new_seconds', display_name='New visible seconds', default=5.0, min=0.1, max=3600, step=0.1),
                    io.Combo.Input('continuation_method', display_name='Continuation method', options=['PROTECTED', 'GUIDE', 'LAST FRAME'], default='PROTECTED', tooltip='PROTECTED freezes the copied head. GUIDE regenerates hidden video context using native latent guidance; HARD also guides audio. Both carry appearance and lighting. LAST FRAME supplies one final decoded image; HARD/SOFT/OFF audio rules stay active. Overlap controls hidden audio context. '
                                    'Before scenes mirror this at their end: the copied beginning of the scene after them is frozen (PROTECTED), guided (GUIDE), '
                                    'or only its first picture is given as the last one (LAST FRAME). BRIDGE always protects both video ends, regardless of this setting.'),
                    io.Boolean.Input('geiru_drop', display_name='Geiru Drop · 17 frames', optional=True, default=False,
                                     tooltip='For forward PROTECTED joins. Start the continuation 17 frames earlier in the previous scene. '
                                             'The active film uses the shorter scene; its original take stays in Saved chains.'),
                    io.Boolean.Input('sound_release', display_name='Sound Release', optional=True, default=False,
                                     tooltip='With Geiru Drop and HARD, carry audio from the discarded tail past the join, '
                                             'then gradually release the last 300 ms or less. The original overlap stays fully protected.')],
            outputs=[VIDEO.Output('video_settings')],
            accept_all_inputs=True,
            description='Use size/duration shortcuts or enter manual values. No 1 MP area cap. Continuing requires matching source geometry.')

    @classmethod
    def execute(cls, **kwargs):
        if kwargs.get('continuity_mode', 'MANUAL') not in ['MANUAL', 'AUTO BALANCED', 'AUTO SAFE']:
            raise ValueError('Unknown continuity mode')
        for key in ['width', 'height']:
            if kwargs[key] < 32 or kwargs[key] % 32:
                raise ValueError(f'{key} must be a positive multiple of 32')
        for key in ['frames', 'overlap_frames']:
            if kwargs[key] < 5 or (kwargs[key]-5) % 17:
                raise ValueError(f'{key} must follow H3 temporal grid 5 + 17*k')
        from .core.duration import duration_plan
        duration_plan(kwargs)
        if kwargs.get('continuation_method', 'PROTECTED') not in ('PROTECTED', 'GUIDE', 'LAST FRAME'):
            raise ValueError('Unknown continuation method')
        return io.NodeOutput(normalize_settings(kwargs))


class SamplingSettings(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        import comfy.samplers
        return io.Schema(node_id='LongForgeSampling', display_name='LongForge • Sampling', category=CATEGORY,
            inputs=[io.Int.Input('steps', display_name='Steps', default=20, min=1, max=10000),
                    io.Combo.Input('sampler', display_name='Sampler', options=list(comfy.samplers.SAMPLER_NAMES), default='euler'),
                    io.Combo.Input('scheduler', display_name='Scheduler', options=list(comfy.samplers.SCHEDULER_NAMES), default='simple'),
                    io.Float.Input('denoise', display_name='Denoise', default=1, min=0.01, max=1, step=0.01),
                    io.Float.Input('cfg', display_name='CFG', default=1, min=0, max=100, step=0.1),
                    io.Int.Input('seed', display_name='Seed', default=201, min=0, max=0xffffffffffffffff, control_after_generate=False),
                    io.Boolean.Input('increment_seed', display_name='Increment seed per scene', default=True,
                                     tooltip='On: each new scene uses the previous saved scene seed + 1, so the Seed widget only '
                                             'sets the first scene. Off: every new scene uses the Seed widget. '
                                             'Before scenes count backwards: the seed of the scene after them - 1. '
                                             'Bridge uses the Seed widget directly, so changing it tries another bridge.'),
                    io.Float.Input('shift_video', display_name='Video shift', default=12, min=0.01, max=100, step=0.01),
                    io.Float.Input('shift_audio', display_name='Audio shift', default=3, min=0.01, max=100, step=0.01)],
            outputs=[SAMPLING.Output('sampling')])

    @classmethod
    def execute(cls, **kwargs):
        if type(kwargs.get('increment_seed')) is not bool:
            raise ValueError('increment_seed must be true/false. Reload the workflow to repair legacy widget values.')
        from .refmod_controls import integer
        for key, low, high in [('steps',1,10000),('seed',0,0xffffffffffffffff)]:
            if key in kwargs:
                integer(kwargs[key], key, low, high)
        for key,low,high in [('denoise',.01,1),('cfg',0,100),('shift_video',.01,100),('shift_audio',.01,100)]:
            if key in kwargs:
                value=kwargs[key]
                if type(value) not in (int,float) or not math.isfinite(value) or not low <= value <= high:
                    raise ValueError(f'{key} must be finite and between {low} and {high}')
        return io.NodeOutput(dict(kwargs))


class NativeCache(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id='LongForgeH3NativeCache',
            display_name='LongForge • H3 Adaptive Native Cache',
            category=CATEGORY,
            inputs=[
                io.Model.Input('model'),
                io.Combo.Input(
                    'profile',
                    display_name='Adaptive cache profile',
                    options=['AUTO', 'QUALITY', 'VOICE', 'ACTION', 'BALANCED', 'FAST', 'PREVIEW', 'DRAFT10', 'CUSTOM'],
                    default='BALANCED',
                    tooltip=(
                        'OUTPUT mode only. AUTO calibrates on the current scene, selects a manual profile, verifies real cached-output error and backs off automatically. '
                        'QUALITY is most conservative. VOICE tightens audio. ACTION keeps audio safe on motion. '
                        'BALANCED is the recommended starting point. FAST allows more reuse. PREVIEW is a faster draft. '
                        'DRAFT10 targets about ten reused steps on a 20-step native path. CUSTOM exposes the advanced '
                        'widgets. Native H3 schedules only (normally 20/25 steps). Cache requires the connected '
                        '07 · Turbo LoRA loader to be bypassed (Ctrl+B), regardless of filename or strength. '
                        'If its bypass state cannot be confirmed, cache stays disabled. Short schedules and CFG other '
                        'than 1 also bypass automatically.'
                    ),
                ),
                io.Boolean.Input(
                    'console_report',
                    display_name='Console report',
                    default=True,
                    advanced=True,
                    tooltip='Print the selected cache method\'s reuse decisions and counters. OUTPUT also reports estimated potential forward time avoided.',
                ),
                io.Float.Input(
                    'video_threshold',
                    display_name='CUSTOM video threshold',
                    default=0.075, min=0.0, max=1.0, step=0.005,
                    advanced=True,
                    tooltip='Used only when profile is CUSTOM. Sampled relative-delta limit for video.',
                ),
                io.Float.Input(
                    'audio_threshold',
                    display_name='CUSTOM audio threshold',
                    default=0.050, min=0.0, max=1.0, step=0.005,
                    advanced=True,
                    tooltip='Used only when profile is CUSTOM. Sampled relative-delta limit for audio (audio can veto video).',
                ),
                io.Int.Input(
                    'max_consecutive',
                    display_name='CUSTOM max consecutive skips',
                    default=1, min=0, max=8, step=1,
                    advanced=True,
                    tooltip='Used only when profile is CUSTOM. 0 disables reuse. Higher is faster and riskier.',
                ),
                io.Float.Input(
                    'start_percent',
                    display_name='CUSTOM window start',
                    default=0.15, min=0.0, max=1.0, step=0.01,
                    advanced=True,
                    tooltip='Used only when profile is CUSTOM. Start of the cache window as a fraction of the sigma schedule.',
                ),
                io.Float.Input(
                    'end_percent',
                    display_name='CUSTOM window end',
                    default=0.84, min=0.0, max=1.0, step=0.01,
                    advanced=True,
                    tooltip='Used only when profile is CUSTOM. End of the cache window as a fraction of the sigma schedule.',
                ),
                io.Int.Input(
                    'warmup',
                    display_name='CUSTOM warmup steps',
                    default=3, min=0, max=8, step=1,
                    advanced=True,
                    tooltip='Used only when profile is CUSTOM. First N steps always run full. 0 allows reuse as soon as the window opens.',
                ),
                io.Float.Input(
                    'video_budget',
                    display_name='CUSTOM video budget',
                    default=0.075, min=0.0, max=1.0, step=0.005,
                    advanced=True,
                    tooltip='Used only when profile is CUSTOM. Accumulated video drift allowed across consecutive skips. Raise this if max skips never complete.',
                ),
                io.Float.Input(
                    'audio_budget',
                    display_name='CUSTOM audio budget',
                    default=0.050, min=0.0, max=1.0, step=0.005,
                    advanced=True,
                    tooltip='Used only when profile is CUSTOM. Accumulated audio drift allowed across consecutive skips. Independent from the audio threshold.',
                ),
                # Append controls: old workflows serialize the preceding widgets positionally.
                io.Combo.Input('cache_method', options=['OUTPUT', 'BLOCK', 'OFF'], default='OUTPUT',
                    display_name='Cache method', optional=True,
                    tooltip='OUTPUT preserves the 7.0 adaptive cache. BLOCK is an experimental first-block residual cache adapted from T8. OFF passes the model through. Use only one cache node per branch.'),
                io.Float.Input('block_threshold', default=0.12, min=0.0, max=1.0, step=0.01,
                    display_name='BLOCK threshold', optional=True,
                    tooltip='Manual residual-difference threshold. Higher values permit more reuse and may change the result.'),
                io.Float.Input('block_start_percent', default=0.08, min=0.0, max=1.0, step=0.01,
                    display_name='BLOCK window start', optional=True,
                    tooltip='Sampling progress before which BLOCK stays in warmup; must be less than window end.'),
                io.Float.Input('block_end_percent', default=0.95, min=0.0, max=1.0, step=0.01,
                    display_name='BLOCK window end', optional=True,
                    tooltip='Sampling progress after which BLOCK stops reusing residuals.'),
                io.Int.Input('block_max_consecutive', default=2, min=0, max=10, step=1,
                    display_name='BLOCK max consecutive reuses', optional=True,
                    tooltip='Maximum cached forwards before a full refresh. 0 disables BLOCK reuse.'),
                io.Combo.Input('block_cache_device', options=['cpu', 'gpu'], default='cpu',
                    display_name='BLOCK cache storage', optional=True,
                    tooltip='cpu saves VRAM but copies residuals across devices. gpu retains residuals on the compute device. Compare on your GPU.'),
                io.Boolean.Input('allow_veda', default=False, optional=True,
                    display_name='BLOCK + VEDA (experimental)',
                    tooltip='Explicitly allow two approximations together in BLOCK mode. Disabled by default; GPU quality and speed are not validated. OUTPUT continues to bypass with VEDA.'),
                io.Int.Input('block_metric_stride', default=8, min=1, max=32, step=1,
                    display_name='BLOCK metric stride', optional=True,
                    tooltip='Sample every Nth row and channel for the stability metric. 1 checks all values; 8 checks about 1/64. Higher values reduce metric work but can miss changes.'),
            ],
            outputs=[io.Model.Output('model')],
            description=(
                'One node, two cache methods. OUTPUT is the unchanged 7.0 adaptive method. '
                'BLOCK recomputes the first DiT block and may reuse the target audio/video residual of later blocks. '
                'BLOCK is experimental, requires LongForge Render preflight, CFG 1 and Euler/RES multistep; '
                'VEDA requires its explicit BLOCK-only option. Never stack cache nodes. '
                'OUTPUT is an adaptive low-memory cache for native MiniMax H3 generation. Video and audio are gated '
                'independently; local/accumulated changes control reuse and sudden input spikes trigger '
                'a forced full-compute cooldown. AUTO adds periodic full verification and automatic backoff; '
                'all named profiles remain manual. PREVIEW is draft-only. LongForge preflight permits OUTPUT '
                'only when 07 · Turbo LoRA is bypassed on the connected generation model path. An active '
                'loader, missing workflow or ambiguous state disables cache regardless of filename or steps. '
                'Place all accelerating LoRAs in the designated Turbo loader.'
            ),
        )

    @classmethod
    def execute(cls, model, profile='BALANCED', console_report=True,
                video_threshold=0.075, audio_threshold=0.050, max_consecutive=1,
                start_percent=0.15, end_percent=0.84, warmup=3,
                video_budget=0.075, audio_budget=0.050,
                cache_method='OUTPUT', block_profile='MANUAL', block_threshold=0.12,
                block_start_percent=0.08, block_end_percent=0.95, block_max_consecutive=2,
                block_cache_device='cpu', allow_veda=False, block_metric_stride=8):
        from .cache import apply
        custom = None
        if profile == 'CUSTOM':
            custom = {
                'video_threshold': video_threshold,
                'audio_threshold': audio_threshold,
                'max_consecutive': max_consecutive,
                'start': start_percent,
                'end': end_percent,
                'warmup': warmup,
                'video_budget': video_budget,
                'audio_budget': audio_budget,
            }
        return io.NodeOutput(apply(model, profile, console_report, custom=custom,
            method=cache_method, block_profile=block_profile, allow_veda=allow_veda,
            block_custom=dict(threshold=block_threshold, start=block_start_percent, end=block_end_percent,
                              max_consecutive=block_max_consecutive, cache_device=block_cache_device,
                              metric_stride=block_metric_stride)))


class HQFinish(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        import comfy.samplers
        return io.Schema(node_id='LongForgeHQFinish', display_name='LongForge • HQ Finish (optional)', category=CATEGORY,
            inputs=[io.Combo.Input('mode', display_name='Scene HQ mode', options=['OFF', 'UPSCALE', 'UPSCALE + REFINE'], default='OFF',
                                   tooltip='OFF keeps native scene latents. UPSCALE adds learned 3D latent upscale. UPSCALE + REFINE runs H3 refinement afterward. Refine audio controls sampling; delivered audio always stays unchanged.'),
                    io.Combo.Input('model_name', display_name='3D upscaler model', options=hq.model_choices(), default=hq.MODEL_PLACEHOLDER),
                    io.Float.Input('scale', display_name='Output scale · exact size 0 × 0', default=2.0, min=1.0, max=4.0, step=0.05,
                                   tooltip='Used only when Exact width, Exact height and Target MP are all 0.'),
                    io.Int.Input('target_width', display_name='Exact width · 0 = use MP/scale', default=0, min=0, max=16384, step=32, advanced=True,
                                 tooltip='Set both exact dimensions or leave both at 0.'),
                    io.Int.Input('target_height', display_name='Exact height · 0 = use MP/scale', default=0, min=0, max=16384, step=32, advanced=True,
                                 tooltip='Set both exact dimensions or leave both at 0.'),
                    io.Combo.Input('precision', display_name='Upscaler compute type', options=['fp16', 'bf16', 'fp32'], default='fp16',
                                   tooltip='fp16 is the normal choice on RTX cards. bf16 can be more numerically stable when supported; fp32 uses much more VRAM.'),
                    io.Boolean.Input('temporal_chunking', display_name='Low-VRAM temporal chunks', default=True,
                                     tooltip='Recommended for long scenes. Upscales short temporal slabs with whole-scene normalization: the same result as off, with lower VRAM.'),
                    io.Int.Input('refine_steps', display_name='Native refine passes', default=5, min=1, max=10000, advanced=True,
                                 tooltip='Actual second-pass samples. With strength 0.25, 5 passes use the final tail of a 20-step native trajectory.'),
                    io.Float.Input('refine_denoise', display_name='Native refine strength', default=0.25, min=0.01, max=1.0, step=0.01, advanced=True,
                                   tooltip='Lower values preserve the upscaled scene. 0.20–0.35 is the normal detail-refinement range.'),
                    io.Combo.Input('refine_sampler', display_name='Refine sampler', options=list(comfy.samplers.SAMPLER_NAMES), default='euler', advanced=True),
                    io.Combo.Input('refine_scheduler', display_name='Refine scheduler', options=list(comfy.samplers.SCHEDULER_NAMES), default='simple', advanced=True),
                    io.Float.Input('refine_cfg', display_name='Refine CFG', default=1.0, min=0.0, max=100.0, step=0.1, advanced=True),
                    io.Combo.Input('refine_memory', display_name='Refine memory mode', options=['FULL','AUTO','TILED'], default='FULL'),
                    io.Int.Input('tile_size', display_name='Tile size · pixels', default=768, min=512, max=4096, step=32, advanced=True),
                    io.Int.Input('refine_chunk_tokens', display_name='Temporal chunk · tokens', default=22, min=12, max=202, step=5, advanced=True),
                    io.Int.Input('memory_budget_mb', display_name='Memory budget · MB, 0 = auto', default=0, min=0, max=1000000, advanced=True),
                    io.Boolean.Input('reencode_endpoints', display_name='Encode original endpoints in HQ', default=False),
                    io.Float.Input('target_megapixels', display_name='Target megapixels · 0 = off', default=0.0, min=0.0, max=16.0, step=0.1, advanced=True, optional=True,
                                   tooltip='Workflow-style sizing (1 MP = 1024x1024 px, source aspect, aligned to 32). Used when Exact width/height are 0; overrides Scale.'),
                    io.Combo.Input('refine_audio', display_name='Refine audio handling', options=['FROZEN', 'JOINT'], default='FROZEN', advanced=True, optional=True,
                                   tooltip='FROZEN: audio is clean and untouched during refine. JOINT: workflow style - audio is re-noised and sampled with the video, then discarded; the base audio is kept.'),
                    *film_upscale.inputs(io)],
            outputs=[HQ.Output('hq_settings')],
            description='Optional per-scene delivery branch. Continuation uses the untouched native AV latent. Refine uses the separate clean refiner-model input; delivered audio remains the base audio in both FROZEN and JOINT modes. After export optionally enlarges the assembled film with the built-in sandpies H3 Video Upsampler.')

    @classmethod
    def execute(cls, **kwargs):
        return io.NodeOutput(dict(kwargs))


class MediaLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id='LongForgeMediaLoader', display_name='LongForge • Media Loader', category=CATEGORY,
            inputs=[io.String.Input('media_state', default='[]', multiline=False)],
            outputs=[io.Custom('H3_REFS').Output('references')],
            description='Add image, video and audio references in one panel. Audio and video can use a fixed reference clip or follow the film scene by scene in REF2VA.')

    @classmethod
    def fingerprint_inputs(cls, media_state='[]'):
        from .media_loader import fingerprint
        return fingerprint(media_state)

    @classmethod
    def execute(cls, media_state='[]'):
        from .media_loader import load_bundle
        return io.NodeOutput(load_bundle(media_state))


class References(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        inputs = [io.Image.Input('first_frame', optional=True), io.Image.Input('last_frame', optional=True)]
        for group, prefix, typ, count in [('ref_images', 'ref_image_', io.Image, 9), ('ref_videos', 'ref_video_', io.Image, 3),
                                          ('ref_video_audios', 'ref_video_audio_', io.Audio, 3), ('ref_audios', 'ref_audio_', io.Audio, 3)]:
            inputs.append(io.Autogrow.Input(group, optional=True, template=io.Autogrow.TemplatePrefix(
                input=typ.Input(prefix.rstrip('_')), prefix=prefix, min=0, max=count)))
        inputs.append(io.String.Input('aliases', default='', multiline=True,
                                     tooltip='Optional: hero=image1 lets you use {hero} in a prompt. Without aliases, use <Picture 1>, <Video 1>, <Audio 1>.'))
        inputs.append(io.Boolean.Input('use_reference_audio', default=True, display_name='Reference audio',
            tooltip='Enable or disable standalone reference audio and video soundtracks. Does not disable generated audio or overlap continuity.'))
        inputs.append(io.Custom('H3_REFS').Input('reference_bundle', optional=True,
            tooltip='Connect LongForge Media Loader or a compatible H3_REFS loader. Individual ports override the same bundle slot.'))
        return io.Schema(node_id='LongForgeReferences', display_name='LongForge • References (optional)', category=CATEGORY,
                         inputs=inputs, outputs=[MEDIA.Output('media')],
                         description='FL2VA first/last frame. REF2VA native media ports; optional {name} aliases. An empty bank is valid.')

    @classmethod
    def execute(cls, **kwargs):
        from .references import prepare_media
        # Pipeline and reference policy are known only by the consuming renderer.
        media = prepare_media(kwargs, validate_audio=False)
        counts = {key: len(media.get(key) or {}) for key in ('ref_images', 'ref_videos', 'ref_video_audios', 'ref_audios')}
        return io.NodeOutput(media, ui={'longforge_media': [dict(counts, audio_enabled=media['use_reference_audio'])]})


class RefMods(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id='LongForgeRefMods', display_name='LongForge • RefMod Library (optional)', category=CATEGORY,
            inputs=[io.Boolean.Input('enabled', default=False, display_name='Enable RefMods'),
                    io.String.Input('library_state', default='[]', multiline=True),
                    io.Combo.Input('policy', display_name='Default scene policy', options=['EVERY SCENE', 'FIRST SCENE'], default='EVERY SCENE'),
                    io.Int.Input('max_total_tokens', display_name='Saved reference budget · tokens', default=32768, min=0, max=1048576,
                                 tooltip='Budget for saved RefMod tokens only. 0 disables this cap. Ordinary references and generation tokens are additional.'),
                    io.Float.Input('reference_fps', display_name='Reference playback · FPS', default=24.0, min=1.0, max=120.0, step=0.1,
                                   tooltip='Playback timing of reconstructed video references. Pooled/stacked refs do not recover original timing.'),
                    io.String.Input('advanced_settings', default='{}', multiline=True, advanced=True)],
            outputs=[REFMODS.Output('refmods')],
            description='Optional native REF2VA saved references. Select defaults here; individual scenes can inherit, disable or replace them. Disabled by default. No additional custom pack required.')

    @classmethod
    def execute(cls, **kwargs):
        from .refmods import settings
        return io.NodeOutput(settings(**kwargs))


class RefModCreate(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        from .refmod_runtime.core import CONCEPT_TYPES
        return io.Schema(node_id='LongForgeRefModCreate', display_name='LongForge • RefMod Studio', category=CATEGORY,
            inputs=[io.Boolean.Input('enabled', default=False, display_name='Run Studio action'),
                    io.String.Input('name', default='reference_01'),
                    io.Combo.Input('kind', options=['IMAGES','VIDEO','AUDIO','MIXED'], default='IMAGES'),
                    io.Combo.Input('mode', options=['FULL','COMPRESSED'], default='FULL',
                        tooltip='FULL stores the VAE encode. COMPRESSED pools/refines latents; no model training.'),
                    io.Int.Input('max_edge', default=768, min=32, max=2048, step=32),
                    io.Int.Input('max_frames', default=73, min=1, max=2147483647),
                    io.Float.Input('max_seconds', default=10.0, min=0.025, max=600.0, step=0.1),
                    io.Int.Input('pool_size', default=16, min=2, max=128, step=2),
                    io.Int.Input('latent_frames', default=7, min=1, max=2147483647),
                    io.Int.Input('max_total_tokens', default=32768, min=0, max=2147483647, tooltip='0 disables this cap.'),
                    io.String.Input('description', default='', multiline=True),
                    io.Vae.Input('video_vae', optional=True, lazy=True),
                    io.Vae.Input('audio_vae', optional=True, lazy=True),
                    io.Image.Input('images', optional=True, lazy=True, tooltip='Individual stills in IMAGES; a video batch in VIDEO/MIXED.'),
                    io.Audio.Input('audio', optional=True, lazy=True),
                    io.Mask.Input('mask', optional=True, lazy=True, tooltip='White keeps detail, black blurs background; per-frame masks supported.'),
                    io.Custom('H3_REFS').Input('reference_bundle', optional=True, lazy=True),
                    io.Combo.Input('operation', options=['CREATE','INSPECT','REPACK','FIX CONFIG','CURVE GRAPH'], default='CREATE'),
                    io.Combo.Input('layout', options=['INDEPENDENT','STACK','MERGE'], default='INDEPENDENT'),
                    io.Int.Input('refinement_steps', default=0, min=0, max=2000, step=50),
                    io.Float.Input('background_retention', default=0.0, min=0.0, max=1.0, step=0.05),
                    io.Boolean.Input('motion_only', default=False),
                    io.Int.Input('multiplier', default=1, min=1, max=10),
                    io.Combo.Input('budget_policy', options=['ERROR','TRUNCATE'], default='ERROR'),
                    io.Combo.Input('resize_basis', options=['LONG EDGE','SHORT EDGE'], default='LONG EDGE'),
                    io.String.Input('subfolder', default='longforge'),
                    io.Boolean.Input('overwrite', default=False),
                    io.Combo.Input('save_layout', options=['BUNDLE','SEPARATE FILES'], default='BUNDLE'),
                    io.Combo.Input('concept_type', options=list(CONCEPT_TYPES), default='generic'),
                    io.Combo.Input('preset', options=['manual','identity_encode','style_experimental','motion_sequence'], default='manual'),
                    io.Int.Input('pool_width', default=0, min=0, max=128, step=2, tooltip='0 follows pool_size.'),
                    io.Custom('H3_REF_LIST').Input('folder_refs', optional=True, lazy=True),
                    io.Custom('H3_MASK_LIST').Input('mask_list', optional=True, lazy=True),
                    REFMODS.Input('selected_refmods', optional=True, lazy=True),
                    io.Custom('H3_REF_MODS').Input('mods', optional=True, lazy=True),
                    io.Combo.Input('preview', options=['off','stored','compare_strength'], default='off'),
                    io.Int.Input('preview_index', default=0, min=0, max=20479),
                    io.Float.Input('preview_strength', default=0.5, min=0.0, max=1.0),
                    io.Combo.Input('visual_preview', options=['first_frame','full_video'], default='first_frame'),
                    io.String.Input('advanced_settings', default='{}', multiline=True, advanced=True),
                    io.Boolean.Input('save_curve_preset', default=False)],
            outputs=[io.String.Output('library_file'), io.String.Output('report'),
                     io.Custom('H3_REF_MODS').Output('mods'), io.Image.Output('image_preview'), io.Audio.Output('audio_preview')],
            is_output_node=True, not_idempotent=True,
            description='One Studio for extraction, previews, repacking, saved settings and curve graphs. Off by default; only the selected action loads its inputs. Saved latents are not re-encoded.')

    @classmethod
    def check_lazy_status(cls, enabled=False, kind='IMAGES', operation='CREATE', preview='off', preview_index=0, **kwargs):
        if not enabled:
            return []
        if operation == 'CURVE GRAPH':
            return ['selected_refmods'] if 'selected_refmods' in kwargs and kwargs['selected_refmods'] is None else []
        if operation != 'CREATE':
            if 'mods' in kwargs and 'selected_refmods' in kwargs:
                raise ValueError('Connect selected_refmods or mods, not both.')
            source = 'mods' if 'mods' in kwargs else 'selected_refmods'
            if kwargs.get(source) is None:
                return [source]
            if operation != 'INSPECT' or preview == 'off':
                return []
            if source == 'mods':
                selected = kwargs[source]
                audio = bool(0 <= preview_index < len(selected) and selected[preview_index][0].kind == 'audio')
            else:
                from .refmods import plan
                selected = plan(kwargs[source], {}, 0, 'REF2VA')['entries']
                audio = bool(0 <= preview_index < len(selected) and selected[preview_index]['kind'] == 'audio')
            need = ['audio_vae' if audio else 'video_vae']
            return [key for key in need if kwargs.get(key) is None]
        if 'reference_bundle' in kwargs and any(key in kwargs for key in ('images', 'audio')):
            raise ValueError('Use reference_bundle or direct images/audio, not both. Folder references may be combined with either.')
        if kind == 'MIXED':
            source = 'reference_bundle' if 'reference_bundle' in kwargs else None
            if source and kwargs.get(source) is None:
                return [source]
            bundle = kwargs.get(source) or {}
            need = ['video_vae'] if bundle.get('pictures') or bundle.get('videos') or 'images' in kwargs or 'folder_refs' in kwargs else []
            if bundle.get('audios') or any(bundle.get('video_audios') or []) or 'audio' in kwargs:
                need.append('audio_vae')
            if source: need.append(source)
            else: need.extend(key for key in ('images','audio') if key in kwargs)
        else:
            source = 'reference_bundle' if 'reference_bundle' in kwargs else 'audio' if kind == 'AUDIO' else 'images' if 'images' in kwargs else 'folder_refs' if 'folder_refs' in kwargs else 'images'
            need = ['audio_vae' if kind == 'AUDIO' else 'video_vae', source]
        if kind != 'AUDIO':
            need.extend(key for key in ('folder_refs','mask','mask_list') if key in kwargs)
        return [key for key in dict.fromkeys(need) if kwargs.get(key) is None]

    @classmethod
    def execute(cls, enabled=False, **kwargs):
        if not enabled:
            import torch
            return io.NodeOutput('', 'Studio is off. No models or media were loaded.', [],
                torch.zeros(1,64,64,3), {'waveform':torch.zeros(1,2,1), 'sample_rate':32000})
        from .refmod_studio import run
        result = run(**kwargs)
        return io.NodeOutput(*result, ui={'text':[result[1]]})


class Render(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id='LongForgeRender', display_name='LongForge • Render & Export', category=CATEGORY,
            inputs=[JOB.Input('job'), VIDEO.Input('video_settings', lazy=True), SAMPLING.Input('sampling', lazy=True),
                    HQ.Input('hq_settings', optional=True, lazy=True),
                    io.Model.Input('model', lazy=True),
                    io.Model.Input('refiner_model', display_name='Clean refiner model', optional=True, lazy=True,
                                   tooltip='UPSCALE + REFINE only. Template branch: 06 Sage → 13a Refiner LoRA → 13b Refiner VEDA (both bypassed by default), separate from the generation LoRAs and Native Cache.'),
                    io.Clip.Input('clip', lazy=True),
                    io.Vae.Input('video_vae', lazy=True), io.Vae.Input('audio_vae', lazy=True),
                    MEDIA.Input('media', optional=True, lazy=True), io.Boolean.Input('preview_new_scene', default=True, display_name='Scene previews', tooltip='Decode a preview after saving each scene. Turn off to skip this extra decode, then use Preview scene on demand. Live Preview during sampling is a separate option.'),
                    io.Int.Input('export_crf', display_name='Export CRF', default=18, min=0, max=40),
                    io.Boolean.Input('repair_audio_seams', display_name='Repair audio clicks', default=True, advanced=True, tooltip='Detect isolated impulse candidates within 3 ms of the audio/video cut; smooth only a short neighboring patch without shifting samples. Broad generated-audio resets are reported but cannot be reconstructed during export.'),
                    io.Boolean.Input('repair_video_seams', display_name='Repair video seams', default=False, tooltip='When on, search a 1–3 frame rewind around the native overlap cut.'),
                    io.Boolean.Input('fade_film_edges', display_name='Fade film edges', default=True, tooltip='3 ms ramps at the start and end of the exported film. Does not change scene joins. With Before scenes the film starts with the earliest one.'),
                    io.Combo.Input('encoding_speed', display_name='Encode speed', options=['ultrafast','veryfast','fast','medium','slow'], default='medium'),
                    io.Combo.Input('metadata_mode', display_name='Video metadata', options=['RECOVERY', 'NONE'], default='RECOVERY',
                        tooltip='RECOVERY embeds saved prompts and workflow/model selections. NONE omits recovery data from newly written videos. --disable-metadata overrides this setting.'),
                    io.Boolean.Input('diagnostic_wavs', display_name='Diagnostic WAVs · export only', default=False, advanced=True,
                        tooltip='Saves two float32 WAVs beside the exported MP4: continuous H3 audio before seam repair and final PCM before AAC. Use only when investigating audible scene joins; no regeneration is needed.'),
                    io.String.Input('seam_request', default='{}', multiline=True, optional=True, advanced=True,
                                    tooltip='Temporary request from the Scene Studio Seam Lab panel.'),
                    REFMODS.Input('refmods', optional=True, lazy=True),
                    SOURCE.Input('source_video', optional=True, lazy=True),
                    EXPORT.Input('export_settings', optional=True, lazy=True),
                    io.Custom('INTERP_MODEL').Input('interpolation_model', optional=True, lazy=True)],
            outputs=[io.String.Output('file'), io.String.Output('report')], hidden=[io.Hidden.unique_id, io.Hidden.prompt, io.Hidden.extra_pnginfo],
            is_output_node=True, not_idempotent=True,
            description='Continue automatically; preview only the new scene. EXPORT FILM reads history explicitly. No latent wiring.')

    @classmethod
    def check_lazy_status(cls, job, **kwargs):
        if job['action'] == 'BRIDGE':
            if kwargs.get('video_settings') is None:
                return ['video_settings']
            from . import bridge
            bridge.prepare(job, normalize_settings(kwargs['video_settings']))
        if job['action'] in ('HQ SELECTED','HQ SAVED FILM'):
            hq_settings = kwargs.get('hq_settings')
            if hq_settings is None:
                return ['hq_settings']
            mode = str(hq_settings.get('mode','OFF')).upper()
            if mode not in ('UPSCALE','UPSCALE + REFINE'):
                raise ValueError('Choose UPSCALE or UPSCALE + REFINE in HQ Finish first.')
            need = ['video_vae','audio_vae'] if kwargs.get('preview_new_scene',True) or job['action']=='HQ SELECTED' or mode=='UPSCALE + REFINE' else []
            if mode == 'UPSCALE + REFINE':
                need += ['clip','refiner_model']
                if 'media' in kwargs: need += ['media']
            return [key for key in need if kwargs.get(key) is None]
        need = engine.required_models(job, kwargs.get('metadata_mode', 'RECOVERY'))
        if job['action'] == 'IMPORT VIDEO' and 'hq_settings' in kwargs: need += ['hq_settings']
        exporting = job['action'] == 'EXPORT FILM' or (job.get('export_when_done') and job['action'] in engine.GENERATE_ACTIONS)
        if exporting and 'hq_settings' in kwargs and 'hq_settings' not in need:
            need.append('hq_settings')
        if exporting and film_upscale.needs_clip(kwargs.get('hq_settings')) and 'clip' not in need:
            need.append('clip')
        if exporting and 'export_settings' in kwargs:
            need += ['export_settings']
            if (kwargs.get('export_settings') or {}).get('interpolation_factor', 1) > 1: need += ['interpolation_model']
        if exporting and job['action'] == 'GENERATE BEFORE' and not job['indices']:
            # Match the saved batch fingerprint on an export-only retry.
            need += ['video_settings', 'sampling']
            need += [key for key in ('hq_settings', 'refmods') if key in kwargs]
        if job['action'] not in ('EXPORT FILM', 'PREVIEW SELECTED', 'IMPORT VIDEO') and job['indices']:
            need += ['video_settings', 'sampling']
        if job['action'] not in ('EXPORT FILM', 'PREVIEW SELECTED', 'IMPORT VIDEO') and job['indices'] and 'hq_settings' in kwargs:
            need += ['hq_settings']
        hq_settings = kwargs.get('hq_settings')
        if (job['action'] not in ('EXPORT FILM', 'PREVIEW SELECTED', 'IMPORT VIDEO') and job['indices']
                and isinstance(hq_settings, dict)
                and str(hq_settings.get('mode', 'OFF')).upper() == 'UPSCALE + REFINE'):
            need += ['refiner_model']
        if job['action'] not in ('EXPORT FILM', 'PREVIEW SELECTED', 'IMPORT VIDEO') and job['indices'] and 'media' in kwargs:
            need += ['media']
        if job['action'] != 'IMPORT VIDEO' and job['indices'] and 'refmods' in kwargs:
            need += ['refmods']
        missing = [name for name in need if kwargs.get(name) is None]
        heavy = ('model', 'clip', 'refiner_model', 'media')
        if (job.get('export_when_done') and job['action'] in engine.GENERATE_ACTIONS and (job.get('run_mode') == 'ALL PENDING' or job['action'] == 'REPLACE SELECTED')
                and job['indices'] and any(name in heavy for name in missing)):
            # An export-only retry of a finished automatic batch must not load
            # the generation model. Its batch fingerprint needs the light
            # settings inputs first; the models follow only when sampling can happen.
            light = [name for name in missing if name not in heavy]
            if light:
                return light
            if cls._export_only_retry(job, kwargs):
                return ['clip'] if 'clip' in missing and film_upscale.needs_clip(hq_settings) else []
        return missing

    @classmethod
    def _export_only_retry(cls, job, values):
        from .run_report import export_only_retry
        hidden = getattr(cls, 'hidden', None)
        return export_only_retry(job, {'video': values.get('video_settings'), 'settings': values.get('sampling'),
                                       'hq_settings': values.get('hq_settings'), 'refmods': values.get('refmods'),
                                       'api_prompt': getattr(hidden, 'prompt', None),
                                       'render_node_id': getattr(hidden, 'unique_id', None)})

    @classmethod
    def execute(cls, job, video_settings, sampling, preview_new_scene, export_crf, repair_audio_seams, repair_video_seams,
                fade_film_edges=True, encoding_speed='medium', diagnostic_wavs=False,
                model=None, refiner_model=None, clip=None, video_vae=None, audio_vae=None, media=None,
                metadata_mode='RECOVERY', hq_settings=None, seam_request='{}', refmods=None,
                source_video=None, export_settings=None, interpolation_model=None):
        import sys
        server = sys.modules.get('server')
        instance = getattr(getattr(server, 'PromptServer', None), 'instance', None)
        # The current executor can interleave async prompts. Prefer its
        # context-local identity; older ComfyUI exposes last_prompt_id.
        prompt_id = None
        if instance is not None:
            try:
                from comfy_execution.utils import current_prompt_id
                prompt_id = current_prompt_id.get()
            except ImportError:
                prompt_id = getattr(instance, 'last_prompt_id', None)
        render_identity = {'project': job['name'], 'node': getattr(cls.hidden, 'unique_id', None),
                           'prompt_id': prompt_id}

        def notify(head, timing, path):
            if instance is not None:
                instance.send_sync('longforge.progress', dict(render_identity, head=head, timing=timing))

        def status(label, scene):
            if instance is not None:
                instance.send_sync('longforge.phase', dict(render_identity, label=label, scene=scene))

        status('Preparing render', None)
        exporting = job['action'] == 'EXPORT FILM' or (job.get('export_when_done') and job['action'] in engine.GENERATE_ACTIONS)
        plan = film_upscale.prepare(hq_settings, export_settings, clip) if exporting else None
        hq_settings = film_upscale.native(hq_settings)

        if (model is None and job.get('export_when_done') and job['action'] in engine.GENERATE_ACTIONS
                and (job.get('run_mode') == 'ALL PENDING' or job['action'] == 'REPLACE SELECTED') and job['indices']
                and not cls._export_only_retry(job, {'video_settings': video_settings, 'sampling': sampling,
                                                     'hq_settings': hq_settings, 'refmods': refmods})):
            raise ValueError('The unfinished automatic run changed after Run was queued, so the generation model '
                             'was not loaded. Run again. Nothing was generated or exported.')
        from . import recovery
        snapshot = None
        if recovery.enabled(metadata_mode) and (job['indices'] or job['action'] in ('HQ SELECTED','HQ SAVED FILM')):
            snapshot = recovery.capture(getattr(cls.hidden, 'prompt', None), getattr(cls.hidden, 'extra_pnginfo', None), getattr(cls.hidden, 'unique_id', None))
        result = engine.run(job, video_settings, sampling, model, clip, video_vae, audio_vae, media, preview_new_scene,
                            export_crf, repair_audio_seams, repair_video_seams, fade_edges=fade_film_edges,
                            encoding_speed=encoding_speed, notify=notify, status=status, graph_snapshot=snapshot, film_plan=plan,
                            metadata_mode=metadata_mode, hq_settings=hq_settings, refiner_model=refiner_model,
                            diagnostic_wavs=diagnostic_wavs,
                            seam_request=seam_request,
                            refmods=refmods, source_video=source_video, export_settings=export_settings, interpolation_model=interpolation_model,
                             api_prompt=getattr(cls.hidden, 'prompt', None),
                             api_workflow=(getattr(cls.hidden, 'extra_pnginfo', None) or {}).get('workflow'),
                            render_node_id=getattr(cls.hidden, 'unique_id', None))
        output_ui = {'text': [result['summary']], 'longforge': [dict(result, _lf_prompt_id=prompt_id)]}
        path = result['preview']
        if path and result.get('kind') in ('export','hq_scene'):
            from pathlib import Path
            ref = storage.media_reference(path)
            relative = Path(ref['file'])
            folder_type = io.FolderType.temp if ref['type'] == 'temp' else io.FolderType.output
            if Path(path).is_file():
                output_ui.update(ui.PreviewVideo([ui.SavedResult(relative.name, relative.parent.as_posix(), folder_type)]).as_dict())
        return io.NodeOutput(result.get('export_file') or path or '', json.dumps(result, ensure_ascii=False, indent=2), ui=output_ui)



class InterpolationLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        import folder_paths
        names = folder_paths.get_filename_list('frame_interpolation') if 'frame_interpolation' in folder_paths.folder_names_and_paths else []
        return io.Schema(node_id='LongForgeInterpolationLoader', display_name='LongForge • Interpolation Model (optional)', category=CATEGORY,
            inputs=[io.Combo.Input('model_name', options=['NONE'] + names, default='NONE')],
            outputs=[io.Custom('INTERP_MODEL').Output('interpolation_model')],
            description='Optional native RIFE/FILM model. NONE needs no weights. Loaded only when final export requests 2× or 4× interpolation.')
    @classmethod
    def execute(cls, model_name='NONE'):
        if model_name == 'NONE': return io.NodeOutput(None)
        try:
            from comfy_extras.nodes_frame_interpolation import FrameInterpolationModelLoader
        except ImportError as exc:
            raise ValueError('Frame interpolation requires a ComfyUI build with native RIFE/FILM support.') from exc
        return FrameInterpolationModelLoader.execute(model_name)

class SourceVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        from .video_source import choices
        return io.Schema(node_id='LongForgeSourceVideo', display_name='LongForge • Source Video (optional)', category=CATEGORY,
            inputs=[io.Boolean.Input('enabled', default=False),
                    io.Combo.Input('video_file', options=choices(), default='SELECT VIDEO'),
                    io.Combo.Input('fit', display_name='Canvas fit', options=['CONTAIN', 'CROP'], default='CONTAIN')],
            outputs=[SOURCE.Output('source_video')],
            description='Upload an ordinary video. In an empty project choose IMPORT VIDEO. It becomes Scene 1; continue with Scene 2. Native VAE encoding happens once, without diffusion sampling.')
    @classmethod
    def execute(cls, enabled=False, video_file='SELECT VIDEO', fit='CONTAIN'):
        if type(enabled) is not bool or fit not in ('CONTAIN', 'CROP'): raise ValueError('Invalid source settings')
        if enabled and video_file != 'SELECT VIDEO':
            from .video_source import probe
            probe(video_file)
        return io.NodeOutput(dict(enabled=enabled, video_file=video_file, fit=fit))

class RTXSettings(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id='LongForgeRTXSettings', display_name='LongForge • RTX Export',
            category=CATEGORY, description='Stream the selected original NVIDIA nodes during film export.',
            inputs=[
                io.Image.Input('upscale', optional=True, lazy=True, tooltip='Connect the original NVIDIA Super Resolution output.'),
                io.Image.Input('frames', optional=True, lazy=True, tooltip='Connect the original NVIDIA Frame Generation output.'),
                io.Image.Input('hdr', optional=True, lazy=True, tooltip='Connect the original NVIDIA HDR output.'),
                io.Boolean.Input('enable_upscale', default=False, display_name='Super Resolution', socketless=True),
                io.Boolean.Input('enable_frames', default=False, display_name='Frame Generation', socketless=True),
                io.Boolean.Input('enable_hdr', default=False, display_name='HDR', socketless=True),
                io.String.Input('config', default='{}', optional=True, advanced=True, socketless=True),
            ], outputs=[RTX.Output('rtx')])

    @classmethod
    def check_lazy_status(cls, **kwargs):
        return []  # These links describe the graph; never schedule a full-image dependency.

    @classmethod
    def execute(cls, enable_upscale=False, enable_frames=False, enable_hdr=False, config='{}', **_):
        from .export.rtx import config as snapshot
        return io.NodeOutput(snapshot(config, {'upscale':enable_upscale, 'frames':enable_frames, 'hdr':enable_hdr}))


class ExportSettings(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id='LongForgeExportSettings', display_name='LongForge • Export Settings', category=CATEGORY,
            inputs=[RTX.Input('rtx', optional=True, display_name='RTX export'),
                    io.Combo.Input('container', options=['MP4', 'MKV', 'WEBM'], default='MP4'),
                    io.Combo.Input('codec', options=['H264', 'HEVC', 'AV1', 'VP9'], default='H264'),
                    io.Combo.Input('encoder', options=['CPU', 'AUTO', 'NVENC', 'QSV', 'AMF'], default='CPU'),
                    io.Combo.Input('bit_depth', display_name='Bit depth', options=['8', '10'], default='8'),
                    io.Combo.Input('interpolation_factor', display_name='Frame interpolation ×', options=[1, 2, 4], default=1,
                                 tooltip='1 = off. 2/4 use the connected native RIFE/FILM interpolation model during final export. Duration and audio stay unchanged.'),
                    io.Boolean.Input('browser_preview', display_name='Compatible browser preview', default=True),
                    io.Combo.Input('loop_mode', display_name='Loop export (experimental)', options=['OFF', 'CROSSFADE', 'BEST MATCH', 'PING-PONG'], default='OFF', optional=True,
                        tooltip='EXPERIMENTAL, export only; takes, previews and continuation are unchanged. '
                                'CROSSFADE blends the end into the start: different start and end images show as a ghost (double image). '
                                'BEST MATCH searches both loop endpoints for similar images, then crossfades: less ghosting. '
                                'Keeps at least half of the film after the transition; decodes twice; clips up to 120 s. '
                                'PING-PONG plays forward, then backward: seamless, no ghost, but motion reverses; clips up to 60 s.'),
                    io.Float.Input('loop_seconds', display_name='Loop transition (s)', default=1.0, min=0.1, max=5.0, step=0.1, optional=True,
                        tooltip='CROSSFADE / BEST MATCH. Rounded to whole frames at 24 FPS; the loop is shortened by this window. '
                                'Film must be longer than twice this window. 0.3–0.5 s suits short clips; longer windows show more ghosting.'),
                    io.Combo.Input('loop_audio', display_name='Loop audio', options=['CROSSFADE', 'MUTE'], default='CROSSFADE', optional=True,
                        tooltip='CROSSFADE keeps sound on the loop clock (PING-PONG: forward, then reversed). '
                                'MUTE exports a silent track, recommended for wallpaper and for speech or music.'),
                    io.Combo.Input('color_drift', display_name='Color drift', options=['OFF', 'BRIGHTNESS', 'COLOR'], default='OFF', optional=True,
                        tooltip='Export only; takes, previews and continuation are unchanged. Evens out slow brightness / colour drift '
                                'along a long film towards the reference scene. BRIGHTNESS corrects exposure and contrast; COLOR also '
                                'corrects tint per channel. Changes are smooth (several seconds), bounded and never jump at scene joins. '
                                'The film is decoded once more for measurement. Leave OFF when lighting changes on purpose.'),
                    io.Float.Input('color_strength', display_name='Color drift strength', default=0.5, min=0.0, max=1.0, step=0.05, optional=True,
                        tooltip='0 = no change, 1 = full correction towards the reference scene (always bounded).'),
                    io.Int.Input('color_reference_scene', display_name='Color reference scene', default=1, min=1, max=9999, step=1, optional=True,
                        tooltip='Scene number (1 = Scene 1 of the active film) whose look the other scenes, Before scenes included, are pulled towards. '
                                'A Before scene cannot be the reference.'),
                    io.Combo.Input('audio_master', display_name='Audio master', options=['AUTO', 'VAE', 'ORIGINAL TRACK', 'MIX (BGM + VAE)'], default='AUTO', optional=True,
                        tooltip='AUTO selects ORIGINAL TRACK (48 kHz) for Lock track (1:1), MIX (BGM + VAE) with auto-ducking for Background mix (1:1), or Audio VAE otherwise. MIX (BGM + VAE) layers the clean source music under H3 SFX/speech with automatic ducking.'),
                    io.Combo.Input('audio_bitrate', display_name='Audio bitrate', options=['192k', '320k', 'FLAC'], default='192k', optional=True,
                        tooltip='AAC/Opus audio bitrate. FLAC is lossless and requires MKV container.'),
                    io.Combo.Input('audio_mastering', display_name='Audio mastering', options=['OFF', 'CLEAR', 'DYNAMIC'], default='OFF', optional=True,
                        tooltip='Optional FFmpeg mastering chain for generated VAE audio (high-pass, EQ, loudnorm, limiter). CLEAR suits dialogue/general scenes; DYNAMIC suits action/music/SFX. Automatically skipped when the original locked track is used.')],
            outputs=[EXPORT.Output('export_settings')])
    @classmethod
    def execute(cls, rtx=None, **kwargs):
        from .export.profiles import normalize
        return io.NodeOutput(normalize(dict(kwargs, rtx=rtx) if rtx else kwargs))

class SemanticBridge(io.ComfyNode):
    """Optional Semantic Bridge adapter between the H3 text encoder and Render."""

    @classmethod
    def define_schema(cls):
        from . import semantic_bridge as sb
        return io.Schema(node_id='LongForgeSemanticBridge', display_name='LongForge • Semantic Bridge (optional)', category=CATEGORY,
            inputs=[io.Clip.Input('clip', lazy=True, tooltip='Connect 02 · Text Encoder. The output goes to the clip input of Render.'),
                    io.Combo.Input('adapter', display_name='Adapter · models/semantic_bridge', options=sb.choices(),
                                   tooltip='A Semantic Bridge adapter (.safetensors, 5120 → H → H → 5120 MLP), for example '
                                           'BUNNY_H3_ActionLogic_Bridge_V1 or MiniMaxH3_SemanticBridge_v1. Adapters are '
                                           'downloaded separately into ComfyUI/models/semantic_bridge/. Original MiniMaxH3 '
                                           'SemanticBridge V1 is intended for FL2VA, not REF2VA or audio-reference singing/lip-sync.'),
                    io.Float.Input('strength', display_name='Strength', default=sb.DEFAULT_STRENGTH,
                                   min=sb.MIN_STRENGTH, max=sb.MAX_STRENGTH, step=0.01,
                                   tooltip='Blend of the adapter output into each prompt token. Start at 0.10; '
                                           '0.10–0.15 is the usual range and higher is not always better. 0 = unchanged.'),
                    io.Combo.Input('token_scope', display_name='Token scope', options=list(sb.SCOPES), default='ALL TOKENS',
                                   advanced=True,
                                   tooltip='ALL TOKENS matches the published bridge nodes. TEXT ONLY leaves the encoded '
                                           'first/last frame and reference pictures untouched and changes only prompt text '
                                           'tokens; try it if references drift.')],
            outputs=[io.Clip.Output('clip')],
            description='Optional. Bypassed (Ctrl+B) = the text encoder passes through unchanged. When active, every '
                        'scene, Before, BRIDGE, REPLACE, Retake and HQ refine prompt uses the same adapter and strength. '
                        'Helps H3 keep who does what in scenes with several characters; single-character scenes '
                        'change little. Compare with the same seed.')

    @classmethod
    def validate_inputs(cls, adapter):
        from . import semantic_bridge as sb
        # ComfyUI validates even lazy ancestors before running Render. Do not
        # require a model file for EXPORT/PREVIEW or an export-only retry.
        # wrap/load check availability and the file format before any sampling.
        return sb.validate_filename(adapter)

    @classmethod
    def check_lazy_status(cls, clip=None, adapter=None, strength=None, token_scope='ALL TOKENS', **_):
        if clip is not None:
            return []
        from . import semantic_bridge as sb
        # Only reached when Render needs the text encoder. Check the settings
        # and load the adapter first, so a missing or invalid file stops the
        # run before 02 · Text Encoder is loaded.
        sb.check_settings(strength, token_scope)
        sb.load(adapter)
        return ['clip']

    @classmethod
    def fingerprint_inputs(cls, adapter=None, **_):
        from . import semantic_bridge as sb
        try:
            import folder_paths
            path = folder_paths.get_full_path(sb.FOLDER, adapter.replace('\\', '/'))
            stat = os.stat(path) if path else None
            return (adapter, stat.st_size, stat.st_mtime_ns) if stat else (adapter, None)
        except Exception:
            return (adapter, None)

    @classmethod
    def execute(cls, clip, adapter, strength, token_scope='ALL TOKENS'):
        from . import semantic_bridge as sb
        return io.NodeOutput(sb.wrap(clip, adapter, strength, token_scope))


NODES = [InterpolationLoader, SourceVideo, RTXSettings, ExportSettings, Project, PromptAssistant, VideoSettings, SamplingSettings, SemanticBridge, NativeCache, HQFinish, MediaLoader, References, RefMods, RefModCreate, Render]


NODE_CLASS_MAPPINGS = {
    'LongForgeSourceVideo': SourceVideo,
    'LongForgeInterpolationLoader': InterpolationLoader,
    'LongForgeExportSettings': ExportSettings,
    'LongForgeRTXSettings': RTXSettings,
    'LongForgeProject': Project,
    'LongForgePromptAssistant': PromptAssistant,
    'LongForgeVideoSettings': VideoSettings,
    'LongForgeSampling': SamplingSettings,
    'LongForgeSemanticBridge': SemanticBridge,
    'LongForgeH3NativeCache': NativeCache,
    'LongForgeHQFinish': HQFinish,
    'LongForgeMediaLoader': MediaLoader,
    'LongForgeReferences': References,
    'LongForgeRefMods': RefMods,
    'LongForgeRefModCreate': RefModCreate,
    'LongForgeRender': Render,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    'LongForgeSourceVideo': 'LongForge • Source Video (optional)',
    'LongForgeInterpolationLoader': 'LongForge • Interpolation Model (optional)',
    'LongForgeExportSettings': 'LongForge • Export Settings',
    'LongForgeRTXSettings': 'LongForge • RTX Export',
    'LongForgeProject': 'LongForge • Project & Scenes',
    'LongForgePromptAssistant': 'LongForge • Prompt Assistant',
    'LongForgeVideoSettings': 'LongForge • Video & Continuity',
    'LongForgeSampling': 'LongForge • Sampling',
    'LongForgeSemanticBridge': 'LongForge • Semantic Bridge (optional)',
    'LongForgeH3NativeCache': 'LongForge • H3 Adaptive Native Cache',
    'LongForgeHQFinish': 'LongForge • HQ Finish (optional)',
    'LongForgeMediaLoader': 'LongForge • Media Loader',
    'LongForgeReferences': 'LongForge • References (optional)',
    'LongForgeRefMods': 'LongForge • RefMod Library (optional)',
    'LongForgeRefModCreate': 'LongForge • RefMod Studio',
    'LongForgeRender': 'LongForge • Render & Export',
}
