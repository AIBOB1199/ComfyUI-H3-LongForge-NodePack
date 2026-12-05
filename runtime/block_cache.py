"""LongForge BLOCK backend: execution-scoped F1B0 residual reuse.

Finalization/prefetch adaptation below derives from T8mars' Apache-2.0 block
cache (36336dcee1ecb49a5ee98426456aeb353c8535bd). LongForge owns admission,
profiles, independent execution state, reporting and the opt-in VEDA policy.
See licenses/T8_BLOCK_CACHE_APACHE_2.0.txt and THIRD_PARTY_NOTICES.md.
"""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
import inspect
import logging
import math
import time
import uuid

import comfy.ldm.common_dit
import comfy.model_patcher
import comfy.model_prefetch
import comfy.model_sampling
import comfy.patcher_extension
from comfy.ldm.minimax.model import FinalLayer, MiniMaxH3Model, unpack_audio, unpatchify_video

from .block_cache_core import CACHE_KEY, H3BlockCache, H3BlockCacheConfig, H3BlockCacheHit, H3BlockPatch

LOG = logging.getLogger(__name__)
WRAPPER_KEY = CACHE_KEY
PROFILES = {
    'SAFE': (0.05, 0.15, 0.85, 1),
    'BALANCED': (0.08, 0.10, 0.90, 2),
    'FAST': (0.12, 0.08, 0.95, 2),
}
SAMPLERS = frozenset({'euler', 'res_multistep', 'res_multistep_cfg_pp'})
UNPREPARED = 'BLOCK cache requires LongForge render preflight for each run.'
RAW_AUDIO = hasattr(comfy.model_sampling, 'ModelSamplingAV')
FINAL_SAMPLING_ARGS = 'sample_sigmas' in inspect.signature(FinalLayer.forward).parameters
# Core renamed its graph registries while retaining the two-argument cleanup
# protocol. Inspect the callable itself; a neighbouring global is not an API
# contract (ComfyUI 0.42.5 has GRAPH_WARMED_MODULES, not GRAPH_MODULES).
PREFETCH_MODULE = 'module' in inspect.signature(comfy.model_prefetch.cleanup_prefetched_modules).parameters
MALLOC_SCOPE = 'malloc_scope' in inspect.signature(comfy.model_prefetch.prefetch_queue_pop).parameters
try:
    from comfy.ldm.minimax.model import time_shift_slope as _legacy_audio_slope
except ImportError:
    _legacy_audio_slope = None


def configuration(profile='MANUAL', threshold=0.12, start=0.08, end=0.95,
                  max_consecutive=2, cache_device='cpu', console_report=True, metric_stride=8):
    # Named profiles remain accepted only for older Python/API callers.
    # The node exposes manual values and never sends a preset.
    if profile not in (*PROFILES, 'CUSTOM', 'MANUAL'):
        raise ValueError(f'Unknown BLOCK profile: {profile}')
    if profile in PROFILES:
        threshold, start, end, max_consecutive = PROFILES[profile]
    values = (float(threshold), float(start), float(end))
    if not all(math.isfinite(x) for x in values):
        raise ValueError('BLOCK cache settings must be finite numbers.')
    threshold, start, end = values
    if not 0 <= threshold <= 1 or not 0 <= start < end <= 1:
        raise ValueError('BLOCK needs threshold 0..1 and 0 <= start < end <= 1.')
    if isinstance(max_consecutive, bool) or int(max_consecutive) != max_consecutive or not 0 <= int(max_consecutive) <= 10:
        raise ValueError('BLOCK max consecutive reuses must be an integer from 0 to 10.')
    if type(metric_stride) is not int or not 1 <= metric_stride <= 32:
        raise ValueError('BLOCK metric stride must be an integer from 1 to 32.')
    if cache_device not in ('cpu', 'gpu'):
        raise ValueError('BLOCK cache device must be cpu or gpu.')
    return H3BlockCacheConfig(threshold, start, end, int(max_consecutive), cache_device, int(metric_stride), bool(console_report))


@dataclass
class Admission:
    token: str
    active: bool
    reason: str | None
    veda_active: bool = False
    report: dict | None = None


class Controller:
    """Shared only across ModelPatcher option copies; tensors live in Runtime.

    Admission/reporting is context-local rather than process-global. Each
    sampling execution creates its own Runtime and releases its tensor state.
    """
    def __init__(self, config, profile, allow_veda, console_report):
        self.config, self.profile = config, profile
        self.allow_veda, self.console_report = bool(allow_veda), bool(console_report)
        self.identity = uuid.uuid4().hex
        self._admission = ContextVar('longforge_block_' + self.identity, default=None)

    def __deepcopy__(self, memo):
        return self

    def snapshot(self):
        return self._admission.get()

    def arm(self, token, settings, model, block_reason=None):
        from .. import cache
        reason = block_reason or compatibility_reason(model, self)
        veda = cache.veda_trace(model) is not None
        if not reason and veda and not self.allow_veda:
            reason = 'VEDA with BLOCK needs the explicit experimental Allow VEDA option.'
        if not reason and cache.stochastic_sampler_reason(settings.get('sampler')):
            reason = 'This stochastic sampler injects fresh noise between steps; BLOCK is bypassed.'
        if not reason and str(settings.get('sampler', '')).lower() not in SAMPLERS:
            reason = 'BLOCK supports Euler and RES multistep; this sampler contract is not reviewed.'
        if not reason and (not math.isfinite(float(settings.get('cfg', 1))) or abs(float(settings.get('cfg', 1))-1) > 1e-6):
            reason = 'BLOCK cache requires CFG 1.'
        if not reason and int(settings.get('steps', 0)) < 4:
            reason = 'BLOCK cache needs at least 4 sampling steps.'
        if not reason and self.config.max_consecutive_hits == 0:
            reason = 'BLOCK reuse is disabled by max consecutive reuses = 0.'
        admission = Admission(str(token), reason is None, reason, veda)
        self._admission.set(admission)
        if reason and self.console_report:
            LOG.info('LongForge BLOCK %s · bypassed before sampling: %s', self.profile, reason)
        return self.empty_report(admission)

    def empty_report(self, admission=None, aborted=False):
        return dict(method='BLOCK', profile=self.profile, effective_profile=self.profile,
                    active=bool(admission and admission.active), reason=admission.reason if admission else UNPREPARED,
                    calls=0, executed=0, reused=0, reuse_percent=0.0, aborted=bool(aborted),
                    cache_device=self.config.cache_device, cache_bytes=0,
                    veda_active=bool(admission and admission.veda_active), veda_allowed=self.allow_veda,
                    experimental=True, executed_steps=[], reused_steps=[])

    def finish(self, aborted=False):
        admission = self.snapshot()
        report = dict(admission.report) if admission and admission.report else self.empty_report(admission)
        report['aborted'] = bool(aborted or report.get('aborted'))
        # No future sampling call inherits this admission, including outside Render.
        self._admission.set(None)
        if self.console_report:
            status = 'execution aborted' if report['aborted'] else 'execution finished'
            if report.get('reason'):
                status += ' · ' + report['reason']
            LOG.info('LongForge BLOCK %s · active %s · reused %s/%s · %s', self.profile,
                     report['active'], report['reused'], report['calls'], status)
        return report


def controller(model):
    return ((getattr(model, 'model_options', {}) or {}).get('transformer_options') or {}).get(CACHE_KEY)


def compatibility_reason(model, control=None, options=None):
    """Inspect the final branch again at preflight and sampling, not only install."""
    from .. import cache
    options = options if options is not None else (getattr(model, 'model_options', {}) or {})
    transformer = options.get('transformer_options') or {}
    additional = getattr(model, 'get_additional_models_with_key', None)
    if callable(additional) and additional('multigpu'):
        return 'BLOCK has one execution stream; multi-GPU model clones are not supported.'
    for key in (cache.MARKER, cache.LEGACY_MARKER, cache.AGSOFT_MARKER, 'easycache',
                'minimax_h3_block_cache_t8', 'minimax_h3_first_block_cache', 'spectrum_h3_binding'):
        if transformer.get(key) is not None:
            return f'Another cache is present ({key}); use only one cache method.'
    if options.get('spectrum_h3_binding') is not None:
        return 'Spectrum and BLOCK cannot be stacked.'
    callbacks = getattr(model, 'callbacks', {}) or {}
    if any(group.get('block_sparse_attention') for group in callbacks.values() if isinstance(group, dict)):
        return 'Native Block Sparse Attention changes block execution; BLOCK is bypassed.'
    wrappers = getattr(model, 'wrappers', {}) or {}
    if any(str(key).startswith('longforge_h3_refmod_step_curve_') and entries
           for group in wrappers.values() if isinstance(group, dict) for key, entries in group.items()):
        return 'Active RefMod sampling-step curve disables BLOCK cache.'
    # The early-exit exception must never skip a downstream wrapper's output
    # processing. Attention overrides (VEDA/KJ) are a different hook and remain
    # allowed. Unknown diffusion-forward wrappers are deliberately not composed.
    for registry in (wrappers, transformer.get('wrappers') or {}):
        for entries in registry.get(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, {}).values():
            if any(function is not diffusion_wrapper for function in entries):
                return 'Another diffusion-model wrapper is present; BLOCK is bypassed to preserve its behavior.'
    for key, value in (getattr(model, 'object_patches', {}) or {}).items():
        if 'final_layer' in str(key) or 'pdd' in str(key).lower() or 'pdd' in str(getattr(value, '__module__', '')).lower():
            return 'A custom/PDD final layer is not reviewed with LongForge BLOCK.'
    replacements = transformer.get('patches_replace', {}).get('dit', {})
    diffusion = model.model.diffusion_model
    final = getattr(diffusion, 'final_layer', None)
    if final is not None:
        if type(final) is not FinalLayer or final.video_out.weight.shape[0] != final.video_dim or final.audio_out.weight.shape[0] != diffusion.audio_latents_dim:
            return 'Custom/PDD output heads are not reviewed with LongForge BLOCK.'
    for key, patch in replacements.items():
        if isinstance(key, tuple) and key and key[0] == 'double_block':
            if not (control and isinstance(patch, BlockPatch) and patch.owner == control.identity):
                return 'Another H3 block replacement is present; BLOCK is bypassed.'
    if control:
        total = len(model.model.diffusion_model.blocks)
        for index in (0, total-1):
            patch = replacements.get(('double_block', index))
            if not isinstance(patch, BlockPatch) or patch.owner != control.identity:
                return 'The BLOCK patch chain changed after installation.'
        for kind, function in ((comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, sample_wrapper),
                               (comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, diffusion_wrapper)):
            if function not in wrappers.get(kind, {}).get(WRAPPER_KEY, []):
                return 'The BLOCK wrapper chain changed after installation.'
    return None


class Runtime(H3BlockCache):
    def __init__(self, config, total_blocks, enabled):
        super().__init__(config, total_blocks)
        self.enabled = bool(enabled)
        self.executed_steps, self.reused_steps = [], []
        self.full_seconds = self.reuse_seconds = 0.0
        self.peak_cache_bytes = 0

    def finish_first_block(self, x):
        super().finish_first_block(x)
        (self.reused_steps if self.current.use_cache else self.executed_steps).append(self.total_forwards)
        self.peak_cache_bytes = max(self.peak_cache_bytes, self.cache_bytes())

    def finish_last_block(self, output):
        super().finish_last_block(output)
        self.peak_cache_bytes = max(self.peak_cache_bytes, self.cache_bytes())


class BlockPatch(H3BlockPatch):
    def __init__(self, block_index, owner):
        super().__init__(block_index)
        self.owner = owner

    def __call__(self, args, extra_options):
        runtime = args.get('transformer_options', {}).get(CACHE_KEY)
        if not isinstance(runtime, Runtime) or not runtime.enabled:
            return extra_options['original_block'](args)
        return super().__call__(args, extra_options)


def sample_wrapper(executor, *args, **kwargs):
    guider = executor.class_obj
    original = guider.model_options
    control = (original.get('transformer_options') or {}).get(CACHE_KEY)
    if not isinstance(control, Controller):
        return executor(*args, **kwargs)
    admission = control.snapshot()
    # A later node can add a conflicting patch after LongForge preflight.
    reason = compatibility_reason(guider.model_patcher, control, original)
    from .. import cache
    veda_active = cache.veda_trace(guider.model_patcher) is not None
    if veda_active and not control.allow_veda:
        reason = reason or 'VEDA with BLOCK needs the explicit experimental Allow VEDA option.'
    if admission is not None:
        admission = Admission(admission.token, admission.active and reason is None,
                              admission.reason or reason, veda_active)
    enabled = bool(admission and admission.active)
    runtime = Runtime(control.config, len(guider.model_patcher.model.diffusion_model.blocks), enabled)
    report = control.empty_report(admission)
    aborted = True
    try:
        if enabled:
            runtime.prepare(guider.model_patcher.model.model_sampling)
        guider.model_options = comfy.model_patcher.create_model_options_clone(original)
        guider.model_options['transformer_options'][CACHE_KEY] = runtime
        result = executor(*args, **kwargs)
        aborted = False
        return result
    finally:
        try:
            report.update(calls=runtime.total_forwards, executed=runtime.full_forwards,
                          reused=runtime.cache_hits, reuse_percent=100*runtime.cache_hits/max(1,runtime.total_forwards),
                          cache_bytes=runtime.peak_cache_bytes, executed_steps=list(runtime.executed_steps),
                          reused_steps=list(runtime.reused_steps), aborted=aborted,
                          measured_host_full_seconds=runtime.full_seconds, measured_host_reuse_seconds=runtime.reuse_seconds)
            current = control.snapshot()
            if current is not None and admission is not None and current.token == admission.token:
                current.report = report
        finally:
            runtime.reset()
            guider.model_options = original


def _cleanup_prefetch(model, device):
    if MALLOC_SCOPE:
        comfy.model_prefetch.prefetch_queue_pop(None, device, None, malloc_scope='block')
    owned = {id(block) for block in model.blocks}
    for queue in reversed(comfy.model_prefetch.PREFETCH_QUEUES):
        if not any(id(entry[1][0] if isinstance(entry, tuple) else entry) in owned for entry in queue):
            continue
        for entry in queue:
            if isinstance(entry, tuple):
                module, modules = entry[1]
                if modules is not None:
                    if PREFETCH_MODULE:
                        comfy.model_prefetch.cleanup_prefetched_modules(module, modules)
                    else:
                        comfy.model_prefetch.cleanup_prefetched_modules(modules)
        queue[:] = [None]
        break


def _finalize_hit(model, hit, x, timestep, options):
    video_x, audio_x = x[0], x[1]
    _cleanup_prefetch(model, video_x.device)
    orig_t, orig_h, orig_w = video_x.shape[2:]
    padded = comfy.ldm.common_dit.pad_to_patch_size(video_x, model.patch_size)
    latent_t, latent_h, latent_w = padded.shape[2:]
    sigma = (timestep.flatten()[0]/1000.0).float().clamp(min=1e-6)
    shift_v = float(options.get('minimax_h3_sigma_shift_video', model.sigma_shift_video))
    shift_a = float(options.get('minimax_h3_sigma_shift_audio', model.sigma_shift_audio))
    if FINAL_SAMPLING_ARGS:
        video_rows, audio_rows = model.final_layer(hit.hidden, hit.t_emb, hit.video_segment, hit.audio_segment,
                                                 sigma, options.get('sample_sigmas'), (shift_v, shift_a))
    else:
        video_rows, audio_rows = model.final_layer(hit.hidden, hit.t_emb, hit.video_segment, hit.audio_segment)
    video = unpatchify_video(video_rows, latent_t, latent_h//model.patch_size[1],
                            latent_w//model.patch_size[2], model.latents_dim, model.patch_size)
    video = video[:, :, :orig_t, :orig_h, :orig_w]
    audio = unpack_audio(audio_rows)
    if RAW_AUDIO:
        audio = -audio
    else:
        if _legacy_audio_slope is None:
            raise RuntimeError('Legacy H3 audio slope helper is unavailable.')
        audio = -_legacy_audio_slope(sigma, shift_v, shift_a).to(audio.dtype)*audio
    return [-video.to(video_x.dtype), audio.to(audio_x.dtype)]


def diffusion_wrapper(executor, *args, **kwargs):
    # Core passes x, timestep, context and transformer_options positionally.
    options = args[3] if len(args) > 3 else kwargs.get('transformer_options', {})
    runtime = options.get(CACHE_KEY)
    if not isinstance(runtime, Runtime) or not runtime.enabled:
        if isinstance(runtime, Runtime):
            runtime.total_forwards += 1
            runtime.full_forwards += 1
            runtime.executed_steps.append(runtime.total_forwards)
        return executor(*args, **kwargs)
    started = time.perf_counter()
    try:
        result = executor(*args, **kwargs)
    except H3BlockCacheHit as hit:
        x = args[0] if args else kwargs['x']
        timestep = args[1] if len(args) > 1 else kwargs['timestep']
        result = _finalize_hit(executor.class_obj, hit, x, timestep, options)
        runtime.reuse_seconds += time.perf_counter()-started
        return result
    runtime.full_seconds += time.perf_counter()-started
    return result


def apply(model, profile='MANUAL', allow_veda=False, console_report=True, **custom):
    diffusion = model.model.diffusion_model
    if not isinstance(diffusion, MiniMaxH3Model) or len(diffusion.blocks) < 2:
        raise ValueError('LongForge BLOCK requires native MiniMax H3 with at least two DiT blocks.')
    reason = compatibility_reason(model)
    if reason or controller(model) is not None:
        raise ValueError(reason or 'A LongForge BLOCK cache is already present on this branch.')
    config = configuration(profile=profile, console_report=console_report, **custom)
    patched = model.clone()
    control = Controller(config, profile, allow_veda, console_report)
    transformer = dict(patched.model_options.get('transformer_options') or {})
    transformer[CACHE_KEY] = control
    patched.model_options['transformer_options'] = transformer
    patched.set_model_patch_replace(BlockPatch(0, control.identity), 'dit', 'double_block', 0)
    patched.set_model_patch_replace(BlockPatch(len(diffusion.blocks)-1, control.identity),
                                    'dit', 'double_block', len(diffusion.blocks)-1)
    patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, WRAPPER_KEY, sample_wrapper)
    patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY, diffusion_wrapper)
    return patched
