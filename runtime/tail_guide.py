"""Optional native latent guide. Sampling regenerates the hidden video head.

Only hidden context is restored for immutable take storage after sampling.
No VAE decode/encode is performed here. Motion, appearance and light all remain
present in a guide; this is not motion-only feature extraction.
"""
import inspect
import comfy.nested_tensor
from .direct_core import (apply_direct_latent_head, _extract_h3_av_streams,
                          video_steps_for_pixel_frames, audio_steps_for_window)
from ..core.timeline import LATENT_TIMELINE_KEY

def require_guides():
    from comfy.ldm.minimax.model import PackedLayout
    if 'keyframes' not in inspect.signature(PackedLayout).parameters:
        raise RuntimeError('GUIDE continuation requires native arbitrary H3 keyframe guides. Update ComfyUI.')

def prepare(conditioning, target, source, context, preserve_audio, history=0,
            audio_continuity='HARD', audio_soft_steps=4):
    require_guides()
    cond, copied, overlap, report = apply_direct_latent_head(
        conditioning, target, source, context, preserve_audio, history,
        audio_continuity=audio_continuity, audio_soft_steps=audio_soft_steps)
    video, audio = _extract_h3_av_streams(copied, 'guided target')
    masks = list(copied['noise_mask'].unbind())
    steps = video_steps_for_pixel_frames(overlap)
    timeline = copied[LATENT_TIMELINE_KEY]
    audio_steps = audio_steps_for_window(timeline['start_frame'], timeline['start_frame'] + overlap)
    # A fresh video head is conditioned by a separate native guide. Audio HARD
    # uses the same AV guide; SOFT retains its proven gradual mask semantics.
    guide = {'resolved_frame_index': 0, 'latent': video[:, :, :steps].clone()}
    if preserve_audio and audio_continuity == 'HARD':
        guide['audio_latent'] = audio[..., :audio_steps].clone()
        masks[1] = masks[1].clone(); masks[1][..., :audio_steps] = 1
        audio = audio.clone(); audio[..., :audio_steps] = 0
    video = video.clone(); video[:, :, :steps] = 0
    masks[0] = masks[0].clone(); masks[0][:, :, :steps] = 1
    guided = []
    for embedding, metadata in cond:
        md = dict(metadata)
        md['minimax_keyframes'] = [guide] + list(md.get('minimax_keyframes') or [])
        guided.append([embedding, md])
    out = dict(copied, samples=comfy.nested_tensor.NestedTensor((video, audio)),
               noise_mask=comfy.nested_tensor.NestedTensor(masks))
    # Keep the original protected target separately, not as sampler metadata.
    return guided, out, copied, overlap, 'GUIDE · hidden head regenerated; ' + report

def finalize(sampled, protected):
    from .prefix_guard import restore_protected_prefix
    return restore_protected_prefix(protected, sampled)
