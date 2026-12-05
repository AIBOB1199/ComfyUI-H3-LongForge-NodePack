"""Release temporary allocations at model boundaries inside Render."""
import gc


def dynamic_vram_enabled():
    import comfy
    return bool(getattr(getattr(comfy, 'memory_management', None), 'aimdo_enabled', False))


def cleanup_dynamic_vram():
    """Mirror the aimdo cleanup that ComfyUI runs between nodes."""
    if not dynamic_vram_enabled():
        return
    import comfy.model_management as mm
    import comfy.model_prefetch as prefetch
    from comfy_aimdo import model_vbar

    prefetch.cleanup_prefetch_queues()
    mm.reset_cast_buffers()
    model_vbar.vbars_reset_watermark_limits()


def prepare_decode():
    """Match execution.py's between-node cleanup without dropping loaded models.

    ComfyUI unloads every model between nodes only with --disable-smart-memory
    (or after an OOM). Unloading unconditionally here made ALL PENDING reload
    the H3 model and text encoder for every scene. The VAE load itself frees
    exactly the memory it needs; decode_with_oom_retry covers a real OOM.
    """
    import comfy.model_management as mm

    cleanup_dynamic_vram()
    if getattr(mm, 'DISABLE_SMART_MEMORY', False):
        mm.unload_all_models()
    gc.collect()
    mm.soft_empty_cache(True)


def decode_with_oom_retry(decode):
    """Run a decode; after an out-of-memory error unload all models once and retry."""
    import comfy.model_management as mm
    try:
        return decode()
    except mm.InterruptProcessingException:
        raise
    except Exception as exc:
        if not mm.is_oom(exc):
            raise
    mm.unload_all_models()
    gc.collect()
    mm.soft_empty_cache(True)
    return decode()
