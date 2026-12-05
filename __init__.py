"""LongForge Unified: one graph, automatic continuation, explicit model controls."""
import logging
from .version import VERSION
from .nodes import NODES, NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

from .refmod_runtime.nodes import NODE_CLASS_MAPPINGS as REFMOD_NODES
from .refmod_runtime.nodes import NODE_DISPLAY_NAME_MAPPINGS as REFMOD_NAMES
NODE_CLASS_MAPPINGS = {**NODE_CLASS_MAPPINGS, **REFMOD_NODES}
NODE_DISPLAY_NAME_MAPPINGS = {**NODE_DISPLAY_NAME_MAPPINGS,
    **{key: "LongForge • " + value for key, value in REFMOD_NAMES.items()}}

WEB_DIRECTORY = "./web"
LOG = logging.getLogger("LongForge")

try:
    from comfy_api.latest import ComfyExtension
except Exception:  # older ComfyUI without V3 API
    ComfyExtension = None


if ComfyExtension is not None:
    class LongForgeExtension(ComfyExtension):
        async def get_node_list(self):
            return NODES

    async def comfy_entrypoint():
        _install_routes()
        return LongForgeExtension()


def _install_routes():
    try:
        from .routes import install as install_routes
        install_routes()
    except Exception as exc:
        LOG.warning("LongForge HTTP routes could not be registered: %s", exc)


_install_routes()
print(f"[LongForge] loaded v{VERSION}", flush=True)

__all__ = [
    "VERSION",
    "WEB_DIRECTORY",
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
]
