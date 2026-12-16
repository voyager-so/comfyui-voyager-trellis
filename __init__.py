"""ComfyUI-Voyager-TRELLIS: fast TRELLIS.2 variations, refine and GLB export on top of ComfyUI's native TRELLIS.2.

Requires ComfyUI >= 0.45.5 (native TRELLIS.2 nodes; tested on v0.45.5, commit 03d670be). If the native internals we
build on are missing, the pack registers no nodes and logs why instead of breaking ComfyUI's startup.
"""
import logging

MIN_COMFYUI = (0, 45, 5)
__version__ = "0.1.0"
log = logging.getLogger("voyager_trellis")

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}


def _comfy_version():
    try:
        from comfyui_version import __version__ as v
        return tuple(int(x) for x in v.split(".")[:3])
    except Exception:  # noqa: BLE001
        return None


_v = _comfy_version()
if _v is not None and _v < MIN_COMFYUI:
    log.error("voyager_trellis: ComfyUI %s is older than %s (needs native TRELLIS.2 nodes); nodes not loaded",
              ".".join(map(str, _v)), ".".join(map(str, MIN_COMFYUI)))
else:
    try:
        from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS  # noqa: F811
    except ImportError as e:
        log.error("voyager_trellis: native TRELLIS.2 internals not found (%s); nodes not loaded. "
                  "Update ComfyUI to >= %s.", e, ".".join(map(str, MIN_COMFYUI)))

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
