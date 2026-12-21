"""GLB export for native TRELLIS.2 outputs (MESH + texture VOXEL): our fast export, or ComfyUI's native chain.

Backend resolution ("auto"):
  1. `._vendor.turbo_export` - the fast export (turbo/export) vendored into this pack at release time
     (packages/vendor_export.py);
  2. `turbo.export` - the same code importable from the environment (development checkouts);
  3. ComfyUI's native chain (RemeshMesh -> DecimateMesh -> MeshSmoothNormals -> UnwrapMesh -> BakeTextureFromVoxel ->
     ApplyTextureToMesh -> GLB), i.e. what the stock template does, just called from one node.

The fast backend is coded against Track D's signature
    export_glb(decoded, path=None, mode="full"|"preview", target_tris=..., tex_size=..., ...) -> bytes | path
with `decoded` a dict(vertices, faces, coords, attrs, voxel_size, origin, voxel_shape) in TRELLIS's Z-up frame.
"""
import importlib
import importlib.util
import logging
import os
import sys
import time

import torch

from . import native as N

log = logging.getLogger("voyager_trellis")
_BACKEND = {}


VENDOR_NAME = "voyager_trellis_turbo_export"


def _load_vendored():
    """Import _vendor/turbo_export under a clean top-level name. ComfyUI imports custom-node packs under their full
    path as the module name ('/opt/ComfyUI/custom_nodes/...'); Warp builds its kernel-cache file names from the module
    name, so a submodule of the pack would produce invalid paths."""
    if VENDOR_NAME in sys.modules:
        return sys.modules[VENDOR_NAME]
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_vendor", "turbo_export")
    if not os.path.exists(os.path.join(d, "__init__.py")):
        raise ImportError("no vendored turbo_export")
    spec = importlib.util.spec_from_file_location(VENDOR_NAME, os.path.join(d, "__init__.py"),
                                                  submodule_search_locations=[d])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[VENDOR_NAME] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        del sys.modules[VENDOR_NAME]
        raise
    return mod


def fast_backend():
    """The turbo export module, or None."""
    if "mod" in _BACKEND:
        return _BACKEND["mod"]
    mod = None
    for name, loader in (("vendored", _load_vendored), ("turbo.export", lambda: importlib.import_module("turbo.export"))):
        try:
            m = loader()
            if hasattr(m, "export_glb"):
                mod = m
                break
        except Exception as e:  # noqa: BLE001 - missing optional deps (warp etc.) must not break the pack
            log.info("voyager_trellis: fast export %s unavailable: %s", name, e)
    _BACKEND["mod"] = mod
    return mod


def native_to_decoded(v, f, coords, feats, res):
    """Native MESH item (glTF Y-up vertices) + VOXEL item (Y-up coords, see VaeDecodeTextureTrellis) -> the Z-up dict
    turbo.export expects. Inverse of the native frame change: vertices (x, z, -y) and coords (x, z, R-1-y)."""
    v = v.float()
    V = torch.stack([v[:, 0], -v[:, 2], v[:, 1]], 1)
    c = coords.long()
    C = torch.stack([c[:, 0], (res - 1) - c[:, 2], c[:, 1]], 1).int()
    return {"vertices": V, "faces": f.int(), "coords": C, "attrs": feats.float(), "voxel_size": 1.0 / res,
            "origin": [-0.5, -0.5, -0.5], "voxel_shape": [res, res, res]}


def _native_chain(v, f, coords, feats, res, target_tris, tex_size):
    from comfy_extras import nodes_mesh_postprocess as MP
    from comfy_extras.nodes_save_3d import mesh_item_to_glb_bytes
    mesh = N.single_mesh(v, f)
    vox = N.single_voxel(coords, feats, res)
    m = N.call(MP.RemeshMesh, mesh=mesh, resolution=768, sign_mode={"sign_mode": "solid", "fill": 20.0, "qef": False},
               band=1.0, project_back=0.0, fix_poles=False, smooth_iters=20, drop_small_components=0.01,
               precluster_max_verts=20_000_000)[0]
    m = N.call(MP.DecimateMesh, mesh=m, target_face_count=int(target_tris), placement_mode={"placement_mode": "midpoint"})[0]
    m = N.call(MP.MeshSmoothNormals, mesh=m, crease_angle=180.0)[0]
    m = N.call(MP.UnwrapMesh, mesh=m, segmenter="pec", resolution=int(tex_size), padding=1, weld_distance=0.0002)[0]
    base, metal, rough = N.call(MP.BakeTextureFromVoxel, mesh=m, voxel_colors=vox, texture_size=int(tex_size),
                                reference_mesh=mesh)
    m = N.call(MP.ApplyTextureToMesh, mesh=m, base_color=base, metallic=metal, roughness=rough)[0]
    return mesh_item_to_glb_bytes(m, 0)


def export_item(v, f, coords, feats, res, path, mode="full", target_tris=700000, tex_size=2048, backend="auto"):
    """Export one item to `path`. Returns a dict with the backend used and seconds."""
    t0 = time.perf_counter()
    used = None
    if backend in ("auto", "voyager"):
        mod = fast_backend()
        if mod is None and backend == "voyager":
            raise RuntimeError("voyager fast export is not installed (vendored turbo_export or turbo.export); "
                               "use backend='native' or 'auto'")
        if mod is not None:
            d = native_to_decoded(v, f, coords, feats, res)
            mod.export_glb(d, path, mode=mode, target_tris=int(target_tris), tex_size=int(tex_size))
            used = "voyager"
    if used is None:
        if mode == "preview":
            raise RuntimeError("preview mode needs the voyager fast export")
        data = _native_chain(v, f, coords, feats, res, target_tris, tex_size)
        with open(path, "wb") as fh:
            fh.write(data)
        used = "native"
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return {"path": path, "backend": used, "seconds": round(time.perf_counter() - t0, 3)}
