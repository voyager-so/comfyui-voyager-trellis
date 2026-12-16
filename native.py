"""Thin glue over ComfyUI's *native* TRELLIS.2 implementation (comfy_extras.nodes_trellis2, ComfyUI >= 0.45.5).

Nothing here patches ComfyUI: we call the stock node classes as a library (V3 nodes are classmethods returning
IO.NodeOutput) and the stock sampler (comfy.sample). These are internal, unversioned APIs, so every import is guarded
in __init__.py and the minimum ComfyUI version is pinned in pyproject.toml.
"""
import torch

import comfy.sample
import comfy.utils
import latent_preview
from comfy_api.latest import Types
from comfy_extras import nodes_trellis2 as T2
from comfy_extras.nodes_model_advanced import ModelSamplingSD3

SS_SHIFT = 5.0          # template value for the sparse-structure pass (ModelSamplingSD3)
MAX_SS_VOXELS = 16000   # of 32^3: near-full (degenerate) structures OOM the shape decoder (docs/speed.md)


class _Hidden:
    unique_id = None
    prompt = None
    extra_pnginfo = None
    auth_token_comfy_org = None
    api_key_comfy_org = None
    dynprompt = None


def call(node_cls, **kw):
    """Run a stock node's execute() and return its outputs as a tuple. Works for V3 (IO.ComfyNode) classes, which may
    read cls.hidden (unique_id for progress text); we give them an empty holder when none is set."""
    if hasattr(node_cls, "define_schema"):
        had = getattr(node_cls, "hidden", None)
        if had is None:
            node_cls.hidden = _Hidden()
        try:
            out = node_cls.execute(**kw)
        finally:
            if had is None:
                node_cls.hidden = None
        return tuple(out.result) if hasattr(out, "result") else tuple(out)
    inst = node_cls()
    return tuple(getattr(inst, node_cls.FUNCTION)(**kw))


def ksample(model, latent, seeds, steps, cfg, sampler_name, scheduler, positive, negative):
    """The stock KSampler, but with one seed per batch item, so variation k is reproducible on its own
    (for the dense sparse-structure stage, item k == a batch-1 run with seed seeds[k])."""
    lat = comfy.sample.fix_empty_latent_channels(model, latent["samples"])
    noise = torch.cat([comfy.sample.prepare_noise(lat[i:i + 1], int(s)) for i, s in enumerate(seeds)], 0)
    cb = latent_preview.prepare_callback(model, steps)
    samples = comfy.sample.sample(model, noise, int(steps), float(cfg), sampler_name, scheduler, positive, negative,
                                  lat, denoise=1.0, callback=cb, disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED,
                                  seed=int(seeds[0]))
    out = dict(latent)
    out["samples"] = samples
    return out


def ss_model(model, cfg=1.0):
    """Sparse-structure model: shift 5 (template). With cfg != 1 (undistilled / stock structure flow) also the
    template's guidance chain: CFGOverride (cfg 1 over the last third, = guidance interval [0.6, 1]) + RescaleCFG 0.7."""
    if float(cfg) != 1.0:
        from comfy_extras.nodes_custom_sampler import CFGOverride
        from comfy_extras.nodes_model_advanced import RescaleCFG
        model = call(CFGOverride, model=model, cfg=1.0, start_percent=0.667, end_percent=1.0)[0]
        model = call(RescaleCFG, model=model, multiplier=0.7)[0]
    return call(ModelSamplingSD3, model=model, shift=SS_SHIFT)[0]


def slice_sparse_latent(lat, k):
    """Item k of a batched native sparse latent (samples [B, C, T, 1] + coords [N, 4] + coord_counts [B])."""
    coords = lat["coords"]
    sel = coords[:, 0].long() == k
    c = coords[sel].clone()
    c[:, 0] = 0
    cnt = int(lat["coord_counts"][k])
    out = dict(lat)
    out["samples"] = lat["samples"][k:k + 1, :, :cnt].clone()
    out["coords"] = c
    out["coord_counts"] = torch.tensor([cnt], dtype=torch.int64)
    return out


def mesh_items(mesh):
    """-> list of (vertices [N,3], faces [M,3], colors [N,3] or None), sliced to real lengths."""
    from comfy_extras.nodes_save_3d import get_mesh_batch_item
    out = []
    for i in range(int(mesh.vertices.shape[0])):
        v, f, col, *_ = get_mesh_batch_item(mesh, i)
        out.append((v, f, col))
    return out


def voxel_item(voxel, k):
    """Item k of a native texture VOXEL (coords [N,4] with batch column, or [N,3]) as (coords [N,3], feats, res)."""
    coords, feats = voxel.data, voxel.voxel_colors
    if coords.shape[-1] == 4:
        sel = coords[:, 0].long() == k
        coords, feats = coords[sel, 1:], feats[sel]
    return coords, feats, int(voxel.resolution)


def single_voxel(coords, feats, res):
    return Types.VOXEL(coords, feats, res)


def single_mesh(v, f):
    return Types.MESH(vertices=v.unsqueeze(0), faces=f.unsqueeze(0))


__all__ = ["T2", "Types", "call", "ksample", "ss_model", "slice_sparse_latent", "mesh_items", "voxel_item",
           "single_voxel", "single_mesh", "MAX_SS_VOXELS"]
