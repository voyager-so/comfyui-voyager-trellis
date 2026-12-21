"""Voyager TRELLIS.2 nodes: fast variations, refine-the-pick, and a drop-in fast GLB export.

All three run on the *native* TRELLIS.2 model objects from the stock loaders (UNETLoader -> MODEL,
VAELoader -> shape / texture VAE, CLIPVisionLoader -> DINOv3), so they work with Comfy-Org's files and with ours
(trellis_2_turbo_bf16.safetensors) unchanged.
"""
import os
import time

import torch

import comfy.model_management
import comfy.samplers
import folder_paths

from . import fast_export as FX
from . import native as N
from . import render as R

CATEGORY = "Voyager/TRELLIS.2"
# rc2 defaults: the sparse-structure flow is the stock one (12 steps, CFG 7.5 with the template's guidance interval +
# rescale); both shape flows are distilled (4 steps, CFG 1); texture is the stock flow at its default 12 steps.
FAST = {"ss_steps": 12, "ss_cfg": 7.5, "shape_steps": 4, "hr_steps": 4, "tex_steps": 12, "cfg": 1.0, "sampler": "euler",
        "scheduler": "normal"}


def _sampler_inputs():
    return {"sampler_name": (comfy.samplers.KSampler.SAMPLERS, {"default": FAST["sampler"]}),
            "scheduler": (comfy.samplers.KSampler.SCHEDULERS, {"default": FAST["scheduler"]})}


def _steps(default, tip):
    return ("INT", {"default": default, "min": 1, "max": 100, "tooltip": tip})


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _save_path(prefix, ext="glb"):
    full, name, counter, sub, _ = folder_paths.get_save_image_path(prefix, folder_paths.get_output_directory())
    fn = f"{name}_{counter:05}_.{ext}"
    return os.path.join(full, fn), {"filename": fn, "subfolder": sub, "type": "output"}


class VoyagerTrellisVariations:
    """Image -> N variations in preview mode (sparse structure + 512 shape, optionally vertex colour), batched with
    one seed per item, empties dropped instead of crashing the batch. Feed `variations` into VoyagerTrellisRefine."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "TRELLIS.2 diffusion model from UNETLoader (ours or Comfy-Org's)."}),
            "clip_vision": ("CLIP_VISION", {"tooltip": "DINOv3 (dino_v3_vit_l) from CLIPVisionLoader."}),
            "shape_vae": ("VAE",),
            "image": ("IMAGE", {"tooltip": "Object image, cropped/padded like the stock graph (ImageCropToMask, "
                                           "pad 1.0)."}),
            "n": ("INT", {"default": 10, "min": 1, "max": 32}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 2**31 - 1, "control_after_generate": True,
                             "tooltip": "Variation k uses seed + k."}),
            "preview": (["shape", "vertex_color"], {"default": "shape",
                                                    "tooltip": "shape: untextured meshes (fastest). vertex_color: "
                                                               "also runs the texture flow at 512 and paints vertices."}),
            "ss_steps": _steps(FAST["ss_steps"], "Sparse-structure steps (12 = stock flow, the Turbo rc2 default)."),
            "shape_steps": _steps(FAST["shape_steps"], "Shape (512) steps."),
            "tex_steps": _steps(FAST["tex_steps"], "Texture steps (vertex_color only)."),
            "cfg": ("FLOAT", {"default": FAST["cfg"], "min": 0.0, "max": 20.0, "step": 0.1,
                              "tooltip": "1.0 skips the unconditional pass (Turbo weights are guidance-distilled)."}),
            **_sampler_inputs(),
            "preview_size": ("INT", {"default": 256, "min": 96, "max": 1024, "step": 32}),
        }, "optional": {
            "texture_vae": ("VAE", {"tooltip": "Needed for preview=vertex_color."}),
            "ss_cfg": ("FLOAT", {"default": FAST["ss_cfg"], "min": -1.0, "max": 20.0, "step": 0.1,
                                 "tooltip": "Sparse-structure CFG; -1 = same as cfg. > 1 adds the template's guidance "
                                            "interval + rescale (use 7.5 with 12 ss_steps for an undistilled structure flow)."}),
        }}

    RETURN_TYPES = ("VOYAGER_TRELLIS_VARIATIONS", "MESH", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("variations", "meshes", "grid", "previews", "info")
    FUNCTION = "run"
    CATEGORY = CATEGORY
    DESCRIPTION = "Image -> N fast TRELLIS.2 previews (batched). Pick one by its label and refine it."

    def run(self, model, clip_vision, shape_vae, image, n, seed, preview, ss_steps, shape_steps, tex_steps, cfg,
            sampler_name, scheduler, preview_size, texture_vae=None, ss_cfg=FAST["ss_cfg"]):
        T2 = N.T2
        t = {}
        _sync()
        t0 = time.perf_counter()
        pos, neg = N.call(T2.Trellis2Conditioning, clip_vision_model=clip_vision, image=image[:1])
        seeds = [seed + i for i in range(n)]
        lat = N.call(T2.EmptyTrellis2LatentStructure, batch_size=n)[0]
        ss_cfg = cfg if ss_cfg is None or ss_cfg < 0 else ss_cfg
        ss = N.ksample(N.ss_model(model, ss_cfg), lat, seeds, ss_steps, ss_cfg, sampler_name, scheduler, pos, neg)
        vox = N.call(T2.VaeDecodeStructureTrellis2, samples=ss, vae=shape_vae, resolution="32")[0]
        _sync()
        t["structure"] = time.perf_counter() - t0
        counts = vox.data.flatten(1).sum(1).long().tolist()
        keep = [i for i, c in enumerate(counts) if 0 < c <= N.MAX_SS_VOXELS]
        dropped = [i for i in range(n) if i not in keep]
        if not keep:
            raise RuntimeError(f"all {n} sparse structures were empty or degenerate (voxels per item: {counts}); "
                               "try another seed, or ss_steps 12 with ss_cfg 7.5")
        vox = N.Types.VOXEL(vox.data[keep])
        kseeds = [seeds[i] for i in keep]
        pos_s, neg_s, shape_lat = N.call(T2.Trellis2ShapeStage, positive=pos, negative=neg, voxel=vox)
        shape_lat = N.ksample(model, shape_lat, kseeds, shape_steps, cfg, sampler_name, scheduler, pos_s, neg_s)
        _sync()
        t["shape"] = time.perf_counter() - t0 - t["structure"]
        mesh, subs = N.call(T2.VaeDecodeShapeTrellis, samples=shape_lat, vae=shape_vae)
        _sync()
        t["shape_decode"] = time.perf_counter() - t0 - t["structure"] - t["shape"]
        if preview == "vertex_color":
            if texture_vae is None:
                raise ValueError("preview=vertex_color needs texture_vae")
            from comfy_extras.nodes_mesh_postprocess import PaintMesh
            pos_t, neg_t, tex_lat = N.call(T2.Trellis2TextureStage, positive=pos, negative=neg, shape_latent=shape_lat)
            tex = N.ksample(model, tex_lat, [s + 1 for s in kseeds], tex_steps, cfg, sampler_name, scheduler,
                            pos_t, neg_t)
            voxc = N.call(T2.VaeDecodeTextureTrellis, samples=tex, vae=texture_vae, shape_subdivides=subs)[0]
            mesh = N.call(PaintMesh, mesh=mesh, voxel_colors=voxc)[0]
            _sync()
            t["texture"] = time.perf_counter() - t0 - sum(t.values())
        tiles, labels = [], []
        dev = comfy.model_management.get_torch_device()
        for j, (v, f, col) in enumerate(N.mesh_items(mesh)):
            c = col[:, :3].clamp(0, 1) ** (1 / 2.2) if col is not None else None  # linear -> sRGB
            tiles.append(R.render_mesh(v, f, c, size=preview_size, device=dev))
            labels.append(f"#{keep[j]}  seed {kseeds[j]}")
        g = R.grid(tiles, labels)
        _sync()
        t["render"] = time.perf_counter() - t0 - sum(t.values())
        state = {"positive": pos, "negative": neg, "shape_latent": shape_lat, "keep": keep, "seeds": kseeds,
                 "n": n, "seed": seed}
        info = (f"{len(keep)}/{n} variations kept (dropped {dropped}); voxels {counts}; " +
                ", ".join(f"{k} {v:.2f}s" for k, v in t.items()) + f"; total {sum(t.values()):.2f}s")
        return (state, mesh, g.unsqueeze(0), torch.stack(tiles), info)


class VoyagerTrellisRefine:
    """The chosen variation -> full textured GLB: continue its 512 shape latent through the 1024 cascade (or stay at
    512), texture flow, decode, then our fast export (falls back to the native export chain)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "shape_vae": ("VAE",),
            "texture_vae": ("VAE",),
            "variations": ("VOYAGER_TRELLIS_VARIATIONS",),
            "index": ("INT", {"default": 0, "min": 0, "max": 31, "tooltip": "The #label in the variations grid."}),
            "resolution": (["1024", "512"], {"default": "1024"}),
            "hr_steps": _steps(FAST["hr_steps"], "Shape 1024 steps."),
            "tex_steps": _steps(FAST["tex_steps"], "Texture steps."),
            "cfg": ("FLOAT", {"default": FAST["cfg"], "min": 0.0, "max": 20.0, "step": 0.1}),
            **_sampler_inputs(),
            "target_tris": ("INT", {"default": 700000, "min": 1000, "max": 2_000_000, "step": 1000}),
            "tex_size": ("INT", {"default": 2048, "min": 256, "max": 8192, "step": 256}),
            "export_backend": (["auto", "voyager", "native"], {"default": "auto"}),
            "filename_prefix": ("STRING", {"default": "3d/voyager_trellis"}),
        }}

    RETURN_TYPES = ("MESH", "VOXEL", "STRING", "STRING")
    RETURN_NAMES = ("mesh", "voxel_colors", "glb_path", "info")
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY
    DESCRIPTION = "Refine one variation into a textured GLB (fast export)."

    def run(self, model, shape_vae, texture_vae, variations, index, resolution, hr_steps, tex_steps, cfg,
            sampler_name, scheduler, target_tris, tex_size, export_backend, filename_prefix):
        T2 = N.T2
        st = variations
        if index not in st["keep"]:
            raise ValueError(f"variation #{index} is not available (kept: {st['keep']})")
        j = st["keep"].index(index)
        seed = st["seeds"][j]
        pos, neg = st["positive"], st["negative"]
        item = N.slice_sparse_latent(st["shape_latent"], j)
        t = {}
        _sync()
        t0 = time.perf_counter()
        if resolution == "1024":
            pos_u, neg_u, up = N.call(T2.Trellis2UpsampleStage, positive=pos, negative=neg, shape_latent=item,
                                      vae=shape_vae, target_resolution=1024)
            shape_lat = N.ksample(model, up, [seed], hr_steps, cfg, sampler_name, scheduler, pos_u, neg_u)
        else:
            shape_lat = item
        _sync()
        t["shape_hr"] = time.perf_counter() - t0
        mesh, subs = N.call(T2.VaeDecodeShapeTrellis, samples=shape_lat, vae=shape_vae)
        pos_t, neg_t, tex_lat = N.call(T2.Trellis2TextureStage, positive=pos, negative=neg, shape_latent=shape_lat)
        tex = N.ksample(model, tex_lat, [seed + 1], tex_steps, cfg, sampler_name, scheduler, pos_t, neg_t)
        voxc = N.call(T2.VaeDecodeTextureTrellis, samples=tex, vae=texture_vae, shape_subdivides=subs)[0]
        _sync()
        t["texture_and_decode"] = time.perf_counter() - t0 - t["shape_hr"]
        v, f, _ = N.mesh_items(mesh)[0]
        coords, feats, res = N.voxel_item(voxc, 0)
        path, ui = _save_path(filename_prefix)
        r = FX.export_item(v, f, coords, feats, res, path, "full", target_tris, tex_size, export_backend)
        t["export"] = r["seconds"]
        info = (f"variation #{index} seed {seed} @ {resolution}; export={r['backend']}; " +
                ", ".join(f"{k} {v:.2f}s" for k, v in t.items()) + f"; total {sum(t.values()):.2f}s")
        return {"ui": {"3d": [ui], "text": [info]}, "result": (mesh, voxc, path, info)}


class VoyagerFastExport:
    """Drop-in for the native textured-GLB chain (Remesh -> Decimate -> Normals -> Unwrap -> Bake -> Apply -> Save):
    takes the decoded MESH + texture VOXEL and writes GLB(s) with our fast export."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "mesh": ("MESH", {"tooltip": "From VaeDecodeShapeTrellis (the dense decoded mesh)."}),
            "voxel_colors": ("VOXEL", {"tooltip": "From VaeDecodeTextureTrellis."}),
            "mode": (["full", "preview"], {"default": "full",
                                           "tooltip": "full: UVs + baked PBR textures. preview: vertex colours."}),
            "target_tris": ("INT", {"default": 700000, "min": 1000, "max": 2_000_000, "step": 1000}),
            "tex_size": ("INT", {"default": 2048, "min": 256, "max": 8192, "step": 256}),
            "backend": (["auto", "voyager", "native"], {"default": "auto"}),
            "filename_prefix": ("STRING", {"default": "3d/voyager_trellis"}),
        }}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("glb_paths", "info")
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = CATEGORY
    DESCRIPTION = "Fast textured GLB export for native TRELLIS.2 outputs (replaces the 7-node native chain)."

    def run(self, mesh, voxel_colors, mode, target_tris, tex_size, backend, filename_prefix):
        paths, uis, rows = [], [], []
        for i, (v, f, _) in enumerate(N.mesh_items(mesh)):
            coords, feats, res = N.voxel_item(voxel_colors, i)
            if coords.shape[0] == 0 or f.numel() == 0:
                rows.append(f"item {i}: empty, skipped")
                continue
            path, ui = _save_path(filename_prefix)
            r = FX.export_item(v, f, coords, feats, res, path, mode, target_tris, tex_size, backend)
            paths.append(path)
            uis.append(ui)
            rows.append(f"item {i}: {r['backend']} {r['seconds']:.2f}s")
        info = "; ".join(rows)
        return {"ui": {"3d": uis, "text": [info]}, "result": ("\n".join(paths), info)}


NODE_CLASS_MAPPINGS = {
    "VoyagerTrellisVariations": VoyagerTrellisVariations,
    "VoyagerTrellisRefine": VoyagerTrellisRefine,
    "VoyagerFastExport": VoyagerFastExport,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "VoyagerTrellisVariations": "Voyager TRELLIS.2 Variations (fast preview)",
    "VoyagerTrellisRefine": "Voyager TRELLIS.2 Refine -> GLB",
    "VoyagerFastExport": "Voyager Fast GLB Export (TRELLIS.2)",
}
