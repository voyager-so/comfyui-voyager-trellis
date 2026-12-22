# Voyager TRELLIS.2 Turbo for ComfyUI

Fast image-to-3D on top of ComfyUI's **native** TRELLIS.2 support: ten previews of one image in one batch, refine
the one you like into a textured GLB, and a one-node fast GLB export that replaces the native 7-node chain.

Works with [TRELLIS.2-Turbo](https://huggingface.co/voyager-so/TRELLIS.2-Turbo) (`trellis_2_turbo_bf16.safetensors`)
and with Comfy-Org's `trellis_2_bf16.safetensors`. Requires **ComfyUI 0.45.5 or newer** (tested on v0.45.5,
`03d670be`).

**Up to 4.5× faster than stock TRELLIS.2 in ComfyUI** for a textured GLB using Turbo weights and the Voyager node pack with `VoyagerFastExport`.

We compared stock nodes and native export with the full Turbo package. Both workflows targeted 700,000 triangles and 2048² textures. Times are medians of nine warm runs per workflow.

## Nodes

| node | inputs | outputs |
|---|---|---|
| **Voyager TRELLIS.2 Variations** (`VoyagerTrellisVariations`) | MODEL, CLIP_VISION (DINOv3), shape VAE, IMAGE (cropped like the stock graph), n=10, seed, preview = shape / vertex_color, steps (4), CFG (1) | variations (for Refine), MESH batch, labelled preview grid, per-variation previews, info |
| **Voyager TRELLIS.2 Refine -> GLB** (`VoyagerTrellisRefine`) | MODEL, shape VAE, texture VAE, variations, index (the grid's `#k`), resolution 1024 / 512, steps, target tris, texture size, export backend | dense MESH, texture VOXEL, GLB path |
| **Voyager Fast GLB Export** (`VoyagerFastExport`) | MESH (from VaeDecodeShapeTrellis), VOXEL (from VaeDecodeTextureTrellis), full / preview, target tris, texture size | GLB paths |

- Variations batch all seeds through the sparse-structure and 512 shape passes, one seed per item (variation *k* =
  seed + *k*). Empty or degenerate structures are dropped and reported, instead of failing the whole batch the way
  a native batch does (`Non-contiguous Trellis2 batch ids`).
- Refine continues the picked variation's own 512 shape latent (so the GLB matches its preview) through the native
  upsample stage, the 1024 shape pass and the texture pass.
- Export backend `auto` uses our fast exporter (vendored in `_vendor/turbo_export`) and falls back to ComfyUI's native
  chain (Remesh -> Decimate -> Normals -> Unwrap -> Bake -> Apply) when its dependencies are missing.

All nodes use the stock loaders (`Load Diffusion Model`, `Load VAE` x2, `Load CLIP Vision`) and call ComfyUI's own
TRELLIS.2 code; nothing in ComfyUI is patched.

## Workflows (`workflows/`, API format: drag onto the canvas)

- `trellis2_turbo_stock_nodes_api.json`: stock nodes only, Turbo settings (shapes 4 steps CFG 1; structure 12 steps CFG 7.5 with the template's guidance chain; texture 12),
  native textured export.
- `trellis2_turbo_fast_export_api.json`: same, with the native export replaced by `VoyagerFastExport`.
- `voyager_variations_refine_api.json`: Variations (10) -> grid -> Refine #0 -> GLB.

The workflows pass the input image's mask to `ImageCropToMask`.

Model files: `models/diffusion_models/trellis_2_turbo_bf16.safetensors` (or Comfy-Org's `trellis_2_bf16`),
`models/vae/trellis_2_shape_vae_bf16.safetensors`, `models/vae/trellis_2_texture_vae_bf16.safetensors`,
`models/clip_vision/dino_v3_vit_l.safetensors` (from Comfy-Org/TRELLIS.2).

## Triangle budget

Textured GLBs target **700,000 triangles** with 2048² textures. The final count depends on the mesh.
Set `target_tris` to `50000` in Refine or Fast Export for a low-poly preview.
Smooth surfaces can look faceted at this setting.

## Install

```
comfy node install comfyui-voyager-trellis
```
or clone into `ComfyUI/custom_nodes/` and `pip install -r requirements.txt` (warp-lang, meshoptimizer, xatlas,
opencv; only the fast export needs them).

MIT licence. DINOv3 (the image encoder) has its own licence: see the model card.
