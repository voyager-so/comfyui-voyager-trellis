# Voyager TRELLIS.2 Turbo for ComfyUI

Generate ten 3D previews from one image, refine your pick into a textured GLB, or use Voyager Fast GLB Export with an existing TRELLIS.2 graph. The pack uses ComfyUI's native TRELLIS.2 nodes and requires ComfyUI 0.45.5 or later.

Get the [TRELLIS.2-Turbo weights](https://huggingface.co/voyager-so/TRELLIS.2-Turbo) or try the hosted version at [Voyager](https://voyager.so).

## Triangle budget

Textured GLBs target **700,000 triangles** with 2048² textures. The final count depends on the mesh.
Set `target_tris` to `50000` in Refine or Fast Export for a faster, low-poly preview.
Smooth surfaces can look faceted at this setting.

## Install

```bash
comfy node install comfyui-voyager-trellis
```

For a manual install, run these commands from your ComfyUI directory with its Python environment active, then restart ComfyUI.

```bash
git clone https://github.com/voyager-so/comfyui-voyager-trellis.git custom_nodes/comfyui-voyager-trellis
python -m pip install -r custom_nodes/comfyui-voyager-trellis/requirements.txt
```

## Quickstart

1. Put `trellis_2_turbo_bf16.safetensors` from the [Turbo model's `comfyui/` directory](https://huggingface.co/voyager-so/TRELLIS.2-Turbo/tree/main/comfyui) in `ComfyUI/models/diffusion_models/`.
2. From [Comfy-Org/TRELLIS.2](https://huggingface.co/Comfy-Org/TRELLIS.2), put `trellis_2_shape_vae_bf16.safetensors` and `trellis_2_texture_vae_bf16.safetensors` in `ComfyUI/models/vae/`, and `dino_v3_vit_l.safetensors` in `ComfyUI/models/clip_vision/`.
3. Drag the [Variations → Refine workflow](workflows/voyager_variations_refine_api.json) onto the canvas, select an input image and queue it. Read the numbered preview grid, then set the index on **Voyager TRELLIS.2 Refine → GLB** and queue again. The pack also includes [stock-node and fast-export examples](workflows/).

## Credits

The node code is [MIT licensed](LICENSE). Voyager builds on Microsoft TRELLIS.2 (MIT) and credits SMD-TRELLIS.2 for the merged 1024 shape LoRA. Voyager has no affiliation with or endorsement from Microsoft. DINOv3 has its own licence. [Microsoft TRELLIS.2](https://github.com/microsoft/TRELLIS.2) · [SMD-TRELLIS.2](https://huggingface.co/zjwfufu/SMD-TRELLIS.2) · [Model and licence details](https://huggingface.co/voyager-so/TRELLIS.2-Turbo)
