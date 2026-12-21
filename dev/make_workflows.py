"""Generate the API-format example workflows in ../workflows/ (run: python dev/make_workflows.py).

API format (the /prompt payload) is what we test headless on Modal; ComfyUI's frontend also opens it (drag the
file onto the canvas). Graph mirrors Comfy-Org's template 3d_pixal3d_trellis2_image_to_model.json (TRELLIS.2 branch).
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "workflows")
UNET = "trellis_2_turbo_bf16.safetensors"   # ours; Comfy-Org's trellis_2_bf16.safetensors works the same
SHAPE_VAE = "trellis_2_shape_vae_bf16.safetensors"
TEX_VAE = "trellis_2_texture_vae_bf16.safetensors"
DINO = "dino_v3_vit_l.safetensors"
# rc2: stock sparse-structure flow (12 steps, CFG 7.5 + the template's CFGOverride / RescaleCFG chain); distilled shape
# flows (4 steps, CFG 1); stock texture flow at its default 12 steps.
FAST = {"steps": (12, 4, 4, 12), "cfg": 1.0, "ss_cfg": 7.5, "sampler": "euler",
        "scheduler": ("normal", "normal", "simple", "normal")}


class G:
    def __init__(self):
        self.p = {}

    def n(self, i, ct, **inp):
        self.p[str(i)] = {"class_type": ct, "inputs": inp, "_meta": {"title": ct}}
        return [str(i), 0]

    @staticmethod
    def o(i, k):
        return [str(i), k]


def _front(g, image):
    g.n(1, "LoadImage", image=image)
    g.n(2, "ImageCropToMask", images=g.o(1, 0), masks=g.o(1, 1), width=1024, height=1024, pad_factor=1.0, grow_mask=0,
        background="#000000")
    g.n(3, "CLIPVisionLoader", clip_name=DINO)
    g.n(5, "UNETLoader", unet_name=UNET, weight_dtype="default")
    g.n(6, "VAELoader", vae_name=SHAPE_VAE)
    g.n(7, "VAELoader", vae_name=TEX_VAE)


def stock_sampling(g, seed=42):
    """Stock nodes only: 4 KSamplers at the Turbo settings (structure: stock 12 steps CFG 7.5 with the template's
    guidance chain; shapes 4 steps CFG 1; texture 12 steps CFG 1). Returns (decoded mesh, texture voxel) node refs."""
    s, cfg, smp, sch = FAST["steps"], FAST["cfg"], FAST["sampler"], FAST["scheduler"]
    g.n(4, "Trellis2Conditioning", clip_vision_model=g.o(3, 0), image=g.o(2, 0))
    if FAST["ss_cfg"] != 1.0:  # template guidance chain for the (stock) sparse-structure flow
        g.n(10, "CFGOverride", model=g.o(5, 0), cfg=1.0, start_percent=0.667, end_percent=1.0)
        g.n(11, "RescaleCFG", model=g.o(10, 0), multiplier=0.7)
        g.n(12, "ModelSamplingSD3", model=g.o(11, 0), shift=5.0)
    else:
        g.n(12, "ModelSamplingSD3", model=g.o(5, 0), shift=5.0)
    g.n(20, "EmptyTrellis2LatentStructure", batch_size=1)
    g.n(21, "KSampler", model=g.o(12, 0), seed=seed, steps=s[0], cfg=FAST["ss_cfg"], sampler_name=smp, scheduler=sch[0],
        positive=g.o(4, 0), negative=g.o(4, 1), latent_image=g.o(20, 0), denoise=1.0)
    g.n(22, "VaeDecodeStructureTrellis2", samples=g.o(21, 0), vae=g.o(6, 0), resolution="32")
    g.n(23, "Trellis2ShapeStage", positive=g.o(4, 0), negative=g.o(4, 1), voxel=g.o(22, 0))
    g.n(24, "KSampler", model=g.o(5, 0), seed=seed, steps=s[1], cfg=cfg, sampler_name=smp, scheduler=sch[1],
        positive=g.o(23, 0), negative=g.o(23, 1), latent_image=g.o(23, 2), denoise=1.0)
    g.n(25, "Trellis2UpsampleStage", positive=g.o(23, 0), negative=g.o(23, 1), shape_latent=g.o(24, 0), vae=g.o(6, 0),
        target_resolution=1024)
    g.n(26, "KSampler", model=g.o(5, 0), seed=seed, steps=s[2], cfg=cfg, sampler_name=smp, scheduler=sch[2],
        positive=g.o(25, 0), negative=g.o(25, 1), latent_image=g.o(25, 2), denoise=1.0)
    g.n(27, "VaeDecodeShapeTrellis", samples=g.o(26, 0), vae=g.o(6, 0))
    g.n(28, "Trellis2TextureStage", positive=g.o(25, 0), negative=g.o(25, 1), shape_latent=g.o(26, 0))
    g.n(29, "KSampler", model=g.o(5, 0), seed=seed + 1, steps=s[3], cfg=cfg, sampler_name=smp, scheduler=sch[3],
        positive=g.o(28, 0), negative=g.o(28, 1), latent_image=g.o(28, 2), denoise=1.0)
    g.n(30, "VaeDecodeTextureTrellis", samples=g.o(29, 0), vae=g.o(7, 0), shape_subdivides=g.o(27, 1))
    return g.o(27, 0), g.o(30, 0)


def wf_stock(image="example.png", tex_size=2048, seed=42):
    """1. Our fast settings with the stock nodes only, stock textured export (the template's chain)."""
    g = G()
    _front(g, image)
    mesh, vox = stock_sampling(g, seed)
    g.n(41, "RemeshMesh", mesh=mesh, resolution=768, **{"sign_mode": "solid", "sign_mode.fill": 20.0,
                                                       "sign_mode.qef": False},
        band=1.0, project_back=0.0, fix_poles=False, smooth_iters=20, drop_small_components=0.01,
        precluster_max_verts=20_000_000)
    g.n(42, "DecimateMesh", mesh=g.o(41, 0), target_face_count=700_000, placement_mode="midpoint")
    g.n(43, "MeshSmoothNormals", mesh=g.o(42, 0), crease_angle=180.0)
    g.n(44, "UnwrapMesh", mesh=g.o(43, 0), segmenter="pec", resolution=tex_size, padding=1, weld_distance=0.0002)
    g.n(45, "BakeTextureFromVoxel", mesh=g.o(44, 0), voxel_colors=vox, texture_size=tex_size, reference_mesh=mesh)
    g.n(46, "ApplyTextureToMesh", mesh=g.o(44, 0), base_color=g.o(45, 0), metallic=g.o(45, 1), roughness=g.o(45, 2))
    g.n(47, "SaveGLB", mesh=g.o(46, 0), filename_prefix="3d/trellis2_turbo_stock")
    return g.p


def wf_fast_export(image="example.png", seed=42):
    """2. Same stock sampling, but the 7-node native export replaced by one VoyagerFastExport node."""
    g = G()
    _front(g, image)
    mesh, vox = stock_sampling(g, seed)
    g.n(50, "VoyagerFastExport", mesh=mesh, voxel_colors=vox, mode="full", target_tris=700000, tex_size=2048,
        backend="auto", filename_prefix="3d/trellis2_turbo_fastexport")
    return g.p


def wf_variations_refine(image="example.png", seed=0, n=10, index=0, preview="shape"):
    """3. Our nodes: 10 fast variations -> grid preview -> refine #index -> textured GLB."""
    g = G()
    _front(g, image)
    g.n(60, "VoyagerTrellisVariations", model=g.o(5, 0), clip_vision=g.o(3, 0), shape_vae=g.o(6, 0),
        texture_vae=g.o(7, 0), image=g.o(2, 0), n=n, seed=seed, preview=preview, ss_steps=FAST["steps"][0], shape_steps=4,
        tex_steps=12, cfg=1.0, sampler_name="euler", scheduler="normal", preview_size=256, ss_cfg=FAST["ss_cfg"])
    g.n(61, "SaveImage", images=g.o(60, 2), filename_prefix="voyager_trellis/variations")
    g.n(62, "VoyagerTrellisRefine", model=g.o(5, 0), shape_vae=g.o(6, 0), texture_vae=g.o(7, 0),
        variations=g.o(60, 0), index=index, resolution="1024", hr_steps=4, tex_steps=12, cfg=1.0,
        sampler_name="euler", scheduler="normal", target_tris=700000, tex_size=2048, export_backend="auto",
        filename_prefix="3d/voyager_trellis")
    return g.p


WORKFLOWS = {
    "trellis2_turbo_stock_nodes_api.json": wf_stock,
    "trellis2_turbo_fast_export_api.json": wf_fast_export,
    "voyager_variations_refine_api.json": wf_variations_refine,
}

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, fn in WORKFLOWS.items():
        with open(os.path.join(OUT, name), "w") as fh:
            json.dump(fn(), fh, indent=1)
        print("wrote", name)
