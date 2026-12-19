"""ComfyUI-ObsidianImage — All-in-One Rust-Accelerated Image Model Studio, Seamless Fusion & Guidance Suite.

Built by Code2Collapse for production-grade local image generation & VFX element editing across:
MiniMax H3 Image, Qwen Image 2.1, Flux 2/3 Klein, Fibo 2.0, Anima 2.0, Ideogram 4.6, Kromoss, MOSS, SD3.5 & SDXL.
"""
from __future__ import annotations

import logging

_LOG = logging.getLogger("ComfyUI-ObsidianImage")

NODE_CLASS_MAPPINGS: dict = {}
NODE_DISPLAY_NAME_MAPPINGS: dict = {}

_MODULES = (
    ".obsidian_nodes.seamless_fusion",
    ".obsidian_nodes.inpainting_pro",
    ".obsidian_nodes.conditioning_pro",
    ".obsidian_nodes.diffusion_pro",
    ".obsidian_nodes.texture_detail_pro",
    ".obsidian_nodes.vae_pro",
    ".obsidian_nodes.lora_studio",
    ".obsidian_nodes.model_studios",
)

import importlib

for _mod_name in _MODULES:
    try:
        _mod = importlib.import_module(_mod_name, package=__name__)
        NODE_CLASS_MAPPINGS.update(getattr(_mod, "NODE_CLASS_MAPPINGS", {}))
        NODE_DISPLAY_NAME_MAPPINGS.update(getattr(_mod, "NODE_DISPLAY_NAME_MAPPINGS", {}))
    except Exception as _exc:
        _LOG.warning("[ObsidianImage] Failed to load %s: %s", _mod_name, _exc)

try:
    import obsidian_image_rs  # noqa: F401
    _LOG.info("[ObsidianImage] Loaded %d nodes (Rust Rayon f32 engine: ACTIVE)", len(NODE_CLASS_MAPPINGS))
except Exception:
    _LOG.info("[ObsidianImage] Loaded %d nodes (Rust engine not built; using Python/OpenCV f32 fallback. Run ./build_rust.sh for 10x speedup.)", len(NODE_CLASS_MAPPINGS))

WEB_DIRECTORY = "./web"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
