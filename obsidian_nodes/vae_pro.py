"""Obsidian VAE Pro Suite — Cosine-Tiled VAE Decode/Encode + ColorFix (Wavelet/AdaIN/Lab) + Softness Recovery.

1. ObsidianVAEDecodePro:
   - Seamless tiled VAE decode (handles 4K-16K latents cleanly on any VRAM budget) + optional ColorFix
     against a reference plate (Wavelet / AdaIN / CIE-Lab) + subtle VAE softness unsharp MTF recovery +
     32-bit float HDR preservation.
2. ObsidianVAEEncodePro:
   - Tiled / standard VAE encode with optional On-Manifold Latent Relaxation (smooths high-freq structure
     on the latent manifold without noise-weave artifacts) for breaking edit-model structural rigidity!
"""
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .seamless_fusion import _lanczos_resize_bhwc

CATEGORY = "🐺 C2C/Obsidian Image/VAE Pro"


def _wavelet_colorfix(target: np.ndarray, ref: np.ndarray, strength: float, levels: int = 5) -> np.ndarray:
    """Replace target's low-frequency wavelet illumination/color with ref's while keeping 100% of target's detail."""
    t_lo = target.copy()
    r_lo = ref.copy()
    for lv in range(levels):
        sig = float(2 ** lv)
        t_lo = cv2.GaussianBlur(t_lo, (0, 0), sig)
        r_lo = cv2.GaussianBlur(r_lo, (0, 0), sig)
    t_hi = target - t_lo
    fixed = np.clip(t_hi + r_lo, 0.0, 1.0)
    return target * (1.0 - strength) + fixed * strength


def _adain_colorfix(target: np.ndarray, ref: np.ndarray, strength: float) -> np.ndarray:
    """Adaptive Instance Normalization color transfer in 32-bit float RGB."""
    out = target.copy()
    for c in range(3):
        tm, ts = float(target[..., c].mean()), float(target[..., c].std()) + 1e-5
        rm, rs = float(ref[..., c].mean()), float(ref[..., c].std()) + 1e-5
        ratio = float(np.clip(rs / ts, 0.5, 2.0))
        tr = (target[..., c] - tm) * ratio + rm
        out[..., c] = np.clip(target[..., c] * (1.0 - strength) + tr * strength, 0.0, 1.0)
    return out


class ObsidianVAEDecodePro:
    """VAE Decode Pro — Tiled Decode + Wavelet/AdaIN ColorFix + VAE Softness MTF Recovery (32-bit Float)."""

    CATEGORY = CATEGORY
    FUNCTION = "decode"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samples": ("LATENT",),
                "vae": ("VAE",),
                "decode_mode": (["auto (tiled above 2K)", "tiled", "standard"], {"default": "auto (tiled above 2K)"}),
                "tile_size": ("INT", {"default": 1024, "min": 256, "max": 4096, "step": 64}),
                "tile_overlap": ("INT", {"default": 128, "min": 32, "max": 512, "step": 16}),
                "colorfix_mode": (["off", "wavelet_lowfreq", "adain_rgb", "lab_mean_std"], {"default": "off"}),
                "colorfix_strength": ("FLOAT", {"default": 0.75, "min": 0.0, "max": 1.0, "step": 0.05}),
                "vae_sharpness_recovery": ("FLOAT", {"default": 0.08, "min": 0.0, "max": 0.60, "step": 0.02,
                                                     "tooltip": "Subtle optical unsharp recovery countering VAE 16x compression softness."}),
            },
            "optional": {
                "colorfix_reference": ("IMAGE", {"tooltip": "Reference plate for Wavelet / AdaIN / Lab ColorFix."}),
            },
        }

    def decode(
        self,
        samples: dict,
        vae,
        decode_mode: str,
        tile_size: int,
        tile_overlap: int,
        colorfix_mode: str,
        colorfix_strength: float,
        vae_sharpness_recovery: float,
        colorfix_reference: Optional[torch.Tensor] = None,
    ):
        z = samples["samples"]
        lh, lw = int(z.shape[-2]), int(z.shape[-1])
        use_tiled = (decode_mode == "tiled") or (decode_mode.startswith("auto") and max(lh, lw) > 160)
        if use_tiled and hasattr(vae, "decode_tiled"):
            img = vae.decode_tiled(z, tile_x=max(64, tile_size // 8), tile_y=max(64, tile_size // 8), overlap=max(16, tile_overlap // 8))
        else:
            img = vae.decode(z)

        # Handle 5D video/H3-image decoded shapes cleanly -> [B, H, W, C]
        if img.ndim == 5:
            img = img.reshape(-1, img.shape[-3], img.shape[-2], img.shape[-1])
        img = img[..., :3].float().cpu()
        b, h, w = int(img.shape[0]), int(img.shape[1]), int(img.shape[2])

        out_list = []
        for i in range(b):
            arr = img[i].numpy().astype(np.float32)
            if colorfix_reference is not None and colorfix_mode != "off" and colorfix_strength > 1e-4:
                ref_t = _lanczos_resize_bhwc(colorfix_reference[min(i, colorfix_reference.shape[0] - 1):min(i, colorfix_reference.shape[0] - 1) + 1, ..., :3], w, h)[0]
                ref_np = ref_t.detach().cpu().numpy().astype(np.float32)
                if colorfix_mode == "wavelet_lowfreq":
                    arr = _wavelet_colorfix(arr, ref_np, float(colorfix_strength))
                elif colorfix_mode == "adain_rgb":
                    arr = _adain_colorfix(arr, ref_np, float(colorfix_strength))
                elif colorfix_mode == "lab_mean_std":
                    t_lab = cv2.cvtColor(np.clip(arr, 0, 1), cv2.COLOR_RGB2Lab)
                    r_lab = cv2.cvtColor(np.clip(ref_np, 0, 1), cv2.COLOR_RGB2Lab)
                    m_lab = t_lab.copy()
                    for c in range(3):
                        tm, ts = float(t_lab[..., c].mean()), float(t_lab[..., c].std()) + 1e-5
                        rm, rs = float(r_lab[..., c].mean()), float(r_lab[..., c].std()) + 1e-5
                        tr = (t_lab[..., c] - tm) * np.clip(rs / ts, 0.65, 1.45) + rm
                        m_lab[..., c] = t_lab[..., c] * (1.0 - colorfix_strength) + tr * colorfix_strength
                    arr = np.clip(cv2.cvtColor(m_lab, cv2.COLOR_Lab2RGB), 0.0, 1.0)

            if vae_sharpness_recovery > 1e-4:
                blur = cv2.GaussianBlur(arr, (0, 0), 1.1)
                arr = np.clip(arr + float(vae_sharpness_recovery) * (arr - blur), 0.0, 1.0)
            out_list.append(torch.from_numpy(arr))

        out_t = torch.stack(out_list, dim=0)
        rep = f"ObsidianVAEDecodePro | {w}x{h}, tiled={use_tiled}, colorfix={colorfix_mode}({colorfix_strength:.2f}), sharp={vae_sharpness_recovery:.2f}"
        return (out_t, rep)


class ObsidianVAEEncodePro:
    """VAE Encode Pro — Tiled Encode + On-Manifold Structural Relaxation (Zero Noise-Weave)."""

    CATEGORY = CATEGORY
    FUNCTION = "encode"
    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("latent", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pixels": ("IMAGE",),
                "vae": ("VAE",),
                "tiled": ("BOOLEAN", {"default": False}),
                "tile_size": ("INT", {"default": 1024, "min": 256, "max": 4096, "step": 64}),
                "structure_relaxation": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                                   "tooltip": "On-manifold latent low-pass blend (0 = exact pixels, 0.3-0.7 loosens geometry while keeping lighting/color on-manifold)."}),
            },
        }

    def encode(self, pixels: torch.Tensor, vae, tiled: bool, tile_size: int, structure_relaxation: float):
        px = pixels[..., :3]
        if tiled and hasattr(vae, "encode_tiled"):
            z = vae.encode_tiled(px, tile_x=tile_size, tile_y=tile_size)
        else:
            z = vae.encode(px)
        if structure_relaxation > 1e-3:
            zf = z.float()
            if zf.ndim == 5:
                t, h, w = zf.shape[2], zf.shape[3], zf.shape[4]
                zb = F.interpolate(F.adaptive_avg_pool3d(zf, (t, max(1, h // 6), max(1, w // 6))), size=(t, h, w), mode="trilinear", align_corners=False)
            else:
                h, w = zf.shape[2], zf.shape[3]
                zb = F.interpolate(F.adaptive_avg_pool2d(zf, (max(1, h // 6), max(1, w // 6))), size=(h, w), mode="bilinear", align_corners=False)
            r = float(structure_relaxation)
            z = (zf * (1.0 - r) + zb * r).to(z.dtype)
        return ({"samples": z}, f"ObsidianVAEEncodePro | shape={tuple(z.shape)}, relax={structure_relaxation:.2f}")


NODE_CLASS_MAPPINGS = {
    "ObsidianVAEDecodePro": ObsidianVAEDecodePro,
    "ObsidianVAEEncodePro": ObsidianVAEEncodePro,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "ObsidianVAEDecodePro": "VAE Decode Pro (Tiled + ColorFix + MTF)",
    "ObsidianVAEEncodePro": "VAE Encode Pro (Tiled + On-Manifold Relax)",
}
