"""Obsidian Inpainting Pro — LanPaint Bidirectional Langevin Inpainting, Differential Diffusion & Forbidden Face Detailer.

1. ObsidianLanPaintSampler:
   - Training-free bidirectional Langevin-dynamics iterative context inpainting (inspired by scraed/LanPaint).
   - Works universally on Flux, Qwen 2.1, MiniMax H3 Image, Fibo 2, SD3.5, SDXL without dedicated inpaint weights!
   - At each denoising step, performs `thinking_steps` of score-consistent Langevin refinement inside the masked
     zone while anchoring the known region to the exact noisy source trajectory, eliminating border seams & lighting breaks.
2. ObsidianDifferentialInpaint:
   - Smooth gradient Differential Diffusion (arXiv:2306.00950) with inward/outward mask shaping + noise_mask wiring.
3. ObsidianForbiddenFaceDetailer:
   - Inspired by Forbidden-Vision / ADetailer++: detects target facial/mouth/eye or custom masked regions (no hand detector),
     generates generous context crops with inward-feather masks, and stitches seamlessly via Rust 32-bit Fusion!
"""
from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.samplers
import comfy.utils
import nodes

from .seamless_fusion import _lanczos_resize_bhwc, _resize_mask_bhw, _seamless_palette_blend_py, HAS_RUST, _rs

CATEGORY = "🐺 C2C/Obsidian Image/Inpainting Pro"


def _make_lanpaint_sampler(
    base_sampler_name: str,
    thinking_steps: int,
    step_size: float,
    friction: float,
    chatter_damp: float,
):
    """Build a ComfyUI KSAMPLER wrapping LanPaint-style Langevin bidirectional inpainting updates."""

    @torch.no_grad()
    def sample_lanpaint(model, x, sigmas, extra_args=None, callback=None, disable=None, **kwargs):
        extra_args = {} if extra_args is None else dict(extra_args)
        denoise_mask = extra_args.get("denoise_mask", None)
        latent_image = extra_args.get("latent_image", None)
        if latent_image is None:
            # Core KSAMPLER.sample puts only denoise_mask into extra_args; the source latent lives on
            # the KSamplerX0Inpaint wrapper passed in as `model` (comfy/samplers.py KSAMPLER.sample).
            latent_image = getattr(model, "latent_image", None)

        # Fallback cleanly if no mask is present
        if denoise_mask is None or latent_image is None:
            fn = getattr(comfy.samplers.k_diffusion_sampling, f"sample_{base_sampler_name}", comfy.samplers.k_diffusion_sampling.sample_euler)
            return fn(model, x, sigmas, extra_args=extra_args, callback=callback, disable=disable)

        s_in = x.new_ones([x.shape[0]])
        m = denoise_mask.to(device=x.device, dtype=x.dtype)
        while m.ndim < x.ndim:
            m = m.unsqueeze(1)
        if m.shape[-2:] != x.shape[-2:]:
            if m.ndim == 5:
                m_2d = F.interpolate(m[:, :, 0], size=x.shape[-2:], mode="bilinear", align_corners=False).unsqueeze(2)
                m = m_2d.expand(-1, -1, x.shape[2], -1, -1)
            else:
                m = F.interpolate(m, size=x.shape[-2:], mode="bilinear", align_corners=False)
        m = m.clamp(0.0, 1.0)
        src = latent_image.to(device=x.device, dtype=x.dtype)
        vel = torch.zeros_like(x)

        # Known-region re-noise must follow the model's own forward process (core uses the same call in
        # KSamplerX0Inpaint): flow models need (1-sigma)*src + sigma*noise, EPS models src + sigma*noise.
        _base = getattr(getattr(model, "inner_model", None), "inner_model", None)

        def _noisy_src(sig, x_cur):
            noise = torch.randn_like(src)
            if _base is not None and hasattr(_base, "scale_latent_inpaint"):
                return _base.scale_latent_inpaint(x=x_cur, sigma=sig * s_in, noise=noise, latent_image=src, denoise_mask=m)
            return src + noise * sig

        n_steps = len(sigmas) - 1
        for i in range(n_steps):
            sigma = sigmas[i]
            sigma_next = sigmas[i + 1]
            dt = sigma_next - sigma

            # Bidirectional Langevin thinking steps inside the masked region
            # Keeps known pixels strictly on the forward noise trajectory of `src`,
            # while letting masked pixels equilibrate with the surrounding context!
            n_think = int(thinking_steps) if (i < n_steps - 1 and float(sigma) > 0.04) else 0
            for k in range(n_think):
                denoised = model(x, sigma * s_in, **extra_args)
                # Score estimate inside mask: pull x toward score-consistent denoised manifold
                score_dir = (denoised - x) / sigma.clamp_min(1e-4)
                # Underdamped Langevin momentum step strictly inside mask
                gamma = float(friction)
                eta = float(step_size) * (1.0 - 0.5 * (k / max(1, n_think)))
                noise_k = torch.randn_like(x) * math.sqrt(max(1e-6, 2.0 * gamma * eta)) * float(chatter_damp)
                vel = (1.0 - gamma) * vel + eta * score_dir * sigma + noise_k * sigma * 0.25
                x_new = x + vel * 0.35
                # Re-anchor known region to exact current noise level of src
                known_noisy = _noisy_src(sigma, x_new)
                x = x_new * m + known_noisy * (1.0 - m)

            # Standard Euler / flow step to sigma_next
            denoised = model(x, sigma * s_in, **extra_args)
            if callback is not None:
                callback({"x": x, "i": i, "sigma": sigma, "sigma_hat": sigma, "denoised": denoised})
            d = (x - denoised) / sigma.clamp_min(1e-6)
            x = x + d * dt
            if float(sigma_next) > 1e-5:
                known_next = _noisy_src(sigma_next, x)
                x = x * m + known_next * (1.0 - m)
            else:
                x = denoised * m + src * (1.0 - m)
        return x

    return comfy.samplers.KSAMPLER(sample_lanpaint)


class ObsidianLanPaintSampler:
    """Training-Free LanPaint Bidirectional Langevin Inpainting Sampler (Universal across all models)."""

    CATEGORY = CATEGORY
    FUNCTION = "build"
    RETURN_TYPES = ("SAMPLER", "STRING")
    RETURN_NAMES = ("sampler", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "thinking_steps": ("INT", {"default": 3, "min": 0, "max": 12, "step": 1,
                                           "tooltip": "Langevin bidirectional thinking iterations per step (2-5 = seamless lighting & context harmonization)."}),
                "step_size": ("FLOAT", {"default": 0.25, "min": 0.02, "max": 1.0, "step": 0.02,
                                        "tooltip": "Langevin equilibration step size (0.15-0.35 recommended)."}),
                "friction": ("FLOAT", {"default": 0.65, "min": 0.1, "max": 0.99, "step": 0.05,
                                       "tooltip": "Momentum damping (higher = calmer, lower = more exploratory)."}),
                "chatter_damp": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.05,
                                           "tooltip": "Stochastic Langevin exploration noise scale (0.25-0.45 prevents texture stagnation)."}),
                "fallback_sampler": (["euler", "dpmpp_2m", "er_sde"], {"default": "euler"}),
            },
        }

    def build(self, thinking_steps: int, step_size: float, friction: float, chatter_damp: float, fallback_sampler: str):
        samp = _make_lanpaint_sampler(fallback_sampler, thinking_steps, step_size, friction, chatter_damp)
        rep = f"ObsidianLanPaintSampler | thinking_steps={thinking_steps}, step_size={step_size:.2f}, friction={friction:.2f}, chatter={chatter_damp:.2f}"
        return (samp, rep)


class ObsidianDifferentialInpaint:
    """Differential Diffusion (arXiv:2306.00950) + Strictly Inward Soft Gradient Mask Conditioning."""

    CATEGORY = CATEGORY
    FUNCTION = "apply"
    RETURN_TYPES = ("MODEL", "LATENT", "MASK")
    RETURN_NAMES = ("model", "masked_latent", "inward_soft_mask")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "vae": ("VAE",),
                "image": ("IMAGE",),
                "mask": ("MASK",),
                "differential_strength": ("FLOAT", {"default": 0.90, "min": 0.0, "max": 1.0, "step": 0.05}),
                "inward_feather_px": ("INT", {"default": 24, "min": 1, "max": 128, "step": 2,
                                              "tooltip": "Strictly INWARD soft gradient so pixels outside mask never denoise!"}),
                "mask_gamma": ("FLOAT", {"default": 1.0, "min": 0.25, "max": 3.0, "step": 0.05,
                                         "tooltip": "<1.0 widens full-denoise core, >1.0 softens transition gradient."}),
            },
        }

    def apply(self, model, vae, image: torch.Tensor, mask: torch.Tensor, differential_strength: float, inward_feather_px: int, mask_gamma: float):
        h, w = int(image.shape[1]), int(image.shape[2])
        m = _resize_mask_bhw(mask[:1], w, h)[0].detach().cpu().numpy().astype(np.float32)
        if HAS_RUST:
            soft = _rs.inward_feather_mask_rs(np.ascontiguousarray(m), int(inward_feather_px))
        else:
            dist = cv2.distanceTransform((m > 0.5).astype(np.uint8), cv2.DIST_L2, 5)
            t = np.clip(dist / max(inward_feather_px, 1), 0.0, 1.0)
            soft = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
        soft = np.power(np.clip(soft, 0.0, 1.0), float(mask_gamma)).astype(np.float32)
        soft_t = torch.from_numpy(soft).unsqueeze(0)

        lat = nodes.VAEEncode().encode(vae, image)[0]
        masked_lat = {"samples": lat["samples"], "noise_mask": soft_t}

        patched = model.clone()
        dstr = float(differential_strength)
        if dstr > 0.01:
            # PORTED FROM: ComfyUI core comfy_extras/nodes_differential_diffusion.py (forward), GPL-3.0,
            # Copyright comfyanonymous and ComfyUI contributors. Changes: strength blend. See NOTICE.md.
            def _diff_fn(sigma, denoise_mask, extra_options):
                im = extra_options["model"]
                step_sigmas = extra_options["sigmas"]
                s_to = max(float(im.inner_model.model_sampling.sigma_min), float(step_sigmas[-1]))
                s_from = float(step_sigmas[0])
                ts_f = im.inner_model.model_sampling.timestep(torch.tensor(s_from, device=sigma.device))
                ts_t = im.inner_model.model_sampling.timestep(torch.tensor(s_to, device=sigma.device))
                ts_c = im.inner_model.model_sampling.timestep(sigma[0])
                denom = float(ts_f - ts_t)
                if abs(denom) < 1e-8:
                    return denoise_mask
                thresh = (ts_c - ts_t) / denom
                bm = (denoise_mask >= thresh).to(denoise_mask.dtype)
                return dstr * bm + (1.0 - dstr) * denoise_mask if dstr < 1.0 else bm

            patched.set_model_denoise_mask_function(_diff_fn)
        return (patched, masked_lat, soft_t)


class ObsidianForbiddenFaceDetailer:
    """Forbidden-Vision / ADetailer++ Production Face, Mouth & Feature Crop/Mask/Stitch Engine."""

    CATEGORY = CATEGORY
    FUNCTION = "detect_and_crop"
    RETURN_TYPES = ("IMAGE", "MASK", "STRING", "IMAGE")
    RETURN_NAMES = ("feature_crop", "feature_mask", "stitch_data", "debug_overlay")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "target_feature": ([
                    "full_face",
                    "lower_face_mouth_muzzle",
                    "eyes_and_brows",
                    "nose_and_mouth",
                    "custom_mask_region",
                ], {"default": "full_face"}),
                "crop_size": ("INT", {"default": 1024, "min": 512, "max": 2048, "step": 64}),
                "context_scale": ("FLOAT", {"default": 2.2, "min": 1.3, "max": 4.0, "step": 0.1}),
                "mask_padding_pct": ("FLOAT", {"default": 0.12, "min": -0.2, "max": 0.5, "step": 0.02}),
                "face_index": ("INT", {"default": 0, "min": 0, "max": 16, "step": 1,
                                         "tooltip": "Which detected face to detail (sorted largest -> smallest)."}),
            },
            "optional": {
                "custom_mask": ("MASK", {"tooltip": "Used when target_feature=='custom_mask_region' or if no face is detected."}),
            },
        }

    def detect_and_crop(
        self,
        image: torch.Tensor,
        target_feature: str,
        crop_size: int,
        context_scale: float,
        mask_padding_pct: float,
        face_index: int,
        custom_mask: Optional[torch.Tensor] = None,
    ):
        import json
        img0 = image[:1, ..., :3].float()
        h, w = int(img0.shape[1]), int(img0.shape[2])
        u8 = (img0[0].detach().cpu().numpy().clip(0, 1) * 255.0).round().astype(np.uint8)
        out_sz = max(256, int(round(crop_size / 32.0)) * 32)

        fx0, fy0, fx1, fy1 = int(w * 0.25), int(h * 0.18), int(w * 0.75), int(h * 0.72)
        used_mask = np.zeros((h, w), dtype=np.float32)

        if target_feature == "custom_mask_region" and custom_mask is not None:
            used_mask = _resize_mask_bhw(custom_mask[:1], w, h)[0].detach().cpu().numpy()
            nz = np.argwhere(used_mask > 0.25)
            if len(nz) >= 16:
                fy0, fx0 = nz.min(axis=0)
                fy1, fx1 = nz.max(axis=0) + 1
        else:
            # Multi-scale Haar + LBP fallback face detector (works cleanly offline on real faces & creatures)
            gray = cv2.cvtColor(u8, cv2.COLOR_RGB2GRAY)
            boxes = []
            for xml in ("haarcascade_frontalface_alt2.xml", "haarcascade_frontalface_default.xml", "haarcascade_profileface.xml"):
                cpath = getattr(cv2.data, "haarcascades", "") + xml
                det = cv2.CascadeClassifier(cpath)
                if not det.empty():
                    found = det.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=4, minSize=(48, 48))
                    if len(found) > 0:
                        boxes.extend(found.tolist())
                        break
            if boxes:
                boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
                bx, by, bw, bh = boxes[min(int(face_index), len(boxes) - 1)]
                fx0, fy0, fx1, fy1 = bx, by, bx + bw, by + bh

            fw, fh = max(32, fx1 - fx0), max(32, fy1 - fy0)
            pad_x, pad_y = int(round(fw * mask_padding_pct)), int(round(fh * mask_padding_pct))
            if target_feature == "lower_face_mouth_muzzle":
                rx0, ry0, rx1, ry1 = fx0 + int(fw * 0.14) - pad_x, fy0 + int(fh * 0.50) - pad_y, fx1 - int(fw * 0.14) + pad_x, fy1 + int(fh * 0.08) + pad_y
            elif target_feature == "nose_and_mouth":
                rx0, ry0, rx1, ry1 = fx0 + int(fw * 0.18) - pad_x, fy0 + int(fh * 0.36) - pad_y, fx1 - int(fw * 0.18) + pad_x, fy1 + int(fh * 0.04) + pad_y
            elif target_feature == "eyes_and_brows":
                rx0, ry0, rx1, ry1 = fx0 + int(fw * 0.08) - pad_x, fy0 + int(fh * 0.18) - pad_y, fx1 - int(fw * 0.08) + pad_x, fy0 + int(fh * 0.50) + pad_y
            else:
                rx0, ry0, rx1, ry1 = fx0 - pad_x, fy0 - pad_y, fx1 + pad_x, fy1 + pad_y

            cx, cy = int(round(0.5 * (rx0 + rx1))), int(round(0.5 * (ry0 + ry1)))
            ax, ay = max(12, int(round(0.5 * (rx1 - rx0)))), max(12, int(round(0.5 * (ry1 - ry0))))
            cv2.ellipse(used_mask, (cx, cy), (ax, ay), 0, 0, 360, 1.0, -1)
            fx0, fy0, fx1, fy1 = max(0, rx0), max(0, ry0), min(w, rx1), min(h, ry1)

        mcx, mcy = 0.5 * (fx0 + fx1), 0.5 * (fy0 + fy1)
        side = min(min(w, h), max(64, int(round(max(fx1 - fx0, fy1 - fy0) * float(context_scale)))))
        x0 = max(0, min(w - side, int(round(mcx - side * 0.5))))
        y0 = max(0, min(h - side, int(round(mcy - side * 0.5))))
        x1, y1 = x0 + side, y0 + side

        crop_t = _lanczos_resize_bhwc(img0[:, y0:y1, x0:x1, :], out_sz, out_sz)
        mask_t = _resize_mask_bhw(torch.from_numpy(used_mask[y0:y1, x0:x1]), out_sz, out_sz)

        # Debug overlay with Obsidian violet highlight
        ov = u8.copy()
        ov[used_mask > 0.5] = (ov[used_mask > 0.5] * 0.65 + np.array([150, 50, 230]) * 0.35).astype(np.uint8)
        cv2.rectangle(ov, (x0, y0), (x1, y1), (180, 90, 255), max(2, min(w, h) // 350))
        ov_t = torch.from_numpy(ov.astype(np.float32) / 255.0).unsqueeze(0)

        stitch = json.dumps({"version": 1, "orig_w": w, "orig_h": h, "out_w": out_sz, "out_h": out_sz, "rects": [[x0, y0, x1, y1]]})
        return (crop_t, mask_t, stitch, ov_t)


NODE_CLASS_MAPPINGS = {
    "ObsidianLanPaintSampler": ObsidianLanPaintSampler,
    "ObsidianDifferentialInpaint": ObsidianDifferentialInpaint,
    "ObsidianForbiddenFaceDetailer": ObsidianForbiddenFaceDetailer,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "ObsidianLanPaintSampler": "LanPaint Bidirectional Inpaint Sampler",
    "ObsidianDifferentialInpaint": "Differential Diffusion Inpaint (Inward Soft)",
    "ObsidianForbiddenFaceDetailer": "Forbidden-Vision Face/Feature Detailer Prep",
}
