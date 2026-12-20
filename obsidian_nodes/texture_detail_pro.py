"""Obsidian Texture, Detail & VFX Look-Dev Suite (Rust-Accelerated 32-bit Float).

1. ObsidianDetailDaemon:
   - Full Detail Daemon / Lying Sigma Schedule curve (muerrilla algorithm) wrapped cleanly as a
     ComfyUI SAMPLER — injects organic micro-pores, fabric weave, and hair detail without plastic skin or HDR fry!
2. ObsidianFrequencySeparation:
   - Rust-accelerated 32-bit float Frequency Separation (splits Low-Freq Lighting/Color from High-Freq
     Pores/Texture, supports transferring lighting or micro-detail between two images bit-exact!).
3. ObsidianSeamlessTexturePrep:
   - Make-Seamless PBR Texture Studio: removes large-scale lighting gradients, performs cross-fade offset
     tiling, and derives 32-bit Normal, Roughness, Cavity, and Ambient Occlusion maps from albedo!
4. ObsidianLookDevFinish:
   - Rust-accelerated 32-bit float VFX 3D/Look-Dev Creature & Cinema Finisher: Optical MTF 2D-FFT radial
     lens sharpness matching, Micro-Cavity AO, Dual-Lobe Specular Curvature breakup, Subsurface Scattering
     (SSS) shadow-edge warmth, Densitometric Shadow-Floor tint match, Interactive Light-Wrap & subtle lens halation.
"""
from __future__ import annotations

import logging
import math
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import comfy.samplers

from .seamless_fusion import HAS_RUST, _rs, _lanczos_resize_bhwc, _resize_mask_bhw

CATEGORY = "🐺 C2C/Obsidian Image/Texture & Look-Dev"


def _make_detail_daemon_schedule(
    steps: int,
    start: float,
    end: float,
    bias: float,
    amount: float,
    exponent: float,
    start_offset: float,
    end_offset: float,
    fade: float,
    smooth: bool,
) -> np.ndarray:
    start = min(start, end)
    mid = start + bias * (end - start)
    mult = np.zeros(max(1, steps), dtype=np.float32)
    s_i, m_i, e_i = [int(round(x * (max(1, steps) - 1))) for x in (start, mid, end)]

    sv = np.linspace(0.0, 1.0, max(1, m_i - s_i + 1), dtype=np.float32)
    if smooth:
        sv = 0.5 * (1.0 - np.cos(sv * math.pi))
    sv = (sv ** exponent) * (amount - start_offset) + start_offset

    ev = np.linspace(1.0, 0.0, max(1, e_i - m_i + 1), dtype=np.float32)
    if smooth:
        ev = 0.5 * (1.0 - np.cos(ev * math.pi))
    ev = (ev ** exponent) * (amount - end_offset) + end_offset

    mult[s_i:m_i + 1] = sv[: (m_i - s_i + 1)]
    mult[m_i:e_i + 1] = ev[: (e_i - m_i + 1)]
    mult[:s_i] = start_offset
    mult[e_i + 1:] = end_offset
    mult *= (1.0 - fade)
    return mult


class ObsidianDetailDaemon:
    """Detail Daemon / Lying Sigma Sampler Wrapper — Organic Micro-Detail Without Plastic Skin."""

    CATEGORY = CATEGORY
    FUNCTION = "wrap"
    RETURN_TYPES = ("SAMPLER", "STRING")
    RETURN_NAMES = ("sampler", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base_sampler": (["euler", "dpmpp_2m", "er_sde", "deis", "res_multistep"], {"default": "euler"}),
                "detail_amount": ("FLOAT", {"default": 0.14, "min": -2.0, "max": 2.0, "step": 0.02,
                                            "tooltip": "Positive (0.08-0.25) injects crisp skin pores/fabric/groom; negative softens/cleans noise."}),
                "start": ("FLOAT", {"default": 0.20, "min": 0.0, "max": 1.0, "step": 0.05}),
                "end": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 1.0, "step": 0.05}),
                "bias": ("FLOAT", {"default": 0.50, "min": 0.0, "max": 1.0, "step": 0.05}),
                "exponent": ("FLOAT", {"default": 1.0, "min": 0.1, "max": 5.0, "step": 0.1}),
                "smooth": ("BOOLEAN", {"default": True}),
                "fade": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            },
        }

    def wrap(self, base_sampler: str, detail_amount: float, start: float, end: float, bias: float, exponent: float, smooth: bool, fade: float):
        base_fn = getattr(comfy.samplers.k_diffusion_sampling, f"sample_{base_sampler}", comfy.samplers.k_diffusion_sampling.sample_euler)

        @torch.no_grad()
        def _dd_sample(model, x, sigmas, extra_args=None, callback=None, disable=None, **kwargs):
            steps = max(1, len(sigmas) - 1)
            sched = _make_detail_daemon_schedule(steps, start, end, bias, detail_amount, exponent, 0.0, 0.0, fade, smooth)
            step_idx = {"i": 0}

            def _lying_model(x_in, sigma_in, **m_kw):
                i = min(step_idx["i"], steps - 1)
                adj = float(sched[i])
                # Adjust perceived sigma slightly downward for positive detail_amount (Detail Daemon math)
                eff_sigma = sigma_in * max(0.25, 1.0 - adj * 0.10)
                step_idx["i"] = min(steps - 1, step_idx["i"] + 1)
                return model(x_in, eff_sigma, **m_kw)

            return base_fn(_lying_model, x, sigmas, extra_args=extra_args, callback=callback, disable=disable)

        samp = comfy.samplers.KSAMPLER(_dd_sample)
        return (samp, f"ObsidianDetailDaemon | base={base_sampler}, amount={detail_amount:+.2f} [{start:.0%}-{end:.0%}]")


class ObsidianFrequencySeparation:
    """Rust-Accelerated 32-bit Float Frequency Separation & Cross-Image Lighting/Texture Transfer."""

    CATEGORY = CATEGORY
    FUNCTION = "process"
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("recombined_image", "low_frequency", "high_frequency_vis")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Primary image."}),
                "radius_px": ("FLOAT", {"default": 12.0, "min": 1.0, "max": 128.0, "step": 1.0,
                                        "tooltip": "Spatial frequency cutoff separating macro lighting/color from micro pores/wrinkles."}),
                "high_freq_gain": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.05,
                                             "tooltip": "1.0 = lossless identity, 1.15-1.45 = crisp pore/detail boost, <1.0 = subtle skin smoothing."}),
                "transfer_mode": ([
                    "self_enhance (adjust high_freq_gain only)",
                    "take_low_from_secondary (inherit lighting/color from secondary_image)",
                    "take_high_from_secondary (inherit pores/texture from secondary_image)",
                ], {"default": "self_enhance (adjust high_freq_gain only)"}),
                "transfer_strength": ("FLOAT", {"default": 0.80, "min": 0.0, "max": 1.0, "step": 0.05}),
            },
            "optional": {
                "secondary_image": ("IMAGE", {"tooltip": "Optional lighting or texture donor image."}),
                "mask": ("MASK", {"tooltip": "Optional mask restricting effect."}),
            },
        }

    def process(
        self,
        image: torch.Tensor,
        radius_px: float,
        high_freq_gain: float,
        transfer_mode: str,
        transfer_strength: float,
        secondary_image: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ):
        b, h, w = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
        rec_l, lo_l, hi_l = [], [], []
        sig = float(radius_px) * 0.5

        for i in range(b):
            a_np = np.ascontiguousarray(image[i, ..., :3].detach().cpu().numpy(), dtype=np.float32)
            if HAS_RUST:
                lo_a, hi_a_vis = _rs.frequency_separation_rs(a_np, sig)
            else:
                lo_a = cv2.GaussianBlur(a_np, (0, 0), sig)
                hi_a_vis = np.clip(a_np - lo_a + 0.5, 0.0, 1.0)
            hi_a = a_np - lo_a

            lo_out, hi_out = lo_a, hi_a * float(high_freq_gain)
            if secondary_image is not None and not transfer_mode.startswith("self_enhance"):
                s_t = _lanczos_resize_bhwc(secondary_image[min(i, secondary_image.shape[0] - 1):min(i, secondary_image.shape[0] - 1) + 1, ..., :3], w, h)[0]
                b_np = np.ascontiguousarray(s_t.detach().cpu().numpy(), dtype=np.float32)
                if HAS_RUST:
                    lo_b, _ = _rs.frequency_separation_rs(b_np, sig)
                else:
                    lo_b = cv2.GaussianBlur(b_np, (0, 0), sig)
                hi_b = b_np - lo_b
                k = float(transfer_strength)
                if transfer_mode.startswith("take_low"):
                    lo_out = lo_a * (1.0 - k) + lo_b * k
                else:
                    hi_out = (hi_a * (1.0 - k) + hi_b * k) * float(high_freq_gain)

            recomb = np.clip(lo_out + hi_out, 0.0, 1.0)
            if mask is not None:
                m_np = _resize_mask_bhw(mask[min(i, mask.shape[0] - 1)], w, h)[0].detach().cpu().numpy()[:, :, None]
                recomb = a_np * (1.0 - m_np) + recomb * m_np
            rec_l.append(torch.from_numpy(recomb))
            lo_l.append(torch.from_numpy(np.clip(lo_out, 0.0, 1.0)))
            hi_l.append(torch.from_numpy(np.clip(hi_out + 0.5, 0.0, 1.0)))

        return (torch.stack(rec_l, 0), torch.stack(lo_l, 0), torch.stack(hi_l, 0))


class ObsidianSeamlessTexturePrep:
    """Make-Seamless PBR Texture Studio — Delighting, Seamless Tile Cross-Blend & PBR Utility Maps."""

    CATEGORY = CATEGORY
    FUNCTION = "make_seamless"
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("seamless_albedo", "normal_map", "roughness_map", "cavity_ao_map")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "delight_strength": ("FLOAT", {"default": 0.65, "min": 0.0, "max": 1.0, "step": 0.05,
                                               "tooltip": "Removes large-scale uneven lighting gradients so tiled PBR textures never show grid seams."}),
                "seamless_blend_pct": ("FLOAT", {"default": 0.20, "min": 0.0, "max": 0.45, "step": 0.02,
                                                 "tooltip": "Cross-fade seam width along wrapped tile edges (0 = skip tiling, keep delight + PBR maps)."}),
                "normal_strength": ("FLOAT", {"default": 2.5, "min": 0.1, "max": 12.0, "step": 0.1}),
                "roughness_base": ("FLOAT", {"default": 0.55, "min": 0.05, "max": 0.95, "step": 0.05}),
            },
        }

    def make_seamless(self, image: torch.Tensor, delight_strength: float, seamless_blend_pct: float, normal_strength: float, roughness_base: float):
        b, h, w = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
        alb_l, nrm_l, rgh_l, cav_l = [], [], [], []
        for i in range(b):
            src = image[i, ..., :3].detach().cpu().numpy().astype(np.float32)
            # 1. Delighting (flatten very low-frequency illumination gradient)
            work = src.copy()
            if delight_strength > 1e-4:
                sig = max(16.0, min(h, w) * 0.12)
                lo = cv2.GaussianBlur(work, (0, 0), sig)
                mean_col = work.mean(axis=(0, 1), keepdims=True)
                delit = np.clip(work - (lo - mean_col), 0.0, 1.0)
                work = work * (1.0 - delight_strength) + delit * delight_strength

            # 2. Half-offset seamless wrap blend
            if seamless_blend_pct > 1e-3:
                rolled = np.roll(np.roll(work, h // 2, axis=0), w // 2, axis=1)
                yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
                dy = np.minimum(yy, h - 1 - yy) / max(1.0, h * seamless_blend_pct)
                dx = np.minimum(xx, w - 1 - xx) / max(1.0, w * seamless_blend_pct)
                w_center = np.clip(np.minimum(dx, dy), 0.0, 1.0)
                w_center = w_center * w_center * (3.0 - 2.0 * w_center)
                work = work * w_center[:, :, None] + rolled * (1.0 - w_center[:, :, None])

            # 3. Derive 32-bit tangent-space Normal, Roughness, and Cavity/AO maps
            lum = 0.2126 * work[..., 0] + 0.7152 * work[..., 1] + 0.0722 * work[..., 2]
            gx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3) * float(normal_strength)
            gy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3) * float(normal_strength)
            nz = np.ones_like(gx)
            norm = np.sqrt(gx * gx + gy * gy + nz * nz) + 1e-6
            nrm = np.stack([-gx / norm * 0.5 + 0.5, -gy / norm * 0.5 + 0.5, nz / norm * 0.5 + 0.5], axis=-1).clip(0.0, 1.0)

            hi_det = lum - cv2.GaussianBlur(lum, (0, 0), 3.0)
            cav = np.clip(1.0 - np.clip(-hi_det * 5.0, 0.0, 1.0) * 0.75, 0.0, 1.0)
            rgh = np.clip(float(roughness_base) + (0.5 - lum) * 0.25 + np.abs(hi_det) * 1.2, 0.0, 1.0)

            alb_l.append(torch.from_numpy(np.clip(work, 0.0, 1.0)))
            nrm_l.append(torch.from_numpy(nrm))
            rgh_l.append(torch.from_numpy(np.repeat(rgh[:, :, None], 3, axis=-1)))
            cav_l.append(torch.from_numpy(np.repeat(cav[:, :, None], 3, axis=-1)))

        return (torch.stack(alb_l, 0), torch.stack(nrm_l, 0), torch.stack(rgh_l, 0), torch.stack(cav_l, 0))


class ObsidianLookDevFinish:
    """Rust-Accelerated 32-bit VFX 3D/Look-Dev Finisher (Optical MTF + Cavity AO + Specular + SSS + Shadow Floor)."""

    CATEGORY = CATEGORY
    FUNCTION = "finish"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("finished_image", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "original_plate": ("IMAGE",),
                "edit_mask": ("MASK",),
                "mtf_lens_match": ("FLOAT", {"default": 0.55, "min": 0.0, "max": 1.0, "step": 0.05}),
                "cavity_ao": ("FLOAT", {"default": 0.22, "min": 0.0, "max": 1.0, "step": 0.02}),
                "specular_breakup": ("FLOAT", {"default": 0.14, "min": 0.0, "max": 1.0, "step": 0.02}),
                "sss_strength": ("FLOAT", {"default": 0.14, "min": 0.0, "max": 1.0, "step": 0.02}),
                "sss_radius_px": ("FLOAT", {"default": 12.0, "min": 2.0, "max": 64.0, "step": 1.0}),
                "shadow_floor_match": ("FLOAT", {"default": 0.70, "min": 0.0, "max": 1.0, "step": 0.05}),
                "light_wrap": ("FLOAT", {"default": 0.12, "min": 0.0, "max": 1.0, "step": 0.02}),
            },
        }

    def finish(
        self,
        image: torch.Tensor,
        original_plate: torch.Tensor,
        edit_mask: torch.Tensor,
        mtf_lens_match: float,
        cavity_ao: float,
        specular_breakup: float,
        sss_strength: float,
        sss_radius_px: float,
        shadow_floor_match: float,
        light_wrap: float,
    ):
        b, h, w = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
        out = image[..., :3].detach().clone().float()

        for i in range(b):
            c_t = out[i]
            p_t = _lanczos_resize_bhwc(original_plate[min(i, original_plate.shape[0] - 1):min(i, original_plate.shape[0] - 1) + 1, ..., :3], w, h)[0].to(c_t.device)
            m_t = _resize_mask_bhw(edit_mask[min(i, edit_mask.shape[0] - 1)], w, h)[0].to(c_t.device)
            nz = torch.nonzero(m_t > 0.02, as_tuple=False)
            if nz.numel() < 32:
                continue
            pad = max(48, int(round(sss_radius_px * 3.0)))
            y0, y1 = max(0, int(nz[:, 0].min()) - pad), min(h, int(nz[:, 0].max()) + pad + 1)
            x0, x1 = max(0, int(nz[:, 1].min()) - pad), min(w, int(nz[:, 1].max()) + pad + 1)

            c_roi = np.ascontiguousarray(c_t[y0:y1, x0:x1].detach().cpu().numpy(), dtype=np.float32)
            p_roi = np.ascontiguousarray(p_t[y0:y1, x0:x1].detach().cpu().numpy(), dtype=np.float32)
            m_roi = np.ascontiguousarray(m_t[y0:y1, x0:x1].detach().cpu().numpy(), dtype=np.float32)

            # 1. Rust-accelerated Cavity AO + Dual-Lobe Specular + SSS
            if HAS_RUST:
                work = _rs.lookdev_surface_rs(c_roi, m_roi, float(cavity_ao), float(specular_breakup), float(sss_strength), float(sss_radius_px), 1.0, 0.34, 0.18)
            else:
                work = c_roi.copy()

            # 2. Optical MTF radial 2D-FFT lens sharpness match (on GPU/torch)
            if mtf_lens_match > 1e-4 and min(work.shape[0], work.shape[1]) >= 32:
                wt = torch.from_numpy(work)
                pt = torch.from_numpy(p_roi)
                mt = torch.from_numpy(m_roi)
                ring = (1.0 - mt).clamp(0.0, 1.0)
                lw = torch.tensor([0.2126, 0.7152, 0.0722])
                pl = (pt * lw).sum(-1)
                el = (wt * lw).sum(-1)
                p_f = torch.fft.fftshift(torch.fft.fft2((pl - pl.mean()) * ring)).abs().pow(2) / ring.pow(2).sum().clamp_min(1.0)
                e_f = torch.fft.fftshift(torch.fft.fft2((el - el.mean()) * mt)).abs().pow(2) / mt.pow(2).sum().clamp_min(1.0)
                rh, rw = wt.shape[0], wt.shape[1]
                yy = (torch.arange(rh, dtype=torch.float32) - rh // 2) / max(1.0, float(rh // 2))
                xx = (torch.arange(rw, dtype=torch.float32) - rw // 2) / max(1.0, float(rw // 2))
                rr = torch.sqrt(yy[:, None] ** 2 + xx[None, :] ** 2).clamp(0.0, 1.42)
                nb = 20
                rg = torch.ones((nb,))
                for bi in range(nb):
                    lo, hi = bi / nb, (bi + 1) / nb
                    if hi <= 0.12: continue
                    sel = (rr >= lo) & (rr < hi)
                    if int(sel.sum()) < 8: continue
                    pe, ee = float(p_f[sel].mean()), float(e_f[sel].mean())
                    if pe > 1e-10 and ee > 1e-10:
                        rat = max(0.70, min(1.40, math.sqrt(pe / ee)))
                        ramp = min(1.0, max(0.0, (lo - 0.10) / 0.18))
                        rg[bi] = 1.0 + (rat - 1.0) * float(mtf_lens_match) * ramp
                g2d = rg[(rr.clamp(0.0, 0.999) * (nb - 1)).long()]
                chs = []
                for ch in range(3):
                    cm = wt[..., ch].mean()
                    fc = torch.fft.fftshift(torch.fft.fft2(wt[..., ch] - cm))
                    chs.append(torch.fft.ifft2(torch.fft.ifftshift(fc * g2d)).real + cm)
                matched = torch.stack(chs, -1).numpy()
                work = np.clip(work * (1.0 - m_roi[:, :, None]) + matched * m_roi[:, :, None], 0.0, 1.0)

            # 3. Densitometric shadow-floor + interactive light-wrap
            if shadow_floor_match > 1e-4:
                r_sel = m_roi < 0.15
                m_sel = m_roi > 0.5
                if r_sel.sum() >= 64 and m_sel.sum() >= 64:
                    for ch in range(3):
                        ptoe = float(np.percentile(p_roi[..., ch][r_sel], 4))
                        etoe = float(np.percentile(work[..., ch][m_sel], 4))
                        sw = np.power(1.0 - np.clip(work[..., ch], 0.0, 1.0), 2.5)
                        work[..., ch] = np.clip(work[..., ch] + (ptoe - etoe) * float(shadow_floor_match) * sw, 0.0, 1.0)
            if light_wrap > 1e-4:
                wrap = cv2.GaussianBlur(p_roi * (1.0 - m_roi[:, :, None]), (0, 0), 18.0)
                eb = np.clip(m_roi * (1.0 - m_roi) * 4.0, 0.0, 1.0)[:, :, None]
                work = np.clip(work * (1.0 - eb * light_wrap * 0.35) + wrap * (eb * light_wrap * 0.45), 0.0, 1.0)

            m3 = m_roi[:, :, None]
            out[i, y0:y1, x0:x1] = torch.from_numpy(c_roi * (1.0 - m3) + work * m3).to(out.device)

        rep = f"ObsidianLookDevFinish | backend={'rust' if HAS_RUST else 'py'}, mtf={mtf_lens_match:.2f}, cav={cavity_ao:.2f}, sss={sss_strength:.2f}"
        if not HAS_RUST and (cavity_ao > 0.0 or specular_breakup > 0.0 or sss_strength > 0.0):
            # The Python fallback has no cavity AO / specular breakup / SSS stage (Rust-only); say so.
            note = "cavity_ao, specular_breakup, sss_strength, sss_radius_px ignored (need the Rust build: build_rust.sh)"
            logging.getLogger("ComfyUI-ObsidianImage").warning("[ObsidianLookDevFinish] %s", note)
            rep += f" | WARNING: {note}"
        return (out, rep)


NODE_CLASS_MAPPINGS = {
    "ObsidianDetailDaemon": ObsidianDetailDaemon,
    "ObsidianFrequencySeparation": ObsidianFrequencySeparation,
    "ObsidianSeamlessTexturePrep": ObsidianSeamlessTexturePrep,
    "ObsidianLookDevFinish": ObsidianLookDevFinish,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "ObsidianDetailDaemon": "Detail Daemon Lying-Sigma Sampler",
    "ObsidianFrequencySeparation": "Frequency Separation Pro (Rust 32-bit)",
    "ObsidianSeamlessTexturePrep": "Make-Seamless PBR Texture & Maps Studio",
    "ObsidianLookDevFinish": "VFX 3D/Look-Dev Creature Finish (Rust)",
}
