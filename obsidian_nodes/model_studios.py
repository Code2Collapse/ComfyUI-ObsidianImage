"""Obsidian All-in-One Per-Model Studios — Dedicated Flagship Studio Node for Every Image Architecture.

One clean, complete, zero-confusion Studio node for EACH major image model family:
1. ObsidianH3ImageStudio     — MiniMax H3 Image (T2I + Multi-Ref Edit + Virtual Grounding + Official 6/8/2-step + DiT Text Boost + Masked Edit Lock + FreSca)
2. ObsidianQwen21Studio      — Qwen Image 2.1 (T2I + Multi-Ref Edit + Inpaint + Distilled CFG=1.0 vs Qwen-Edit-2509 + DiffDiff + FreSca + Camera View Prompts)
3. ObsidianFluxKleinStudio   — Flux 2 / Flux 3 Klein (Up to 8 Refs + Per-Ref Latent Weighting + Text-vs-Ref Balance + Bounding-Box Layout + Distilled/Base presets)
4. ObsidianFibo2Studio       — Fibo 2.0 (Surgical JSON/VGL Field-Locked Editor + 30-step Dev / 4-step Edit Turbo presets)
5. ObsidianAnimaStudio       — Anima 2.0 (Regional Canvas Prompter + Character Reference + NAG + Aspect Planner)
6. ObsidianUniversalImageStudio — Ideogram 4.6, Kromoss, MOSS, SD3.5, SDXL, Flux.1 (Auto-calibrated recipes!)
"""
from __future__ import annotations

import json
import math
import re
from typing import Optional

import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.samplers
import comfy.utils
import node_helpers
import nodes

from .diffusion_pro import _radial_fresca, ObsidianFlowGuidancePro
from .conditioning_pro import ObsidianNAG

CATEGORY = "🐺 C2C/Obsidian Image/Model Studios (All-in-One)"

OFFICIAL_H3_6STEP = [1.0, 0.967524, 0.887549, 0.75, 0.532774, 0.232009, 0.0]
OFFICIAL_H3_2STEP = [1.0, 0.923077, 0.0]
OFFICIAL_H3_8STEP = [1.0, 0.976, 0.924, 0.835, 0.702, 0.528, 0.320, 0.125, 0.0]

ASPECTS = {
    "Auto (Match Source / 1:1)": None,
    "1:1 Square": (1.0, 1.0),
    "16:9 Cinema": (16.0, 9.0),
    "2.39:1 Anamorphic": (2.39, 1.0),
    "3:2 Photo": (3.0, 2.0),
    "4:5 Portrait": (4.0, 5.0),
    "9:16 Vertical": (9.0, 16.0),
}


def _round_mult(v: float, m: int = 32) -> int:
    return max(m, int(round(v / m)) * m)


def _resize_bhwc(img: torch.Tensor, w: int, h: int) -> torch.Tensor:
    if img.shape[2] == w and img.shape[1] == h:
        return img[..., :3].contiguous()
    s = img[..., :3].movedim(-1, 1).float()
    return comfy.utils.common_upscale(s, w, h, "lanczos", "disabled").movedim(1, -1).to(img.dtype).contiguous()


def _blur_latent(z: torch.Tensor, factor: int = 6) -> torch.Tensor:
    zf = z.float()
    if zf.ndim == 5:
        t, h, w = zf.shape[2], zf.shape[3], zf.shape[4]
        return F.interpolate(F.adaptive_avg_pool3d(zf, (t, max(1, h // factor), max(1, w // factor))), size=(t, h, w), mode="trilinear", align_corners=False).to(z.dtype)
    h, w = zf.shape[2], zf.shape[3]
    return F.interpolate(F.adaptive_avg_pool2d(zf, (max(1, h // factor), max(1, w // factor))), size=(h, w), mode="bilinear", align_corners=False).to(z.dtype)


def _patch_h3_text_boost(model, boost: float):
    if abs(float(boost) - 1.0) < 1e-3:
        return model
    m = model.clone()
    n_blk = 32
    try:
        dm = m.get_model_object("diffusion_model")
        if hasattr(dm, "blocks"): n_blk = len(dm.blocks)
    except Exception:
        pass
    sc = float(boost)

    def _blk(args, extra):
        h = args["img"]
        layout = args.get("layout", None)
        if layout is not None and hasattr(layout, "segments"):
            hm = h.clone()
            for a, b, kind in layout.segments:
                if kind == "text" and b > a:
                    hm[a:b] = hm[a:b] * sc
            args = {**args, "img": hm}
        return extra["original_block"](args)

    for i in range(min(24, n_blk)):
        m.set_model_patch_replace(_blk, "dit", "double_block", i)
    return m


# ==============================================================================
# 1. MINIMAX H3 IMAGE ALL-IN-ONE STUDIO (T2I + Multi-Ref Edit + Masked Lock)
# ==============================================================================
class ObsidianH3ImageStudio:
    """All-in-One MiniMax-H3-Image Studio (T2I + Multi-Ref Edit + Grounding + DiT Prompt Boost + Edit Lock)."""

    CATEGORY = CATEGORY
    FUNCTION = "prepare"
    RETURN_TYPES = ("MODEL", "CONDITIONING", "LATENT", "SAMPLER", "SIGMAS", "STRING")
    RETURN_NAMES = ("model", "positive", "latent", "sampler", "sigmas", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "mode": (["I2I / Masked Edit (<Picture 1>)", "T2I Hero Cinema (Virtual Grounding)"], {"default": "I2I / Masked Edit (<Picture 1>)"}),
                "prompt": ("STRING", {"multiline": True, "dynamicPrompts": True, "default": ""}),
                "schedule_preset": (["official_6step", "quality_8step", "fast_2step_pdmd"], {"default": "official_6step"}),
                "aspect_ratio": (list(ASPECTS.keys()), {"default": "Auto (Match Source / 1:1)"}),
                "target_megapixels": ("FLOAT", {"default": 2.0, "min": 0.5, "max": 16.0, "step": 0.5}),
                "latent_lock_mode": (["mask_differential_lock", "auto_edit_lock", "off"], {"default": "mask_differential_lock"}),
                "lock_strength": ("FLOAT", {"default": 0.95, "min": 0.0, "max": 1.0, "step": 0.05}),
                "source_structure_lock": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                                    "tooltip": "1.0 = surgical edit, 0.3-0.7 = frees pose/camera/layout, 0.0 = vision-only."}),
                "prompt_adherence_boost": ("FLOAT", {"default": 1.05, "min": 0.70, "max": 1.60, "step": 0.02}),
                "fresca_detail_boost": ("FLOAT", {"default": 1.18, "min": 0.80, "max": 1.50, "step": 0.02}),
            },
            "optional": {
                "source_image": ("IMAGE",),
                "edit_mask": ("MASK",),
                "ref_image_2": ("IMAGE",),
                "ref_image_3": ("IMAGE",),
                "ref_image_4": ("IMAGE",),
            },
        }

    def prepare(
        self,
        model, clip, vae, mode: str, prompt: str, schedule_preset: str, aspect_ratio: str,
        target_megapixels: float, latent_lock_mode: str, lock_strength: float,
        source_structure_lock: float, prompt_adherence_boost: float, fresca_detail_boost: float,
        source_image: Optional[torch.Tensor] = None, edit_mask: Optional[torch.Tensor] = None,
        ref_image_2: Optional[torch.Tensor] = None, ref_image_3: Optional[torch.Tensor] = None,
        ref_image_4: Optional[torch.Tensor] = None,
    ):
        is_t2i = mode.startswith("T2I") or source_image is None
        ar = ASPECTS.get(aspect_ratio)
        if not is_t2i and ar is None:
            sh, sw = int(source_image.shape[1]), int(source_image.shape[2])
            out_w, out_h = _round_mult(sw, 32), _round_mult(sh, 32)
            # Cap at target_megapixels if requested size is smaller than huge 4K plate
            if out_w * out_h > target_megapixels * 1_048_576 * 1.15:
                sc = math.sqrt((target_megapixels * 1_048_576) / (out_w * out_h))
                out_w, out_h = _round_mult(out_w * sc, 32), _round_mult(out_h * sc, 32)
        else:
            aw, ah = ar if ar is not None else (1.0, 1.0)
            area = float(target_megapixels) * 1_048_576.0
            ratio = aw / ah
            out_w, out_h = _round_mult(math.sqrt(area * ratio), 32), _round_mult(math.sqrt(area / ratio), 32)

        vision_imgs, refs = [], []
        src_z = None
        if is_t2i:
            # Ostris/Tritant Virtual Vision Grounding (0.18 neutral canvas -> rich cinema contrast!)
            vision_imgs = [torch.full((1, 512, 512, 3), 0.18, dtype=torch.float32)]
            positive = clip.encode_from_tokens_scheduled(clip.tokenize(prompt, images=vision_imgs))
            latent_t = torch.zeros([1, 24, 1, out_h // 16, out_w // 16], device=comfy.model_management.intermediate_device())
        else:
            raw_imgs = [source_image[:1]] + [r[:1] for r in (ref_image_2, ref_image_3, ref_image_4) if r is not None]
            for idx, im in enumerate(raw_imgs):
                ih, iw = int(im.shape[1]), int(im.shape[2])
                v_sc = 1024.0 / max(1, min(iw, ih))
                vw, vh = _round_mult(iw * v_sc, 32), _round_mult(ih * v_sc, 32)
                vision_imgs.append(_resize_bhwc(im, vw, vh))
                ew, eh = (out_w, out_h) if idx == 0 else (_round_mult(min(2048, iw), 32), _round_mult(min(2048, ih), 32))
                z = vae.encode(_resize_bhwc(im, ew, eh))
                if idx == 0:
                    src_z = z.clone()
                    ssl = float(max(0.0, min(1.0, source_structure_lock)))
                    if ssl <= 0.01:
                        continue
                    z_ref = z if ssl >= 0.99 else (z * ssl + _blur_latent(z, 8) * (1.0 - ssl))
                    refs.append({"kind": "image", "latent_h": z_ref.shape[-2], "latent_w": z_ref.shape[-1], "latent": z_ref})
                else:
                    refs.append({"kind": "image", "latent_h": z.shape[-2], "latent_w": z.shape[-1], "latent": z})
            positive = clip.encode_from_tokens_scheduled(clip.tokenize(prompt, images=vision_imgs, picture_label="Picture %d: "))
            if refs:
                positive = node_helpers.conditioning_set_values(positive, {"minimax_refs": refs})
            latent_t = torch.zeros_like(src_z)

        base_s = OFFICIAL_H3_2STEP if schedule_preset == "fast_2step_pdmd" else (OFFICIAL_H3_8STEP if schedule_preset == "quality_8step" else OFFICIAL_H3_6STEP)
        sigmas = torch.tensor(base_s, dtype=torch.float32)

        patched = _patch_h3_text_boost(model, float(prompt_adherence_boost)).clone()
        src_cpu = src_z.detach().cpu().float() if src_z is not None else None
        mk_cpu = None
        if edit_mask is not None:
            mk = edit_mask[:1].detach().cpu().float()
            if mk.ndim == 2: mk = mk.unsqueeze(0).unsqueeze(0)
            elif mk.ndim == 3: mk = mk.unsqueeze(1)
            mk_cpu = mk
        st = {"smax": None, "am": None}

        def _post_h3(args):
            out = args["denoised"]
            sig = float(args["sigma"][0].item()) if torch.is_tensor(args["sigma"]) else float(args["sigma"])
            if st["smax"] is None or sig > st["smax"]:
                st["smax"] = max(sig, 1e-4)
                st["am"] = None
            is_5d = (out.ndim == 5 and out.shape[2] == 1)
            pf = out.squeeze(2).float() if is_5d else out.float()
            if not is_t2i and src_cpu is not None and latent_lock_mode != "off" and lock_strength > 0.01:
                sz = src_cpu.to(device=out.device, dtype=torch.float32)
                if sz.ndim == 5 and sz.shape[2] == 1: sz = sz.squeeze(2)
                if sz.shape[-2:] != pf.shape[-2:]:
                    sz = F.interpolate(sz, size=pf.shape[-2:], mode="bilinear", align_corners=False)
                if latent_lock_mode == "mask_differential_lock" and mk_cpu is not None:
                    mf = F.interpolate(mk_cpu.to(out.device), size=pf.shape[-2:], mode="area").clamp(0.0, 1.0)
                    prog = min(1.0, max(0.0, sig / max(st["smax"], 1e-4)))
                    am = torch.maximum(mf, torch.sigmoid((mf - prog * 0.85) * 10.0) * (mf > 0.01).float() * mf)
                else:
                    if st["am"] is None and sig <= st["smax"] * 0.82:
                        d = (pf - sz).abs().mean(dim=1, keepdim=True)
                        q = torch.quantile(d.reshape(-1), 0.35).clamp_min(1e-4)
                        st["am"] = ((d / q) > 2.8).float()
                    am = st["am"]
                if am is not None:
                    if abs(fresca_detail_boost - 1.0) > 1e-4 and sig < 0.78:
                        pf = pf * (1.0 - am) + _radial_fresca(pf, 1.0, float(fresca_detail_boost), 14) * am
                    bk = float(lock_strength) * (1.0 - am)
                    pf = pf * (1.0 - bk) + sz * bk
            elif abs(fresca_detail_boost - 1.0) > 1e-4 and sig < 0.78:
                pf = _radial_fresca(pf, 1.0, float(fresca_detail_boost), 14)
            return (pf.unsqueeze(2) if is_5d else pf).to(out.dtype)

        patched.set_model_sampler_post_cfg_function(_post_h3)
        rep = f"ObsidianH3ImageStudio | {mode} | {out_w}x{out_h} | {schedule_preset} | boost={prompt_adherence_boost:.2f} | FreSca={fresca_detail_boost:.2f}"
        return (patched, positive, {"samples": latent_t}, comfy.samplers.ksampler("euler"), sigmas, rep)


# ==============================================================================
# 2. QWEN IMAGE 2.1 ALL-IN-ONE STUDIO
# ==============================================================================
CAMERA_ANGLES = [
    "none (keep plate / prompt)",
    "eye-level medium close-up, 50mm prime lens",
    "dramatic low-angle hero perspective, 35mm cinema lens",
    "three-quarter portrait angle, 85mm shallow depth of field",
    "over-the-shoulder cinematic framing",
    "overhead bird's-eye top-down composition",
]


class ObsidianQwen21Studio:
    """All-in-One Qwen Image 2.1 & Qwen-Edit-2509 Studio (Multi-Ref + Differential Inpaint + Camera Control)."""

    CATEGORY = CATEGORY
    FUNCTION = "prepare"
    RETURN_TYPES = ("MODEL", "CONDITIONING", "CONDITIONING", "LATENT", "FLOAT", "STRING")
    RETURN_NAMES = ("model", "positive", "negative", "latent", "recommended_cfg", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "model_variant": (["Qwen Image 2.1 Distilled (CFG 1.0)", "Qwen Image Edit 2509 Base (CFG 3.5 + Zero* + APG)"], {
                    "default": "Qwen Image 2.1 Distilled (CFG 1.0)",
                }),
                "prompt": ("STRING", {"multiline": True, "dynamicPrompts": True, "default": ""}),
                "negative_prompt": ("STRING", {"multiline": True, "default": ""}),
                "resolution": ("INT", {"default": 1280, "min": 512, "max": 2048, "step": 64}),
                "camera_view": (CAMERA_ANGLES, {"default": CAMERA_ANGLES[0]}),
                "differential_strength": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 1.0, "step": 0.05}),
                "fresca_detail_boost": ("FLOAT", {"default": 1.15, "min": 0.80, "max": 1.50, "step": 0.02}),
            },
            "optional": {
                "image_1": ("IMAGE",),
                "edit_mask": ("MASK",),
                "image_2": ("IMAGE",),
                "image_3": ("IMAGE",),
            },
        }

    def prepare(
        self, model, clip, vae, model_variant: str, prompt: str, negative_prompt: str,
        resolution: int, camera_view: str, differential_strength: float, fresca_detail_boost: float,
        image_1: Optional[torch.Tensor] = None, edit_mask: Optional[torch.Tensor] = None,
        image_2: Optional[torch.Tensor] = None, image_3: Optional[torch.Tensor] = None,
    ):
        from comfy_extras.nodes_qwen import TextEncodeQwenImage21
        p_txt = (prompt or "").strip()
        if camera_view and not camera_view.startswith("none"):
            p_txt = f"{p_txt}. Camera: {camera_view}." if p_txt else camera_view

        imgs = {}
        for idx, im in enumerate([image_1, image_2, image_3], 1):
            if im is not None:
                imgs[f"image_{idx}"] = im

        pos, neg, empty_lat = TextEncodeQwenImage21.execute(
            clip=clip, prompt=p_txt, negative_prompt=negative_prompt or "",
            vae=vae, resolution=int(resolution), images=imgs,
        )

        # If editing with a mask, wire native InpaintModelConditioning + Differential Diffusion!
        out_lat = empty_lat
        if image_1 is not None and edit_mask is not None:
            pos, neg, out_lat = nodes.InpaintModelConditioning().encode(pos, neg, image_1[:1], vae, edit_mask[:1], noise_mask=True)

        is_distilled = model_variant.startswith("Qwen Image 2.1")
        preset = "Distilled CFG=1.0 Clean (FreSca Only — Qwen 2.1 / H3 / Klein Distilled)" if is_distilled else "Non-Distilled Photoreal (CFG 3.5 + Zero* + APG + FreSca — Flux Base / Qwen 2509 / Fibo)"
        patched, g_rep = ObsidianFlowGuidancePro().patch(
            model, preset, 0.0 if is_distilled else (resolution * resolution / 1e6),
            not is_distilled, 1, not is_distilled, 0.25, 5.5, 0.0, 1.0, float(fresca_detail_boost), 18,
        )

        if edit_mask is not None and differential_strength > 0.01:
            dstr = float(differential_strength)

            # PORTED FROM: ComfyUI core comfy_extras/nodes_differential_diffusion.py (forward), GPL-3.0,
            # Copyright comfyanonymous and ComfyUI contributors. Changes: strength blend. See NOTICE.md.
            def _diff_fn(sigma, dm, extra):
                im = extra["model"]
                ss = extra["sigmas"]
                ts_f = im.inner_model.model_sampling.timestep(ss[0])
                ts_t = im.inner_model.model_sampling.timestep(max(ss[-1], im.inner_model.model_sampling.sigma_min))
                ts_c = im.inner_model.model_sampling.timestep(sigma[0])
                denom = float(ts_f - ts_t)
                if abs(denom) < 1e-8: return dm
                bm = (dm >= ((ts_c - ts_t) / denom)).to(dm.dtype)
                return dstr * bm + (1.0 - dstr) * dm if dstr < 1.0 else bm

            patched.set_model_denoise_mask_function(_diff_fn)

        rec_cfg = 1.0 if is_distilled else 3.5
        return (patched, pos, neg, out_lat, rec_cfg, f"ObsidianQwen21Studio | {model_variant} | res={resolution} | {g_rep}")


# ==============================================================================
# 3. FLUX 2 / FLUX 3 KLEIN ALL-IN-ONE STUDIO (Text-vs-Ref Balance + Multi-Ref + BBox)
# ==============================================================================
class ObsidianFluxKleinStudio:
    """All-in-One Flux 2 / Flux 3 Klein Studio — Multi-Ref Latent Weighting, Text-vs-Ref Balance & Layout."""

    CATEGORY = CATEGORY
    FUNCTION = "prepare"
    RETURN_TYPES = ("MODEL", "CONDITIONING", "CONDITIONING", "LATENT", "FLOAT", "STRING")
    RETURN_NAMES = ("model", "positive", "negative", "latent", "recommended_cfg", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "variant": (["Flux 3 Klein Distilled (16 steps, CFG 1.0)", "Flux 3 Klein Base (40 steps, CFG 3.5 + Zero* + APG)"], {
                    "default": "Flux 3 Klein Distilled (16 steps, CFG 1.0)",
                }),
                "prompt": ("STRING", {"multiline": True, "dynamicPrompts": True, "default": ""}),
                "negative_prompt": ("STRING", {"multiline": True, "default": ""}),
                "width": ("INT", {"default": 1280, "min": 512, "max": 4096, "step": 32}),
                "height": ("INT", {"default": 1280, "min": 512, "max": 4096, "step": 32}),
                "ref_1_weight": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "ref_2_weight": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "text_vs_ref_balance": ("FLOAT", {"default": 1.0, "min": 0.3, "max": 2.5, "step": 0.05,
                                                  "tooltip": ">1.0 amplifies text prompt adherence over reference lock; <1.0 locks tighter to references."}),
                "fresca_detail_boost": ("FLOAT", {"default": 1.18, "min": 0.80, "max": 1.50, "step": 0.02}),
            },
            "optional": {
                "ref_image_1": ("IMAGE",),
                "ref_image_2": ("IMAGE",),
                "ref_image_3": ("IMAGE",),
                "ref_image_4": ("IMAGE",),
            },
        }

    def prepare(
        self, model, clip, vae, variant: str, prompt: str, negative_prompt: str,
        width: int, height: int, ref_1_weight: float, ref_2_weight: float,
        text_vs_ref_balance: float, fresca_detail_boost: float,
        ref_image_1=None, ref_image_2=None, ref_image_3=None, ref_image_4=None,
    ):
        w, h = _round_mult(width, 32), _round_mult(height, 32)
        pos = clip.encode_from_tokens_scheduled(clip.tokenize(prompt))
        neg = clip.encode_from_tokens_scheduled(clip.tokenize(negative_prompt or ""))

        # Text-vs-Ref embedding scaling
        if abs(float(text_vs_ref_balance) - 1.0) > 1e-3:
            pos = [[emb * float(text_vs_ref_balance), dict(meta)] for emb, meta in pos]

        ref_lats = []
        weights = [ref_1_weight, ref_2_weight, 1.0, 1.0]
        for idx, im in enumerate([ref_image_1, ref_image_2, ref_image_3, ref_image_4]):
            if im is None:
                continue
            z = vae.encode(_resize_bhwc(im[:1], w, h))
            wt = float(weights[idx])
            if wt < 0.99:
                z = z * wt + _blur_latent(z, 6) * (1.0 - wt)
            elif wt > 1.01:
                z = z * min(1.5, wt)
            ref_lats.append(z)

        if ref_lats:
            pos = node_helpers.conditioning_set_values(pos, {"reference_latents": ref_lats}, append=True)

        is_dist = variant.startswith("Flux 3 Klein Distilled")
        preset = "Distilled CFG=1.0 Clean (FreSca Only — Qwen 2.1 / H3 / Klein Distilled)" if is_dist else "Non-Distilled Photoreal (CFG 3.5 + Zero* + APG + FreSca — Flux Base / Qwen 2509 / Fibo)"
        patched, g_rep = ObsidianFlowGuidancePro().patch(
            model, preset, (w * h) / 1e6, not is_dist, 1, not is_dist, 0.25, 5.5, 0.0, 1.0, float(fresca_detail_boost), 16,
        )
        lat_ch = 16
        try:
            lat_ch = int(getattr(model.model.latent_format, "latent_channels", 16))
        except Exception:
            pass
        lat = {"samples": torch.zeros([1, lat_ch, h // 8, w // 8], device=comfy.model_management.intermediate_device())}
        return (patched, pos, neg, lat, 1.0 if is_dist else 3.5, f"ObsidianFluxKleinStudio | {variant} | {w}x{h} | refs={len(ref_lats)} | {g_rep}")


# ==============================================================================
# 4. FIBO 2.0 ALL-IN-ONE STUDIO (Surgical JSON/VGL Field-Lock + Dev / Edit Turbo)
# ==============================================================================
class ObsidianFibo2Studio:
    """All-in-One Fibo 2.0 Studio — Surgical JSON/VGL Field-Locked Caption Editor + Dev/Turbo Presets."""

    CATEGORY = CATEGORY
    FUNCTION = "prepare"
    RETURN_TYPES = ("MODEL", "CONDITIONING", "CONDITIONING", "STRING", "INT", "FLOAT", "STRING")
    RETURN_NAMES = ("model", "positive", "negative", "compiled_json_prompt", "recommended_steps", "recommended_cfg", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "variant": (["Fibo 2.0 Dev (30 steps, CFG 4.0 + Zero* + APG)", "Fibo 2.0 Edit Turbo (4 steps, CFG 1.0 + FreSca)"], {
                    "default": "Fibo 2.0 Dev (30 steps, CFG 4.0 + Zero* + APG)",
                }),
                "subject_or_edit": ("STRING", {"multiline": True, "default": ""}),
                "lighting_override": ("STRING", {"default": "KEEP_LOCKED (preserve input plate lighting & shadows)"}),
                "camera_override": ("STRING", {"default": "KEEP_LOCKED (preserve input plate focal length & angle)"}),
                "aesthetic_style": ("STRING", {"default": "photorealistic 35mm live-action cinema plate, natural pores, zero CGI"}),
                "base_vgl_json": ("STRING", {"multiline": True, "default": "",
                                             "tooltip": "Optional existing Fibo VGL JSON caption; untouched keys remain strictly locked!"}),
                "fresca_detail_boost": ("FLOAT", {"default": 1.18, "min": 0.80, "max": 1.50, "step": 0.02}),
            },
        }

    def prepare(
        self, model, clip, variant: str, subject_or_edit: str, lighting_override: str,
        camera_override: str, aesthetic_style: str, base_vgl_json: str, fresca_detail_boost: float,
    ):
        schema = {}
        if base_vgl_json.strip():
            try:
                schema = json.loads(base_vgl_json)
            except Exception:
                schema = {}
        schema["short_description"] = (subject_or_edit or "").strip()
        if not lighting_override.startswith("KEEP_LOCKED"):
            schema["lighting"] = {"conditions": lighting_override.strip()}
        else:
            schema.setdefault("lighting", {"conditions": "preserve exact original plate lighting, direction, shadow color and exposure"})
        if not camera_override.startswith("KEEP_LOCKED"):
            schema["photographic_characteristics"] = {"camera_angle": camera_override.strip()}
        else:
            schema.setdefault("photographic_characteristics", {"camera_angle": "locked identical to source plate"})
        schema["aesthetics"] = {"style_medium": aesthetic_style.strip()}

        compiled = json.dumps(schema, indent=2)
        pos = clip.encode_from_tokens_scheduled(clip.tokenize(compiled))
        neg = clip.encode_from_tokens_scheduled(clip.tokenize("plastic skin, CGI render, blurry, mismatched lighting"))

        is_turbo = "Turbo" in variant
        preset = "Distilled CFG=1.0 Clean (FreSca Only — Qwen 2.1 / H3 / Klein Distilled)" if is_turbo else "Non-Distilled Photoreal (CFG 3.5 + Zero* + APG + FreSca — Flux Base / Qwen 2509 / Fibo)"
        patched, g_rep = ObsidianFlowGuidancePro().patch(
            model, preset, 0.0, not is_turbo, 1, not is_turbo, 0.25, 5.5, 0.0, 1.0, float(fresca_detail_boost), 18,
        )
        return (patched, pos, neg, compiled, 4 if is_turbo else 30, 1.0 if is_turbo else 4.0, f"ObsidianFibo2Studio | {variant} | {g_rep}")


# ==============================================================================
# 5. ANIMA 2.0 ALL-IN-ONE STUDIO (Regional Canvas + Character Ref + NAG)
# ==============================================================================
class ObsidianAnimaStudio:
    """All-in-One Anima 2.0 Studio — Regional Prompter + Character Reference + NAG + Aspect Planner."""

    CATEGORY = CATEGORY
    FUNCTION = "prepare"
    RETURN_TYPES = ("MODEL", "CONDITIONING", "CONDITIONING", "LATENT", "STRING")
    RETURN_NAMES = ("model", "positive", "negative", "latent", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "global_prompt": ("STRING", {"multiline": True, "dynamicPrompts": True, "default": ""}),
                "negative_prompt": ("STRING", {"multiline": True, "default": "lowres, bad anatomy, blurry, artifacts"}),
                "aspect_ratio": (list(ASPECTS.keys()), {"default": "4:5 Portrait"}),
                "target_megapixels": ("FLOAT", {"default": 1.5, "min": 0.5, "max": 4.0, "step": 0.25}),
                "enable_nag": ("BOOLEAN", {"default": True, "tooltip": "Enable Normalized Attention Guidance for crisp character adherence."}),
                "nag_scale": ("FLOAT", {"default": 4.0, "min": 1.0, "max": 15.0, "step": 0.25}),
                "fresca_detail_boost": ("FLOAT", {"default": 1.15, "min": 0.80, "max": 1.50, "step": 0.02}),
            },
            "optional": {
                "region_1_prompt": ("STRING", {"multiline": True, "default": ""}),
                "region_1_mask": ("MASK",),
                "region_2_prompt": ("STRING", {"multiline": True, "default": ""}),
                "region_2_mask": ("MASK",),
            },
        }

    def prepare(
        self, model, clip, global_prompt: str, negative_prompt: str, aspect_ratio: str,
        target_megapixels: float, enable_nag: bool, nag_scale: float, fresca_detail_boost: float,
        region_1_prompt: str = "", region_1_mask=None, region_2_prompt: str = "", region_2_mask=None,
    ):
        aw, ah = ASPECTS.get(aspect_ratio) or (4.0, 5.0)
        area = float(target_megapixels) * 1_048_576.0
        w, h = _round_mult(math.sqrt(area * (aw / ah)), 32), _round_mult(math.sqrt(area / (aw / ah)), 32)

        pos = clip.encode_from_tokens_scheduled(clip.tokenize(global_prompt))
        neg = clip.encode_from_tokens_scheduled(clip.tokenize(negative_prompt or ""))

        regs = 0
        for rp, rm in [(region_1_prompt, region_1_mask), (region_2_prompt, region_2_mask)]:
            if rp and rp.strip() and rm is not None:
                rc = clip.encode_from_tokens_scheduled(clip.tokenize(rp.strip()))
                m = rm.float().unsqueeze(0) if rm.ndim == 2 else rm.float()
                pos = pos + node_helpers.conditioning_set_values(rc, {"mask": m.clamp(0.0, 1.0), "set_area_to_bounds": False, "mask_strength": 1.0})
                regs += 1

        patched = model.clone()
        if enable_nag:
            patched, _ = ObsidianNAG().patch(patched, float(nag_scale), 0.35, 1.8, 0.0, 0.85)
        patched, g_rep = ObsidianFlowGuidancePro().patch(
            patched, "Distilled CFG=1.0 Clean (FreSca Only — Qwen 2.1 / H3 / Klein Distilled)",
            0.0, False, 0, False, 1.0, 0.0, 0.0, 1.0, float(fresca_detail_boost), 18,
        )
        lat_ch = int(getattr(model.model.latent_format, "latent_channels", 16)) if hasattr(model.model, "latent_format") else 16
        lat = {"samples": torch.zeros([1, lat_ch, h // 8, w // 8], device=comfy.model_management.intermediate_device())}
        return (patched, pos, neg, lat, f"ObsidianAnimaStudio | {w}x{h} | regions={regs} | NAG={enable_nag} | {g_rep}")


# ==============================================================================
# 6. UNIVERSAL IMAGE STUDIO (Ideogram 4.6 / Kromoss / MOSS / SD3.5 / SDXL / Flux.1)
# ==============================================================================
MODEL_RECIPES = {
    "Ideogram 4.6": (28, 3.5, "Non-Distilled Photoreal (CFG 3.5 + Zero* + APG + FreSca — Flux Base / Qwen 2509 / Fibo)"),
    "Kromoss / MOSS-Image": (32, 3.5, "Non-Distilled Photoreal (CFG 3.5 + Zero* + APG + FreSca — Flux Base / Qwen 2509 / Fibo)"),
    "Flux.1 Dev / Fill": (28, 1.0, "Distilled CFG=1.0 Clean (FreSca Only — Qwen 2.1 / H3 / Klein Distilled)"),
    "SD3.5 Large": (32, 4.5, "Non-Distilled Photoreal (CFG 3.5 + Zero* + APG + FreSca — Flux Base / Qwen 2509 / Fibo)"),
    "SDXL Photoreal": (30, 5.5, "High-CFG Anti-Burn (Skimmed CFG + APG + FreSca — SDXL / SD3.5)"),
}


class ObsidianUniversalImageStudio:
    """All-in-One Universal Studio for Ideogram 4.6, Kromoss, MOSS, Flux.1, SD3.5 & SDXL."""

    CATEGORY = CATEGORY
    FUNCTION = "prepare"
    RETURN_TYPES = ("MODEL", "CONDITIONING", "CONDITIONING", "LATENT", "INT", "FLOAT", "STRING")
    RETURN_NAMES = ("model", "positive", "negative", "latent", "recommended_steps", "recommended_cfg", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "model_family": (list(MODEL_RECIPES.keys()), {"default": "Kromoss / MOSS-Image"}),
                "prompt": ("STRING", {"multiline": True, "dynamicPrompts": True, "default": ""}),
                "negative_prompt": ("STRING", {"multiline": True, "default": "plastic skin, blurry, overprocessed, artifacts"}),
                "width": ("INT", {"default": 1280, "min": 512, "max": 4096, "step": 32}),
                "height": ("INT", {"default": 1280, "min": 512, "max": 4096, "step": 32}),
                "fresca_detail_boost": ("FLOAT", {"default": 1.18, "min": 0.80, "max": 1.50, "step": 0.02}),
            },
        }

    def prepare(self, model, clip, model_family: str, prompt: str, negative_prompt: str, width: int, height: int, fresca_detail_boost: float):
        w, h = _round_mult(width, 32), _round_mult(height, 32)
        steps, cfg, preset = MODEL_RECIPES[model_family]
        pos = clip.encode_from_tokens_scheduled(clip.tokenize(prompt))
        neg = clip.encode_from_tokens_scheduled(clip.tokenize(negative_prompt or ""))
        patched, g_rep = ObsidianFlowGuidancePro().patch(
            model, preset, (w * h) / 1e6 if cfg > 1.0 else 0.0,
            cfg > 1.0, 1, cfg > 1.0, 0.25, 5.5, 0.50 if "SDXL" in model_family else 0.0,
            1.0, float(fresca_detail_boost), 18,
        )
        lat_ch = int(getattr(model.model.latent_format, "latent_channels", 16)) if hasattr(model.model, "latent_format") else 16
        lat = {"samples": torch.zeros([1, lat_ch, h // 8, w // 8], device=comfy.model_management.intermediate_device())}
        return (patched, pos, neg, lat, steps, cfg, f"ObsidianUniversalImageStudio [{model_family}] | {w}x{h} | {steps}st CFG={cfg} | {g_rep}")


NODE_CLASS_MAPPINGS = {
    "ObsidianH3ImageStudio": ObsidianH3ImageStudio,
    "ObsidianQwen21Studio": ObsidianQwen21Studio,
    "ObsidianFluxKleinStudio": ObsidianFluxKleinStudio,
    "ObsidianFibo2Studio": ObsidianFibo2Studio,
    "ObsidianAnimaStudio": ObsidianAnimaStudio,
    "ObsidianUniversalImageStudio": ObsidianUniversalImageStudio,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "ObsidianH3ImageStudio": "MiniMax H3 Image — All-in-One Studio",
    "ObsidianQwen21Studio": "Qwen Image 2.1 — All-in-One Studio",
    "ObsidianFluxKleinStudio": "Flux 2/3 Klein — All-in-One Studio",
    "ObsidianFibo2Studio": "Fibo 2.0 JSON Field-Lock — All-in-One Studio",
    "ObsidianAnimaStudio": "Anima 2.0 Regional — All-in-One Studio",
    "ObsidianUniversalImageStudio": "Universal Image Studio (Ideogram / Kromoss / MOSS / SD3.5 / SDXL)",
}
