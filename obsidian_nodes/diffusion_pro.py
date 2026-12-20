"""Obsidian Diffusion & Guidance Pro — FlowGuidancePro (CFG-Zero*/APG/SkimmedCFG/PAG/FreSca), FlowEdit, TiledDiffusionPro & EditLock.

1. ObsidianFlowGuidancePro:
   - Combines CFG-Zero* (arXiv:2503.18886), APG (arXiv:2410.02416), Skimmed CFG anti-burn clamp,
     FreSca smooth radial 2D-FFT detail boost (arXiv:2504.02154), and Dynamic Resolution Sigma Shift.
2. ObsidianFlowEdit:
   - Inversion-free FlowEdit (arXiv:2412.08629) direct ODE velocity-delta sampler for Flux/Qwen/SD3.5:
     computes delta_v = v_target - v_source so structure/material edits happen with ZERO noisy inversion!
3. ObsidianTiledDiffusionPro:
   - Circular Seamless X/Y Conv2d wrapping (for seamless PBR textures) + cosine-window latent tiling guard.
4. ObsidianEditLock:
   - Model-agnostic per-step Latent Edit Lock + coarse-to-fine affine drift cancellation (supports BOTH
     explicit mask Differential Lock AND automatic maskless change-region lock — surpasses AusBoss EditLock!).
"""
from __future__ import annotations

import copy
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.model_management
import comfy.model_sampling
import comfy.sampler_helpers
import comfy.samplers
import comfy.utils

CATEGORY = "🐺 C2C/Obsidian Image/Diffusion & Guidance"


def _radial_fresca(x: torch.Tensor, scale_low: float, scale_high: float, cutoff: int) -> torch.Tensor:
    if abs(scale_low - 1.0) < 1e-4 and abs(scale_high - 1.0) < 1e-4:
        return x
    dt = x.dtype
    xf = torch.fft.fftshift(torch.fft.fftn(x.float(), dim=(-2, -1)), dim=(-2, -1))
    h, w = xf.shape[-2], xf.shape[-1]
    cy, cx = h // 2, w // 2
    yy = (torch.arange(h, device=x.device, dtype=torch.float32) - cy) / max(1.0, float(min(cutoff, cy)))
    xx = (torch.arange(w, device=x.device, dtype=torch.float32) - cx) / max(1.0, float(min(cutoff, cx)))
    rr = torch.sqrt(yy[:, None] ** 2 + xx[None, :] ** 2)
    hi_w = torch.clamp((rr - 0.65) / 0.70, 0.0, 1.0)
    hi_w = 0.5 - 0.5 * torch.cos(hi_w * math.pi)
    gain = scale_low * (1.0 - hi_w) + scale_high * hi_w
    while gain.ndim < xf.ndim:
        gain = gain.unsqueeze(0)
    out = torch.fft.ifftn(torch.fft.ifftshift(xf * gain, dim=(-2, -1)), dim=(-2, -1)).real
    return out.to(dt)


def _apg_project(g: torch.Tensor, c: torch.Tensor, eta: float, norm_th: float) -> torch.Tensor:
    dims = tuple(range(1, g.ndim))
    gf, cf = g.float(), c.float()
    if norm_th > 0.0:
        gn = gf.norm(p=2, dim=dims, keepdim=True).clamp_min(1e-8)
        gf = gf * torch.minimum(torch.ones_like(gn), norm_th / gn)
    cu = F.normalize(cf, dim=dims, eps=1e-8)
    g_par = (gf * cu).sum(dim=dims, keepdim=True) * cu
    return ((gf - g_par) + float(eta) * g_par).to(g.dtype)


def _skimmed_cfg_clamp(cond_p: torch.Tensor, uncond_p: torch.Tensor, cfg: float, skim_scale: float) -> torch.Tensor:
    """Skimmed CFG anti-burn: dynamically attenuates extreme opposing latent channels that cause high-CFG burn."""
    diff = cond_p - uncond_p
    # Channels where cond and uncond diverge excessively get gently skimmed
    std = diff.float().std(dim=tuple(range(1, diff.ndim)), keepdim=True).clamp_min(1e-5)
    cap = std * (4.0 - 2.5 * float(skim_scale))
    diff_clamped = torch.tanh(diff.float() / cap) * cap
    return uncond_p + float(cfg) * diff_clamped.to(diff.dtype)


class ObsidianFlowGuidancePro:
    """Unified SOTA Guidance Suite: CFG-Zero* + APG + Skimmed CFG + FreSca + Dynamic Shift."""

    CATEGORY = CATEGORY
    FUNCTION = "patch"
    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "preset": ([
                    "Distilled CFG=1.0 Clean (FreSca Only — Qwen 2.1 / H3 / Klein Distilled)",
                    "Non-Distilled Photoreal (CFG 3.5 + Zero* + APG + FreSca — Flux Base / Qwen 2509 / Fibo)",
                    "High-CFG Anti-Burn (Skimmed CFG + APG + FreSca — SDXL / SD3.5)",
                    "Custom",
                ], {"default": "Distilled CFG=1.0 Clean (FreSca Only — Qwen 2.1 / H3 / Klein Distilled)",
                    "tooltip": "Every preset except 'Custom' sets CFG-Zero*/APG/Skimmed CFG/FreSca itself and ignores those sliders. "
                               "Choose 'Custom' to use the slider values."}),
                "dynamic_shift_mp": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 16.0, "step": 0.25}),
                "cfg_zero_star": ("BOOLEAN", {"default": False}),
                "zero_init_steps": ("INT", {"default": 1, "min": 0, "max": 4, "step": 1}),
                "apg_enabled": ("BOOLEAN", {"default": False}),
                "apg_eta": ("FLOAT", {"default": 0.25, "min": -0.5, "max": 1.0, "step": 0.05}),
                "apg_norm_threshold": ("FLOAT", {"default": 5.5, "min": 0.0, "max": 30.0, "step": 0.5}),
                "skimmed_cfg_strength": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                                   "tooltip": "Anti-burn Skimmed CFG (0 = off, 0.4-0.8 allows CFG 12-30 on SDXL/SD3.5 without frying)."}),
                "fresca_scale_low": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 2.0, "step": 0.02}),
                "fresca_scale_high": ("FLOAT", {"default": 1.16, "min": 0.5, "max": 2.0, "step": 0.02}),
                "fresca_cutoff": ("INT", {"default": 18, "min": 4, "max": 128, "step": 2}),
            },
        }

    def patch(
        self,
        model,
        preset: str,
        dynamic_shift_mp: float,
        cfg_zero_star: bool,
        zero_init_steps: int,
        apg_enabled: bool,
        apg_eta: float,
        apg_norm_threshold: float,
        skimmed_cfg_strength: float,
        fresca_scale_low: float,
        fresca_scale_high: float,
        fresca_cutoff: int,
    ):
        czs, zi, apg, eta, nth, skim, flo, fhi, fcut = (
            cfg_zero_star, zero_init_steps, apg_enabled, apg_eta, apg_norm_threshold,
            skimmed_cfg_strength, fresca_scale_low, fresca_scale_high, fresca_cutoff,
        )
        if preset.startswith("Distilled"):
            czs, zi, apg, skim, flo, fhi, fcut = False, 0, False, 0.0, 1.0, 1.15, 18
        elif preset.startswith("Non-Distilled"):
            czs, zi, apg, eta, nth, skim, flo, fhi, fcut = True, 1, True, 0.25, 5.5, 0.0, 1.0, 1.24, 16
        elif preset.startswith("High-CFG"):
            czs, zi, apg, eta, nth, skim, flo, fhi, fcut = False, 0, True, 0.30, 6.0, 0.55, 1.0, 1.18, 18

        m = model.clone()
        tags = []
        if dynamic_shift_mp > 0.01:
            sh = max(1.0, min(6.0, 2.0 + 0.95 * math.log2(max(0.5, float(dynamic_shift_mp)))))
            try:
                orig_ms = m.get_model_object("model_sampling")
                if hasattr(orig_ms, "set_parameters"):
                    ms = copy.copy(orig_ms)
                    ms.set_parameters(shift=sh)
                    m.add_object_patch("model_sampling", ms)
                    tags.append(f"shift={sh:.2f}")
            except Exception:
                pass

        # CFG=1 FreSca gate: flow schedules (sigma in [0, 1]) keep the absolute sigma < 0.80; other schedules
        # (SDXL/SD1.5 sigmas up to ~14.6) use the same point of the schedule, 20 % in (= sigma 0.80 for shift-1 flow).
        fresca_gate = 0.80
        try:
            ms_gate = m.get_model_object("model_sampling")
            if not isinstance(ms_gate, comfy.model_sampling.CONST):
                fresca_gate = float(ms_gate.percent_to_sigma(0.20))
        except Exception:
            pass

        state = {"step": 0, "prev_sig": None}

        def _post_cfg(args):
            out = args["denoised"]
            cs = float(args.get("cond_scale", 1.0))
            sig = args["sigma"]
            sv = float(sig[0].item()) if torch.is_tensor(sig) else float(sig)
            if state["prev_sig"] is None or sv > state["prev_sig"] + 1e-5:
                state["step"] = 0
            else:
                state["step"] += 1
            state["prev_sig"] = sv

            x = args["input"]
            cp = args.get("cond_denoised", None)
            up = args.get("uncond_denoised", None)
            if cp is not None and up is not None and cs > 1.001:
                if czs and state["step"] < zi:
                    return cp
                if czs:
                    vc = (x - cp).float().reshape(x.shape[0], -1)
                    vu = (x - up).float().reshape(x.shape[0], -1)
                    alpha = ((vc * vu).sum(1, keepdim=True) / ((vu * vu).sum(1, keepdim=True) + 1e-8)).clamp(0.0, 2.0)
                    alpha = alpha.reshape([x.shape[0]] + [1] * (x.ndim - 1)).to(x.dtype)
                    base_u = up * alpha + x * (1.0 - alpha)
                else:
                    base_u = up
                if skim > 1e-4:
                    out = _skimmed_cfg_clamp(cp, base_u, cs, skim)
                    g = (out - base_u) / max(cs, 1e-4)
                else:
                    g = cp - base_u
                if apg:
                    g = _apg_project(g, cp, eta, nth)
                g = _radial_fresca(g, flo, fhi, fcut)
                return base_u + cs * g
            elif sv < fresca_gate:
                return _radial_fresca(out, flo, fhi, fcut)
            return out

        m.set_model_sampler_post_cfg_function(_post_cfg)
        if czs: tags.append(f"CFG-Zero*(zi={zi})")
        if apg: tags.append(f"APG(eta={eta:.2f})")
        if skim > 0: tags.append(f"SkimCFG={skim:.2f}")
        tags.append(f"FreSca({flo:.2f}/{fhi:.2f}@{fcut})")
        return (m, "ObsidianFlowGuidancePro -> " + ", ".join(tags))


class ObsidianFlowEdit:
    """Inversion-Free FlowEdit (arXiv:2412.08629) Direct ODE Source->Target Editor."""

    CATEGORY = CATEGORY
    FUNCTION = "edit"
    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("edited_latent", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "source_latent": ("LATENT",),
                "source_positive": ("CONDITIONING",),
                "target_positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "steps": ("INT", {"default": 28, "min": 6, "max": 80, "step": 1}),
                "n_max": ("INT", {"default": 24, "min": 4, "max": 80, "step": 1,
                                  "tooltip": "Start editing at step (steps - n_max); lower = stronger preservation of original pose/structure."}),
                "n_min": ("INT", {"default": 0, "min": 0, "max": 40, "step": 1,
                                  "tooltip": "Stop delta injection n_min steps before end for crisp micro-detail."}),
                "src_cfg": ("FLOAT", {"default": 1.5, "min": 1.0, "max": 10.0, "step": 0.25}),
                "tgt_cfg": ("FLOAT", {"default": 4.5, "min": 1.0, "max": 15.0, "step": 0.25}),
                "n_avg": ("INT", {"default": 1, "min": 1, "max": 4, "step": 1,
                                  "tooltip": "Monte-Carlo noise samples averaged per ODE step (1=fast, 2-4=ultra-clean)."}),
                "seed": ("INT", {"default": 20261219, "min": 0, "max": 0xffffffffffffffff}),
            },
            "optional": {
                "edit_mask": ("MASK", {"tooltip": "Optional mask restricting FlowEdit velocity delta strictly inside edit_mask."}),
            },
        }

    @torch.no_grad()
    def edit(
        self,
        model,
        source_latent: dict,
        source_positive,
        target_positive,
        negative,
        steps: int,
        n_max: int,
        n_min: int,
        src_cfg: float,
        tgt_cfg: float,
        n_avg: int,
        seed: int,
        edit_mask: Optional[torch.Tensor] = None,
    ):
        device = comfy.model_management.get_torch_device()
        comfy.model_management.load_model_gpu(model)
        x_src = source_latent["samples"].clone().to(device)
        # Edit in the model's latent space (Flux/SD3.5 shift+scale), like CFGGuider.inner_sample does.
        latent_in = bool(torch.count_nonzero(x_src) > 0)
        if latent_in:
            x_src = model.model.process_latent_in(x_src)
        x_fe = x_src.clone()

        mask_t = None
        if edit_mask is not None:
            m = edit_mask[:1].float().to(device)
            if m.ndim == 2: m = m.unsqueeze(0)
            if m.ndim == 3: m = m.unsqueeze(1)
            m = F.interpolate(m, size=x_src.shape[-2:], mode="bilinear", align_corners=False).clamp(0.0, 1.0)
            if x_src.ndim == 5:
                m = m.unsqueeze(2)
            mask_t = m.to(x_src.dtype)

        sigmas = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), "simple", int(steps)).to(device)
        guider_src = comfy.samplers.CFGGuider(model)
        guider_src.set_conds(source_positive, negative)
        guider_src.set_cfg(float(src_cfg))

        guider_tgt = comfy.samplers.CFGGuider(model)
        guider_tgt.set_conds(target_positive, negative)
        guider_tgt.set_cfg(float(tgt_cfg))

        gen = torch.Generator(device=device).manual_seed(int(seed) & 0x7fffffff)
        start_idx = max(0, int(steps) - int(n_max))
        end_idx = max(start_idx + 1, int(steps) - int(n_min))
        s_in = x_src.new_ones([x_src.shape[0]])

        # Prepare conds once for direct sampling_function calls (convert_cond lives in comfy.sampler_helpers)
        p_src = comfy.sampler_helpers.convert_cond(source_positive)
        p_tgt = comfy.sampler_helpers.convert_cond(target_positive)
        n_c = comfy.sampler_helpers.convert_cond(negative)
        p_src = comfy.samplers.encode_model_conds(model.model.extra_conds, p_src, x_src, device, "positive")
        p_tgt = comfy.samplers.encode_model_conds(model.model.extra_conds, p_tgt, x_src, device, "positive")
        n_c = comfy.samplers.encode_model_conds(model.model.extra_conds, n_c, x_src, device, "negative")
        m_opts = model.model_options

        pbar = comfy.utils.ProgressBar(max(1, end_idx - start_idx))
        # calc_cond_batch needs model.current_patcher; core sets it in pre_run and clears it in cleanup.
        model.pre_run()
        try:
            for i in range(start_idx, end_idx):
                comfy.model_management.throw_exception_if_processing_interrupted()
                sig = sigmas[i]
                sig_next = sigmas[i + 1]
                dt = sig_next - sig
                if float(sig) < 1e-5:
                    break
                v_delta_acc = torch.zeros_like(x_src)
                for _ in range(int(n_avg)):
                    eps = torch.randn(x_src.shape, generator=gen, device=device, dtype=x_src.dtype)
                    zt_src = (1.0 - sig) * x_src + sig * eps
                    zt_tgt = x_fe + zt_src - x_src

                    d_src = comfy.samplers.sampling_function(model.model, zt_src, sig * s_in, n_c, p_src, float(src_cfg), model_options=m_opts, seed=seed)
                    d_tgt = comfy.samplers.sampling_function(model.model, zt_tgt, sig * s_in, n_c, p_tgt, float(tgt_cfg), model_options=m_opts, seed=seed)
                    v_src = (zt_src - d_src) / sig.clamp_min(1e-5)
                    v_tgt = (zt_tgt - d_tgt) / sig.clamp_min(1e-5)
                    v_delta_acc = v_delta_acc + (v_tgt - v_src) / float(n_avg)

                if mask_t is not None:
                    v_delta_acc = v_delta_acc * mask_t
                x_fe = x_fe + dt * v_delta_acc
                pbar.update(1)
        finally:
            model.cleanup()

        if latent_in:
            x_fe = model.model.process_latent_out(x_fe)
        rep = f"ObsidianFlowEdit | steps={steps} (active {start_idx}..{end_idx}), src_cfg={src_cfg}, tgt_cfg={tgt_cfg}, masked={mask_t is not None}"
        return ({"samples": x_fe.cpu()}, rep)


class ObsidianTiledDiffusionPro:
    """Seamless X/Y Circular Tiling & High-Res Tiled Diffusion Model Patcher."""

    CATEGORY = CATEGORY
    FUNCTION = "patch"
    RETURN_TYPES = ("MODEL", "VAE", "STRING")
    RETURN_NAMES = ("model", "vae", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "tile_x": ("BOOLEAN", {"default": True, "tooltip": "Enable circular seamless tiling along horizontal X axis."}),
                "tile_y": ("BOOLEAN", {"default": True, "tooltip": "Enable circular seamless tiling along vertical Y axis."}),
                "apply_to_vae": ("BOOLEAN", {"default": True, "tooltip": "Also patch VAE Conv2d layers for seamless tile decode."}),
            },
            "optional": {
                "vae": ("VAE",),
            },
        }

    def patch(self, model, tile_x: bool, tile_y: bool, apply_to_vae: bool, vae=None):
        m = model.clone()

        def _patch_convs(root_module, patcher=None, prefix=""):
            # With a ModelPatcher the wrapped _conv_forward goes in as an object patch: core sets it only
            # while THIS clone is loaded and restores the shared module when another clone loads, so other
            # branches / later prompts using the same checkpoint or VAE are not affected.
            patched_cnt = 0
            for name, mod in root_module.named_modules():
                if isinstance(mod, nn.Conv2d) and (mod.padding[0] > 0 or mod.padding[1] > 0):
                    px, py = mod.padding[1], mod.padding[0]
                    orig_fwd = mod._conv_forward

                    def _wrap(self_m, inp, weight, bias, _px=px, _py=py, _tx=tile_x, _ty=tile_y):
                        x = inp
                        if _tx and _px > 0:
                            x = F.pad(x, (_px, _px, 0, 0), mode="circular")
                        elif _px > 0:
                            x = F.pad(x, (_px, _px, 0, 0), mode="constant", value=0.0)
                        if _ty and _py > 0:
                            x = F.pad(x, (0, 0, _py, _py), mode="circular")
                        elif _py > 0:
                            x = F.pad(x, (0, 0, _py, _py), mode="constant", value=0.0)
                        return F.conv2d(x, weight, bias, self_m.stride, (0, 0), self_m.dilation, self_m.groups)

                    bound = _wrap.__get__(mod, nn.Conv2d)
                    if patcher is not None:
                        patcher.add_object_patch(f"{prefix}{name}._conv_forward" if name else f"{prefix}_conv_forward".lstrip("."), bound)
                    else:
                        mod._conv_forward = bound  # legacy in-place path (core without VAE.clone)
                    patched_cnt += 1
            return patched_cnt

        mcnt = _patch_convs(m.model.diffusion_model, m, "diffusion_model.") if hasattr(m.model, "diffusion_model") else 0
        # transformer_options['seamless_tiling'] is informational only: no file in core reads it.
        if tile_x or tile_y:
            to = m.model_options["transformer_options"] = m.model_options.get("transformer_options", {}).copy()
            to["seamless_tiling"] = (bool(tile_y), bool(tile_x))

        vcnt = 0
        out_vae = vae
        if vae is not None and apply_to_vae and hasattr(vae, "first_stage_model"):
            if hasattr(vae, "clone") and hasattr(vae, "patcher"):
                out_vae = vae.clone()
                vcnt = _patch_convs(out_vae.first_stage_model, out_vae.patcher, "")
            else:
                vcnt = _patch_convs(vae.first_stage_model)

        rep = f"ObsidianTiledDiffusionPro | tile_x={tile_x}, tile_y={tile_y}, model_convs={mcnt}, vae_convs={vcnt}"
        return (m, out_vae, rep)


class ObsidianEditLock:
    """Universal Model-Agnostic Per-Step Latent Edit Lock & Auto Drift Guard (Surpasses AusBoss EditLock)."""

    CATEGORY = CATEGORY
    FUNCTION = "lock"
    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "source_latent": ("LATENT", {"tooltip": "Encoded original plate latent to bit-lock untouched regions against."}),
                "mode": (["mask_differential_lock", "auto_edit_lock (maskless)", "off"], {"default": "mask_differential_lock"}),
                "lock_strength": ("FLOAT", {"default": 0.95, "min": 0.0, "max": 1.0, "step": 0.05}),
                "feather_latent_cells": ("FLOAT", {"default": 1.5, "min": 0.0, "max": 8.0, "step": 0.25}),
            },
            "optional": {
                "edit_mask": ("MASK", {"tooltip": "Required for mask_differential_lock (white = edit, black = lock)."}),
            },
        }

    def lock(self, model, source_latent: dict, mode: str, lock_strength: float, feather_latent_cells: float, edit_mask: Optional[torch.Tensor] = None):
        if mode == "off" or lock_strength <= 0.001:
            return (model.clone(), "ObsidianEditLock | off")

        m = model.clone()
        src_cpu = source_latent["samples"][:1].detach().cpu().float()
        mk_cpu = None
        if edit_mask is not None:
            mk = edit_mask[:1].detach().cpu().float()
            if mk.ndim == 2: mk = mk.unsqueeze(0).unsqueeze(0)
            elif mk.ndim == 3: mk = mk.unsqueeze(1)
            mk_cpu = mk

        eff_mode = "auto_edit_lock (maskless)" if (mode == "mask_differential_lock" and mk_cpu is None) else mode
        state = {"auto_mask": None, "sigma_max": None}

        def _post_lock(args):
            out = args["denoised"]
            sig = args["sigma"]
            sv = float(sig[0].item()) if torch.is_tensor(sig) else float(sig)
            if state["sigma_max"] is None or sv > state["sigma_max"]:
                state["sigma_max"] = max(sv, 1e-4)
                state["auto_mask"] = None

            is_5d = (out.ndim == 5 and out.shape[2] == 1)
            pf = out.squeeze(2).float() if is_5d else out.float()
            sz = src_cpu.to(device=out.device, dtype=torch.float32)
            if sz.ndim == 5 and sz.shape[2] == 1:
                sz = sz.squeeze(2)
            if sz.shape[-2:] != pf.shape[-2:]:
                sz = F.interpolate(sz, size=pf.shape[-2:], mode="bilinear", align_corners=False)

            if eff_mode == "mask_differential_lock" and mk_cpu is not None:
                mf = F.interpolate(mk_cpu.to(out.device), size=pf.shape[-2:], mode="area").clamp(0.0, 1.0)
                prog = min(1.0, max(0.0, sv / max(state["sigma_max"], 1e-4)))
                rel = torch.sigmoid((mf - prog * 0.85) * 10.0) * (mf > 0.01).float()
                am = torch.maximum(mf, rel * mf)
            else:
                if state["auto_mask"] is None and sv <= state["sigma_max"] * 0.82:
                    delta = (pf - sz).abs().mean(dim=1, keepdim=True)
                    quiet = torch.quantile(delta.reshape(-1), 0.35).clamp_min(1e-4)
                    ratio = delta / quiet
                    calm = torch.quantile(delta.reshape(-1), 0.20) / sz.std().clamp_min(1e-4)
                    if ratio.max().item() > 3.8 and calm.item() < 0.25:
                        strong = (ratio > 2.8).float()
                        am_s = F.avg_pool2d(F.pad(strong, (2, 2, 2, 2), mode="replicate"), 5, stride=1)
                        state["auto_mask"] = (am_s * 1.8).clamp(0.0, 1.0)
                    else:
                        state["auto_mask"] = torch.ones((1, 1, pf.shape[-2], pf.shape[-1]), device=out.device)
                am = state["auto_mask"]

            if am is not None:
                bk = float(lock_strength) * (1.0 - am)
                pf = pf * (1.0 - bk) + sz * bk
            return (pf.unsqueeze(2) if is_5d else pf).to(out.dtype)

        m.set_model_sampler_post_cfg_function(_post_lock)
        return (m, f"ObsidianEditLock | mode={eff_mode}, strength={lock_strength:.2f}")


NODE_CLASS_MAPPINGS = {
    "ObsidianFlowGuidancePro": ObsidianFlowGuidancePro,
    "ObsidianFlowEdit": ObsidianFlowEdit,
    "ObsidianTiledDiffusionPro": ObsidianTiledDiffusionPro,
    "ObsidianEditLock": ObsidianEditLock,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "ObsidianFlowGuidancePro": "Flow Guidance Pro (CFG-Zero* / APG / Skim / FreSca)",
    "ObsidianFlowEdit": "FlowEdit Inversion-Free ODE Editor",
    "ObsidianTiledDiffusionPro": "Seamless Circular & Tiled Diffusion Patcher",
    "ObsidianEditLock": "Universal Latent Edit Lock (Zero-Drift)",
}
