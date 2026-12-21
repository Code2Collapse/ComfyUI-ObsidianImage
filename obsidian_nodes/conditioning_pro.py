"""Obsidian Conditioning & Attention Pro — NegPiP, NAG (Normalized Attention Guidance), Attention Couple & Prompt Director.

1. ObsidianNegPiP:
   - NegPiP-style inline negatives: parses inline negative weights `(concept:-1.2)` directly in your
     positive prompt, encodes both the positive prompt and extracted negative concepts, and subtracts the
     mean negative embedding direction from the positive embeddings + compiles positive exclusion clauses
     for CFG=1.0 models. Note: this is embedding repulsion, not hako-mikan NegPiP (which negates the token
     contribution inside cross-attention).
2. ObsidianNAG:
   - Normalized Attention Guidance (L1-norm clamped attention guidance) enabling negative prompt control on
     CFG=1.0 distilled models whose blocks call core's attn1_output_patch (SD/SDXL, Flux-family blocks).
     Other architectures (e.g. MiniMax H3 Image, Qwen 2.1, Fibo, Anima) are reported as unsupported and left unchanged.
3. ObsidianAttentionCouple:
   - Mask-driven multi-region conditioning (Attention Couple / Regional Prompter) combining base prompt +
     up to 4 spatial regions cleanly with zero overlap seams.
4. ObsidianPromptDirector:
   - Universal Constrained Prompt Director & Clause-Level Anti-Hijack Enhancer Guard supporting
     MiniMax `<Picture N>`, Qwen `<imageN>`, Flux natural prose, and Fibo 2.0 JSON field locking!
"""
from __future__ import annotations

import inspect
import json
import re
from typing import Optional

import torch
import torch.nn.functional as F

import node_helpers

CATEGORY = "🐺 C2C/Obsidian Image/Conditioning & Attention"

_NEG_TOKEN_RE = re.compile(r"\(([^():]+):\s*(-\d+(?:\.\d+)?)\)")


class ObsidianNegPiP:
    """NegPiP-style inline `(concept:-1.2)` negatives via embedding repulsion (not hako-mikan's cross-attention NegPiP)."""

    CATEGORY = CATEGORY
    FUNCTION = "encode"
    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "STRING", "STRING")
    RETURN_NAMES = ("positive", "extracted_negative", "clean_positive_prompt", "extracted_negative_prompt")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "prompt": ("STRING", {"multiline": True, "dynamicPrompts": True,
                                      "default": "cinematic portrait, sharp pores, (plastic skin:-1.3), (blurry:-1.1)"}),
                "repulsion_strength": ("FLOAT", {"default": 0.45, "min": 0.0, "max": 2.0, "step": 0.05,
                                                 "tooltip": "Orthogonal embedding repulsion subtracted from positive cond embeddings."}),
                "cfg1_positive_fallback": ("BOOLEAN", {"default": True,
                                                       "tooltip": "Appends explicit 'completely free of ...' clauses so CFG=1.0 distilled models also obey negative tokens."}),
            },
        }

    def encode(self, clip, prompt: str, repulsion_strength: float, cfg1_positive_fallback: bool):
        neg_items = []
        weights = []

        def _collect(m):
            concept = m.group(1).strip()
            w = abs(float(m.group(2)))
            if concept:
                neg_items.append(concept)
                weights.append(w)
            return ""

        clean_pos = _NEG_TOKEN_RE.sub(_collect, prompt or "")
        clean_pos = re.sub(r",\s*,+", ",", clean_pos)
        clean_pos = re.sub(r"\s{2,}", " ", clean_pos).strip(" ,")
        neg_prompt = ", ".join(neg_items)

        pos_for_enc = clean_pos
        if cfg1_positive_fallback and neg_items:
            pos_for_enc = f"{clean_pos}. Strictly free of {', '.join(neg_items)}."

        pos_cond = clip.encode_from_tokens_scheduled(clip.tokenize(pos_for_enc))
        neg_cond = clip.encode_from_tokens_scheduled(clip.tokenize(neg_prompt)) if neg_items else clip.encode_from_tokens_scheduled(clip.tokenize(""))

        # Apply orthogonal embedding repulsion on matched sequence shapes
        if neg_items and repulsion_strength > 1e-4:
            avg_w = float(sum(weights) / max(1, len(weights)))
            scale = float(repulsion_strength) * min(2.0, avg_w)
            out_pos = []
            for idx, (p_emb, p_meta) in enumerate(pos_cond):
                n_emb = neg_cond[min(idx, len(neg_cond) - 1)][0]
                pe = p_emb.clone()
                if pe.ndim == 3 and n_emb.ndim == 3 and pe.shape[-1] == n_emb.shape[-1]:
                    # Compute mean negative direction vector across tokens & project orthogonally
                    n_dir = n_emb.float().mean(dim=1, keepdim=True)
                    n_unit = F.normalize(n_dir, dim=-1, eps=1e-6)
                    proj = (pe.float() * n_unit).sum(dim=-1, keepdim=True) * n_unit
                    # Subtract parallel projection onto forbidden concept direction while preserving norm
                    pe_norm = pe.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    pe_mod = pe.float() - proj * scale
                    pe_mod = F.normalize(pe_mod, dim=-1, eps=1e-6) * pe_norm
                    pe = pe_mod.to(p_emb.dtype)
                out_pos.append([pe, dict(p_meta)])
            pos_cond = out_pos

        return (pos_cond, neg_cond, pos_for_enc, neg_prompt)


_ATTN1_SUPPORT_CACHE: dict = {}


def _model_calls_attn1_output_patch(model_patcher) -> bool:
    """True if some block class of the diffusion model reads ``attn1_output_patch`` (SD/SDXL
    BasicTransformerBlock, Flux Double/SingleStreamBlock, Krea2 ...). Unknown -> True (keep old behaviour)."""
    try:
        dm = model_patcher.get_model_object("diffusion_model")
    except Exception:
        return True
    seen_any = False
    for cls in {type(mod) for mod in dm.modules()}:
        if cls not in _ATTN1_SUPPORT_CACHE:
            hit_cls = False
            try:
                # check the class and its bases (a subclass may inherit the forward that calls the patch)
                for c in cls.__mro__:
                    if c is object or c.__module__.startswith("torch."):
                        continue
                    if "attn1_output_patch" in inspect.getsource(c):
                        hit_cls = True
                        break
                _ATTN1_SUPPORT_CACHE[cls] = hit_cls
            except (OSError, TypeError):
                _ATTN1_SUPPORT_CACHE[cls] = None
        hit = _ATTN1_SUPPORT_CACHE[cls]
        if hit is None:
            return True
        seen_any = True
        if hit:
            return True
    return not seen_any


class ObsidianNAG:
    """Normalized Attention Guidance (NAG) — Negative Prompt Control for CFG=1.0 Distilled Models."""

    CATEGORY = CATEGORY
    FUNCTION = "patch"
    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "nag_scale": ("FLOAT", {"default": 4.5, "min": 1.0, "max": 25.0, "step": 0.25,
                                        "tooltip": "Extrapolation strength away from negative attention (3.0-6.0 recommended)."}),
                "nag_alpha": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.05,
                                        "tooltip": "Blend weight of normalized guided attention into positive attention."}),
                "nag_tau": ("FLOAT", {"default": 1.8, "min": 1.0, "max": 8.0, "step": 0.1,
                                      "tooltip": "L1-norm ceiling ratio preventing attention blow-up / fried artifacts."}),
                "start_percent": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "end_percent": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 1.0, "step": 0.05}),
            },
        }

    def patch(self, model, nag_scale: float, nag_alpha: float, nag_tau: float, start_percent: float, end_percent: float):
        m = model.clone()
        if not _model_calls_attn1_output_patch(m):
            # NAG hooks attn1_output_patch; this architecture never calls it, so the patch would do nothing
            # while disable_model_cfg1_optimization() still doubled every step. Leave the model unchanged.
            return (m, f"ObsidianNAG | unsupported on {type(m.model).__name__} (no attn1_output_patch hook): model unchanged")
        ms = m.get_model_object("model_sampling")
        sig_start = float(ms.percent_to_sigma(start_percent))
        sig_end = float(ms.percent_to_sigma(end_percent))

        # PORTED FROM: ComfyUI core comfy_extras/nodes_nag.py (nag_attention_output_patch), GPL-3.0,
        # Copyright comfyanonymous and ComfyUI contributors. Changes: sigma gate enabled. See NOTICE.md.
        def _nag_attn1_patch(out, extra_options):
            cond_or_uncond = extra_options.get("cond_or_uncond", None)
            if not cond_or_uncond or not (1 in cond_or_uncond and 0 in cond_or_uncond):
                return out
            sigmas = extra_options.get("sigmas", None)
            if sigmas is not None and len(sigmas) > 0:
                sv = float(sigmas[0].item())
                if sv > sig_start + 1e-5 or sv < sig_end - 1e-5:
                    return out

            img_slice = extra_options.get("img_slice", None)
            work = out[:, img_slice[0]:img_slice[1]] if img_slice is not None else out
            half = work.shape[0] // len(cond_or_uncond)
            i_pos = cond_or_uncond.index(0)
            i_neg = cond_or_uncond.index(1)
            z_pos = work[half * i_pos:half * (i_pos + 1)]
            z_neg = work[half * i_neg:half * (i_neg + 1)]

            guided = z_pos * float(nag_scale) - z_neg * (float(nag_scale) - 1.0)
            eps = 1e-6
            n_pos = torch.norm(z_pos.float(), p=1, dim=-1, keepdim=True).clamp_min(eps)
            n_g = torch.norm(guided.float(), p=1, dim=-1, keepdim=True).clamp_min(eps)
            ratio = n_g / n_pos
            scale = (torch.minimum(ratio, torch.full_like(ratio, float(nag_tau))) / ratio).to(guided.dtype)
            z_fin = guided * scale * float(nag_alpha) + z_pos * (1.0 - float(nag_alpha))

            if img_slice is not None:
                res = out.clone()
                res[half * i_pos:half * (i_pos + 1), img_slice[0]:img_slice[1]] = z_fin
                res[half * i_neg:half * (i_neg + 1), img_slice[0]:img_slice[1]] = z_fin
                return res
            res = out.clone()
            res[half * i_pos:half * (i_pos + 1)] = z_fin
            return res

        m.set_model_attn1_output_patch(_nag_attn1_patch)
        m.disable_model_cfg1_optimization()
        rep = f"ObsidianNAG | scale={nag_scale:.2f}, alpha={nag_alpha:.2f}, tau={nag_tau:.2f} [{start_percent:.0%}-{end_percent:.0%}]"
        return (m, rep)


class ObsidianAttentionCouple:
    """Multi-Region Mask Conditioning (Attention Couple / Regional Prompter)."""

    CATEGORY = CATEGORY
    FUNCTION = "couple"
    RETURN_TYPES = ("CONDITIONING", "STRING")
    RETURN_NAMES = ("coupled_conditioning", "report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base_conditioning": ("CONDITIONING",),
                "base_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
            },
            "optional": {
                "region_1_cond": ("CONDITIONING",),
                "region_1_mask": ("MASK",),
                "region_1_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "region_2_cond": ("CONDITIONING",),
                "region_2_mask": ("MASK",),
                "region_2_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "region_3_cond": ("CONDITIONING",),
                "region_3_mask": ("MASK",),
                "region_3_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "region_4_cond": ("CONDITIONING",),
                "region_4_mask": ("MASK",),
                "region_4_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
            },
        }

    def couple(
        self,
        base_conditioning,
        base_strength: float,
        region_1_cond=None, region_1_mask=None, region_1_strength: float = 1.0,
        region_2_cond=None, region_2_mask=None, region_2_strength: float = 1.0,
        region_3_cond=None, region_3_mask=None, region_3_strength: float = 1.0,
        region_4_cond=None, region_4_mask=None, region_4_strength: float = 1.0,
    ):
        out = node_helpers.conditioning_set_values(base_conditioning, {"strength": float(base_strength)})
        active = 0
        for idx, (rc, rm, rs) in enumerate([
            (region_1_cond, region_1_mask, region_1_strength),
            (region_2_cond, region_2_mask, region_2_strength),
            (region_3_cond, region_3_mask, region_3_strength),
            (region_4_cond, region_4_mask, region_4_strength),
        ], 1):
            if rc is not None and rm is not None and rs > 0.001:
                m = rm.float()
                if m.ndim == 2:
                    m = m.unsqueeze(0)
                reg = node_helpers.conditioning_set_values(rc, {
                    "mask": m.clamp(0.0, 1.0),
                    "set_area_to_bounds": False,
                    "mask_strength": float(rs),
                })
                out = out + reg
                active += 1
        return (out, f"ObsidianAttentionCouple | base={base_strength:.2f}, active_regions={active}")


_HALLUC_LIGHT_RE = re.compile(
    r"\b(golden\s+hour|warm\s+sunlight|sunlight|sunset|neon\s+rim|neon[- ]lit|teal\s+and\s+orange|bokeh\s+lights|studio\s+softbox|god\s+rays|lens\s+flare)\b",
    re.IGNORECASE,
)
_HALLUC_CAM_RE = re.compile(
    r"\b(low[- ]angle|high[- ]angle|dutch\s+angle|fisheye|side\s+profile|bird'?s[- ]eye|extreme\s+close[- ]up|full[- ]body)\b",
    re.IGNORECASE,
)


class ObsidianPromptDirector:
    """Universal Constrained Prompt Director & Anti-Hijack Enhancer Guard (H3 / Qwen / Flux / Fibo JSON)."""

    CATEGORY = CATEGORY
    FUNCTION = "direct"
    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("final_prompt", "enhancer_system_prompt", "audit_report")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_grammar": ([
                    "MiniMax H3 Image (<Picture 1> / <Picture 2>)",
                    "Qwen Image 2.1 (<image1> / <image2>)",
                    "Flux 3 Klein / Natural Cinema Prose",
                    "Fibo 2.0 Structured JSON Field-Lock",
                ], {"default": "MiniMax H3 Image (<Picture 1> / <Picture 2>)"}),
                "user_instruction": ("STRING", {"multiline": True, "default": ""}),
                "edit_zone": ("STRING", {"default": ""}),
                "do_not_change_or_avoid": ("STRING", {"multiline": True, "default": "teeth, plastic skin, lighting shift, seam"}),
                "lock_lighting_and_color": ("BOOLEAN", {"default": True}),
                "lock_pose_and_camera": ("BOOLEAN", {"default": True}),
                "lock_identity_outside_mask": ("BOOLEAN", {"default": True}),
                "vfx_lookdev_detail": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "external_enhanced_prompt": ("STRING", {"forceInput": True, "multiline": True}),
                "fibo_base_json": ("STRING", {"multiline": True, "default": "",
                                              "tooltip": "For Fibo 2.0 JSON Field-Lock: base VGL/JSON caption whose untouched keys remain strictly locked."}),
            },
        }

    def direct(
        self,
        model_grammar: str,
        user_instruction: str,
        edit_zone: str,
        do_not_change_or_avoid: str,
        lock_lighting_and_color: bool,
        lock_pose_and_camera: bool,
        lock_identity_outside_mask: bool,
        vfx_lookdev_detail: bool,
        external_enhanced_prompt: str = "",
        fibo_base_json: str = "",
    ):
        raw = (user_instruction or "").strip()
        notes = []

        # Fibo 2.0 Surgical JSON Field-Lock Mode
        if model_grammar.startswith("Fibo 2.0"):
            base = {}
            if fibo_base_json.strip():
                try:
                    base = json.loads(fibo_base_json)
                except Exception:
                    notes.append("fibo_base_json invalid JSON; built fresh schema")
            base.setdefault("lighting", "Strictly preserved from input plate" if lock_lighting_and_color else "natural cinematic")
            base.setdefault("camera", "Strictly locked to input plate focal length, angle, and DoF" if lock_pose_and_camera else "50mm cinema lens")
            base["edit_target_zone"] = edit_zone or "specified subject region"
            base["edit_instruction"] = raw
            if do_not_change_or_avoid.strip():
                base["strict_exclusions"] = [x.strip() for x in do_not_change_or_avoid.split(",") if x.strip()]
            if vfx_lookdev_detail:
                base["surface_lookdev"] = "8K photographic micro-pores, cavity occlusion, natural SSS, optical MTF & film grain match"
            final_p = json.dumps(base, indent=2)
            sys_p = "Update ONLY 'edit_instruction' and 'edit_target_zone' in the JSON. NEVER modify 'lighting', 'camera', or untouched keys."
            return (final_p, sys_p, "Fibo 2.0 JSON Field-Lock active | " + "; ".join(notes))

        p1, p2 = ("<Picture 1>", "<Picture 2>") if model_grammar.startswith("MiniMax") else (
            ("<image1>", "<image2>") if model_grammar.startswith("Qwen") else ("Image 1", "Image 2")
        )
        raw = re.sub(r"<\s*(?:image|picture)\s*1\s*>", p1, raw, flags=re.IGNORECASE)
        raw = re.sub(r"<\s*(?:image|picture)\s*2\s*>", p2, raw, flags=re.IGNORECASE)

        ext = (external_enhanced_prompt or "").strip()
        if ext:
            clauses = re.split(r"(?<=[.!?;])\s+", ext)
            kept = []
            for cl in clauses:
                if lock_lighting_and_color and _HALLUC_LIGHT_RE.search(cl) and not _HALLUC_LIGHT_RE.search(raw):
                    notes.append("dropped hallucinated lighting clause")
                    continue
                if lock_pose_and_camera and _HALLUC_CAM_RE.search(cl) and not _HALLUC_CAM_RE.search(raw):
                    notes.append("dropped hallucinated camera/pose clause")
                    continue
                kept.append(cl)
            ext = " ".join(kept).strip()

        parts = [f"Edit {p1}" + (f" strictly inside the {edit_zone}" if edit_zone.strip() else "") + f": {raw}"]
        if ext:
            parts.append("Detail spec: " + ext)
        if vfx_lookdev_detail:
            parts.append("Hero VFX micro-detail: visible epidermal pores, crisp wrinkle grain, deep cavity occlusion, realistic SSS, matched lens MTF and film grain.")
        if do_not_change_or_avoid.strip():
            parts.append("Strictly free of: " + do_not_change_or_avoid.strip() + ".")
        if lock_lighting_and_color:
            parts.append(f"Take 100% of lighting direction, shadow color, exposure, white balance, and grade exclusively from {p1}.")
        if lock_pose_and_camera:
            parts.append(f"Preserve {p1}'s exact 3D head pose, yaw, camera perspective, and framing with zero shift.")
        if lock_identity_outside_mask:
            parts.append(f"Keep eyes, gaze, brows, background, wardrobe, and every pixel outside the edit zone identical to {p1}.")

        sys_p = (
            f"Expand ONLY the physical geometry and surface micro-texture inside the edit zone for {model_grammar}. "
            f"Refer to the plate as {p1} and reference as {p2}. NEVER invent lighting, camera angles, or style changes."
        )
        return (" ".join(parts), sys_p, f"ObsidianPromptDirector [{model_grammar}] | " + ("; ".join(notes) if notes else "clean"))


NODE_CLASS_MAPPINGS = {
    "ObsidianNegPiP": ObsidianNegPiP,
    "ObsidianNAG": ObsidianNAG,
    "ObsidianAttentionCouple": ObsidianAttentionCouple,
    "ObsidianPromptDirector": ObsidianPromptDirector,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "ObsidianNegPiP": "NegPiP Inline Negative Prompt Control",
    "ObsidianNAG": "NAG Normalized Attention Guidance (CFG=1 Negative)",
    "ObsidianAttentionCouple": "Attention Couple Regional Prompter",
    "ObsidianPromptDirector": "Universal Prompt Director & Enhancer Guard",
}
