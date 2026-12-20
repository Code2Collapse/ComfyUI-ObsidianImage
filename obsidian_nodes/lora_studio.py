"""Obsidian Civitai & HuggingFace LoRA Studio — Curated Open-Source Quality/Layout/Restore Catalog & Stacker.

Solves two real production gaps:
1. Clean 4-slot Power LoRA Stacker with individual enable switches & strengths (works on H3-Image, Qwen 2.1,
   Flux 3 Klein, Fibo 2, MOSS, SDXL, SD3.5).
2. Built-in Curated Civitai + HuggingFace LoRA Preset Catalog (with exact recommended strengths, trigger notes,
   auto-matching against your local `loras/` directory; missing presets are listed with their source to download manually).
"""
from __future__ import annotations

import os
from typing import Optional

import comfy.sd
import comfy.utils
import folder_paths

CATEGORY = "🐺 C2C/Obsidian Image/LoRA & Catalog"

# Curated open-source quality / layout / restoration LoRAs from Civitai & HuggingFace
CURATED_LORA_PRESETS = {
    "None (Use Manual Slots Below)": [],
    "MiniMax H3 Image · Hero Photoreal Fidelity (H3_Image_Fidelity_E10 @ 0.65)": [
        {
            "patterns": ["H3_Image_Fidelity_E10", "HighQuality-H3I", "HighQuality_H3I"],
            "strength": 0.65,
            "source": "Civitai / HF — MiniMax H3 Image high-definition photographic fidelity & texture restoration",
        },
    ],
    "MiniMax H3 Image · Fast 2-Step pDMD + Fidelity Stack": [
        {
            "patterns": ["minimax_h3_pdmd_2nfe"],
            "strength": 1.0,
            "source": "Comfy-Org / MiniMax — Official 2-NFE distilled speed LoRA (pair with [1.0, 0.923077, 0.0])",
        },
        {
            "patterns": ["H3_Image_Fidelity_E10"],
            "strength": 0.50,
            "source": "Civitai / HF — Fidelity detail boost",
        },
    ],
    "Qwen Image 2.1 · Hero Edit Stack (Consistency 0.50 + Elusarcas Detailer 0.55)": [
        {
            "patterns": ["qwen-image-2.1-consistency", "qwen_image_2.1_consistency"],
            "strength": 0.50,
            "source": "Civitai / HF — Locks framing, horizon & identity across local edits",
        },
        {
            "patterns": ["elusarcas-qwen2-1-detailer", "qwen2-1-detailer"],
            "strength": 0.55,
            "source": "Civitai (elusarcas) — Photo restoration & micro-detail pore/texture enhancer",
        },
    ],
    "Qwen Image 2.1 · Anti-Grit Clean Restore (AusBoss Restore + Consistency)": [
        {
            "patterns": ["qwen-image-2.1-restore", "qwen_image_2.1_restore", "Restore"],
            "strength": 0.65,
            "source": "HuggingFace / Civitai (AusBoss) — Removes synthetic over-sharpening & pixel drift on upscales",
        },
        {
            "patterns": ["qwen-image-2.1-consistency"],
            "strength": 0.50,
            "source": "Civitai / HF — Layout & identity lock",
        },
    ],
    "Qwen Image 2.1 · Character Turnaround / Sheet (Character-Sheet E9)": [
        {
            "patterns": ["character-sheet-qwen-image-2.1"],
            "strength": 0.80,
            "source": "Civitai / HF — Multi-angle character reference consistency",
        },
    ],
    "MOSS / General Photoreal · Smartphone Snapshot Photo Reality v1.5": [
        {
            "patterns": ["smartphone_snapshot", "photo_reality", "Smartphone-Snapshot"],
            "strength": 0.70,
            "source": "Reddit / HuggingFace — Authentic handheld smartphone camera skin & optics realism",
        },
    ],
}


def _find_local_lora(patterns: list[str], available: list[str]) -> Optional[str]:
    for pat in patterns:
        pl = pat.lower()
        for fn in available:
            if pl in fn.lower():
                return fn
    return None


def _apply_lora_model_only(model, lora_rel_path: str, strength: float):
    if not lora_rel_path or lora_rel_path == "None" or abs(float(strength)) < 1e-4:
        return model, None
    full = folder_paths.get_full_path("loras", lora_rel_path)
    if not full or not os.path.isfile(full):
        return model, f"missing:{lora_rel_path}"
    lora = comfy.utils.load_torch_file(full, safe_load=True)
    m_out, _ = comfy.sd.load_lora_for_models(model, None, lora, float(strength), 0.0)
    # A LoRA trained for another base model maps to zero keys of this one: report it, don't claim 'loaded'.
    def _n_patches(mp):
        return sum(len(v) for v in getattr(mp, "patches", {}).values())
    if _n_patches(m_out) <= _n_patches(model):
        return model, f"skipped:{os.path.basename(lora_rel_path)} (0 keys match this model, wrong base model?)"
    return m_out, f"loaded:{os.path.basename(lora_rel_path)}@{strength:.2f}"


class ObsidianLoRAStudio:
    """Curated Civitai/HF LoRA Preset Registry + 4-Slot Power LoRA Stacker."""

    CATEGORY = CATEGORY
    FUNCTION = "apply"
    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "lora_report")

    @classmethod
    def INPUT_TYPES(cls):
        loras = ["None"] + sorted(folder_paths.get_filename_list("loras"))
        return {
            "required": {
                "model": ("MODEL",),
                "curated_preset": (list(CURATED_LORA_PRESETS.keys()), {
                    "default": "None (Use Manual Slots Below)",
                    "tooltip": "Auto-locates & applies proven Civitai/HuggingFace quality, consistency, and detail LoRAs from your local loras/ folder.",
                }),
                "preset_strength_mult": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "lora_1": (loras, {"default": "None"}),
                "strength_1": ("FLOAT", {"default": 0.65, "min": -2.0, "max": 2.0, "step": 0.05}),
                "lora_2": (loras, {"default": "None"}),
                "strength_2": ("FLOAT", {"default": 0.55, "min": -2.0, "max": 2.0, "step": 0.05}),
                "lora_3": (loras, {"default": "None"}),
                "strength_3": ("FLOAT", {"default": 0.50, "min": -2.0, "max": 2.0, "step": 0.05}),
                "lora_4": (loras, {"default": "None"}),
                "strength_4": ("FLOAT", {"default": 0.50, "min": -2.0, "max": 2.0, "step": 0.05}),
            },
        }

    def apply(
        self,
        model,
        curated_preset: str,
        preset_strength_mult: float,
        lora_1: str, strength_1: float,
        lora_2: str, strength_2: float,
        lora_3: str, strength_3: float,
        lora_4: str, strength_4: float,
    ):
        avail = folder_paths.get_filename_list("loras")
        cur_model = model
        logs = []

        # 1. Apply curated Civitai/HF preset entries
        for entry in CURATED_LORA_PRESETS.get(curated_preset, []):
            found = _find_local_lora(entry["patterns"], avail)
            if found:
                eff_s = float(entry["strength"]) * float(preset_strength_mult)
                cur_model, st = _apply_lora_model_only(cur_model, found, eff_s)
                logs.append(f"[Preset] {st}")
            else:
                logs.append(f"[Preset MISSING — download from {entry['source']}] expected pattern: {entry['patterns'][0]}")

        # 2. Apply manual slots
        for idx, (ln, ls) in enumerate([(lora_1, strength_1), (lora_2, strength_2), (lora_3, strength_3), (lora_4, strength_4)], 1):
            if ln and ln != "None" and abs(float(ls)) > 1e-4:
                cur_model, st = _apply_lora_model_only(cur_model, ln, ls)
                logs.append(f"[Slot {idx}] {st}")

        report = "ObsidianLoRAStudio | " + (" | ".join(logs) if logs else "no LoRAs active")
        return (cur_model, report)


NODE_CLASS_MAPPINGS = {
    "ObsidianLoRAStudio": ObsidianLoRAStudio,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "ObsidianLoRAStudio": "Civitai/HF Curated LoRA Studio & Stacker",
}
