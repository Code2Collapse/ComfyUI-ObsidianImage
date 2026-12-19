# Curated Civitai & HuggingFace LoRA Catalog (Built Into `ObsidianLoRAStudio`)

Place downloaded `.safetensors` files anywhere inside `ComfyUI/models/loras/` — **`ObsidianLoRAStudio`** automatically detects them by pattern and applies the calibrated strength.

| Model Family | LoRA Name | Recommended Strength | Source | What It Solves |
|---|---|---|---|---|
| **MiniMax H3 Image** | `H3_Image_Fidelity_E10.safetensors` | `0.60 – 0.70` | Civitai / HF | Sharper photographic pores, fabrics, skin realism & contrast on 6-step edits & T2I |
| **MiniMax H3 Image** | `HighQuality - H3I` | `0.55 – 0.75` | Civitai | High-definition restoration & micro-detail recovery on H3-Image |
| **MiniMax H3 Image** | `minimax_h3_pdmd_2nfe_comfyui.safetensors` | `1.00` | Comfy-Org / HF | Official 2-step ultra-fast distilled schedule (`[1.0, 0.923077, 0.0]`) |
| **Qwen Image 2.1** | `qwen-image-2.1-consistency.safetensors` | `0.45 – 0.55` | Civitai / HF | Prevents camera/horizon/identity drift during local edits & character sheets |
| **Qwen Image 2.1** | `elusarcas-qwen2-1-detailer-v1.safetensors` | `0.50 – 0.65` | Civitai (`elusarcas`) | Restores crisp skin pores, eye clarity, and photographic micro-detail |
| **Qwen Image 2.1** | `Qwen-Image-2.1-Restore` (AusBoss) | `0.60 – 0.75` | HuggingFace / Civitai | Eliminates synthetic grit, fake pores, and over-sharpening on 2K/4K upscales |
| **Qwen Image 2.1** | `character-sheet-qwen-image-2.1-edit-lora-e9.safetensors` | `0.75 – 0.85` | Civitai / HF | Multi-angle character turnarounds (great for generating paired edit training data!) |
| **MOSS / Photoreal** | `Smartphone Snapshot Photo Reality v1.5` | `0.65 – 0.80` | HuggingFace / Reddit | Authentic unretouched handheld camera optics & natural skin imperfections |

### Tip: Training a Locked Production Creature / Prosthetic Paired LoRA
As noted in community VFX research, no public LoRA exists specifically for photorealistic simian/Hanuman facial prosthetics. When a single feature film requires the **exact same creature anatomy across 50+ shots and angles**:
1. Generate 20–40 hero before/after pairs across front, 3/4, profile, and expressions using **`ObsidianH3ImageStudio` + `ObsidianSeamlessPaletteBlend`**.
2. Train a paired **Qwen-Image-Edit** or **MiniMax-H3-Image** LoRA via **AI Toolkit** (`ostris/ai-toolkit`) or **OneTrainer** — learning the exact anatomical delta while preserving actor likeness & scene lighting.
