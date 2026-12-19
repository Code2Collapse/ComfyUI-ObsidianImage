# 3-Stage VFX Seamless Replacement Guide (Beating Closed-Source APIs Locally)

Why do single-shot open-source edits fail while closed APIs blend effortlessly?
Because single-shot edits force a local model to guess **3D placement**, **scene relighting**, and **pixel-level compositing** simultaneously on a downscaled full-frame canvas.

## The Proven 3-Stage ObsidianImage Pipeline

### Stage 1 — High-Density Context Crop (`Obsidian3StageHarmonizePrep`)
1. Connect your full-res plate (`2K–4K`), painted `edit_mask`, and reference image (`ref_image`).
2. Set `target_size = 1280` and `context_scale = 2.6` (keeps eyes, cheeks, key-light, and shadow direction visible in-frame while giving the edited feature **3×–5× more pixel density**).
3. **Rule for `bash_comp_mode`**:
   - **Cross-angle faces/creatures** (e.g., 50° profile reference onto 20° front actor): keep `off (pose-safe clean plate)` so you NEVER twist a sideways 2D photo onto a front-facing jawline — let the DiT synthesize in 3D inside the mask!
   - **Same-angle faces, 3D renders, props, logos, scars**: switch to `bbox_bash_comp` to lock placement before Stage 2 harmonization (`denoise = 0.50–0.65`).

### Stage 2 — Masked Generative Edit & Relighting (`ObsidianH3ImageStudio` / `ObsidianQwen21Studio` / `ObsidianLanPaintSampler`)
- **Best overall for VFX creature/anatomy swaps**: `ObsidianH3ImageStudio` (`official_6step`, `H3_Image_Fidelity_E10 @ 0.65`, `mask_differential_lock = 0.95`, `FreSca = 1.18–1.20`) driven by `ObsidianPromptDirector` (keeps `<Picture 2>` strictly as anatomy/texture only, locks lighting & pose to `<Picture 1>`).
- **Best for Qwen Image 2.1**: `ObsidianQwen21Studio` (`CFG = 1.0`, `er_sde/beta`, 32 steps, `consistency 0.50` + `elusarcas-detailer 0.55`, `differential_strength = 0.85`). **Never feed Canny edges of the old human nose/lips inside the edit zone!**
- **Optional Relight Pass**: Wire the decoded crop through `ObsidianRelightBridge` (`plate_lighting_transfer = 0.45–0.65`, `shadow_color_lock = 0.65`) or feed `iclight_map` into an IC-Light pass if the scene has extreme colored rim lighting.

### Stage 3 — Rust Zero-Border-Bleed Fusion + Look-Dev Finish (`ObsidianSeamlessPaletteBlend` -> `ObsidianLookDevFinish`)
1. Wire `original_plate`, `edited_crop`, `mask_crop`, and `stitch_data` into **`ObsidianSeamlessPaletteBlend`**:
   - **Sub-pixel ECC Affine Registration** cancels VAE/DiT 1–8 px drift (`< 0.12 px` residual).
   - **Outer-Ring-ONLY CIE-Lab Transfer** (`ring_px = 24`) matches exact adjacent skin tone & luminance (never polluted by background!).
   - **Strictly Inward Distance Feather** (`inward_feather_px = 18`) guarantees `mask == 0` stays **100% bit-exact** (`0.00000000` border bleed!).
   - **6-Level Laplacian Pyramid (or Hybrid Poisson+Laplacian)** + **Outer-Ring Sensor Grain** seamlessly merges lighting, pores, and camera noise in **~97 ms** via Rust.
2. Wire into **`ObsidianLookDevFinish`**:
   - **Optical MTF 2D-FFT Lens Match** matches the generated pores' spatial sharpness roll-off to the live-action lens.
   - **Cavity AO + Dual-Lobe Specular + SSS Warmth + Densitometric Shadow-Floor Match** integrates biological depth and cool/warm ambient shadow color so nobody can tell it was generated.
