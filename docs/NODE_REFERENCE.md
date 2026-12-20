# ComfyUI-ObsidianImage — Complete Node Reference (27 Nodes)

All nodes appear under **`🐺 C2C / Obsidian Image`**.

---

## 1. Seamless Fusion (`🐺 C2C/Obsidian Image/Seamless Fusion`)

| Node | Display Name | What It Does | Key Parameters |
|---|---|---|---|
| `ObsidianSeamlessPaletteBlend` | Seamless Palette & Gradient Fusion (Rust) | Zero-border-bleed 32-bit float fusion: strictly inward EDT feather (`mask==0` bit-exact), outer-ring-only CIE-Lab color/luminance transfer, 6-level Laplacian / Poisson / Hybrid frequency blend, ECC affine drift cancel, outer-ring sensor grain. | `blend_engine`, `ring_px=24`, `inward_feather_px=18`, `color_match_strength=0.85`, `grain_match_strength=0.85`, `ecc_register=True` |
| `Obsidian3StageHarmonizePrep` | 3-Stage VFX Harmonize & Bash-Comp Prep | Stage 1 tight context crop (`2.0–3.0×` mask area so the model sees key-light, cheeks, and shadows), reference auto-crop, and optional bbox bash-comp for same-angle/prop Stage 2 harmonization. | `target_size=1280`, `context_scale=2.6`, `bash_comp_mode` |
| `ObsidianRelightBridge` | Relight & IC-Light Illumination Bridge | Stage 2 spatial low-frequency key-light & shadow transfer from `plate_reference`, deep shadow color-temperature lock, and directional IC-Light RGB light-map generator. | `plate_lighting_transfer=0.55`, `shadow_color_lock=0.65`, `key_light_azimuth_deg` |

---

## 2. Inpainting Pro (`🐺 C2C/Obsidian Image/Inpainting Pro`)

| Node | Display Name | What It Does | Key Parameters |
|---|---|---|---|
| `ObsidianLanPaintSampler` | LanPaint Bidirectional Inpaint Sampler | Training-free bidirectional Langevin thinking-step inpainting sampler compatible with ANY base model (H3, Qwen 2.1, Flux, Fibo, SD3.5, SDXL). | `thinking_steps=3`, `step_size=0.25`, `friction=0.65`, `chatter_damp=0.35` |
| `ObsidianDifferentialInpaint` | Differential Diffusion Inpaint (Inward Soft) | Strictly inward Euclidean soft-gradient mask + Differential Diffusion (`arXiv:2306.00950`) patcher + masked latent builder. | `differential_strength=0.90`, `inward_feather_px=24`, `mask_gamma=1.0` |
| `ObsidianForbiddenFaceDetailer` | Forbidden-Vision Face/Feature Detailer Prep | Auto-detects face / lower-face / nose+mouth / eyes or custom mask region, outputs high-density crop + mask + `stitch_data` for zero-seam Rust re-stitching. | `target_feature`, `crop_size=1024`, `context_scale=2.2` |

---

## 3. Conditioning & Attention (`🐺 C2C/Obsidian Image/Conditioning & Attention`)

| Node | Display Name | What It Does | Key Parameters |
|---|---|---|---|
| `ObsidianNegPiP` | NegPiP Inline Negative Prompt Control | Parses inline `(concept:-1.2)` negative weights directly inside your positive prompt; subtracts orthogonal negative embedding direction + emits CFG=1.0 positive exclusion clauses. | `repulsion_strength=0.45`, `cfg1_positive_fallback=True` |
| `ObsidianNAG` | NAG Normalized Attention Guidance | Negative-prompt repulsion on `CFG=1.0` distilled models via L1-norm clamped attention guidance. Works only on models whose blocks call core `attn1_output_patch` (SD/SDXL, Flux-family); on others (e.g. H3 Image, Qwen 2.1, Fibo, Anima) it reports "unsupported" and leaves the model unchanged. | `nag_scale=4.5`, `nag_alpha=0.35`, `nag_tau=1.8` |
| `ObsidianAttentionCouple` | Attention Couple Regional Prompter | Multi-region mask conditioning combining base prompt + up to 4 independent spatial regions cleanly. | `base_strength=1.0`, `region_1..4_mask` |
| `ObsidianPromptDirector` | Universal Prompt Director & Enhancer Guard | Compiles obedient grammar for H3 `<Picture N>`, Qwen `<imageN>`, Flux prose, and Fibo 2.0 JSON Field-Lock; drops hallucinated lighting/camera clauses from LLM enhancers. | `model_grammar`, `lock_lighting_and_color`, `lock_pose_and_camera` |

---

## 4. Diffusion & Guidance (`🐺 C2C/Obsidian Image/Diffusion & Guidance`)

| Node | Display Name | What It Does | Key Parameters |
|---|---|---|---|
| `ObsidianFlowGuidancePro` | Flow Guidance Pro (CFG-Zero* / APG / Skim / FreSca) | Unified guidance suite with calibrated presets for Distilled `CFG=1.0`, Non-Distilled Flow-DiTs (`CFG 3.5 + Zero* + APG + Shift`), and High-CFG Anti-Burn (`Skimmed CFG`). | `preset`, `dynamic_shift_mp`, `fresca_scale_high` |
| `ObsidianFlowEdit` | FlowEdit Inversion-Free ODE Editor | Direct source→target ODE velocity delta editing (`arXiv:2412.08629`) preserving 100% of original pose/layout without noisy inversion. | `steps=28`, `n_max=24`, `src_cfg=1.5`, `tgt_cfg=4.5`, `edit_mask` |
| `ObsidianTiledDiffusionPro` | Seamless Circular & Tiled Diffusion Patcher | Circular X/Y Conv2d wrapping on model + VAE plus native DiT `seamless_tiling` option for 4K–16K seamless PBR textures. | `tile_x`, `tile_y`, `apply_to_vae` |
| `ObsidianEditLock` | Universal Latent Edit Lock (Zero-Drift) | Model-agnostic per-step Latent Edit Lock supporting both explicit `mask_differential_lock` and maskless `auto_edit_lock`. | `mode`, `lock_strength=0.95` |

---

## 5. Texture, Detail & Look-Dev (`🐺 C2C/Obsidian Image/Texture & Look-Dev`)

| Node | Display Name | What It Does | Key Parameters |
|---|---|---|---|
| `ObsidianDetailDaemon` | Detail Daemon Lying-Sigma Sampler | Smooth bell-curve sigma adjustment injecting crisp pores, fabric weave, and hair detail without plastic skin or HDR burn. | `base_sampler`, `detail_amount=0.14`, `start=0.20`, `end=0.85` |
| `ObsidianFrequencySeparation` | Frequency Separation Pro (Rust 32-bit) | Splits Low-Freq Lighting/Color from High-Freq Pores/Wrinkles in Rust; supports boosting high-freq or transferring lighting/texture from a second image. | `radius_px=12`, `high_freq_gain=1.0`, `transfer_mode` |
| `ObsidianSeamlessTexturePrep` | Make-Seamless PBR Texture & Maps Studio | Removes uneven lighting gradients, cross-fades wrapped tile edges, and derives 32-bit Normal, Roughness, and Cavity/AO maps. | `delight_strength=0.65`, `seamless_blend_pct=0.20`, `normal_strength=2.5` |
| `ObsidianLookDevFinish` | VFX 3D/Look-Dev Creature Finish (Rust) | Optical MTF radial 2D-FFT lens sharpness match, Micro-Cavity AO, Dual-Lobe Specular Curvature, SSS shadow-edge warmth, Shadow-Floor tint lock & Edge Light-Wrap. | `mtf_lens_match=0.55`, `cavity_ao=0.22`, `sss_strength=0.14`, `shadow_floor_match=0.70` |

---

## 6. VAE Pro & LoRA Catalog (`VAE Pro` / `LoRA & Catalog`)

- **`ObsidianVAEDecodePro`**: Auto/manual tiled VAE decode + Wavelet / AdaIN / CIE-Lab ColorFix + VAE softness MTF recovery.
- **`ObsidianVAEEncodePro`**: Tiled encode + On-Manifold Structural Relaxation (`structure_relaxation`) without noise-weave artifacts.
- **`ObsidianLoRAStudio`**: Curated Civitai & HuggingFace LoRA Preset Registry + 4 manual stack slots.

---

## 7. All-in-One Per-Model Studios (`Model Studios (All-in-One)`)

- **`ObsidianH3ImageStudio`**: MiniMax H3 Image (T2I Virtual Grounding + Multi-Ref I2I + Official 6/8/2-step + DiT Text Boost + On-Manifold Structure Lock + Masked Edit Lock + FreSca).
- **`ObsidianQwen21Studio`**: Qwen Image 2.1 (`CFG=1.0`) & Qwen-Edit-2509 (`CFG=3.5 + Zero* + APG`) + Differential Inpaint + Camera View Control.
- **`ObsidianFluxKleinStudio`**: Flux 2/3 Klein (Multi-Ref Latent Weighting + Text-vs-Ref Attention Balance + Distilled/Base presets).
- **`ObsidianFibo2Studio`**: Fibo 2.0 Surgical JSON/VGL Field-Lock Studio (Dev 30-step & Edit Turbo 4-step).
- **`ObsidianAnimaStudio`**: Anima 2.0 Regional Canvas Prompter + Character Ref + NAG.
- **`ObsidianUniversalImageStudio`**: Ideogram 4.6, Kromoss, MOSS, Flux.1, SD3.5, SDXL auto-calibrated recipes.
