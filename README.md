# 🐺 ComfyUI-ObsidianImage

**All-in-One Rust-Accelerated Image Model Studio, Seamless Zero-Border-Bleed Fusion, Inpainting, Conditioning, Texture & Guidance Suite for ComfyUI.**

Built by **Code2Collapse** to close the gap between open-source local image models and closed-source APIs — combining a multi-threaded **32-bit float Rust (`PyO3` + `rayon`)** pixel engine (`obsidian_image_rs`) with dedicated flagship studios for **MiniMax H3 Image, Qwen Image 2.1, Flux 2/3 Klein, Fibo 2.0, Anima 2.0, Ideogram 4.6, Kromoss, MOSS, SD3.5, and SDXL**.

---

> **Recent changes**
>
> - 2026-12-21: FlowEdit runs again (bad core import removed, model latent space, progress bar); LanPaint Langevin steps now actually run and use flow-model noise; NAG reports "unsupported" and leaves the model unchanged on models without the attention hook; Tiled Diffusion no longer changes the shared checkpoint/VAE; LookDev warns when Rust-only controls are ignored; CFG=1 FreSca gate on SD/SDXL now at 20 % of the schedule (changes SD/SDXL output at CFG=1; flow models unchanged). Repo licensed GPL-3.0-only with NOTICE.md crediting ported ComfyUI core code.

---

## ⚡ Why ObsidianImage Exists

1. **Zero-Border-Bleed "Qwen Fusion" in Rust (outside-mask diff `0.0` measured on the Python backend; Rust timing not yet benchmarked)**:
   - **Strictly Inward Euclidean Distance-Transform Feather**: every pixel where `mask == 0` stays **100% bit-for-bit identical** to your original plate (zero outward blur/bleed!).
   - **Outer-Ring-ONLY CIE-Lab Color & Luminance Transfer**: samples strictly `(dilate(mask) - mask)` immediately outside the boundary — never polluted by background sky/walls/clothes.
   - **Multi-Band Laplacian Pyramid + Poisson Mixed-Gradient + Hybrid Frequency-Separated Fusion**.
   - **Sub-pixel ECC Affine Outer-Ring Registration** (cancels 1–8 px VAE/DiT shift) + **Outer-Ring Sensor Grain Synthesis**.
2. **All Famous Open-Source Image Control Techniques in One Cohesive Pack**:
   - **LanPaint** training-free bidirectional Langevin inpainting sampler (`ObsidianLanPaintSampler`)
   - **Forbidden-Vision** multi-feature face/mouth/eye/custom detailer prep (`ObsidianForbiddenFaceDetailer`)
   - **NegPiP** inline `(concept:-1.2)` negative prompt token repulsion (`ObsidianNegPiP`)
   - **NAG** Normalized Attention Guidance — negative prompts on `CFG=1.0` distilled models whose blocks call core `attn1_output_patch` (SD/SDXL, Flux-family); other models are reported as unsupported and left unchanged (`ObsidianNAG`)
   - **Attention Couple** multi-region spatial prompting (`ObsidianAttentionCouple`)
   - **Universal Prompt Director & Anti-Hijack Enhancer Guard** (`ObsidianPromptDirector`)
   - **FlowEdit** inversion-free direct ODE trajectory editor (`ObsidianFlowEdit`)
   - **Flow Guidance Pro**: `CFG-Zero*` (`arXiv:2503.18886`) + `APG` (`arXiv:2410.02416`) + `Skimmed CFG` + `FreSca` (`arXiv:2504.02154`) + Dynamic Resolution Sigma Shift (`ObsidianFlowGuidancePro`)
   - **Detail Daemon** lying-sigma organic micro-detail sampler (`ObsidianDetailDaemon`)
   - **Differential Diffusion** (`arXiv:2306.00950`) strictly inward gradient masking (`ObsidianDifferentialInpaint`)
   - **Seamless Circular X/Y Tiling & MultiDiffusion** (`ObsidianTiledDiffusionPro`)
   - **Universal Latent Edit Lock** (`ObsidianEditLock`)
   - **Frequency Separation Pro (Rust)** & **Make-Seamless PBR Texture + Normal/Roughness/Cavity Maps**
   - **VFX 3D/Look-Dev Creature Finish (Rust)**: Optical MTF radial 2D-FFT lens sharpness match, Micro-Cavity AO, Dual-Lobe Specular Curvature, Subsurface Scattering warmth, Shadow-Floor tint lock & Edge Light-Wrap (`ObsidianLookDevFinish`)
   - **VAE Decode/Encode Pro**: Tiled decode + Wavelet/AdaIN/Lab ColorFix + MTF softness recovery + On-Manifold Latent Relaxation (`ObsidianVAEDecodePro`, `ObsidianVAEEncodePro`)
   - **Curated Civitai & HuggingFace LoRA Studio** (`ObsidianLoRAStudio`)
3. **All-in-One Dedicated Per-Model Studios**:
   - `ObsidianH3ImageStudio` — MiniMax H3 Image (Virtual Grounding, Official 6/8/2-step, DiT Text-Token Boost, On-Manifold Structure Lock, Masked Latent Lock, FreSca)
   - `ObsidianQwen21Studio` — Qwen Image 2.1 & Qwen-Edit-2509
   - `ObsidianFluxKleinStudio` — Flux 2/3 Klein (Multi-Ref Latent Weighting + Text-vs-Ref Attention Balance)
   - `ObsidianFibo2Studio` — Fibo 2.0 Surgical JSON/VGL Field-Lock Studio
   - `ObsidianAnimaStudio` — Anima 2.0 Regional Canvas + Character Ref + NAG
   - `ObsidianUniversalImageStudio` — Ideogram 4.6, Kromoss, MOSS, Flux.1, SD3.5, SDXL

---

## 🛠️ Installation & Rust Acceleration

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Code2Collapse/ComfyUI-ObsidianImage.git
cd ComfyUI-ObsidianImage
pip install -r requirements.txt

# Optional (recommended): Compile multi-threaded 32-bit float Rust engine (speed-up not yet benchmarked)
./build_rust.sh
```
*(If Rust is not installed, ObsidianImage automatically falls back to 32-bit float OpenCV/PyTorch math. The fallback approximates the Rust exact distance transform, so results can differ slightly, and the `ObsidianLookDevFinish` cavity AO / specular breakup / SSS controls are Rust-only: without the build they are ignored and the report says so.)*

---

## 📚 Documentation
- **[Complete Node Reference](docs/NODE_REFERENCE.md)** — every node, input, output, and recommended parameter range.
- **[3-Stage VFX Seamless Blending Guide](docs/VFX_3STAGE_WORKFLOW_GUIDE.md)** — how to beat closed-source APIs on complex face/creature/prop swaps without seams, color shift, or lighting mismatch.
- **[Civitai & HuggingFace LoRA Catalog](docs/CIVITAI_HF_LORA_CATALOG.md)** — verified open-source quality, consistency, detailer, and restoration LoRAs per model family.

---

## Licence
GPL-3.0-only (see [LICENSE](LICENSE)). Some functions are ported from ComfyUI core (GPL-3.0); credits and third-party licences are listed in [NOTICE.md](NOTICE.md).
