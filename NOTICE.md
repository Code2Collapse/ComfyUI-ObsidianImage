# NOTICE

ComfyUI-ObsidianImage
Copyright (C) 2026 Code2Collapse

This program is free software: you can redistribute it and/or modify it under the terms of the
GNU General Public License as published by the Free Software Foundation, version 3 (GPL-3.0-only).
See `LICENSE` for the full text.

The repository is GPL-3.0 because it contains code ported from ComfyUI core, which is GPL-3.0.

## Ported code

| Where in this repo | Source | Licence | Changes |
|---|---|---|---|
| `obsidian_nodes/conditioning_pro.py`: `ObsidianNAG._nag_attn1_patch` | ComfyUI core, `comfy_extras/nodes_nag.py` (`nag_attention_output_patch`), https://github.com/comfyanonymous/ComfyUI, Copyright comfyanonymous and ComfyUI contributors | GPL-3.0 | Sigma start/end gate enabled; support check for models that never call `attn1_output_patch`. |
| `obsidian_nodes/inpainting_pro.py`: `ObsidianDifferentialInpaint._diff_fn` | ComfyUI core, `comfy_extras/nodes_differential_diffusion.py` (`forward`), same repo and copyright | GPL-3.0 | Strength blend between the binary and the soft mask. |
| `obsidian_nodes/model_studios.py`: `ObsidianQwen21Studio` `_diff_fn` | ComfyUI core, `comfy_extras/nodes_differential_diffusion.py` (`forward`), same repo and copyright | GPL-3.0 | Strength blend between the binary and the soft mask. |

Each ported function carries a `# PORTED FROM:` comment.

The nodes also call ComfyUI core APIs at run time (`comfy.*`, `comfy_extras.*`, `folder_paths`);
those modules are not copied into this repository.

## Methods implemented from papers or other projects (credit)

These nodes implement published methods. No `# PORTED FROM` header or copied file from these
projects was found in this repository (2026-12-21 review; LanPaint was not compared line by line
against upstream). The projects are named for credit. All listed licences are compatible with GPL-3.0.

| Method | Reference | Upstream code licence |
|---|---|---|
| NAG, Normalized Attention Guidance | ChenDarYen/Normalized-Attention-Guidance | MIT |
| LanPaint (Langevin inpainting) | scraed/LanPaint | GPL-3.0 |
| FlowEdit | arXiv:2412.08629, fallenshock/FlowEdit | MIT |
| Skimmed CFG | Extraltodeus/Skimmed_CFG | Apache-2.0 |
| CFG-Zero* | arXiv:2503.18886 | (paper) |
| APG, Adaptive Projected Guidance | arXiv:2410.02416 | (paper) |
| FreSca | arXiv:2504.02154 | (paper) |
| Differential Diffusion | arXiv:2306.00950 | (paper; code path via ComfyUI core above) |
| NegPiP-style inline negatives | idea only; this is embedding repulsion, not hako-mikan NegPiP | (no code used) |

## Dependencies (not bundled)

Python: torch, numpy, opencv-python (see `requirements.txt`).
Rust engine `rust_core/` links pyo3 (MIT OR Apache-2.0), numpy crate (BSD-2-Clause) and rayon
(MIT OR Apache-2.0). All are compatible with GPL-3.0.
