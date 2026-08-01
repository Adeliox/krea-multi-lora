# Krea Multi Lora

Regional multi-LoRA for **Forge Neo** with **Krea 2 / Klein** checkpoints: place two (or more) separately trained character LoRAs in the **same prompt** and generation, each LoRA locked to its own region of the image (left/right, top/bottom, or custom boxes).

![UI](screenshot.png)

Until now, this kind of regional LoRA fusion was only possible in ComfyUI via the `Krea2RegionalMultiLoRA` node. This is the same technique (masked activation-delta injection) ported to Forge as an extension: the raw LoRA A/B matrices are loaded and the LoRA deltas are injected at forward time, multiplied by a per-region token mask — a hard spatial guarantee, not an attention-bias nudge.

## Installation

1. Copy the `krea-multi-lora` folder into `extensions/` inside your Forge Neo install:
   ```
   <forge-neo>/extensions/krea-multi-lora/
   ├── metadata.ini
   ├── screenshot.png
   └── scripts/
       └── krea_multi_lora.py
   ```
2. Restart Forge Neo and load a Krea 2 / Klein preset checkpoint (works with GGUF, int8 and fp8 — quantized weights are never touched).
3. In the txt2img sidebar, open the **Krea Multi Lora** accordion, enable it, pick the split mode and load the two trained LoRAs.

## Usage

- **Split mode**: Left / Right, Top / Bottom, or Custom (normalized box sliders, 0..1)
- **Region 1 / Region 2**: LoRA file + strength for each character
- **Seam feather**: softness of the region edge (0 = hard cut, higher = smoother seam)
- **Blend override**: 0 = clean regional split (recommended), raising it mixes every LoRA uniformly across the image

Example use case: character A's LoRA on the left half, character B's LoRA on the right half, describe the scene once — both characters render in a single image with their own identities.

## How it works

- LoRA A/B matrices (kohya `lora_down/up`, diffusers `lora_A/B`, and LoKr) are loaded raw and matched to the live model Linears by normalized name — compatible with both `transformer.blocks...` (ComfyUI/ai-toolkit) and `blocks...` (Forge) key layouts.
- A `model_function_wrapper` installs forward hooks only for the duration of `apply_model`: no monkey-patching, no conflicts with other extensions (e.g. `krea2-identity-edit`).
- Each region's activation delta `mask * (x @ down.T @ up.T * scale)` is computed in bf16; the mask is built at runtime from the real latent grid (patch size 2) with inward feathering, so a LoRA delta cannot leak into a neighbour's box.
- Text (prompt) tokens are never masked — only image tokens.
- Weak references are used throughout, so the session never pins the UNet in memory.

## Credits

Port of [Krea2RegionalMultiLoRA (By Fedor)](https://github.com/CliffNodes/Krea2-Multi-Character-Lora-Node-w-bounding-box) to Forge Neo.
