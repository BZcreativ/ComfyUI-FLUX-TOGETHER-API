# ComfyUI Together.ai FLUX API Nodes — Usage Guide

## Setup

1. Obtain an API key from [Together.ai](https://api.together.ai).
2. If you plan to use Black Forest Labs (`black-forest-labs/*`) or RunDiffusion partner models, enable **Third-Party Data Sharing** at `https://api.together.ai/settings/privacy`.
3. Configure your API key using **one** of these methods (highest priority first):
   - Set the `TOGETHER_API_KEY` environment variable, **or**
   - Create a `.env` file in `ComfyUI/custom_nodes/ComfyUI-FLUX-TOGETHER-API/.env`:
     ```env
     TOGETHER_API_KEY=your_api_key_here
     ```
   - Or copy `config.ini.example` to `config.ini` and set `TOGETHER_API_KEY` (both `.env` and `config.ini` are in `.gitignore`).

## Nodes

### 1. Flux 2 / Together Image (TOGETHER) — Recommended for New Workflows
- **model**: Choose any active Together FLUX model (`FLUX.2-pro`, `FLUX.2-dev`, `FLUX.2-flex`, `FLUX.2-max`, `FLUX.1.1-pro`, `FLUX.1-kontext-pro`, `FLUX.1-kontext-max`, `Juggernaut-pro-flux`, `Juggernaut-Lightning-Flux`).
- **prompt**: Multiline text prompt.
- **width / height**: 256–1920 in steps of 16 (FLUX.1.1-pro requires multiples of 32).
- **steps**: 1–50 (automatically forwarded only for models that support step control, such as `FLUX.2-dev`, `FLUX.2-flex`, Kontext, and Juggernaut).
- **guidance**: 0.0–20.0 (forwarded for models supporting CFG/guidance).
- **n**: Number of images to return as a ComfyUI image batch (`[N, H, W, 3]`).
- **seed**: `-1` for random seed, or `0..2147483647` for reproducible results.
- **disable_safety_checker**: Toggle Together's safety checker where supported.
- **reference_image_1..4** *(optional)*: Connect ComfyUI `IMAGE` tensors for FLUX.2 multi-reference generation or Kontext editing.
- **negative_prompt** *(optional)*: Used by models that support negative prompts (e.g. Juggernaut FLUX).
- **custom_model** *(optional)*: Override the model dropdown with any Together AI image model ID.
- **output_format** *(optional)*: `png` or `jpeg`.
- **api_key** *(optional)*: Per-node API key override.

### 2. Flux Kontext Edit (TOGETHER)
- **image**: Required input `IMAGE` to edit.
- **prompt**: Describe the desired edit (e.g., *"change the background to a rainy neon Tokyo street"*).
- **model**: Choose between `FLUX.1-kontext-pro`, `FLUX.1-kontext-max`, or `FLUX.2` variants.
- **extra_reference_image** *(optional)*: Additional reference image for FLUX.2 multi-reference edits.

### 3. Legacy Nodes (`FluxPro11_TOGETHER`, `FluxDev_TOGETHER`, `FluxPro_TOGETHER`)
Preserved with identical node IDs and widget ordering so existing workflows (such as `workflows/workflow_together.json`) continue working:
- `FluxPro11_TOGETHER` → `black-forest-labs/FLUX.1.1-pro` (`safety_tolerance` properly sent as integer `0..6`).
- `FluxDev_TOGETHER` → `black-forest-labs/FLUX.2-dev` (replaces retired `FLUX.1-schnell-Free`).
- `FluxPro_TOGETHER` → `black-forest-labs/FLUX.2-pro` (replaces retired `FLUX.1-pro`).

## Troubleshooting

- **`HTTP 403: third_party_data_sharing_blocked`**: Enable Third-Party Data Sharing at `https://api.together.ai/settings/privacy`.
- **`HTTP 401: authentication failed`**: Verify your key in `.env`, `TOGETHER_API_KEY`, or `config.ini`.
- **Dimension error**: Ensure `width` and `height` are multiples of 16 (or 32 for `FLUX.1.1-pro`).
- **Together SDK versions**: Works with both `together` 1.x (e.g. `1.5.21`) and `together` 2.x/3.x (`3.6.0+`), and automatically falls back to direct HTTP via `requests` if the `together` SDK is absent.
