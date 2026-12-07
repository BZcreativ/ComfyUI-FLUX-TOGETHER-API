# ComfyUI Together.ai FLUX API Nodes

Custom nodes for ComfyUI integrating **Together.ai's FLUX image generation and editing models**, supporting both **new and legacy ComfyUI versions** (native V3 `comfy_api` + automatic V1 `NODE_CLASS_MAPPINGS` fallback) and **Together Python SDK v1.x, v2.x, and v3.x** (plus direct REST fallback).

## Features

- **Modern FLUX Model Lineup** (verified against Together AI `/v1/models`):
  - `black-forest-labs/FLUX.2-pro`
  - `black-forest-labs/FLUX.2-dev`
  - `black-forest-labs/FLUX.2-flex`
  - `black-forest-labs/FLUX.2-max`
  - `black-forest-labs/FLUX.1.1-pro`
  - `black-forest-labs/FLUX.1-kontext-pro` & `black-forest-labs/FLUX.1-kontext-max`
  - `RunDiffusion/Juggernaut-pro-flux` & `Rundiffusion/Juggernaut-Lightning-Flux`
  - Custom model ID override for future Together AI models
- **Image Editing & Multi-Reference Support**:
  - Dedicated **Flux Kontext Edit (TOGETHER)** node and up to 4 optional reference images on **Flux 2 / Together Image (TOGETHER)**
- **Backward Compatibility**:
  - Works on both modern ComfyUI (V3 `comfy_entrypoint` / `io.ComfyNode`) and older ComfyUI (V1 `NODE_CLASS_MAPPINGS`)
  - Preserves legacy node IDs (`FluxPro11_TOGETHER`, `FluxDev_TOGETHER`, `FluxPro_TOGETHER`) and input order so existing workflows keep loading cleanly
  - Fixes legacy bugs (`safety_tolerance` int coercion, retired FLUX.1 serverless endpoints, `guidance` naming, retry handling, RGB conversion, and actionable error messages)

## Installation

1. Clone into your ComfyUI `custom_nodes` directory:
   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/BZcreativ/ComfyUI-FLUX-TOGETHER-API.git
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   Or for ComfyUI Windows Portable:
   ```powershell
   .\python_embeded\python.exe -m pip install -r ComfyUI\custom_nodes\ComfyUI-FLUX-TOGETHER-API\requirements.txt
   ```

## Configuration (API Key)

Credentials are resolved in the following priority order (never logged or printed):

1. Node `api_key` optional input (if non-empty)
2. `TOGETHER_API_KEY` environment variable
3. `.env` file in the custom node folder (**recommended**, git-ignored):
   ```env
   TOGETHER_API_KEY=your_api_key_here
   ```
4. `config.ini` in the custom node folder (copy from `config.ini.example`, git-ignored):
   ```ini
   [API]
   TOGETHER_API_KEY = your_api_key_here
   ```

> **Important (Together AI Privacy Setting):** Black Forest Labs (`black-forest-labs/*`) and partner models on Together AI require enabling **Third-Party Data Sharing** in your Together AI account settings at `https://api.together.ai/settings/privacy`.

## Available Nodes (`Together.ai` category)

| Node Display Name | Node ID | Purpose |
|---|---|---|
| **Flux 2 / Together Image (TOGETHER)** | `Flux2_TOGETHER` | Unified generator for FLUX.2, FLUX.1.1-pro, Kontext, Juggernaut FLUX, multi-reference images, batch `n`, and custom model IDs |
| **Flux Kontext Edit (TOGETHER)** | `FluxKontext_TOGETHER` | Image-to-image / context-aware editing with FLUX.1 Kontext & FLUX.2 |
| **Flux Pro 1.1 (TOGETHER)** | `FluxPro11_TOGETHER` | Legacy-compatible node targeting `black-forest-labs/FLUX.1.1-pro` |
| **Flux Dev (TOGETHER)** | `FluxDev_TOGETHER` | Legacy-compatible node targeting `black-forest-labs/FLUX.2-dev` |
| **Flux Pro (TOGETHER)** | `FluxPro_TOGETHER` | Legacy-compatible node targeting `black-forest-labs/FLUX.2-pro` |

For detailed parameter notes and troubleshooting, see [USAGE.md](USAGE.md).

## Version History

### v2.0.0 — Modern FLUX.2 / Kontext, ComfyUI V1+V3 & Together SDK v1–v3
- **New Models & Nodes**:
  - Added **Flux 2 / Together Image (`Flux2_TOGETHER`)** supporting `black-forest-labs/FLUX.2-pro`, `FLUX.2-dev`, `FLUX.2-flex`, `FLUX.2-max`, `FLUX.1.1-pro`, `FLUX.1-kontext-pro`, `FLUX.1-kontext-max`, `RunDiffusion/Juggernaut-pro-flux`, `Rundiffusion/Juggernaut-Lightning-Flux`, up to 4 reference images, batch generation (`n`), and a `custom_model` override.
  - Added **Flux Kontext Edit (`FluxKontext_TOGETHER`)** for context-aware image editing with FLUX.1 Kontext and FLUX.2.
- **Full Old & New Compatibility**:
  - Dual **ComfyUI V3** (`comfy_entrypoint` / `io.ComfyNode`) and automatic **ComfyUI V1** (`NODE_CLASS_MAPPINGS`) support.
  - Preserved legacy node IDs and widget ordering (`FluxPro11_TOGETHER`, `FluxDev_TOGETHER`, `FluxPro_TOGETHER`) and remapped retired FLUX.1 serverless endpoints (`FLUX.1-schnell-Free`, `FLUX.1-pro`) to active FLUX.2 successors (`FLUX.2-dev`, `FLUX.2-pro`).
  - Multi-version **Together Python SDK** adapter (`1.x`, `2.x`, `3.x`) plus direct HTTP (`requests`) fallback.
- **Bug Fixes & Security**:
  - Fixed `#5`: `safety_tolerance` is now coerced to an integer (`0..6`) instead of a string.
  - Fixed `#1`: removed obsolete `configparser` PyPI backport, added lazy client initialization, and added REST fallback to prevent import failures.
  - Fixed `#2`: added image-to-image / multi-reference editing via FLUX.1 Kontext and FLUX.2.
  - Fixed `guidance` parameter naming, SDK v1 default `steps=20` injection on models that disallow `steps`, `prompt_upsampling` filtering per model, transient-only retry handling, RGB conversion, and actionable UI error reporting (no silent black images or base64 console spam).
  - Untracked `config.ini`, added `.env` / `config.ini` / `temp/` to `.gitignore`, and prioritized `.env` and `TOGETHER_API_KEY` without overwriting real keys with placeholders.
  - Added cleaned `pyproject.toml` for Comfy Registry (superseding `#3`) and automated test suite (`tests/test_together_nodes.py`).

### v1.0.0 — Initial Release (Oct–Nov 2024)
- Initial ComfyUI custom nodes (`FluxPro11_TOGETHER`, `FluxDev_TOGETHER`, `FluxPro_TOGETHER`) with sample workflow (`workflows/workflow_together.json`).
- Added `together` and `tenacity` dependencies to `requirements.txt`.

## License

MIT License — see [LICENSE](LICENSE).

## Credits

- Inspired by [ComfyUI-FLUX-BFL-API](https://github.com/gelasdev/ComfyUI-FLUX-BFL-API)
- Created by [BZcreativ](https://github.com/BZcreativ)
