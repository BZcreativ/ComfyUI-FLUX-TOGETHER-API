from __future__ import annotations

from typing import Any

from .together_client import (
    FLUX_MODELS,
    KONTEXT_EDIT_MODELS,
    LEGACY_MODEL_MAP,
    TogetherImageClient,
    tensor_to_data_uri,
)

SAFETY_TOLERANCE_OPTIONS = ["0", "1", "2", "3", "4", "5", "6"]
OUTPUT_FORMAT_OPTIONS = ["png", "jpeg"]
MAX_SEED = 2147483647


# ---------------------------------------------------------------------------
# Shared execution functions (used identically by both V1 and V3 nodes)
# ---------------------------------------------------------------------------


def _run_flux_pro11(
    prompt: str,
    width: int,
    height: int,
    prompt_upsampling: bool,
    steps: int,
    safety_tolerance: str | int,
    seed: int = -1,
    api_key: str = "",
):
    client = TogetherImageClient(api_key=api_key or None)
    return client.generate(
        model=LEGACY_MODEL_MAP["FluxPro11_TOGETHER"],
        prompt=prompt,
        width=width,
        height=height,
        steps=steps,
        prompt_upsampling=prompt_upsampling,
        safety_tolerance=safety_tolerance,
        seed=seed,
    )


def _run_flux_dev(
    prompt: str,
    width: int,
    height: int,
    steps: int,
    prompt_upsampling: bool,
    safety_tolerance: str | int,
    guidance: float,
    seed: int = -1,
    api_key: str = "",
):
    client = TogetherImageClient(api_key=api_key or None)
    return client.generate(
        model=LEGACY_MODEL_MAP["FluxDev_TOGETHER"],
        prompt=prompt,
        width=width,
        height=height,
        steps=steps,
        guidance=guidance,
        prompt_upsampling=prompt_upsampling,
        safety_tolerance=safety_tolerance,
        seed=seed,
    )


def _run_flux_pro(
    prompt: str,
    width: int,
    height: int,
    steps: int,
    prompt_upsampling: bool,
    safety_tolerance: str | int,
    guidance: float,
    interval: int,
    seed: int = -1,
    api_key: str = "",
):
    # `interval` is kept in the signature for saved-workflow compatibility;
    # Together's FLUX.2-pro endpoint does not accept it.
    _ = interval
    client = TogetherImageClient(api_key=api_key or None)
    return client.generate(
        model=LEGACY_MODEL_MAP["FluxPro_TOGETHER"],
        prompt=prompt,
        width=width,
        height=height,
        steps=steps,
        guidance=guidance,
        prompt_upsampling=prompt_upsampling,
        safety_tolerance=safety_tolerance,
        seed=seed,
    )


def _run_flux2_together(
    model: str,
    prompt: str,
    width: int,
    height: int,
    steps: int,
    guidance: float,
    n: int,
    seed: int,
    disable_safety_checker: bool,
    reference_image_1: Any = None,
    reference_image_2: Any = None,
    reference_image_3: Any = None,
    reference_image_4: Any = None,
    negative_prompt: str = "",
    custom_model: str = "",
    output_format: str = "png",
    api_key: str = "",
):
    selected_model = (custom_model or "").strip() or model
    ref_uris: list[str] = []
    for img in (reference_image_1, reference_image_2, reference_image_3, reference_image_4):
        if img is not None:
            ref_uris.append(tensor_to_data_uri(img, fmt=output_format))

    client = TogetherImageClient(api_key=api_key or None)
    return client.generate(
        model=selected_model,
        prompt=prompt,
        width=width,
        height=height,
        steps=steps,
        guidance=guidance,
        n=n,
        seed=seed,
        negative_prompt=negative_prompt or None,
        disable_safety_checker=disable_safety_checker,
        reference_images=ref_uris or None,
        output_format=output_format,
    )


def _run_flux_kontext(
    image: Any,
    prompt: str,
    model: str,
    width: int,
    height: int,
    steps: int,
    guidance: float,
    seed: int,
    disable_safety_checker: bool,
    extra_reference_image: Any = None,
    output_format: str = "png",
    api_key: str = "",
):
    primary_uri = tensor_to_data_uri(image, fmt=output_format)
    refs = [primary_uri]
    if extra_reference_image is not None:
        refs.append(tensor_to_data_uri(extra_reference_image, fmt=output_format))

    client = TogetherImageClient(api_key=api_key or None)
    return client.generate(
        model=model,
        prompt=prompt,
        width=width,
        height=height,
        steps=steps,
        guidance=guidance,
        seed=seed,
        disable_safety_checker=disable_safety_checker,
        image_url=primary_uri,
        reference_images=refs,
        output_format=output_format,
    )


# ---------------------------------------------------------------------------
# ComfyUI V1 Nodes (backward compatibility for older ComfyUI versions)
# ---------------------------------------------------------------------------


class BaseFlux:
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("IMAGE",)
    FUNCTION = "generate_image"
    CATEGORY = "Together.ai"


class FluxPro11(BaseFlux):
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "width": ("INT", {"default": 1024, "min": 256, "max": 1440, "step": 32}),
                "height": ("INT", {"default": 1024, "min": 256, "max": 1440, "step": 32}),
                "prompt_upsampling": ("BOOLEAN", {"default": True}),
                "steps": ("INT", {"default": 1, "min": 1, "max": 1}),
                "safety_tolerance": (SAFETY_TOLERANCE_OPTIONS, {"default": "2"}),
            },
            "optional": {
                "seed": ("INT", {"default": -1, "min": -1, "max": MAX_SEED}),
                "api_key": ("STRING", {"default": ""}),
            },
        }

    def generate_image(
        self,
        prompt,
        width,
        height,
        prompt_upsampling,
        steps,
        safety_tolerance,
        seed=-1,
        api_key="",
    ):
        tensor = _run_flux_pro11(
            prompt=prompt,
            width=width,
            height=height,
            prompt_upsampling=prompt_upsampling,
            steps=steps,
            safety_tolerance=safety_tolerance,
            seed=seed,
            api_key=api_key,
        )
        return (tensor,)


class FluxDev(BaseFlux):
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "width": ("INT", {"default": 1024, "min": 256, "max": 1920, "step": 16}),
                "height": ("INT", {"default": 1024, "min": 256, "max": 1920, "step": 16}),
                "steps": ("INT", {"default": 28, "min": 1, "max": 50}),
                "prompt_upsampling": ("BOOLEAN", {"default": True}),
                "safety_tolerance": (SAFETY_TOLERANCE_OPTIONS, {"default": "2"}),
                "guidance": ("FLOAT", {"default": 3.5, "min": 0.1, "max": 20.0, "step": 0.1}),
            },
            "optional": {
                "seed": ("INT", {"default": -1, "min": -1, "max": MAX_SEED}),
                "api_key": ("STRING", {"default": ""}),
            },
        }

    def generate_image(
        self,
        prompt,
        width,
        height,
        steps,
        prompt_upsampling,
        safety_tolerance,
        guidance,
        seed=-1,
        api_key="",
    ):
        tensor = _run_flux_dev(
            prompt=prompt,
            width=width,
            height=height,
            steps=steps,
            prompt_upsampling=prompt_upsampling,
            safety_tolerance=safety_tolerance,
            guidance=guidance,
            seed=seed,
            api_key=api_key,
        )
        return (tensor,)


class FluxPro(BaseFlux):
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "width": ("INT", {"default": 1024, "min": 256, "max": 1920, "step": 16}),
                "height": ("INT", {"default": 1024, "min": 256, "max": 1920, "step": 16}),
                "steps": ("INT", {"default": 28, "min": 1, "max": 50}),
                "prompt_upsampling": ("BOOLEAN", {"default": True}),
                "safety_tolerance": (SAFETY_TOLERANCE_OPTIONS, {"default": "2"}),
                "guidance": ("FLOAT", {"default": 2.5, "min": 0.1, "max": 20.0, "step": 0.1}),
                "interval": ("INT", {"default": 2, "min": 1, "max": 10}),
            },
            "optional": {
                "seed": ("INT", {"default": -1, "min": -1, "max": MAX_SEED}),
                "api_key": ("STRING", {"default": ""}),
            },
        }

    def generate_image(
        self,
        prompt,
        width,
        height,
        steps,
        prompt_upsampling,
        safety_tolerance,
        guidance,
        interval,
        seed=-1,
        api_key="",
    ):
        tensor = _run_flux_pro(
            prompt=prompt,
            width=width,
            height=height,
            steps=steps,
            prompt_upsampling=prompt_upsampling,
            safety_tolerance=safety_tolerance,
            guidance=guidance,
            interval=interval,
            seed=seed,
            api_key=api_key,
        )
        return (tensor,)


class Flux2Together(BaseFlux):
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (FLUX_MODELS, {"default": FLUX_MODELS[0]}),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "width": ("INT", {"default": 1024, "min": 256, "max": 1920, "step": 16}),
                "height": ("INT", {"default": 1024, "min": 256, "max": 1920, "step": 16}),
                "steps": ("INT", {"default": 28, "min": 1, "max": 50}),
                "guidance": ("FLOAT", {"default": 3.5, "min": 0.0, "max": 20.0, "step": 0.1}),
                "n": ("INT", {"default": 1, "min": 1, "max": 4}),
                "seed": ("INT", {"default": -1, "min": -1, "max": MAX_SEED}),
                "disable_safety_checker": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "reference_image_1": ("IMAGE",),
                "reference_image_2": ("IMAGE",),
                "reference_image_3": ("IMAGE",),
                "reference_image_4": ("IMAGE",),
                "negative_prompt": ("STRING", {"default": "", "multiline": True}),
                "custom_model": ("STRING", {"default": ""}),
                "output_format": (OUTPUT_FORMAT_OPTIONS, {"default": "png"}),
                "api_key": ("STRING", {"default": ""}),
            },
        }

    def generate_image(
        self,
        model,
        prompt,
        width,
        height,
        steps,
        guidance,
        n,
        seed,
        disable_safety_checker,
        reference_image_1=None,
        reference_image_2=None,
        reference_image_3=None,
        reference_image_4=None,
        negative_prompt="",
        custom_model="",
        output_format="png",
        api_key="",
    ):
        tensor = _run_flux2_together(
            model=model,
            prompt=prompt,
            width=width,
            height=height,
            steps=steps,
            guidance=guidance,
            n=n,
            seed=seed,
            disable_safety_checker=disable_safety_checker,
            reference_image_1=reference_image_1,
            reference_image_2=reference_image_2,
            reference_image_3=reference_image_3,
            reference_image_4=reference_image_4,
            negative_prompt=negative_prompt,
            custom_model=custom_model,
            output_format=output_format,
            api_key=api_key,
        )
        return (tensor,)


class FluxKontextTogether(BaseFlux):
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "model": (KONTEXT_EDIT_MODELS, {"default": KONTEXT_EDIT_MODELS[0]}),
                "width": ("INT", {"default": 1024, "min": 256, "max": 1920, "step": 16}),
                "height": ("INT", {"default": 1024, "min": 256, "max": 1920, "step": 16}),
                "steps": ("INT", {"default": 28, "min": 1, "max": 50}),
                "guidance": ("FLOAT", {"default": 3.5, "min": 0.0, "max": 20.0, "step": 0.1}),
                "seed": ("INT", {"default": -1, "min": -1, "max": MAX_SEED}),
                "disable_safety_checker": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "extra_reference_image": ("IMAGE",),
                "output_format": (OUTPUT_FORMAT_OPTIONS, {"default": "png"}),
                "api_key": ("STRING", {"default": ""}),
            },
        }

    def generate_image(
        self,
        image,
        prompt,
        model,
        width,
        height,
        steps,
        guidance,
        seed,
        disable_safety_checker,
        extra_reference_image=None,
        output_format="png",
        api_key="",
    ):
        tensor = _run_flux_kontext(
            image=image,
            prompt=prompt,
            model=model,
            width=width,
            height=height,
            steps=steps,
            guidance=guidance,
            seed=seed,
            disable_safety_checker=disable_safety_checker,
            extra_reference_image=extra_reference_image,
            output_format=output_format,
            api_key=api_key,
        )
        return (tensor,)


NODE_CLASS_MAPPINGS = {
    "FluxPro11_TOGETHER": FluxPro11,
    "FluxDev_TOGETHER": FluxDev,
    "FluxPro_TOGETHER": FluxPro,
    "Flux2_TOGETHER": Flux2Together,
    "FluxKontext_TOGETHER": FluxKontextTogether,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FluxPro11_TOGETHER": "Flux Pro 1.1 (TOGETHER)",
    "FluxDev_TOGETHER": "Flux Dev (TOGETHER)",
    "FluxPro_TOGETHER": "Flux Pro (TOGETHER)",
    "Flux2_TOGETHER": "Flux 2 / Together Image (TOGETHER)",
    "FluxKontext_TOGETHER": "Flux Kontext Edit (TOGETHER)",
}


# ---------------------------------------------------------------------------
# ComfyUI V3 Nodes (native comfy_api.latest support for modern ComfyUI)
# ---------------------------------------------------------------------------


def _has_comfy_v3() -> bool:
    try:
        from comfy_api.latest import ComfyExtension, io

        required_attrs = (
            "ComfyNode",
            "Schema",
            "NodeOutput",
            "String",
            "Int",
            "Float",
            "Boolean",
            "Combo",
            "Image",
        )
        return ComfyExtension is not None and all(hasattr(io, a) for a in required_attrs)
    except Exception:
        return False


HAS_COMFY_V3 = _has_comfy_v3()

if HAS_COMFY_V3:
    from comfy_api.latest import ComfyExtension, io

    class FluxPro11V3(io.ComfyNode):
        @classmethod
        def define_schema(cls) -> io.Schema:
            return io.Schema(
                node_id="FluxPro11_TOGETHER",
                display_name="Flux Pro 1.1 (TOGETHER)",
                category="Together.ai",
                description="Generate images with black-forest-labs/FLUX.1.1-pro via Together AI.",
                search_aliases=["Together FLUX 1.1 Pro", "FLUX.1.1-pro"],
                is_api_node=False,
                inputs=[
                    io.String.Input("prompt", multiline=True, default=""),
                    io.Int.Input("width", default=1024, min=256, max=1440, step=32),
                    io.Int.Input("height", default=1024, min=256, max=1440, step=32),
                    io.Boolean.Input("prompt_upsampling", default=True),
                    io.Int.Input("steps", default=1, min=1, max=1),
                    io.Combo.Input(
                        "safety_tolerance",
                        options=SAFETY_TOLERANCE_OPTIONS,
                        default="2",
                        tooltip="Moderation tolerance (0 = strictest, 6 = most permissive).",
                    ),
                    io.Int.Input(
                        "seed",
                        default=-1,
                        min=-1,
                        max=MAX_SEED,
                        optional=True,
                        control_after_generate=True,
                        tooltip="Set -1 for random seed.",
                    ),
                    io.String.Input(
                        "api_key",
                        default="",
                        optional=True,
                        advanced=True,
                        tooltip="Optional override. Leave blank to use TOGETHER_API_KEY env / .env / config.ini.",
                    ),
                ],
                outputs=[io.Image.Output(display_name="IMAGE")],
            )

        @classmethod
        def execute(
            cls,
            prompt: str,
            width: int,
            height: int,
            prompt_upsampling: bool,
            steps: int,
            safety_tolerance: str,
            seed: int = -1,
            api_key: str = "",
        ) -> io.NodeOutput:
            return io.NodeOutput(
                _run_flux_pro11(
                    prompt=prompt,
                    width=width,
                    height=height,
                    prompt_upsampling=prompt_upsampling,
                    steps=steps,
                    safety_tolerance=safety_tolerance,
                    seed=seed,
                    api_key=api_key,
                )
            )

    class FluxDevV3(io.ComfyNode):
        @classmethod
        def define_schema(cls) -> io.Schema:
            return io.Schema(
                node_id="FluxDev_TOGETHER",
                display_name="Flux Dev (TOGETHER)",
                category="Together.ai",
                description="Generate images with black-forest-labs/FLUX.2-dev via Together AI (backward-compatible Flux Dev node).",
                search_aliases=["Together FLUX Dev", "FLUX.2-dev"],
                is_api_node=False,
                inputs=[
                    io.String.Input("prompt", multiline=True, default=""),
                    io.Int.Input("width", default=1024, min=256, max=1920, step=16),
                    io.Int.Input("height", default=1024, min=256, max=1920, step=16),
                    io.Int.Input("steps", default=28, min=1, max=50),
                    io.Boolean.Input("prompt_upsampling", default=True),
                    io.Combo.Input(
                        "safety_tolerance",
                        options=SAFETY_TOLERANCE_OPTIONS,
                        default="2",
                        tooltip="Retained for legacy workflow compatibility.",
                    ),
                    io.Float.Input("guidance", default=3.5, min=0.1, max=20.0, step=0.1),
                    io.Int.Input(
                        "seed",
                        default=-1,
                        min=-1,
                        max=MAX_SEED,
                        optional=True,
                        control_after_generate=True,
                        tooltip="Set -1 for random seed.",
                    ),
                    io.String.Input(
                        "api_key",
                        default="",
                        optional=True,
                        advanced=True,
                        tooltip="Optional override. Leave blank to use TOGETHER_API_KEY env / .env / config.ini.",
                    ),
                ],
                outputs=[io.Image.Output(display_name="IMAGE")],
            )

        @classmethod
        def execute(
            cls,
            prompt: str,
            width: int,
            height: int,
            steps: int,
            prompt_upsampling: bool,
            safety_tolerance: str,
            guidance: float,
            seed: int = -1,
            api_key: str = "",
        ) -> io.NodeOutput:
            return io.NodeOutput(
                _run_flux_dev(
                    prompt=prompt,
                    width=width,
                    height=height,
                    steps=steps,
                    prompt_upsampling=prompt_upsampling,
                    safety_tolerance=safety_tolerance,
                    guidance=guidance,
                    seed=seed,
                    api_key=api_key,
                )
            )

    class FluxProV3(io.ComfyNode):
        @classmethod
        def define_schema(cls) -> io.Schema:
            return io.Schema(
                node_id="FluxPro_TOGETHER",
                display_name="Flux Pro (TOGETHER)",
                category="Together.ai",
                description="Generate images with black-forest-labs/FLUX.2-pro via Together AI (backward-compatible Flux Pro node).",
                search_aliases=["Together FLUX Pro", "FLUX.2-pro"],
                is_api_node=False,
                inputs=[
                    io.String.Input("prompt", multiline=True, default=""),
                    io.Int.Input("width", default=1024, min=256, max=1920, step=16),
                    io.Int.Input("height", default=1024, min=256, max=1920, step=16),
                    io.Int.Input("steps", default=28, min=1, max=50),
                    io.Boolean.Input("prompt_upsampling", default=True),
                    io.Combo.Input(
                        "safety_tolerance",
                        options=SAFETY_TOLERANCE_OPTIONS,
                        default="2",
                        tooltip="Retained for legacy workflow compatibility.",
                    ),
                    io.Float.Input("guidance", default=2.5, min=0.1, max=20.0, step=0.1),
                    io.Int.Input("interval", default=2, min=1, max=10),
                    io.Int.Input(
                        "seed",
                        default=-1,
                        min=-1,
                        max=MAX_SEED,
                        optional=True,
                        control_after_generate=True,
                        tooltip="Set -1 for random seed.",
                    ),
                    io.String.Input(
                        "api_key",
                        default="",
                        optional=True,
                        advanced=True,
                        tooltip="Optional override. Leave blank to use TOGETHER_API_KEY env / .env / config.ini.",
                    ),
                ],
                outputs=[io.Image.Output(display_name="IMAGE")],
            )

        @classmethod
        def execute(
            cls,
            prompt: str,
            width: int,
            height: int,
            steps: int,
            prompt_upsampling: bool,
            safety_tolerance: str,
            guidance: float,
            interval: int,
            seed: int = -1,
            api_key: str = "",
        ) -> io.NodeOutput:
            return io.NodeOutput(
                _run_flux_pro(
                    prompt=prompt,
                    width=width,
                    height=height,
                    steps=steps,
                    prompt_upsampling=prompt_upsampling,
                    safety_tolerance=safety_tolerance,
                    guidance=guidance,
                    interval=interval,
                    seed=seed,
                    api_key=api_key,
                )
            )

    class Flux2TogetherV3(io.ComfyNode):
        @classmethod
        def define_schema(cls) -> io.Schema:
            return io.Schema(
                node_id="Flux2_TOGETHER",
                display_name="Flux 2 / Together Image (TOGETHER)",
                category="Together.ai",
                description=(
                    "Unified Together AI FLUX generator supporting FLUX.2 (pro/dev/flex/max), "
                    "FLUX.1.1-pro, FLUX.1 Kontext, RunDiffusion Juggernaut FLUX, multi-reference "
                    "images, and custom model IDs."
                ),
                search_aliases=["Together FLUX 2", "FLUX.2", "Together AI Image"],
                is_api_node=False,
                inputs=[
                    io.Combo.Input("model", options=FLUX_MODELS, default=FLUX_MODELS[0]),
                    io.String.Input("prompt", multiline=True, default=""),
                    io.Int.Input("width", default=1024, min=256, max=1920, step=16),
                    io.Int.Input("height", default=1024, min=256, max=1920, step=16),
                    io.Int.Input("steps", default=28, min=1, max=50),
                    io.Float.Input("guidance", default=3.5, min=0.0, max=20.0, step=0.1),
                    io.Int.Input("n", default=1, min=1, max=4, tooltip="Number of images to generate."),
                    io.Int.Input(
                        "seed",
                        default=-1,
                        min=-1,
                        max=MAX_SEED,
                        control_after_generate=True,
                        tooltip="Set -1 for random seed.",
                    ),
                    io.Boolean.Input("disable_safety_checker", default=False),
                    io.Image.Input("reference_image_1", optional=True),
                    io.Image.Input("reference_image_2", optional=True),
                    io.Image.Input("reference_image_3", optional=True),
                    io.Image.Input("reference_image_4", optional=True),
                    io.String.Input(
                        "negative_prompt",
                        multiline=True,
                        default="",
                        optional=True,
                        advanced=True,
                    ),
                    io.String.Input(
                        "custom_model",
                        default="",
                        optional=True,
                        advanced=True,
                        tooltip="Optional Together model ID override (e.g. for newly released models).",
                    ),
                    io.Combo.Input(
                        "output_format",
                        options=OUTPUT_FORMAT_OPTIONS,
                        default="png",
                        optional=True,
                        advanced=True,
                    ),
                    io.String.Input(
                        "api_key",
                        default="",
                        optional=True,
                        advanced=True,
                        tooltip="Optional override. Leave blank to use TOGETHER_API_KEY env / .env / config.ini.",
                    ),
                ],
                outputs=[io.Image.Output(display_name="IMAGE")],
            )

        @classmethod
        def execute(
            cls,
            model: str,
            prompt: str,
            width: int,
            height: int,
            steps: int,
            guidance: float,
            n: int,
            seed: int,
            disable_safety_checker: bool,
            reference_image_1: Any = None,
            reference_image_2: Any = None,
            reference_image_3: Any = None,
            reference_image_4: Any = None,
            negative_prompt: str = "",
            custom_model: str = "",
            output_format: str = "png",
            api_key: str = "",
        ) -> io.NodeOutput:
            return io.NodeOutput(
                _run_flux2_together(
                    model=model,
                    prompt=prompt,
                    width=width,
                    height=height,
                    steps=steps,
                    guidance=guidance,
                    n=n,
                    seed=seed,
                    disable_safety_checker=disable_safety_checker,
                    reference_image_1=reference_image_1,
                    reference_image_2=reference_image_2,
                    reference_image_3=reference_image_3,
                    reference_image_4=reference_image_4,
                    negative_prompt=negative_prompt,
                    custom_model=custom_model,
                    output_format=output_format,
                    api_key=api_key,
                )
            )

    class FluxKontextTogetherV3(io.ComfyNode):
        @classmethod
        def define_schema(cls) -> io.Schema:
            return io.Schema(
                node_id="FluxKontext_TOGETHER",
                display_name="Flux Kontext Edit (TOGETHER)",
                category="Together.ai",
                description="Context-aware image editing with FLUX.1 Kontext and FLUX.2 models via Together AI.",
                search_aliases=["Together Kontext", "FLUX Kontext", "FLUX Edit"],
                is_api_node=False,
                inputs=[
                    io.Image.Input("image"),
                    io.String.Input(
                        "prompt",
                        multiline=True,
                        default="",
                        tooltip="Instruction describing how to edit the input image.",
                    ),
                    io.Combo.Input(
                        "model",
                        options=KONTEXT_EDIT_MODELS,
                        default=KONTEXT_EDIT_MODELS[0],
                    ),
                    io.Int.Input("width", default=1024, min=256, max=1920, step=16),
                    io.Int.Input("height", default=1024, min=256, max=1920, step=16),
                    io.Int.Input("steps", default=28, min=1, max=50),
                    io.Float.Input("guidance", default=3.5, min=0.0, max=20.0, step=0.1),
                    io.Int.Input(
                        "seed",
                        default=-1,
                        min=-1,
                        max=MAX_SEED,
                        control_after_generate=True,
                    ),
                    io.Boolean.Input("disable_safety_checker", default=False),
                    io.Image.Input("extra_reference_image", optional=True),
                    io.Combo.Input(
                        "output_format",
                        options=OUTPUT_FORMAT_OPTIONS,
                        default="png",
                        optional=True,
                        advanced=True,
                    ),
                    io.String.Input(
                        "api_key",
                        default="",
                        optional=True,
                        advanced=True,
                        tooltip="Optional override. Leave blank to use TOGETHER_API_KEY env / .env / config.ini.",
                    ),
                ],
                outputs=[io.Image.Output(display_name="IMAGE")],
            )

        @classmethod
        def execute(
            cls,
            image: Any,
            prompt: str,
            model: str,
            width: int,
            height: int,
            steps: int,
            guidance: float,
            seed: int,
            disable_safety_checker: bool,
            extra_reference_image: Any = None,
            output_format: str = "png",
            api_key: str = "",
        ) -> io.NodeOutput:
            return io.NodeOutput(
                _run_flux_kontext(
                    image=image,
                    prompt=prompt,
                    model=model,
                    width=width,
                    height=height,
                    steps=steps,
                    guidance=guidance,
                    seed=seed,
                    disable_safety_checker=disable_safety_checker,
                    extra_reference_image=extra_reference_image,
                    output_format=output_format,
                    api_key=api_key,
                )
            )

    class FluxTogetherExtension(ComfyExtension):
        async def get_node_list(self) -> list[type[io.ComfyNode]]:
            return [
                FluxPro11V3,
                FluxDevV3,
                FluxProV3,
                Flux2TogetherV3,
                FluxKontextTogetherV3,
            ]

    async def comfy_entrypoint() -> ComfyExtension:
        return FluxTogetherExtension()
