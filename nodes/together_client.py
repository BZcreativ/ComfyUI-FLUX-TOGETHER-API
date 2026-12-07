from __future__ import annotations

import base64
import configparser
import inspect
import io
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import requests
import torch
from PIL import Image

try:
    from together import Together as _TogetherSDK
except ImportError:
    _TogetherSDK = None

try:
    from tenacity import (
        retry,
        retry_if_exception,
        stop_after_attempt,
        wait_exponential,
    )
    _HAS_TENACITY = True
except ImportError:
    _HAS_TENACITY = False

logger = logging.getLogger("ComfyUI-FLUX-TOGETHER-API")

DEFAULT_BASE_URL = "https://api.together.xyz/v1"

PLACEHOLDER_KEYS = {
    "",
    "xxxxxx",
    "your_api_key_here",
    "your-api-key-here",
    "changeme",
    "replace_me",
    "none",
    "null",
}

# Verified active FLUX image models on Together AI (/v1/models)
FLUX_MODELS: list[str] = [
    "black-forest-labs/FLUX.2-pro",
    "black-forest-labs/FLUX.2-dev",
    "black-forest-labs/FLUX.2-flex",
    "black-forest-labs/FLUX.2-max",
    "black-forest-labs/FLUX.1.1-pro",
    "black-forest-labs/FLUX.1-kontext-pro",
    "black-forest-labs/FLUX.1-kontext-max",
    "RunDiffusion/Juggernaut-pro-flux",
    "Rundiffusion/Juggernaut-Lightning-Flux",
]

KONTEXT_EDIT_MODELS: list[str] = [
    "black-forest-labs/FLUX.1-kontext-pro",
    "black-forest-labs/FLUX.1-kontext-max",
    "black-forest-labs/FLUX.2-pro",
    "black-forest-labs/FLUX.2-dev",
    "black-forest-labs/FLUX.2-flex",
    "black-forest-labs/FLUX.2-max",
]

# Legacy model aliases -> active serverless replacements when legacy nodes run
LEGACY_MODEL_MAP: dict[str, str] = {
    "FluxPro11_TOGETHER": "black-forest-labs/FLUX.1.1-pro",
    "FluxDev_TOGETHER": "black-forest-labs/FLUX.2-dev",
    "FluxPro_TOGETHER": "black-forest-labs/FLUX.2-pro",
}


@dataclass(frozen=True)
class ModelCapabilities:
    supports_steps: bool = True
    supports_guidance: bool = True
    supports_negative_prompt: bool = False
    supports_safety_tolerance: bool = False
    supports_disable_safety_checker: bool = True
    supports_prompt_upsampling: bool = False
    supports_reference_images: bool = False
    supports_image_url: bool = False
    dimension_multiple: int = 16


MODEL_CAPABILITIES: dict[str, ModelCapabilities] = {
    "black-forest-labs/FLUX.2-pro": ModelCapabilities(
        supports_steps=False,
        supports_guidance=False,
        supports_negative_prompt=False,
        supports_safety_tolerance=False,
        supports_disable_safety_checker=True,
        supports_prompt_upsampling=False,
        supports_reference_images=True,
        supports_image_url=True,
        dimension_multiple=16,
    ),
    "black-forest-labs/FLUX.2-dev": ModelCapabilities(
        supports_steps=True,
        supports_guidance=True,
        supports_negative_prompt=False,
        supports_safety_tolerance=False,
        supports_disable_safety_checker=True,
        supports_prompt_upsampling=False,
        supports_reference_images=True,
        supports_image_url=False,
        dimension_multiple=16,
    ),
    "black-forest-labs/FLUX.2-flex": ModelCapabilities(
        supports_steps=True,
        supports_guidance=True,
        supports_negative_prompt=False,
        supports_safety_tolerance=False,
        supports_disable_safety_checker=True,
        supports_prompt_upsampling=False,
        supports_reference_images=True,
        supports_image_url=True,
        dimension_multiple=16,
    ),
    "black-forest-labs/FLUX.2-max": ModelCapabilities(
        supports_steps=False,
        supports_guidance=False,
        supports_negative_prompt=False,
        supports_safety_tolerance=False,
        supports_disable_safety_checker=True,
        supports_prompt_upsampling=False,
        supports_reference_images=True,
        supports_image_url=True,
        dimension_multiple=16,
    ),
    "black-forest-labs/FLUX.1.1-pro": ModelCapabilities(
        supports_steps=False,
        supports_guidance=False,
        supports_negative_prompt=False,
        supports_safety_tolerance=True,
        supports_disable_safety_checker=True,
        supports_prompt_upsampling=True,
        supports_reference_images=False,
        supports_image_url=False,
        dimension_multiple=32,
    ),
    "black-forest-labs/FLUX.1-kontext-pro": ModelCapabilities(
        supports_steps=True,
        supports_guidance=True,
        supports_negative_prompt=False,
        supports_safety_tolerance=True,
        supports_disable_safety_checker=True,
        supports_prompt_upsampling=False,
        supports_reference_images=False,
        supports_image_url=True,
        dimension_multiple=16,
    ),
    "black-forest-labs/FLUX.1-kontext-max": ModelCapabilities(
        supports_steps=True,
        supports_guidance=True,
        supports_negative_prompt=False,
        supports_safety_tolerance=True,
        supports_disable_safety_checker=True,
        supports_prompt_upsampling=False,
        supports_reference_images=False,
        supports_image_url=True,
        dimension_multiple=16,
    ),
    "RunDiffusion/Juggernaut-pro-flux": ModelCapabilities(
        supports_steps=True,
        supports_guidance=True,
        supports_negative_prompt=True,
        supports_safety_tolerance=False,
        supports_disable_safety_checker=True,
        supports_prompt_upsampling=False,
        supports_reference_images=False,
        supports_image_url=False,
        dimension_multiple=16,
    ),
    "Rundiffusion/Juggernaut-Lightning-Flux": ModelCapabilities(
        supports_steps=True,
        supports_guidance=True,
        supports_negative_prompt=True,
        supports_safety_tolerance=False,
        supports_disable_safety_checker=True,
        supports_prompt_upsampling=False,
        supports_reference_images=False,
        supports_image_url=False,
        dimension_multiple=16,
    ),
}

DEFAULT_CAPABILITIES = ModelCapabilities(
    supports_steps=True,
    supports_guidance=True,
    supports_negative_prompt=True,
    supports_safety_tolerance=False,
    supports_disable_safety_checker=True,
    supports_prompt_upsampling=False,
    supports_reference_images=True,
    supports_image_url=True,
    dimension_multiple=16,
)


def _package_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _is_valid_secret(value: str | None) -> bool:
    if not value:
        return False
    cleaned = value.strip()
    return cleaned.lower() not in PLACEHOLDER_KEYS


def _parse_dotenv_file(path: Path) -> dict[str, str]:
    """Parse a .env file, tolerating both KEY=VALUE lines and INI [section] headers."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    try:
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or line.startswith("["):
                continue
            if line.lower().startswith("export "):
                line = line[7:].strip()
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip().upper()
            val = val.strip()
            if (len(val) >= 2) and (
                (val[0] == '"' and val[-1] == '"')
                or (val[0] == "'" and val[-1] == "'")
            ):
                val = val[1:-1].strip()
            if key:
                values[key] = val
    except OSError as exc:
        logger.warning("Unable to read %s: %s", path.name, exc)
    return values


def _parse_config_ini(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    parser = configparser.ConfigParser()
    try:
        parser.read(path, encoding="utf-8")
    except (configparser.Error, OSError) as exc:
        logger.warning("Unable to parse %s: %s", path.name, exc)
        return values

    if parser.has_section("API"):
        for key, val in parser.items("API"):
            values[key.strip().upper()] = val.strip()
    return values


def resolve_credentials(
    api_key_override: str | None = None,
    base_url_override: str | None = None,
    root_dir: Path | None = None,
) -> tuple[str, str]:
    """Resolve Together API key and base URL without ever logging or mutating secrets.

    Precedence:
      1. Explicit node override (if provided)
      2. Environment variable (TOGETHER_API_KEY / TOGETHER_BASE_URL)
      3. .env in package root (supports TOGETHER_API_KEY, API_KEY, TOGETHER_KEY)
      4. config.ini [API] section (supports API_KEY, TOGETHER_API_KEY, BASE_URL)
    """
    root = root_dir or _package_root()
    env_vals = _parse_dotenv_file(root / ".env")
    ini_vals = _parse_config_ini(root / "config.ini")

    key_candidates = [
        api_key_override,
        os.environ.get("TOGETHER_API_KEY"),
        env_vals.get("TOGETHER_API_KEY"),
        env_vals.get("API_KEY"),
        env_vals.get("TOGETHER_KEY"),
        ini_vals.get("TOGETHER_API_KEY"),
        ini_vals.get("API_KEY"),
    ]
    api_key = ""
    for candidate in key_candidates:
        if _is_valid_secret(candidate):
            api_key = candidate.strip()
            break

    url_candidates = [
        base_url_override,
        os.environ.get("TOGETHER_BASE_URL"),
        env_vals.get("TOGETHER_BASE_URL"),
        env_vals.get("BASE_URL"),
        ini_vals.get("TOGETHER_BASE_URL"),
        ini_vals.get("BASE_URL"),
        DEFAULT_BASE_URL,
    ]
    base_url = DEFAULT_BASE_URL
    for candidate in url_candidates:
        if candidate and candidate.strip():
            base_url = candidate.strip().rstrip("/")
            break

    return api_key, base_url


def normalize_safety_tolerance(value: int | str | None) -> int | None:
    """Coerce safety_tolerance (legacy string '0'..'6' or int 0..6) to an integer."""
    if value is None or value == "":
        return None
    try:
        parsed = int(str(value).strip())
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f"safety_tolerance must be an integer between 0 and 6, got {value!r}."
        ) from exc
    if not 0 <= parsed <= 6:
        raise ValueError(
            f"safety_tolerance must be between 0 and 6, got {parsed}."
        )
    return parsed


def validate_dimensions(width: int, height: int, multiple: int = 16) -> tuple[int, int]:
    """Validate width and height are positive multiples of the required grid size."""
    w = int(width)
    h = int(height)
    if w <= 0 or h <= 0:
        raise ValueError(f"Width ({w}) and height ({h}) must be positive integers.")
    if w % multiple != 0 or h % multiple != 0:
        raise ValueError(
            f"Width ({w}) and height ({h}) must be multiples of {multiple}."
        )
    return w, h


def tensor_to_data_uri(image_tensor: torch.Tensor, fmt: str = "PNG") -> str:
    """Convert a ComfyUI IMAGE tensor ([B, H, W, C] or [H, W, C]) to a base64 data URI."""
    if image_tensor is None:
        raise ValueError("image_tensor cannot be None.")
    tensor = image_tensor.detach().cpu()
    if tensor.ndim == 4:
        tensor = tensor[0]
    if tensor.ndim != 3:
        raise ValueError(f"Expected 3D or 4D image tensor, got shape {tuple(tensor.shape)}.")

    arr = (tensor.clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
    if arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.shape[2] > 3:
        arr = arr[:, :, :3]

    pil_img = Image.fromarray(arr)
    buf = io.BytesIO()
    fmt_upper = fmt.upper()
    mime = "image/jpeg" if fmt_upper in ("JPG", "JPEG") else "image/png"
    save_fmt = "JPEG" if fmt_upper in ("JPG", "JPEG") else "PNG"
    pil_img.save(buf, format=save_fmt)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def decode_image_response(result: Any, timeout: int = 60) -> torch.Tensor:
    """Decode Together SDK or REST image response into a [N, H, W, 3] float32 torch.Tensor."""
    items: Sequence[Any] | None = None
    if isinstance(result, dict):
        items = result.get("data")
    elif hasattr(result, "data"):
        items = result.data

    if not items:
        raise RuntimeError("Together API returned an empty image response (no 'data' items).")

    tensors: list[torch.Tensor] = []
    for idx, item in enumerate(items):
        b64_data = None
        url = None
        if isinstance(item, dict):
            b64_data = item.get("b64_json") or item.get("base64")
            url = item.get("url")
        else:
            b64_data = getattr(item, "b64_json", None) or getattr(item, "base64", None)
            url = getattr(item, "url", None)

        if b64_data:
            if "," in b64_data and b64_data.startswith("data:"):
                b64_data = b64_data.split(",", 1)[1]
            img_bytes = base64.b64decode(b64_data)
        elif url:
            resp = requests.get(url, timeout=timeout)
            resp.raise_for_status()
            img_bytes = resp.content
        else:
            raise RuntimeError(
                f"Together API response item {idx} contained neither base64 data nor an image URL."
            )

        with Image.open(io.BytesIO(img_bytes)) as pil_img:
            rgb_img = pil_img.convert("RGB")
            arr = np.asarray(rgb_img, dtype=np.float32) / 255.0
            tensors.append(torch.from_numpy(arr))

    if len(tensors) == 1:
        return tensors[0].unsqueeze(0)

    # Ensure matching dimensions when stacking multiple images
    target_h, target_w = tensors[0].shape[0], tensors[0].shape[1]
    aligned = []
    for t in tensors:
        if t.shape[0] != target_h or t.shape[1] != target_w:
            pil = Image.fromarray((t.numpy() * 255.0).round().astype(np.uint8))
            pil = pil.resize((target_w, target_h), Image.Resampling.LANCZOS)
            t = torch.from_numpy(np.asarray(pil, dtype=np.float32) / 255.0)
        aligned.append(t)
    return torch.stack(aligned, dim=0)


class TogetherAPIError(RuntimeError):
    """Actionable error raised when Together API rejects or fails a request."""

    def __init__(self, message: str, status_code: int | None = None, retryable: bool = False):
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


def _extract_status_code(exc: BaseException) -> int | None:
    for attr in ("status_code", "http_status"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    resp = getattr(exc, "response", None)
    if resp is not None:
        code = getattr(resp, "status_code", None)
        if isinstance(code, int):
            return code
    return None


def _is_retryable_exception(exc: BaseException) -> bool:
    if isinstance(exc, TogetherAPIError):
        return exc.retryable
    if isinstance(exc, (requests.Timeout, requests.ConnectionError, TimeoutError, ConnectionError)):
        return True
    status = _extract_status_code(exc)
    if status in (408, 429, 500, 502, 503, 504):
        return True
    return False


def _format_api_error(exc: BaseException, model: str) -> TogetherAPIError:
    if isinstance(exc, TogetherAPIError):
        return exc

    status = _extract_status_code(exc)
    raw_msg = str(exc)

    if status == 403 and "third_party_data_sharing_blocked" in raw_msg:
        return TogetherAPIError(
            f"Together API blocked model '{model}' (HTTP 403: third_party_data_sharing_blocked). "
            "Black Forest Labs / partner models require enabling Third-Party Data Sharing in "
            "your Together AI account at https://api.together.ai/settings/privacy.",
            status_code=403,
            retryable=False,
        )
    if status == 401:
        return TogetherAPIError(
            "Together API authentication failed (HTTP 401). "
            "Check your TOGETHER_API_KEY in .env, environment variables, or config.ini.",
            status_code=401,
            retryable=False,
        )
    if status in (400, 404, 422):
        return TogetherAPIError(
            f"Together API rejected request for '{model}' (HTTP {status}): {raw_msg}",
            status_code=status,
            retryable=False,
        )

    retryable = _is_retryable_exception(exc)
    prefix = f"Together API error for '{model}'"
    if status is not None:
        prefix += f" (HTTP {status})"
    return TogetherAPIError(f"{prefix}: {raw_msg}", status_code=status, retryable=retryable)


def _run_with_retry(fn: Callable[[], Any]) -> Any:
    if _HAS_TENACITY:
        wrapped = retry(
            stop=stop_after_attempt(3),
            wait=wait_exponential(multiplier=1, min=2, max=8),
            retry=retry_if_exception(_is_retryable_exception),
            reraise=True,
        )(fn)
        return wrapped()

    last_exc: BaseException | None = None
    for attempt in range(3):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if not _is_retryable_exception(exc) or attempt == 2:
                raise
            time.sleep(2 ** (attempt + 1))
    assert last_exc is not None
    raise last_exc


def build_generation_payload(
    *,
    model: str,
    prompt: str,
    width: int | None = None,
    height: int | None = None,
    steps: int | None = None,
    guidance: float | None = None,
    n: int = 1,
    seed: int | None = None,
    negative_prompt: str | None = None,
    prompt_upsampling: bool | None = None,
    safety_tolerance: int | str | None = None,
    disable_safety_checker: bool | None = None,
    reference_images: Sequence[str] | None = None,
    image_url: str | None = None,
    output_format: str | None = None,
    response_format: str = "base64",
) -> dict[str, Any]:
    """Build a clean Together /v1/images/generations payload tailored to the model."""
    if not prompt or not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    caps = MODEL_CAPABILITIES.get(model, DEFAULT_CAPABILITIES)
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "n": int(n) if n is not None else 1,
        "response_format": response_format,
    }

    if width is not None and height is not None:
        w, h = validate_dimensions(width, height, multiple=caps.dimension_multiple)
        payload["width"] = w
        payload["height"] = h

    if steps is not None and caps.supports_steps:
        payload["steps"] = int(steps)

    if guidance is not None and caps.supports_guidance:
        payload["guidance"] = float(guidance)

    if seed is not None and int(seed) >= 0:
        payload["seed"] = int(seed)

    if negative_prompt and negative_prompt.strip() and caps.supports_negative_prompt:
        payload["negative_prompt"] = negative_prompt.strip()

    if prompt_upsampling is not None and caps.supports_prompt_upsampling:
        payload["prompt_upsampling"] = bool(prompt_upsampling)

    if safety_tolerance is not None and caps.supports_safety_tolerance:
        coerced = normalize_safety_tolerance(safety_tolerance)
        if coerced is not None:
            payload["safety_tolerance"] = coerced

    if disable_safety_checker is True and caps.supports_disable_safety_checker:
        payload["disable_safety_checker"] = True

    if output_format and output_format.strip():
        payload["output_format"] = output_format.strip().lower()

    refs = [r for r in (reference_images or []) if r]
    if image_url and image_url.strip():
        if caps.supports_image_url:
            payload["image_url"] = image_url.strip()
        elif caps.supports_reference_images:
            refs = [image_url.strip(), *refs]

    if refs:
        if caps.supports_reference_images:
            payload["reference_images"] = refs
        elif caps.supports_image_url and "image_url" not in payload:
            payload["image_url"] = refs[0]

    return payload


class TogetherImageClient:
    """Adapter supporting Together Python SDK v1.x, v2.x/v3.x, and direct REST fallback."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        root_dir: Path | None = None,
        sdk_client: Any = None,
        timeout: int = 120,
    ):
        resolved_key, resolved_url = resolve_credentials(
            api_key_override=api_key,
            base_url_override=base_url,
            root_dir=root_dir,
        )
        self.api_key = resolved_key
        self.base_url = resolved_url
        self.timeout = timeout
        self._sdk_client = sdk_client

    def _ensure_api_key(self) -> str:
        if not _is_valid_secret(self.api_key):
            raise TogetherAPIError(
                "Missing Together AI API key. Add TOGETHER_API_KEY=... to .env "
                "(or set the TOGETHER_API_KEY environment variable, config.ini, or the node's api_key input).",
                status_code=401,
                retryable=False,
            )
        return self.api_key

    def _get_sdk_client(self) -> Any:
        if self._sdk_client is not None:
            return self._sdk_client
        if _TogetherSDK is None:
            return None

        key = self._ensure_api_key()
        init_sig = inspect.signature(_TogetherSDK.__init__)
        init_kwargs: dict[str, Any] = {"api_key": key}
        if "base_url" in init_sig.parameters and self.base_url != DEFAULT_BASE_URL:
            init_kwargs["base_url"] = self.base_url
        self._sdk_client = _TogetherSDK(**init_kwargs)
        return self._sdk_client

    def _call_sdk(self, client: Any, payload: dict[str, Any]) -> Any:
        generate_fn = client.images.generate
        sig = inspect.signature(generate_fn)
        params = sig.parameters

        has_var_kwargs = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )

        # SDK v1.x accepts arbitrary **kwargs directly, BUT defaults e.g. `steps=20`
        # are injected into ImageRequest unless explicitly passed as None so
        # ImageRequest(...).model_dump(exclude_none=True) strips them!
        if has_var_kwargs and "extra_body" not in params:
            v1_kwargs = dict(payload)
            for name, param in params.items():
                if (
                    name not in v1_kwargs
                    and param.kind in (inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                    and param.default is not inspect.Parameter.empty
                    and param.default is not None
                ):
                    v1_kwargs[name] = None
            return generate_fn(**v1_kwargs)

        # SDK v2.x / v3.x uses typed keyword-only parameters + extra_body for extras
        direct_kwargs: dict[str, Any] = {}
        extra_body: dict[str, Any] = {}
        for k, v in payload.items():
            if v is None:
                continue
            if k in params:
                direct_kwargs[k] = v
            else:
                extra_body[k] = v

        if extra_body:
            if "extra_body" in params:
                direct_kwargs["extra_body"] = extra_body
            elif has_var_kwargs:
                direct_kwargs.update(extra_body)
            else:
                # Fallback to REST if the SDK cannot carry required extra fields
                return self._call_rest(payload)

        return generate_fn(**direct_kwargs)

    def _call_rest(self, payload: dict[str, Any]) -> dict[str, Any]:
        key = self._ensure_api_key()
        url = f"{self.base_url.rstrip('/')}/images/generations"
        resp = requests.post(
            url,
            json=payload,
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "User-Agent": "ComfyUI-FLUX-TOGETHER-API",
            },
            timeout=self.timeout,
        )
        if resp.status_code >= 400:
            try:
                err_json = resp.json()
                err_text = str(err_json)
            except ValueError:
                err_text = resp.text[:500]
            exc = requests.HTTPError(err_text, response=resp)
            raise _format_api_error(exc, payload.get("model", "unknown"))
        return resp.json()

    def generate(self, **kwargs: Any) -> torch.Tensor:
        payload = build_generation_payload(**kwargs)
        model = payload["model"]

        def _do_request() -> Any:
            try:
                client = self._get_sdk_client()
                if client is not None:
                    return self._call_sdk(client, payload)
                return self._call_rest(payload)
            except TogetherAPIError:
                raise
            except Exception as exc:
                raise _format_api_error(exc, model) from exc

        response = _run_with_retry(_do_request)
        return decode_image_response(response, timeout=self.timeout)
