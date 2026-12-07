from __future__ import annotations

import asyncio
import base64
import importlib
import io
import json
import sys
import types
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import requests
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT.parent))

# Load package via its folder name (ComfyUI-FLUX-TOGETHER-API uses hyphens, so load via spec)
def _load_package(alias: str = "comfyui_flux_together_pkg"):
    spec = importlib.util.spec_from_file_location(
        alias,
        REPO_ROOT / "__init__.py",
        submodule_search_locations=[str(REPO_ROOT)],
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[alias] = module
    spec.loader.exec_module(module)
    return module


PKG = _load_package()
TC = importlib.import_module("comfyui_flux_together_pkg.nodes.together_client")
API = importlib.import_module("comfyui_flux_together_pkg.nodes.api_node")


def _make_b64_png(width: int = 32, height: int = 32, mode: str = "RGB") -> str:
    if mode == "RGBA":
        img = Image.new("RGBA", (width, height), color=(10, 120, 240, 128))
    elif mode == "L":
        img = Image.new("L", (width, height), color=200)
    elif mode == "P":
        img = Image.new("RGB", (width, height), color=(40, 200, 90)).convert("P")
    else:
        img = Image.new("RGB", (width, height), color=(255, 64, 32))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


# ---------------------------------------------------------------------------
# 1. Credential resolution & security tests
# ---------------------------------------------------------------------------


def test_resolve_credentials_precedence_and_placeholders(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("TOGETHER_API_KEY", raising=False)
    monkeypatch.delenv("TOGETHER_BASE_URL", raising=False)

    # Placeholder config.ini should NOT be accepted as a valid key
    (tmp_path / "config.ini").write_text(
        "[API]\nAPI_KEY = XXXXXX\nBASE_URL = https://custom.example/v1\n",
        encoding="utf-8",
    )
    key, base_url = TC.resolve_credentials(root_dir=tmp_path)
    assert key == ""
    assert base_url == "https://custom.example/v1"

    # INI-style .env (matching user's .env format) overrides placeholder config.ini
    (tmp_path / ".env").write_text(
        "[API]\nAPI_KEY = dotenv_secret_123\nBASE_URL = https://env.example/v1\n",
        encoding="utf-8",
    )
    key, base_url = TC.resolve_credentials(root_dir=tmp_path)
    assert key == "dotenv_secret_123"
    assert base_url == "https://env.example/v1"

    # Standard TOGETHER_API_KEY env var overrides .env and config.ini
    monkeypatch.setenv("TOGETHER_API_KEY", "env_var_secret_456")
    key, _ = TC.resolve_credentials(root_dir=tmp_path)
    assert key == "env_var_secret_456"

    # Explicit node override wins over all
    key, _ = TC.resolve_credentials(api_key_override="node_secret_789", root_dir=tmp_path)
    assert key == "node_secret_789"


def test_config_ini_legacy_together_api_key_supported(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("TOGETHER_API_KEY", raising=False)
    (tmp_path / "config.ini").write_text(
        "[API]\ntogether_api_key = legacy_ini_secret\n",
        encoding="utf-8",
    )
    key, base_url = TC.resolve_credentials(root_dir=tmp_path)
    assert key == "legacy_ini_secret"
    assert base_url == TC.DEFAULT_BASE_URL


# ---------------------------------------------------------------------------
# 2. Payload normalization & Issue #5 fix
# ---------------------------------------------------------------------------


def test_safety_tolerance_coerced_to_int_and_validated():
    assert TC.normalize_safety_tolerance("0") == 0
    assert TC.normalize_safety_tolerance("2") == 2
    assert TC.normalize_safety_tolerance(6) == 6
    with pytest.raises(ValueError):
        TC.normalize_safety_tolerance("7")
    with pytest.raises(ValueError):
        TC.normalize_safety_tolerance("-1")
    with pytest.raises(ValueError):
        TC.normalize_safety_tolerance("invalid")


def test_payload_flux11_pro_sends_int_safety_tolerance_and_omits_neg_seed():
    payload = TC.build_generation_payload(
        model="black-forest-labs/FLUX.1.1-pro",
        prompt="a red cube",
        width=1024,
        height=1024,
        steps=1,
        prompt_upsampling=True,
        safety_tolerance="2",
        seed=-1,
    )
    assert payload["model"] == "black-forest-labs/FLUX.1.1-pro"
    assert payload["safety_tolerance"] == 2
    assert isinstance(payload["safety_tolerance"], int)
    assert payload["prompt_upsampling"] is True
    assert "seed" not in payload
    assert "steps" not in payload  # FLUX.1.1-pro ignores/disallows custom steps
    assert payload["response_format"] == "base64"


def test_payload_flux2_dev_uses_guidance_and_reference_images():
    uri = "data:image/png;base64," + _make_b64_png()
    payload = TC.build_generation_payload(
        model="black-forest-labs/FLUX.2-dev",
        prompt="edit image",
        width=1024,
        height=768,
        steps=24,
        guidance=3.5,
        seed=42,
        image_url=uri,
    )
    assert payload["guidance"] == 3.5
    assert "guidance_scale" not in payload
    assert payload["steps"] == 24
    assert payload["seed"] == 42
    assert payload["reference_images"] == [uri]
    assert "image_url" not in payload
    assert "prompt_upsampling" not in payload


def test_payload_flux2_pro_omits_unsupported_prompt_upsampling():
    payload = TC.build_generation_payload(
        model="black-forest-labs/FLUX.2-pro",
        prompt="coffee cup",
        width=512,
        height=512,
        steps=28,
        guidance=2.5,
        prompt_upsampling=True,
        safety_tolerance="2",
        seed=456,
    )
    assert payload["model"] == "black-forest-labs/FLUX.2-pro"
    assert "prompt_upsampling" not in payload
    assert "steps" not in payload
    assert "guidance" not in payload
    assert "safety_tolerance" not in payload
    assert payload["seed"] == 456


def test_payload_kontext_routes_to_image_url():
    uri = "data:image/png;base64," + _make_b64_png()
    payload = TC.build_generation_payload(
        model="black-forest-labs/FLUX.1-kontext-pro",
        prompt="add sunglasses",
        width=1024,
        height=1024,
        steps=20,
        guidance=3.5,
        reference_images=[uri],
    )
    assert payload["image_url"] == uri
    assert "reference_images" not in payload


# ---------------------------------------------------------------------------
# 3. Together SDK v1.x, v2.x/v3.x, and REST compatibility
# ---------------------------------------------------------------------------


def test_sdk_v1_kwargs_dispatch():
    captured = {}

    class FakeV1Images:
        def generate(self, *, prompt, model, steps=20, seed=None, n=1, height=1024, width=1024, negative_prompt=None, **kwargs):
            captured.update({"prompt": prompt, "model": model, "steps": steps, "width": width, "height": height, **kwargs})
            return types.SimpleNamespace(
                data=[types.SimpleNamespace(b64_json=_make_b64_png(64, 64, "RGBA"), url=None)]
            )

    fake_sdk = types.SimpleNamespace(images=FakeV1Images())
    client = TC.TogetherImageClient(api_key="test_key", sdk_client=fake_sdk)
    tensor = client.generate(
        model="black-forest-labs/FLUX.1.1-pro",
        prompt="cube",
        width=512,
        height=512,
        safety_tolerance="3",
        prompt_upsampling=True,
        seed=-1,
    )
    assert captured["safety_tolerance"] == 3
    assert isinstance(captured["safety_tolerance"], int)
    assert captured["prompt_upsampling"] is True
    assert captured["steps"] is None  # Must override SDK v1 default steps=20 so exclude_none strips it
    assert "seed" not in captured
    assert tensor.shape == (1, 64, 64, 3)  # RGBA converted cleanly to RGB
    assert tensor.dtype == torch.float32


def test_sdk_v2_v3_strict_typed_extra_body_dispatch():
    captured = {}

    class FakeV3Images:
        # Strict OpenAPI signature: NO **kwargs, rejects None, accepts extra_body
        def generate(
            self,
            *,
            prompt: str,
            model: str,
            width: int = 1024,
            height: int = 1024,
            steps: int = 20,
            n: int = 1,
            seed: int = 0,
            response_format: str = "base64",
            extra_body: dict | None = None,
        ):
            for k, v in locals().items():
                if k != "self" and v is None and k != "extra_body":
                    raise TypeError(f"SDK v3 forbids None for {k}")
            captured["direct"] = {
                "prompt": prompt,
                "model": model,
                "width": width,
                "height": height,
                "n": n,
                "response_format": response_format,
            }
            captured["extra_body"] = extra_body
            return types.SimpleNamespace(
                data=[
                    types.SimpleNamespace(b64_json=_make_b64_png(32, 32, "L"), url=None),
                    types.SimpleNamespace(b64_json=_make_b64_png(32, 32, "P"), url=None),
                ]
            )

    fake_sdk = types.SimpleNamespace(images=FakeV3Images())
    client = TC.TogetherImageClient(api_key="test_key", sdk_client=fake_sdk)
    tensor = client.generate(
        model="black-forest-labs/FLUX.1.1-pro",
        prompt="two cubes",
        width=512,
        height=512,
        n=2,
        safety_tolerance="4",
        prompt_upsampling=False,
        seed=-1,
    )
    assert captured["extra_body"] == {
        "prompt_upsampling": False,
        "safety_tolerance": 4,
    }
    assert tensor.shape == (2, 32, 32, 3)


def test_rest_fallback_and_url_decoding(monkeypatch):
    monkeypatch.setattr(TC, "_TogetherSDK", None)
    png_bytes = base64.b64decode(_make_b64_png(48, 48, "RGB"))

    fake_post_resp = mock.MagicMock()
    fake_post_resp.status_code = 200
    fake_post_resp.json.return_value = {"data": [{"url": "https://cdn.example/out.png"}]}

    fake_get_resp = mock.MagicMock()
    fake_get_resp.content = png_bytes
    fake_get_resp.raise_for_status.return_value = None

    with mock.patch.object(TC.requests, "post", return_value=fake_post_resp) as m_post, mock.patch.object(
        TC.requests, "get", return_value=fake_get_resp
    ) as m_get:
        client = TC.TogetherImageClient(api_key="test_rest_key")
        tensor = client.generate(
            model="black-forest-labs/FLUX.2-pro",
            prompt="sunset",
            width=512,
            height=512,
        )
        assert m_post.call_count == 1
        assert m_get.call_count == 1
        assert tensor.shape == (1, 48, 48, 3)


def test_retry_on_503_and_fail_fast_on_403(monkeypatch):
    # Fail fast on 403 third_party_data_sharing_blocked (no retries!)
    calls_403 = {"n": 0}

    class Fake403Error(Exception):
        status_code = 403

    class Fake403Images:
        def generate(self, **kwargs):
            calls_403["n"] += 1
            raise Fake403Error("third_party_data_sharing_blocked")

    client_403 = TC.TogetherImageClient(
        api_key="secret_never_leak",
        sdk_client=types.SimpleNamespace(images=Fake403Images()),
    )
    with pytest.raises(TC.TogetherAPIError) as exc_info:
        client_403.generate(
            model="black-forest-labs/FLUX.2-pro",
            prompt="test",
            width=512,
            height=512,
        )
    assert calls_403["n"] == 1
    assert "settings/privacy" in str(exc_info.value)
    assert "secret_never_leak" not in str(exc_info.value)

    # Retry transient 503 and succeed on second attempt
    calls_503 = {"n": 0}

    class Fake503Error(Exception):
        status_code = 503

    class FakeFlakyImages:
        def generate(self, **kwargs):
            calls_503["n"] += 1
            if calls_503["n"] == 1:
                raise Fake503Error("Service Unavailable")
            return types.SimpleNamespace(
                data=[types.SimpleNamespace(b64_json=_make_b64_png(32, 32), url=None)]
            )

    monkeypatch.setattr(TC, "_HAS_TENACITY", False)
    monkeypatch.setattr(TC.time, "sleep", lambda _s: None)
    client_503 = TC.TogetherImageClient(
        api_key="test_key",
        sdk_client=types.SimpleNamespace(images=FakeFlakyImages()),
    )
    tensor = client_503.generate(
        model="black-forest-labs/FLUX.2-dev",
        prompt="retry test",
        width=512,
        height=512,
    )
    assert calls_503["n"] == 2
    assert tensor.shape == (1, 32, 32, 3)


# ---------------------------------------------------------------------------
# 4. ComfyUI V1 & V3 Dual Compatibility + Saved Workflow Check
# ---------------------------------------------------------------------------


def test_v1_nodes_preserve_legacy_workflow_widget_order():
    workflow = json.loads((REPO_ROOT / "workflows" / "workflow_together.json").read_text(encoding="utf-8"))
    workflow_nodes = {n["type"]: n for n in workflow["nodes"] if "TOGETHER" in n["type"]}

    # Verify all 3 legacy node IDs exist in NODE_CLASS_MAPPINGS
    for node_id in ("FluxPro11_TOGETHER", "FluxDev_TOGETHER", "FluxPro_TOGETHER"):
        assert node_id in API.NODE_CLASS_MAPPINGS
        assert node_id in API.NODE_DISPLAY_NAME_MAPPINGS
        assert node_id in workflow_nodes

    # Verify exact required + seed order matches workflow_together.json
    p11_in = API.FluxPro11.INPUT_TYPES()
    assert list(p11_in["required"].keys()) == [
        "prompt",
        "width",
        "height",
        "prompt_upsampling",
        "steps",
        "safety_tolerance",
    ]
    assert list(p11_in["optional"].keys())[0] == "seed"

    dev_in = API.FluxDev.INPUT_TYPES()
    assert list(dev_in["required"].keys()) == [
        "prompt",
        "width",
        "height",
        "steps",
        "prompt_upsampling",
        "safety_tolerance",
        "guidance",
    ]
    assert list(dev_in["optional"].keys())[0] == "seed"

    pro_in = API.FluxPro.INPUT_TYPES()
    assert list(pro_in["required"].keys()) == [
        "prompt",
        "width",
        "height",
        "steps",
        "prompt_upsampling",
        "safety_tolerance",
        "guidance",
        "interval",
    ]
    assert list(pro_in["optional"].keys())[0] == "seed"


def test_v1_nodes_execute_all_five_nodes():
    fake_tensor = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
    ref_img = torch.ones((1, 32, 32, 3), dtype=torch.float32) * 0.5

    with mock.patch.object(TC.TogetherImageClient, "generate", return_value=fake_tensor) as m_gen:
        out1 = API.FluxPro11().generate_image("p", 512, 512, True, 1, "2", seed=123)
        out2 = API.FluxDev().generate_image("p", 512, 512, 20, True, "2", 3.5, seed=123)
        out3 = API.FluxPro().generate_image("p", 512, 512, 20, True, "2", 2.5, 2, seed=123)
        out4 = API.Flux2Together().generate_image(
            TC.FLUX_MODELS[0], "p", 512, 512, 20, 3.5, 1, -1, False, reference_image_1=ref_img
        )
        out5 = API.FluxKontextTogether().generate_image(
            ref_img, "edit", TC.KONTEXT_EDIT_MODELS[0], 512, 512, 20, 3.5, -1, False
        )
        assert m_gen.call_count == 5
        for out in (out1, out2, out3, out4, out5):
            assert isinstance(out, tuple) and len(out) == 1
            assert out[0].shape == (1, 64, 64, 3)


def test_v3_entrypoint_when_comfy_api_present():
    if not API.HAS_COMFY_V3:
        pytest.skip("comfy_api.latest not installed in this Python environment")

    assert hasattr(PKG, "comfy_entrypoint")
    assert not hasattr(PKG, "NODE_CLASS_MAPPINGS")

    ext = asyncio.run(PKG.comfy_entrypoint())
    node_classes = asyncio.run(ext.get_node_list())
    node_ids = [cls.GET_SCHEMA().node_id for cls in node_classes]
    assert all(cls.GET_SCHEMA().is_api_node is False for cls in node_classes)
    assert node_ids == [
        "FluxPro11_TOGETHER",
        "FluxDev_TOGETHER",
        "FluxPro_TOGETHER",
        "Flux2_TOGETHER",
        "FluxKontext_TOGETHER",
    ]

    fake_tensor = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
    with mock.patch.object(TC.TogetherImageClient, "generate", return_value=fake_tensor):
        out = node_classes[0].execute("test", 512, 512, True, 1, "2", seed=1)
        assert out.args[0].shape == (1, 64, 64, 3)


def test_v1_fallback_when_comfy_api_absent(monkeypatch):
    # Simulate an older ComfyUI without comfy_api
    monkeypatch.setitem(sys.modules, "comfy_api", None)
    monkeypatch.setitem(sys.modules, "comfy_api.latest", None)
    for key in list(sys.modules):
        if key.startswith("comfyui_flux_v1_sim"):
            monkeypatch.delitem(sys.modules, key, raising=False)

    pkg_v1 = _load_package("comfyui_flux_v1_sim")
    assert hasattr(pkg_v1, "NODE_CLASS_MAPPINGS")
    assert hasattr(pkg_v1, "NODE_DISPLAY_NAME_MAPPINGS")
    assert not hasattr(pkg_v1, "comfy_entrypoint")
    assert set(pkg_v1.NODE_CLASS_MAPPINGS.keys()) == {
        "FluxPro11_TOGETHER",
        "FluxDev_TOGETHER",
        "FluxPro_TOGETHER",
        "Flux2_TOGETHER",
        "FluxKontext_TOGETHER",
    }
