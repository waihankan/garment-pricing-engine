"""CPU contract tests and optional integration tests for the external artifact bundle."""

import inspect
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import inference_api as api


def test_public_signatures():
    expected = {
        "predict_brand": ["image_path", "category"],
        "predict_garment": ["image_path", "category"],
        "predict_price_quantiles": ["brand_or_probs", "category"],
    }
    assert set(api.__all__) == set(expected)
    for name, params in expected.items():
        assert list(inspect.signature(getattr(api, name)).parameters) == params


def test_import_without_artifacts(tmp_path):
    env = dict(os.environ, GARMENT_STUDY=str(tmp_path))
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import inference_api as api
assert "torch" not in sys.modules
for function in (api.predict_brand, api.predict_garment, api.predict_price_quantiles):
    try:
        function("unknown", "shirt")
    except FileNotFoundError as error:
        assert "GARMENT_STUDY" in str(error)
    else:
        raise AssertionError("Expected a missing artifact")
""",
        ],
        env=env,
        check=True,
    )


def artifact(relative):
    root = os.environ.get("GARMENT_STUDY")
    if not root or not (Path(root) / relative).is_file():
        pytest.skip(f"Requires external {relative}")


def test_frozen_catalog():
    artifact("output/price_lock.json")
    result = api.predict_price_quantiles({"unknown": 1.0}, "shirt")
    assert result == api.predict_price_quantiles("unknown", "shirt")
    usd = list(result["usd"].values())
    assert len(usd) == 5 and usd == sorted(usd) and usd[0] > 0
    np.testing.assert_allclose(np.log(usd), list(result["log_usd"].values()))


def test_frozen_visual_api(tmp_path):
    artifact("stage1_v2/artifacts/train_gallery.npz")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA for photo inference")
    from PIL import Image

    path = tmp_path / "sample.png"
    Image.new("RGB", (576, 768), "gray").save(path)
    brand = api.predict_brand(path, "jacket")
    assert sum(brand["probabilities"].values()) == pytest.approx(brand["p_known"])
    result = api.predict_garment(path, "jacket")
    assert result["recognition"] == brand
    assert result["quantiles"] == api.predict_price_quantiles(brand, "jacket")
    assert result["predicted_usd"] > 0
