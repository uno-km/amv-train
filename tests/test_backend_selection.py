# Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""A backend is only offered under a GPU name when the GPU really does the work."""
import pytest

import amv_train.backend as backend


def test_listed_vulkan_backend_is_really_active():
    vulkan = backend._BACKENDS.get("vulkan")
    assert vulkan is None or vulkan.is_vulkan_active


def test_auto_never_selects_the_cpu_under_a_gpu_name():
    before = backend._ACTIVE_BACKEND_VAR.get()
    try:
        assert "cpu_fallback" not in backend.set_backend("auto").name
    finally:
        backend._ACTIVE_BACKEND_VAR.set(before)


@pytest.mark.parametrize("name,hint", [("vulkan", "pip install amv-runtime"), ("amuda", "not on PyPI")])
def test_missing_gpu_backend_stops_with_cause_and_action(monkeypatch, name, hint):
    monkeypatch.setattr(backend, "_BACKENDS", {"python": backend._BACKENDS["python"]})
    monkeypatch.setitem(backend._UNAVAILABLE, name, "test cause")
    for call in (backend.set_backend, backend.get_backend):
        with pytest.raises(ValueError) as info:
            call(name)
        assert "[Cause] test cause" in str(info.value)
        assert hint in str(info.value)


@pytest.mark.parametrize("cause,action", [
    ("amv-runtime is not installed", "pip install amv-runtime"),
    ("amv-runtime is installed, but libameva_vulkan.so could not be loaded", "no published download"),
    ("amv-runtime is installed, but it found no usable Vulkan GPU", "ameva-vulkan doctor"),
    ("Vulkan initialisation failed: OSError: x", "ameva-vulkan doctor"),
    ("[amv-train:VulkanBackend] NumPy is missing", "pip install numpy"),
])
def test_vulkan_action_follows_the_cause(monkeypatch, cause, action):
    monkeypatch.setattr(backend, "_BACKENDS", {"python": backend._BACKENDS["python"]})
    monkeypatch.setitem(backend._UNAVAILABLE, "vulkan", cause)
    with pytest.raises(ValueError) as info:
        backend.set_backend("vulkan")
    message = str(info.value)
    assert action in message.split("[Action]")[1]
    if action != "pip install amv-runtime":
        assert "pip install amv-runtime" not in message
