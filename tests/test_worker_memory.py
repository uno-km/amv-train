# Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""A worker reports measured memory, with or without psutil."""
import sys

import pytest

from amv_train.cluster_trainer import _host_memory_mb


def test_meminfo_is_used_without_psutil(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "psutil", None)
    f = tmp_path / "meminfo"
    f.write_text("MemTotal:  5767168 kB\nMemFree: 100 kB\nMemAvailable:  2097152 kB\n", encoding="ascii")
    assert _host_memory_mb(str(f)) == (5632, 2048)


def test_unreadable_memory_is_an_error_not_a_guess(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "psutil", None)
    with pytest.raises(RuntimeError, match="could not be read"):
        _host_memory_mb(str(tmp_path / "missing"))
