"""Run the host dispatch assertions without importing the NPU extension."""

import os
from pathlib import Path
import shlex
import subprocess

import pytest


@pytest.mark.parametrize("module", ["flash_attn_npu", "flash_attn_npu_3", "flash_attn_npu_4"])
def test_910_kv_pack_policy(tmp_path, module):
    source = Path(__file__).with_suffix(".cpp")
    include = source.parents[1] / "csrc" / "ascend910" / module
    binary = tmp_path / source.stem
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    subprocess.run(
        [*compiler, "-std=c++17", "-UNDEBUG", f"-I{include}", str(source), "-o", str(binary)],
        check=True,
    )
    subprocess.run([str(binary)], check=True)
