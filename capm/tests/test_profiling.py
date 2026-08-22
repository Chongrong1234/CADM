"""utils.profiling：NVTX 标注与 torch.profiler 开关行为。"""

import os

import utils.profiling as profiling


def test_nvtx_range_noop_without_nvtx(monkeypatch):
    monkeypatch.setattr(profiling, "nvtx", None)
    with profiling.nvtx_range("noop"):
        pass  # 不应抛异常


def test_nvtx_range_roundtrip_with_nvtx():
    if profiling.nvtx is None:
        return  # 环境未装 nvtx 时跳过
    with profiling.nvtx_range("roundtrip", color="green"):
        pass


def test_profiling_enabled_flag_and_env(monkeypatch):
    monkeypatch.delenv(profiling._ENV_FLAG, raising=False)
    assert not profiling.profiling_enabled()
    assert profiling.profiling_enabled(True)
    assert not profiling.profiling_enabled(False)
    monkeypatch.setenv(profiling._ENV_FLAG, "1")
    assert profiling.profiling_enabled()


def test_profile_run_disabled_yields_none(tmp_path, monkeypatch):
    monkeypatch.delenv(profiling._ENV_FLAG, raising=False)
    with profiling.profile_run("off", enabled=False, out_dir=str(tmp_path)) as prof:
        assert prof is None
    assert os.listdir(tmp_path) == []


def test_profile_run_enabled_writes_trace(tmp_path):
    import torch

    with profiling.profile_run("on", enabled=True, out_dir=str(tmp_path)) as prof:
        assert prof is not None
        (torch.ones(8, 8) @ torch.ones(8, 8)).sum().item()
    traces = [name for name in os.listdir(tmp_path) if name.endswith(".trace.json.gz")]
    assert traces, "启用后应写出 chrome trace"
