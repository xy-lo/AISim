# SPDX-License-Identifier: Apache-2.0
"""Contracts for the experimental V4.1 H200 cost model."""

import json
from types import SimpleNamespace

import pytest

from aisim_core.sdk import common
from aisim_core.sdk.config import ModelConfig
from aisim_core.sdk.deepseek_v41 import MODEL_PATH
from aisim_core.sdk.models import get_model

pytestmark = pytest.mark.unit


def build(*, system="h200_sxm", depth=0, dp=1, backend="vllm", quant=None):
    database = SimpleNamespace(system=system, backend=backend, version="0.31.0")
    config = ModelConfig(
        tp_size=4, attention_dp_size=dp, moe_tp_size=dp, moe_ep_size=4, nextn=depth, moe_quant_mode=quant
    )
    return get_model(MODEL_PATH, config, backend, database=database)


@pytest.fixture(autouse=True)
def experimental(monkeypatch):
    monkeypatch.setenv("AISIM_DSV41_H200_EXPERIMENTAL", "1")
    monkeypatch.delenv("AISIM_V41_HOST_ENGRAM", raising=False)


def test_opt_in_and_device_boundary(monkeypatch):
    with pytest.raises(NotImplementedError, match="DSpark"):
        build(system="b200_sxm", depth=5)
    monkeypatch.delenv("AISIM_DSV41_H200_EXPERIMENTAL")
    with pytest.raises(NotImplementedError, match="attention_dp_size"):
        build(dp=2)


@pytest.mark.parametrize("depth", [3, 5])
def test_draft_cost_is_generation_only(depth):
    baseline = build()
    draft = build(depth=depth)
    assert len(draft.context_ops) == len(baseline.context_ops)
    assert len(draft.generation_ops) > len(baseline.generation_ops)
    assert draft.get_resident_weights_bytes() > baseline.get_resident_weights_bytes()


@pytest.mark.parametrize("depth", [3, 5])
@pytest.mark.parametrize("dp", [1, 2])
def test_draft_experts_count_attention_dp_once(depth, dp):
    model = build(depth=depth, dp=dp)
    ops = [json.loads(op._spec_json()) for op in model.generation_ops]
    experts = [op["TokenScale"] for op in ops if "TokenScale" in op and "Moe" in op["TokenScale"]["op"]]
    assert len(experts) == 3
    for scale in experts:
        # One target round has depth + 1 positions per lane. Only the
        # native MoE query gathers draft positions across DP ranks.
        assert (depth + 1) * scale["numerator"] == depth * scale["denominator"]
        assert scale["op"]["Moe"]["attention_dp_size"] == dp


def test_reject_unsupported_depth():
    with pytest.raises(NotImplementedError, match="DSpark"):
        build(depth=2)


def test_quantization_override():
    assert build().config.moe_quant_mode == common.MoEQuantMode.w4a16_mxfp4
    assert build(quant=common.MoEQuantMode.bfloat16).config.moe_quant_mode == common.MoEQuantMode.bfloat16


@pytest.mark.parametrize("dp", [1, 2])
def test_host_removes_only_one_table_shard(monkeypatch, dp):
    device = build(dp=dp)
    monkeypatch.setenv("AISIM_V41_HOST_ENGRAM", "1")
    host = build(dp=dp)
    # Shard each table separately, rounding up rows before multiplying by row size.
    descriptor = device.extra_params
    row_size = descriptor.engram_head_dim + (descriptor.engram_head_dim + 31) // 32
    ranks = 4 * dp
    rows = sum((size + ranks - 1) // ranks for size in descriptor.engram_num_embeddings)
    assert device.get_resident_weights_bytes() - host.get_resident_weights_bytes() == rows * row_size
    assert host.get_additional_activation_bytes(128) == device.get_additional_activation_bytes(128)
