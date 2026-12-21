# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare A3 commit and the Triton path on packed, strided GDN pages."""

import pytest
import torch

pytest.importorskip("torch_npu")

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.gdn_recoverssm_test_utils import (  # noqa: E402
    npu_device,
    packed_layer,
)
from vllm_ascend.ops.triton.gdn.gdn_recoverssm_commit import gdn_recoverssm_commit  # noqa: E402

npu = pytest.fixture(npu_device, name="npu")


@pytest.mark.parametrize("window", [4, 6, 8])
@torch.inference_mode()
def test_native_commit_pages(npu, window, monkeypatch):
    pytest.importorskip("vllm_ascend.vllm_ascend_C")
    if not hasattr(torch.ops._C_ascend, "gdn_recoverssm_commit_a3"):
        pytest.skip("This build does not provide A3 GDN commit")

    def index(values):
        return torch.tensor(values, dtype=torch.int32, device=npu)

    # Cover source-as-boundary, identical final/boundary, an extra destination,
    # null and negative sources, zero accepted tokens and null destination.
    src = index([[p] + [0] * (window - 1) for p in (1, 2, 3, 4, 5, 6, 0, -1)])[:, 0]
    plan = (
        index([window, 2, 3, 1, 0, 1, 2, 1]),
        index([7, 2, 3, 4, 5, 0, 6, 6]),
        index([1, 2, 8, 0, 0, 0, 0, 0]),
        index([window - 1, 2, 1, 0, 0, 0, 0, 0]),
    )
    layers = []
    for channel_first in (True, False):
        layer, _ = packed_layer(npu, 9, 16, 32, 128, 128, window, torch.float32, channel_first)
        _, state, replay = layer.kv_cache
        state.normal_(0, 0.1)
        replay.normal_(0, 0.2)
        replay[..., -1].fill_(0.982)
        layers.append((state, replay))
    table = torch.tensor(
        [[[t.data_ptr() for t in group], [t.stride(0) for t in group]] for group in zip(*layers)],
        device=npu,
        dtype=torch.int64,
    )
    initial = [(s.clone(), r.clone()) for s, r in layers]

    def run(addresses):
        gdn_recoverssm_commit(*layers[0], addresses, src, *plan, spec_query_len=window, align_mode=True)

    # Padding the layer axis keeps the same valid per-layer addresses while
    # forcing the fallback through the original strided table views.
    fallback_table = torch.empty((2, 2, 3), device=npu, dtype=torch.int64)[:, :, :2]
    fallback_table.copy_(table)
    run(fallback_table)
    reference = [s.clone() for s, _ in layers]
    calls = []
    native = torch.ops._C_ascend.gdn_recoverssm_commit_a3

    def counted(*args):
        calls.append(True)
        native(*args)

    monkeypatch.setattr(torch.ops._C_ascend, "gdn_recoverssm_commit_a3", counted)

    def reset():
        for (state, _), (original, _) in zip(layers, initial):
            state.copy_(original)

    def check_pages():
        for (state, replay), expected, (_, records) in zip(layers, reference, initial):
            torch.testing.assert_close(state.cpu(), expected.cpu(), atol=2e-6, rtol=2e-5)
            assert torch.equal(replay.cpu(), records.cpu())

    reset()
    run(table)
    assert calls == [True]
    check_pages()

    # Reset in place so graph replay sees the original source pages at the
    # addresses captured by the device table, including the aliased boundary.
    reset()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        run(table)
    assert len(calls) == 2
    reset()
    graph.replay()
    check_pages()
