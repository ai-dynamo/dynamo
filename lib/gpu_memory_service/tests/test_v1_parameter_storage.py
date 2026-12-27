# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import gc

import pytest
from _deps import HAS_GMS, HAS_TORCH

if not HAS_GMS:
    pytest.skip(
        "gpu_memory_service package is not available in this test image",
        allow_module_level=True,
    )

if not HAS_TORCH:
    pytest.skip("PyTorch is required", allow_module_level=True)

import torch
from gpu_memory_service.v1.client import parameter_storage
from gpu_memory_service.v1.client.mapping import LocalMapping
from gpu_memory_service.v1.client.parameter_storage import (
    copy_non_parameter_tensors_to_default_allocator,
    unused_live_blocks,
)
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode
from torch.func import grad

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.none,
    pytest.mark.gpu_0,
]


def test_copy_out_preserves_tensorimpls_and_nonparameter_aliases() -> None:
    model = torch.nn.Module()
    draft_model = torch.nn.Module()
    source = torch.arange(64, dtype=torch.float32)
    source_storage = source.untyped_storage()
    model.weight = torch.nn.Parameter(source[:32])
    model.overlapping_weight = torch.nn.Parameter(source[16:40])
    model.strided_weight = torch.nn.Parameter(source[32:52:2])
    draft_model.weight = torch.nn.Parameter(source[60:64])
    model.register_buffer("overlap", model.weight[8:24])
    model.overlap_alias = model.overlap[4:12]
    model.register_buffer(
        "empty_view",
        torch.empty(0, dtype=torch.float32).set_(
            source_storage,
            44,
            (0, 3),
            (5, 1),
        ),
    )
    model.register_buffer(
        "disjoint",
        torch.empty(0, dtype=torch.float32).set_(
            source_storage,
            48,
            (4,),
            (1,),
        ),
    )
    workspace = torch.empty(0, dtype=torch.float32).set_(
        source_storage,
        56,
        (4,),
        (1,),
    )
    outside = torch.arange(8, dtype=torch.float32)
    outside_storage = int(outside.untyped_storage()._cdata)
    del source

    mapping = LocalMapping(
        "mixed",
        source_storage.nbytes(),
        source_storage.nbytes(),
        source_storage.data_ptr(),
        source_storage.nbytes(),
    )
    tensor_impls = {
        name: int(tensor._cdata)
        for name, tensor in (
            ("weight", model.weight),
            ("overlapping_weight", model.overlapping_weight),
            ("strided_weight", model.strided_weight),
            ("draft_weight", draft_model.weight),
            ("overlap", model.overlap),
            ("overlap_alias", model.overlap_alias),
            ("empty_view", model.empty_view),
            ("disjoint", model.disjoint),
            ("workspace", workspace),
        )
    }
    original_storage = int(source_storage._cdata)
    empty_layout = (
        model.empty_view.storage_offset(),
        model.empty_view.shape,
        model.empty_view.stride(),
    )

    accounting = copy_non_parameter_tensors_to_default_allocator(
        (model, draft_model),
        (mapping,),
    )

    assert {
        name: int(tensor._cdata)
        for name, tensor in (
            ("weight", model.weight),
            ("overlapping_weight", model.overlapping_weight),
            ("strided_weight", model.strided_weight),
            ("draft_weight", draft_model.weight),
            ("overlap", model.overlap),
            ("overlap_alias", model.overlap_alias),
            ("empty_view", model.empty_view),
            ("disjoint", model.disjoint),
            ("workspace", workspace),
        )
    } == tensor_impls
    assert int(model.weight.untyped_storage()._cdata) == original_storage
    assert int(model.overlapping_weight.untyped_storage()._cdata) == original_storage
    assert int(model.strided_weight.untyped_storage()._cdata) == original_storage
    assert int(draft_model.weight.untyped_storage()._cdata) == original_storage
    assert int(model.empty_view.untyped_storage()._cdata) != original_storage
    assert (
        model.empty_view.storage_offset(),
        model.empty_view.shape,
        model.empty_view.stride(),
    ) == empty_layout
    assert int(model.overlap.untyped_storage()._cdata) != original_storage
    assert (
        model.overlap.untyped_storage()._cdata
        == model.overlap_alias.untyped_storage()._cdata
    )
    assert (
        model.disjoint.untyped_storage()._cdata
        != model.overlap.untyped_storage()._cdata
    )
    assert int(workspace.untyped_storage()._cdata) != original_storage
    assert workspace.untyped_storage()._cdata != model.disjoint.untyped_storage()._cdata
    assert int(outside.untyped_storage()._cdata) == outside_storage
    assert outside.tolist() == list(map(float, range(8)))
    assert model.weight.tolist() == list(map(float, range(32)))
    assert draft_model.weight.tolist() == list(map(float, range(60, 64)))
    assert model.overlap.tolist() == list(map(float, range(8, 24)))
    assert model.disjoint.tolist() == [48.0, 49.0, 50.0, 51.0]
    assert workspace.tolist() == [56.0, 57.0, 58.0, 59.0]

    with torch.inference_mode():
        model.overlap_alias.fill_(23)
    assert model.overlap.tolist()[4:12] == [23.0] * 8
    assert model.weight.tolist()[12:20] == list(map(float, range(12, 20)))
    assert accounting == (55 * 4, (16 + 4 + 4) * 4)


def _mapping(name: str, base: int, size: int) -> LocalMapping:
    return LocalMapping(name, size, size, base, size)


def _model_over_one_storage() -> tuple[torch.nn.Module, torch.UntypedStorage]:
    model = torch.nn.Module()
    source = torch.arange(16, dtype=torch.float32)
    storage = source.untyped_storage()
    model.weight = torch.nn.Parameter(source[:8])
    model.register_buffer(
        "buffer",
        torch.empty(0, dtype=torch.float32).set_(storage, 8, (8,), (1,)),
    )
    return model, storage


def test_copy_out_follows_storage_across_adjacent_mappings() -> None:
    model, storage = _model_over_one_storage()
    base, half = storage.data_ptr(), storage.nbytes() // 2
    original_storage = int(storage._cdata)

    accounting = copy_non_parameter_tensors_to_default_allocator(
        (model,),
        (_mapping("first", base, half), _mapping("second", base + half, half)),
    )

    assert int(model.weight.untyped_storage()._cdata) == original_storage
    assert int(model.buffer.untyped_storage()._cdata) != original_storage
    assert model.buffer.tolist() == list(map(float, range(8, 16)))
    assert accounting == (8 * 4, 8 * 4)


def test_storage_across_an_unmapped_gap_is_not_gms_owned() -> None:
    model, storage = _model_over_one_storage()
    base, quarter = storage.data_ptr(), storage.nbytes() // 4
    original_storage = int(storage._cdata)

    accounting = copy_non_parameter_tensors_to_default_allocator(
        (model,),
        (
            _mapping("first", base, 2 * quarter),
            _mapping("after-gap", base + 3 * quarter, quarter),
        ),
    )

    assert int(model.buffer.untyped_storage()._cdata) == original_storage
    assert accounting == (0, 0)


def test_copy_out_ignores_instances_of_unhashable_classes() -> None:
    class UnhashableMeta(type):
        __hash__ = None

    class Unrelated(metaclass=UnhashableMeta):
        pass

    instance = Unrelated()
    assert gc.is_tracked(instance)
    assert copy_non_parameter_tensors_to_default_allocator((), ()) == (0, 0)


def test_discovery_skips_subclass_dispatch_for_metadata() -> None:
    calls = []

    class Wrapped(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            calls.append(func)
            return NotImplemented

    unrelated = torch.zeros(1).as_subclass(Wrapped)
    assert copy_non_parameter_tensors_to_default_allocator((), ()) == (0, 0)
    assert type(unrelated) is Wrapped
    assert not calls


def test_copy_out_skips_uninitialized_parameters() -> None:
    layer = torch.nn.LazyLinear(10)
    assert copy_non_parameter_tensors_to_default_allocator((), ()) == (0, 0)
    assert layer.has_uninitialized_params()


def test_copy_out_skips_tensors_without_device_storage() -> None:
    """The process-wide scan can see torch.compile FakeTensors, meta tensors and
    wrapper subclasses; none of them can be GMS-backed."""
    everything = (_mapping("all", 0, 1 << 62),)
    bases = (0,)

    def not_owned(tensor: torch.Tensor) -> bool:
        return parameter_storage._containing_mapping(tensor, everything, bases) is None

    with FakeTensorMode():
        fake = torch.empty(4)
    assert not_owned(fake)
    assert not_owned(torch.empty(4, device="meta"))
    with FunctionalTensorMode():
        functional = FunctionalTensor.to_functional(torch.empty(4))
    assert not_owned(functional)

    wrapped = []

    def record(x: torch.Tensor) -> torch.Tensor:
        wrapped.append(not_owned(x))
        return x.sum()

    grad(record)(torch.ones(3))
    assert wrapped == [True]


def test_copy_out_reports_each_copy_without_collecting(monkeypatch) -> None:
    model, storage = _model_over_one_storage()
    workspace = torch.empty(0, dtype=torch.float32).set_(storage, 12, (4,), (1,))
    collections = []
    monkeypatch.setattr(gc, "collect", lambda *args: collections.append(args))
    copied: list = []

    accounting = copy_non_parameter_tensors_to_default_allocator(
        (model,),
        (_mapping("all", storage.data_ptr(), storage.nbytes()),),
        collect_garbage=False,
        copied=copied,
    )

    assert collections == []
    assert accounting == (8 * 4, 8 * 4)
    assert [
        (nbytes, {int(t._cdata) for t in tensors}) for nbytes, tensors in copied
    ] == [(8 * 4, {int(model.buffer._cdata), int(workspace._cdata)})]


def test_unused_live_blocks_lists_blocks_without_a_tensor() -> None:
    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.zeros(4))
    weight_block = model.weight.untyped_storage().data_ptr()
    pool = type(
        "Pool",
        (),
        {
            "snapshot": lambda self: [
                {
                    "blocks": [
                        {
                            "address": weight_block,
                            "size": 16,
                            "state": "active_allocated",
                        },
                        {"address": 0x1000, "size": 512, "state": "active_allocated"},
                        {"address": 0x1200, "size": 512, "state": "inactive"},
                    ]
                }
            ]
        },
    )()

    assert unused_live_blocks(pool, (model,)) == [(0x1000, 512)]
