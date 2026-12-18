# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the vLLM first writer leaves in GMS memory before it publishes.

Publication remaps every kept allocation read-only, so a non-Parameter tensor
still inside one faults on its next write. These tests drive the writer's
prepare step (``_load_write_mode``) with CPU tensors standing in for the GMS
pool: one "allocation" is a single storage that the model's tensors view.
"""

import gc
import hashlib
import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace

import pytest
from _deps import HAS_GMS, HAS_TORCH

if not HAS_GMS or not HAS_TORCH:
    pytest.skip("GMS and Torch are required", allow_module_level=True)

pytest.importorskip("vllm.model_executor")

import torch
from gpu_memory_service.client.torch import allocator, module
from gpu_memory_service.common.locks import GrantedLockType
from gpu_memory_service.integrations.common import utils as common_utils
from gpu_memory_service.integrations.vllm import model_loader
from gpu_memory_service.integrations.vllm.load_diff import descriptor

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.core,
    pytest.mark.gpu_0,
]

_ARENA_BYTES = 1 << 16


class _Manager:
    """The parts of GMSClientMemoryManager the writer's prepare step uses."""

    tag = "weights"
    device = 0
    granted_lock_type = GrantedLockType.RW
    is_unmapped = False

    def __init__(self, *storages: torch.UntypedStorage):
        self.mappings = {
            storage.data_ptr(): SimpleNamespace(
                va=storage.data_ptr(),
                aligned_size=storage.nbytes(),
                allocation_id=f"weights-{index}",
                handle=1,
            )
            for index, storage in enumerate(storages)
        }
        self.total_bytes = sum(storage.nbytes() for storage in storages)
        self.metadata = {}

    def metadata_put(self, key, allocation_id, offset_bytes, value):
        self.metadata[key] = (allocation_id, offset_bytes, value)

    def metadata_get(self, key):
        return self.metadata.get(key)

    def metadata_list(self):
        return list(self.metadata)

    def destroy_mapping(self, va):
        self.total_bytes -= self.mappings.pop(va).aligned_size

    def close(self, *, best_effort=False):
        pass

    def in_gms(self, tensor: torch.Tensor) -> bool:
        ptr = tensor.data_ptr()
        return any(va <= ptr < va + m.aligned_size for va, m in self.mappings.items())


def _view(storage, dtype, byte_offset, shape):
    # set_ instead of slicing a base tensor, which would keep the base alive.
    item = torch.empty(0, dtype=dtype).element_size()
    stride = []
    step = 1
    for size in reversed(shape):
        stride.insert(0, step)
        step *= size
    return torch.empty(0, dtype=dtype).set_(
        storage, byte_offset // item, tuple(shape), tuple(stride)
    )


@pytest.fixture
def write_with(monkeypatch):
    """Run the vLLM writer's prepare step on a model ``build(storage)`` returns.

    ``allocations=2`` gives ``build`` a second storage, in its own allocation.
    """
    monkeypatch.setattr(model_loader, "_pending_write", None)
    monkeypatch.setattr(model_loader, "_last_imported_weights_bytes", 0)
    monkeypatch.setattr(model_loader, "_last_model_memory_usage_offset_bytes", 0)
    monkeypatch.setattr(model_loader, "_published_gms_tensor_owners", [], raising=False)
    monkeypatch.setattr(module, "_is_accelerator_tensor", lambda t: True)
    device = SimpleNamespace(synchronize=lambda index: None, empty_cache=lambda: None)
    monkeypatch.setattr(model_loader, "torch_device", lambda: device)
    monkeypatch.setattr(common_utils, "torch_device", lambda: device)
    monkeypatch.setattr(model_loader, "get_mx_load_context", lambda *args: None)
    monkeypatch.setattr(model_loader, "gms_use_mem_pool", lambda *args: nullcontext())

    def run(
        build,
        extra_config=None,
        load_weights=lambda model, model_config: None,
        allocations=1,
    ):
        storages = [
            torch.zeros(_ARENA_BYTES, dtype=torch.uint8).untyped_storage()
            for _ in range(allocations)
        ]
        manager = _Manager(*storages)

        class Pool:
            def snapshot(self):
                return [
                    {"blocks": [{"address": va, "state": "active_allocated"}]}
                    for va in manager.mappings
                ]

        monkeypatch.setattr(
            allocator,
            "_tag_states",
            {
                "weights": SimpleNamespace(
                    manager=manager, mem_pool=Pool(), callback_failure=None
                )
            },
        )
        loader_utils = ModuleType("vllm.model_executor.model_loader.utils")
        loader_utils.initialize_model = lambda **kwargs: build(*storages)
        loader_utils.process_weights_after_loading = lambda *args: None
        torch_utils = ModuleType("vllm.utils.torch_utils")
        torch_utils.set_default_torch_dtype = lambda dtype: nullcontext()
        monkeypatch.setitem(sys.modules, loader_utils.__name__, loader_utils)
        monkeypatch.setitem(sys.modules, torch_utils.__name__, torch_utils)

        vllm_config = SimpleNamespace(
            load_config=SimpleNamespace(model_loader_extra_config=extra_config or {})
        )
        model = model_loader._load_write_mode(
            manager,
            vllm_config,
            SimpleNamespace(dtype=torch.float32),
            SimpleNamespace(load_weights=load_weights),
            torch.device("cpu"),
        )
        return manager, model, storages[0]

    return run


@pytest.fixture(params=["default", "load_diff"])
def write_in_mode(request, write_with, monkeypatch):
    """Run the same ownership checks with and without a reconstruction descriptor."""
    use_diff = request.param == "load_diff"
    config = {"gms_reconstruction_mode": "load_diff"} if use_diff else {}
    monkeypatch.setattr(descriptor, "identity", lambda *args: {"model": "test"})

    def run(build, **kwargs):
        manager, model, storage = write_with(build, config, **kwargs)
        assert (descriptor.KEY in manager.metadata) == use_diff
        if use_diff:
            registered = {
                name for name in manager.metadata if not name.startswith(descriptor.KEY)
            }
            assert set(descriptor.get(manager)["aliases"]) == registered
        return manager, model, storage

    return run


class _SparseMLAIndexGroup:
    """Stand-in for vLLM's SparseMLAIndexGroup: a plain object, not a module."""

    def __init__(self, physical_topk_indices: torch.Tensor):
        self.physical_topk_indices = physical_topk_indices


class _AttentionImpl:
    """Attention impls are plain objects held by the attention layer."""

    def __init__(self, storage, backend):
        # A kernel counter that the attention backend keeps in a module global
        # and creates during model construction, so inside the GMS pool.
        backend.kv_counter = _view(storage, torch.uint8, 0x2200, (512,))
        self._kv_counter_buffer = backend.kv_counter
        topk = _view(storage, torch.int32, 0x4000, (8, 64))
        topk.copy_(torch.arange(8 * 64, dtype=torch.int32).view(8, 64))
        self.index_group = _SparseMLAIndexGroup(topk)


def test_writable_buffer_held_outside_the_module_tree_leaves_gms(write_with):
    """A kernel-written buffer in a kept allocation but outside the module tree
    must not stay in memory that publication remaps read-only (FlashInfer's
    multi-CTA KV counter, SparseMLAIndexGroup.physical_topk_indices)."""
    backend = SimpleNamespace()

    def build(storage):
        model = torch.nn.Module()
        # The weight keeps the allocation: it is registered, so not pruned.
        model.weight = torch.nn.Parameter(
            _view(storage, torch.float32, 0, (1024,)), requires_grad=False
        )
        model.attn = torch.nn.Module()
        model.attn.register_buffer(
            "_k_scale", _view(storage, torch.float32, 0x2000, (1,))
        )
        model.attn.impl = _AttentionImpl(storage, backend)
        return model

    manager, model, storage = write_with(build)

    counter = backend.kv_counter
    topk = model.attn.impl.index_group.physical_topk_indices
    assert manager.in_gms(model.weight)
    assert "weight" in manager.metadata
    # Neither out-of-tree buffer may remain in it ...
    assert [manager.in_gms(counter), manager.in_gms(topk)] == [False, False]
    # ... and every holder still sees one writable tensor with the old values.
    assert model.attn.impl._kv_counter_buffer is counter
    assert topk.flatten().tolist() == list(range(8 * 64))
    counter.add_(1)
    assert torch.equal(
        model.attn.impl._kv_counter_buffer, torch.ones(512, dtype=torch.uint8)
    )
    assert not manager.in_gms(model.attn._k_scale)


def test_parameter_held_outside_the_module_tree_fails_the_write(write_with):
    """Only non-Parameters are copied out, so a Parameter that no module holds
    stays in GMS, and nothing registers it. In an allocation of its own it
    would be committed without metadata. A reader maps only the allocations
    its metadata references, so it could not remap that layout."""
    kernel = SimpleNamespace()

    def build(storage, own):
        model = torch.nn.Module()
        model.weight = torch.nn.Parameter(
            _view(storage, torch.float32, 0, (1024,)), requires_grad=False
        )
        kernel.table = torch.nn.Parameter(
            _view(own, torch.float32, 0, (1024,)), requires_grad=False
        )
        return model

    with pytest.raises(RuntimeError, match="keeps 1 allocation"):
        write_with(build, allocations=2)
    assert model_loader._pending_write is None


@pytest.mark.parametrize("sparse", [False, True])
def test_writer_ignores_unregistered_cpu_parameters(write_in_mode, monkeypatch, sparse):
    """Only the simulated pool weights should participate in ownership checks."""
    extra = torch.nn.Parameter(torch.eye(2), requires_grad=False)
    if sparse:
        extra = torch.nn.Parameter(extra.to_sparse(), requires_grad=False)
    else:
        exported = torch.from_dlpack(extra)
    monkeypatch.setattr(module, "_is_accelerator_tensor", lambda t: t is not extra)

    def build(storage):
        model = torch.nn.Module()
        model.extra = extra
        model.weight = torch.nn.Parameter(_view(storage, torch.float32, 0, (4,)))
        model.tied = model.weight
        return model

    manager, model, _ = write_in_mode(build)
    assert {k for k in manager.metadata if not k.startswith(descriptor.KEY)} == {
        "weight",
        "tied",
    }
    assert model.extra is extra
    if not sparse:
        assert exported.data_ptr() == extra.data_ptr()


@pytest.mark.parametrize(
    "transpose,retry", [(False, False), (True, False), (False, True)]
)
def test_mx_exports_keep_registered_addresses(
    write_in_mode, monkeypatch, transpose, retry
):
    """MX reuses these exact tensors for NIXL registration after wake."""
    ctx = SimpleNamespace(p2p_enabled=True, tensors={})
    registered = {}

    def build(storage):
        model = torch.nn.Module()
        weight = _view(storage, torch.float32, 0, (64, 128))
        model.weight = torch.nn.Parameter(weight.t() if transpose else weight)
        model.row = _view(storage, torch.float32, 0, (128,))
        model.register_buffer("counts", _view(storage, torch.int32, 0x9000, (4,)))
        return model

    def register(model, ctx):
        if retry:
            # MX clears a partially loaded module and continues with a fresh one.
            replacement = build(model.weight.untyped_storage())
            model.__dict__.clear()
            model = replacement
        # MX exports contiguous weights directly and strided ones as raw bytes.
        if transpose:
            ctx.tensors["weight.__storage"] = torch.empty(0, dtype=torch.uint8).set_(
                model.weight.untyped_storage()
            )
        else:
            ctx.tensors["weight"] = model.weight.data
        ctx.tensors["counts"] = model.counts.data
        registered.update({name: t.data_ptr() for name, t in ctx.tensors.items()})
        return model

    monkeypatch.setattr(model_loader, "get_mx_load_context", lambda *args: ctx)
    monkeypatch.setattr(
        model_loader, "LoadStrategyChain", SimpleNamespace(run=register), raising=False
    )
    manager, model, _ = write_in_mode(build)

    assert {k: t.data_ptr() for k, t in ctx.tensors.items()} == registered
    assert all(manager.in_gms(t) for t in ctx.tensors.values())
    assert not manager.in_gms(model.row)
    assert not manager.in_gms(model.counts)
    # Only the writable row and counter are copied, even for a full byte export.
    assert model_loader.get_model_memory_usage_offset_bytes() == (128 + 4) * 4
    model.row.fill_(1)
    model.counts.fill_(2)
    assert not model.weight.count_nonzero()
    assert not ctx.tensors["counts"].count_nonzero()
    committed = []
    monkeypatch.setattr(model_loader, "publish_gms_write", committed.append)
    assert model_loader.publish_pending_gms_write()
    assert committed == [manager]
    assert {k: t.data_ptr() for k, t in ctx.tensors.items()} == registered


@pytest.mark.parametrize("grad", [True, False])
@pytest.mark.parametrize("export", [False, True])
def test_weight_view_with_autograd_and_dlpack(write_in_mode, grad, export):
    """A gradient accumulator and a DLPack export can each add one reference."""
    capsules = []

    def build(storage):
        model = torch.nn.Linear(8, 4, bias=False).eval()
        model.weight = torch.nn.Parameter(_view(storage, torch.float32, 0, (4, 8)))
        with torch.set_grad_enabled(grad):
            model.rows = model.weight[:1]
        if export:
            capsules.append(torch.utils.dlpack.to_dlpack(model.weight))
        return model

    if export:
        with pytest.raises(RuntimeError, match="DLPack exports"):
            write_in_mode(build)
        assert not model_loader.has_pending_gms_write()
        return

    manager, model, _ = write_in_mode(build)
    assert manager.in_gms(model.weight)
    assert not manager.in_gms(model.rows)
    with torch.no_grad():
        model.rows.fill_(1)
    assert not model.weight.count_nonzero()


def test_derived_weights_do_not_retain_a_training_graph(write_with):
    def build(storage):
        model = torch.nn.Module()
        model.weight = torch.nn.Parameter(_view(storage, torch.float32, 0, (4, 8)))
        model.register_buffer("scales", model.weight.norm(dim=1))
        model.cache = model.weight.T.contiguous()
        return model

    with torch.enable_grad():
        manager, model, _ = write_with(build)
        assert torch.is_grad_enabled()
    assert manager.in_gms(model.weight)
    assert model.scales.grad_fn is None and model.cache.grad_fn is None


@pytest.mark.parametrize("export", [False, True])
def test_complex_rotary_cache_and_hidden_export(write_with, export):
    """Llama 4 vision builds its rotary cache with view_as_complex."""
    capsules = []

    def build(storage):
        model = torch.nn.Module()
        pairs = _view(storage, torch.float32, 0, (8, 2))
        pairs.copy_(torch.tensor([1.0, 2.0]))
        model.register_buffer("cache", torch.view_as_complex(pairs))
        if export:
            capsules.append(torch.utils.dlpack.to_dlpack(pairs))
        return model

    if export:
        with pytest.raises(RuntimeError, match="DLPack exports"):
            write_with(build)
        return
    manager, model, _ = write_with(build)
    assert not manager.in_gms(model.cache)
    assert model.cache.tolist() == [1 + 2j] * 8


def test_frozen_buffer_owns_an_anonymous_view_base(write_with):
    def build(storage):
        model = torch.nn.Module()
        values = _view(storage, torch.float32, 0, (32,))
        model.register_buffer("table", values.view(4, 8))
        gc.freeze()
        return model

    try:
        manager, model, _ = write_with(build)
    finally:
        gc.unfreeze()
    assert not manager.in_gms(model.table)
    assert not manager.in_gms(model.table._base)
    model.table.fill_(1)
    assert model.table._base.sum().item() == 32


@pytest.mark.parametrize(
    "kind", ["buffer", "replacement", "dlpack", "dropped_view", "parameter"]
)
def test_alias_created_during_profiling(write_in_mode, monkeypatch, kind):
    def build(storage):
        model = torch.nn.Module()
        model.weight = torch.nn.Parameter(_view(storage, torch.float32, 0, (4, 8)))
        if kind == "dropped_view":
            model.rows = model.weight[1:]
        return model

    committed = []
    monkeypatch.setattr(model_loader, "publish_gms_write", committed.append)
    manager, model, _ = write_in_mode(build)
    if kind == "parameter":
        model.weight = torch.nn.Parameter(model.weight.detach())
        assert model_loader.publish_pending_gms_write()
        assert committed == [manager]
        assert model_loader._pending_write is None
        return

    if kind == "dlpack":
        model.capsule = torch.utils.dlpack.to_dlpack(model.weight)
    elif kind == "dropped_view":
        # The net TensorImpl count stays unchanged, and the exporter itself
        # switches storage. The capsule still has the registered address.
        del model.rows
        model.capsule = torch.utils.dlpack.to_dlpack(model.weight)
        model.weight.data = torch.zeros_like(model.weight)
    else:
        model.register_buffer("scratch", model.weight.detach()[1:])
        if kind == "replacement":
            model.weight = torch.nn.Parameter(torch.zeros_like(model.weight))
    with pytest.raises(RuntimeError, match="during profiling"):
        model_loader.publish_pending_gms_write()
    assert not committed
    assert not model_loader.has_pending_gms_write()
    assert model_loader._pending_write is None


def test_module_buffers_frozen_by_gc_still_leave_gms(write_in_mode):
    """gc.freeze() hides objects from the heap scan (Dynamo's benchmark GC
    policy freezes periodically); tensors that modules hold are still found."""

    def build(storage):
        model = torch.nn.Module()
        model.weight = torch.nn.Parameter(
            _view(storage, torch.float32, 0, (1024,)), requires_grad=False
        )
        model.register_buffer("_k_scale", _view(storage, torch.float32, 0x2000, (1,)))
        model.scales = [_view(storage, torch.float32, 0x2100, (4,))]
        model.tail = model.scales[0][1:]
        model.last = model.scales[0][-1:]
        gc.freeze()
        return model

    try:
        manager, model, storage = write_in_mode(build)
    finally:
        gc.unfreeze()

    assert manager.in_gms(model.weight)
    assert not manager.in_gms(model._k_scale)
    assert not manager.in_gms(model.scales[0])
    model.scales[0].fill_(7)
    assert model.tail.tolist() == [7, 7, 7]
    assert model.last.item() == 7


def test_writer_refuses_to_split_aliases_across_storages(write_in_mode):
    external = []

    def build(storage):
        model = torch.nn.Module()
        model.weight = torch.nn.Parameter(_view(storage, torch.float32, 0, (4,)))
        model.register_buffer("counts", _view(storage, torch.float32, 128, (8,)))
        external.append(torch.from_dlpack(model.counts[1:]))
        return model

    with pytest.raises(RuntimeError, match="distinct storages"):
        write_in_mode(build)
    assert not model_loader.has_pending_gms_write()


def test_ownership_is_captured_when_the_property_is_registered(write_in_mode):
    values = []

    class Layer(torch.nn.Module):
        @property
        def initial(self):
            return values.pop() if values else None

    def build(weight, buffer):
        model = Layer()
        model.weight = torch.nn.Parameter(_view(weight, torch.float32, 0, (4,)))
        values.append(_view(buffer, torch.float32, 0, (4,)))
        return model

    manager, _, _ = write_in_mode(build, allocations=2)
    assert {k for k in manager.metadata if not k.startswith(descriptor.KEY)} == {
        "weight",
        "initial",
    }
    assert len(model_loader._pending_write.owners) == len(manager.mappings) == 2


def test_eval_failure_releases_the_writer(write_with, monkeypatch):
    closed = []
    monkeypatch.setattr(_Manager, "close", lambda self, **kw: closed.append(self))

    class BrokenLayer(torch.nn.Module):
        def eval(self):
            raise RuntimeError("eval failed")

    def build(storage):
        model = BrokenLayer()
        model.weight = torch.nn.Parameter(_view(storage, torch.float32, 0, (4,)))
        return model

    with pytest.raises(RuntimeError, match="eval failed"):
        write_with(build)
    assert not model_loader.has_pending_gms_write()
    assert len(closed) == 1


def test_one_tensor_under_many_names_stays_one_copy(write_with):
    """GLM-5.2's topk_indices_buffer is one tensor reachable under 121 module
    names (the model, and every layer's attention and indexer). The indexer
    writes it and sparse attention reads it, so the writer must move it out
    once and keep every name on the same memory."""
    layers = 60

    def build(storage):
        model = torch.nn.Module()
        model.embed = torch.nn.Parameter(
            _view(storage, torch.float32, 0, (1024,)), requires_grad=False
        )
        shared = _view(storage, torch.int32, 0x8000, (16, 64))
        model.topk_indices_buffer = shared
        model.layers = torch.nn.ModuleList()
        for _ in range(layers):
            layer = torch.nn.Module()
            layer.self_attn = torch.nn.Module()
            layer.self_attn.topk_indices_buffer = shared
            layer.self_attn.indexer = torch.nn.Module()
            layer.self_attn.indexer.topk_indices_buffer = shared
            model.layers.append(layer)
        return model

    manager, model, storage = write_with(build)

    holders = [model] + [
        owner
        for layer in model.layers
        for owner in (layer.self_attn, layer.self_attn.indexer)
    ]
    names = [owner.topk_indices_buffer for owner in holders]
    assert len(names) == 2 * layers + 1
    assert not any(manager.in_gms(tensor) for tensor in names)
    assert len({tensor.data_ptr() for tensor in names}) == 1
    # What the indexer writes, the attention reads.
    model.layers[7].self_attn.indexer.topk_indices_buffer.fill_(5)
    assert int(model.layers[42].self_attn.topk_indices_buffer.sum()) == 5 * 16 * 64
    assert int(model.topk_indices_buffer.sum()) == 5 * 16 * 64
    # One copy's worth of private memory, not one per name.
    assert model_loader.get_model_memory_usage_offset_bytes() == 16 * 64 * 4


class _Method:
    pass


class _Impl:
    pass


def test_load_diff_writer_publishes_what_loading_changed(write_with, monkeypatch):
    """In load-diff mode the writer takes identity before construction, which
    can change the HF config, snapshots the model before and after loading,
    and describes the registered tensors as they sit in GMS, before the
    copy-out moves the non-parameters."""
    events = []

    def identity(vllm_config, model_config):
        events.append("identity")
        return {"model": "m"}

    monkeypatch.setattr(model_loader.load_diff_descriptor, "identity", identity)

    def build(storage):
        events.append("construct")
        model = torch.nn.Module()
        model.weight = torch.nn.Parameter(
            _view(storage, torch.float32, 0, (1024,)), requires_grad=False
        )
        model.register_buffer("scale", _view(storage, torch.float32, 0x2000, (1,)))
        model.register_buffer("shift", _view(storage, torch.float32, 0x2100, (1,)))
        model.register_buffer("outside_gms", torch.zeros(4))
        model.experts = torch.nn.Module()
        model.experts.quant_method = _Method()
        model.experts.impl = _Impl()
        model.experts.register_buffer(
            "_expert_map", _view(storage, torch.int32, 0x3000, (4,))
        )
        return model

    def load_weights(model, model_config):
        model.loaded_scale = 0.5

    manager, model, _ = write_with(
        build, {"gms_reconstruction_mode": "load_diff"}, load_weights
    )

    assert events == ["identity", "construct"]
    published = descriptor.get(manager)
    assert published["identity"] == {"model": "m"}
    names = ["weight", "scale", "shift", "experts._expert_map"]
    assert published["aliases"] == {name: name for name in names}
    assert published["storage_aliases"] == {
        "scale": ["scale", 0],
        "shift": ["scale", 0x100],
        "experts._expert_map": ["scale", 0x1000],
    }
    # The registered model has already entered eval mode.
    assert published["changed"] == {
        "|module": {"loaded_scale": {"absent": True}, "training": {"v": True}},
        "experts|module": {"training": {"v": True}},
    }
    assert published["final"]["|module"]["training"] == {"v": False}
    assert published["modules"]["experts"] == {
        "cls": "torch.nn.modules.module.Module",
        "quant": f"{__name__}._Method",
        "impl": f"{__name__}._Impl",
        "params": [],
        "routing": {
            "shape": [4],
            "dtype": "torch.int32",
            "sha256": hashlib.sha256(bytes(16)).hexdigest(),
        },
    }
    assert not manager.in_gms(model.scale)


def test_load_diff_aliases_only_names_of_one_tensor(write_with, monkeypatch):
    """Tensors a property creates must not be taken for aliases of each other
    because a freed tensor's id was reused."""
    monkeypatch.setattr(model_loader.load_diff_descriptor, "identity", lambda *args: {})

    def build(storage):
        # Properties that return a new view of the weight on every access.
        views = type(
            "Views",
            (torch.nn.Module,),
            {
                f"row{i}": property(lambda self, i=i: self.weight[i : i + 1])
                for i in range(8)
            },
        )()
        views.weight = torch.nn.Parameter(
            _view(storage, torch.float32, 0, (8, 4)), requires_grad=False
        )
        return views

    manager, _, _ = write_with(build, {"gms_reconstruction_mode": "load_diff"})

    aliases = descriptor.get(manager)["aliases"]
    assert {name: aliases[name] for name in aliases if name.startswith("row")} == {
        f"row{i}": f"row{i}" for i in range(8)
    }
