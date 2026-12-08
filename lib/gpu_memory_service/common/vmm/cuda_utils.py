# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA driver helpers shared by the GMS client and server."""

from __future__ import annotations

import functools
import os

from gpu_memory_service.common.locks import GrantedLockType
from gpu_memory_service.common.utils import (
    fail,
    nvml_device_handle,
    visible_cuda_devices,
)
from gpu_memory_service.common.vmm.device import VMMDevice

try:
    from cuda.bindings import driver as cuda
except ImportError:
    # Keep import-time collection working in CPU-only environments and let the
    # first real CUDA call fail with a targeted message instead.
    class _MissingCuda:
        def __getattr__(self, name):
            raise RuntimeError(
                "cuda-python is required for GPU Memory Service CUDA operations"
            )

    cuda = _MissingCuda()

try:
    from cuda.bindings import runtime as cuda_runtime
except ImportError:
    # Keep CPU-only import/collection working. Runtime calls fail with a
    # targeted message when the sharded-SSD backend is actually used.
    class _MissingCudaRuntime:
        def __getattr__(self, name):
            raise RuntimeError(
                "cuda-python is required for GPU Memory Service CUDA runtime operations"
            )

    cuda_runtime = _MissingCudaRuntime()

_cuda_initialized_pid: int | None = None


def list_cuda_devices() -> list[int]:
    """Return the CUDA device ordinals visible to this process.

    With ``CUDA_VISIBLE_DEVICES`` set, these are its entries; otherwise every GPU
    NVML enumerates.
    """
    entries = visible_cuda_devices()
    if entries is not None:
        count = len(entries)
    else:
        import pynvml

        pynvml.nvmlInit()
        try:
            count = pynvml.nvmlDeviceGetCount()
        finally:
            pynvml.nvmlShutdown()
    if count == 0:
        raise SystemExit("no nvidia devices found")
    return list(range(count))


def cuda_device_memory_info(device: int) -> tuple[int, int]:
    """Return ``(free_bytes, total_bytes)`` for a CUDA device via NVML."""
    import pynvml

    pynvml.nvmlInit()
    try:
        info = pynvml.nvmlDeviceGetMemoryInfo(nvml_device_handle(pynvml, device))
        return int(info.free), int(info.total)
    finally:
        pynvml.nvmlShutdown()


def cuda_device_total_memory(device: int) -> int:
    """Return the total memory of a CUDA-visible device ordinal."""
    result, cuda_device = cuda.cuDeviceGet(device)
    cuda_check_result(result, "cuDeviceGet")
    result, total = cuda.cuDeviceTotalMem(cuda_device)
    cuda_check_result(result, "cuDeviceTotalMem")
    return int(total)


def cuda_check_result(result: cuda.CUresult, name: str) -> None:
    if result != cuda.CUresult.CUDA_SUCCESS:
        err_result, err_str = cuda.cuGetErrorString(result)
        if err_result == cuda.CUresult.CUDA_SUCCESS and err_str:
            err_msg = err_str.decode() if isinstance(err_str, bytes) else str(err_str)
        else:
            err_msg = str(result)
        fail("fatal CUDA VMM error in %s: %s", name, err_msg)


def cuda_ensure_initialized() -> None:
    """Run ``cuInit`` once per process."""
    global _cuda_initialized_pid
    pid = os.getpid()
    if _cuda_initialized_pid == pid:
        return
    (result,) = cuda.cuInit(0)
    cuda_check_result(result, "cuInit")
    _cuda_initialized_pid = pid


def cumem_get_allocation_granularity(device: int) -> int:
    """Get VMM allocation granularity for a device.

    Args:
        device: CUDA device index

    Returns:
        Allocation granularity in bytes (typically 2 MiB)
    """
    prop = cuda.CUmemAllocationProp()
    prop.type = cuda.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = device
    prop.requestedHandleTypes = (
        cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
    )

    result, granularity = cuda.cuMemGetAllocationGranularity(
        prop, cuda.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM
    )
    cuda_check_result(result, "cuMemGetAllocationGranularity")
    return int(granularity)


@functools.cache
def _gpu_direct_rdma_with_vmm_supported(device: int) -> bool:
    result, supported = cuda.cuDeviceGetAttribute(
        cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED,
        device,
    )
    cuda_check_result(result, "cuDeviceGetAttribute")
    return bool(supported)


def cumem_create_tolerate_oom(size: int, device: int) -> tuple[bool, int]:
    prop = cuda.CUmemAllocationProp()
    prop.type = cuda.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = device
    prop.requestedHandleTypes = (
        cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
    )
    # GPUDirect RDMA (NIXL/UCX dma-buf registration) needs this on exported
    # memory. Devices without VMM GPUDirect RDMA support reject the flag.
    if _gpu_direct_rdma_with_vmm_supported(device):
        prop.allocFlags.gpuDirectRDMACapable = 1

    result, handle = cuda.cuMemCreate(size, prop, 0)
    if result == cuda.CUresult.CUDA_SUCCESS:
        return True, int(handle)
    if result == cuda.CUresult.CUDA_ERROR_OUT_OF_MEMORY:
        return False, 0
    cuda_check_result(result, "cuMemCreate")
    return False, 0


def cumem_export_to_shareable_handle(handle: int) -> int:
    result, fd = cuda.cuMemExportToShareableHandle(
        handle,
        cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
        0,
    )
    cuda_check_result(result, "cuMemExportToShareableHandle")
    return int(fd)


def cumem_import_from_shareable_handle_close_fd(fd: int) -> int:
    try:
        result, handle = cuda.cuMemImportFromShareableHandle(
            fd,
            cuda.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
        )
        cuda_check_result(result, "cuMemImportFromShareableHandle")
        return int(handle)
    finally:
        os.close(fd)


def cumem_address_reserve(size: int, granularity: int) -> int:
    result, va = cuda.cuMemAddressReserve(size, granularity, 0, 0)
    cuda_check_result(result, "cuMemAddressReserve")
    return int(va)


def cumem_address_free(va: int, size: int) -> None:
    (result,) = cuda.cuMemAddressFree(va, size)
    cuda_check_result(result, "cuMemAddressFree")


def cumem_map(va: int, size: int, handle: int) -> None:
    (result,) = cuda.cuMemMap(va, size, 0, handle, 0)
    cuda_check_result(result, "cuMemMap")


def cumem_set_access(va: int, size: int, device: int, access: GrantedLockType) -> None:
    access_desc = cuda.CUmemAccessDesc()
    access_desc.location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    access_desc.location.id = device
    access_desc.flags = (
        cuda.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READ
        if access == GrantedLockType.RO
        else cuda.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    )
    (result,) = cuda.cuMemSetAccess(va, size, [access_desc], 1)
    cuda_check_result(result, "cuMemSetAccess")


def cumem_unmap(va: int, size: int) -> None:
    (result,) = cuda.cuMemUnmap(va, size)
    cuda_check_result(result, "cuMemUnmap")


def cumem_release(handle: int) -> None:
    (result,) = cuda.cuMemRelease(handle)
    cuda_check_result(result, "cuMemRelease")


def cuda_validate_pointer(va: int) -> None:
    result, _ = cuda.cuPointerGetAttribute(
        cuda.CUpointer_attribute.CU_POINTER_ATTRIBUTE_DEVICE_POINTER, va
    )
    cuda_check_result(result, "cuPointerGetAttribute")


def cuda_synchronize() -> None:
    (result,) = cuda.cuCtxSynchronize()
    cuda_check_result(result, "cuCtxSynchronize")


def cuda_runtime_check_result(result, name: str):
    if isinstance(result, tuple):
        code = result[0]
        payload = result[1:]
    else:
        code = result
        payload = ()
    if code == cuda_runtime.cudaError_t.cudaSuccess:
        if len(payload) == 1:
            return payload[0]
        return payload

    message_result = cuda_runtime.cudaGetErrorString(code)
    if isinstance(message_result, tuple):
        message = message_result[1] if len(message_result) > 1 else message_result[0]
    else:
        message = message_result
    if isinstance(message, bytes):
        err_msg = message.decode("utf-8", errors="replace")
    else:
        err_msg = str(message)
    raise RuntimeError(f"CUDA runtime error in {name}: {err_msg}")


def cuda_runtime_set_device(device: int) -> None:
    cuda_runtime_check_result(
        cuda_runtime.cudaSetDevice(device),
        f"cudaSetDevice({device})",
    )


def cuda_host_register(ptr: int, size: int) -> None:
    cuda_runtime_check_result(
        cuda_runtime.cudaHostRegister(ptr, size, 0),
        "cudaHostRegister",
    )


def cuda_host_unregister(ptr: int) -> None:
    cuda_runtime_check_result(
        cuda_runtime.cudaHostUnregister(ptr), "cudaHostUnregister"
    )


def cuda_stream_create_nonblocking():
    flag = getattr(cuda_runtime, "cudaStreamNonBlocking", 1)
    return cuda_runtime_check_result(
        cuda_runtime.cudaStreamCreateWithFlags(flag),
        "cudaStreamCreateWithFlags",
    )


def cuda_stream_destroy(stream) -> None:
    cuda_runtime_check_result(
        cuda_runtime.cudaStreamDestroy(stream), "cudaStreamDestroy"
    )


def cuda_stream_synchronize(stream) -> None:
    cuda_runtime_check_result(
        cuda_runtime.cudaStreamSynchronize(stream),
        "cudaStreamSynchronize",
    )


def cuda_memcpy_h2d_async(
    dst_ptr: int,
    src_ptr: int,
    size: int,
    stream,
) -> None:
    cuda_runtime_check_result(
        cuda_runtime.cudaMemcpyAsync(
            dst_ptr,
            src_ptr,
            size,
            cuda_runtime.cudaMemcpyKind.cudaMemcpyHostToDevice,
            stream,
        ),
        "cudaMemcpyAsync",
    )


def cuda_memcpy_d2h_async(
    dst_ptr: int,
    src_ptr: int,
    size: int,
    stream,
) -> None:
    cuda_runtime_check_result(
        cuda_runtime.cudaMemcpyAsync(
            dst_ptr,
            src_ptr,
            size,
            cuda_runtime.cudaMemcpyKind.cudaMemcpyDeviceToHost,
            stream,
        ),
        "cudaMemcpyAsync",
    )


class CudaVMM(VMMDevice):
    """``VMMDevice`` Protocol implementation backed by the CUDA driver API.

    Methods delegate to the module-level helper.

    """

    # ----- driver lifecycle -------------------------------------------------

    def ensure_initialized(self) -> None:
        cuda_ensure_initialized()

    def synchronize(self) -> None:
        cuda_synchronize()

    # ----- discovery / sizing -----------------------------------------------

    def list_devices(self) -> list[int]:
        return list_cuda_devices()

    def device_memory_info(self, device: int) -> tuple[int, int]:
        return cuda_device_memory_info(device)

    def total_memory(self, device: int) -> int:
        return cuda_device_total_memory(device)

    def get_allocation_granularity(self, device: int) -> int:
        return cumem_get_allocation_granularity(device)

    # ----- physical memory --------------------------------------------------

    def create_tolerate_oom(self, size: int, device: int) -> tuple[bool, int]:
        return cumem_create_tolerate_oom(size, device)

    def release(self, handle: int) -> None:
        cumem_release(handle)

    # ----- shareable-handle export / import ---------------------------------

    def export_to_shareable_handle(self, handle: int) -> int:
        return cumem_export_to_shareable_handle(handle)

    def import_shareable_handle_close_fd(self, fd: int, import_size: int = 0) -> int:
        return cumem_import_from_shareable_handle_close_fd(fd)

    # ----- virtual address space + mapping ----------------------------------

    def address_reserve(self, size: int, granularity: int) -> int:
        return cumem_address_reserve(size, granularity)

    def address_free(self, va: int, size: int) -> None:
        cumem_address_free(va, size)

    def map(self, va: int, size: int, handle: int) -> None:
        cumem_map(va, size, handle)

    def unmap(self, va: int, size: int) -> None:
        cumem_unmap(va, size)

    def set_access(
        self, va: int, size: int, device: int, access: GrantedLockType
    ) -> None:
        cumem_set_access(va, size, device, access)

    # ----- pointer validation -----------------------------------------------

    def validate_pointer(self, va: int) -> None:
        cuda_validate_pointer(va)

    # ----- runtime helpers --------------------------------------------------

    def runtime_check_result(self, result, name: str) -> None:
        cuda_runtime_check_result(result, name)

    def runtime_set_device(self, device: int) -> None:
        cuda_runtime_set_device(device)

    def host_register(self, ptr: int, size: int) -> None:
        cuda_host_register(ptr, size)

    def host_unregister(self, ptr: int) -> None:
        cuda_host_unregister(ptr)

    def stream_create_nonblocking(self):
        return cuda_stream_create_nonblocking()

    def stream_destroy(self, stream) -> None:
        cuda_stream_destroy(stream)

    def stream_synchronize(self, stream) -> None:
        cuda_stream_synchronize(stream)

    def memcpy_h2d_async(
        self,
        dst_ptr: int,
        src_ptr: int,
        size: int,
        stream,
    ) -> None:
        cuda_memcpy_h2d_async(dst_ptr, src_ptr, size, stream)

    def memcpy_d2h_async(
        self,
        dst_ptr: int,
        src_ptr: int,
        size: int,
        stream,
    ) -> None:
        cuda_memcpy_d2h_async(dst_ptr, src_ptr, size, stream)
