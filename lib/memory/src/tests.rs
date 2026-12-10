// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the storage-next module.

use super::*;

#[test]
fn storage_kind_predicates_and_device_index() {
    let cases = [
        (StorageKind::System, None, false, true, false, false),
        (StorageKind::Pinned, None, false, false, true, false),
        (StorageKind::Device(3), Some(3), true, false, false, false),
        (StorageKind::Disk(123), None, false, false, false, true),
    ];

    for (kind, expected_idx, is_cuda, is_system, is_pinned, is_disk) in cases {
        assert_eq!(kind.cuda_device_index(), expected_idx);
        assert_eq!(kind.is_cuda(), is_cuda);
        assert_eq!(kind.is_system(), is_system);
        assert_eq!(kind.is_pinned(), is_pinned);
        assert_eq!(kind.is_disk(), is_disk);
    }
}

#[test]
fn buffer_wraps_and_clones_type_erased_storage() {
    use std::sync::Arc;

    let buffer = Buffer::new(SystemStorage::new(1024).unwrap());
    assert_eq!(buffer.size(), 1024);
    assert_eq!(buffer.storage_kind(), StorageKind::System);
    assert!(buffer.as_any().downcast_ref::<SystemStorage>().is_some());
    assert!(buffer.nixl_descriptor().is_none());

    let cloned = buffer.clone();
    assert_eq!(buffer.addr(), cloned.addr());
    assert_eq!(buffer.size(), cloned.size());

    let debug_str = format!("{:?}", buffer);
    assert!(debug_str.contains("Buffer"));
    assert!(debug_str.contains("size"));
    assert!(debug_str.contains("addr"));

    let helper_buf = create_buffer(SystemStorage::new(1024).unwrap());
    assert_eq!(helper_buf.size(), 1024);
    assert_eq!(helper_buf.storage_kind(), StorageKind::System);

    let arc: Arc<dyn MemoryDescriptor> = Arc::new(SystemStorage::new(2048).unwrap());
    let from_arc = Buffer::from_arc(arc.clone());
    assert_eq!(from_arc.size(), 2048);

    let from_into: Buffer = arc.into();
    assert_eq!(from_into.size(), 2048);
}

#[test]
fn test_memory_region_new() {
    let region = MemoryRegion::new(0x1000, 4096);
    assert_eq!(region.addr, 0x1000);
    assert_eq!(region.size, 4096);
    assert_eq!(region.addr(), 0x1000);
    assert_eq!(region.size(), 4096);
}

#[cfg(target_os = "linux")]
#[test]
fn test_disk_storage_temp() {
    let storage = DiskStorage::new(4096).unwrap();
    assert_eq!(storage.size(), 4096);
    assert!(matches!(storage.storage_kind(), StorageKind::Disk(_)));
    // Disk storage is file-backed, so addr() returns 0 (no memory address)
    assert_eq!(storage.addr(), 0);
    assert!(storage.path().exists());
}

#[cfg(target_os = "linux")]
#[test]
fn test_disk_storage_at_path() {
    let temp_dir = tempfile::tempdir().unwrap();
    let path = temp_dir.path().join("test.bin");

    let storage = DiskStorage::new_at(&path, 8192).unwrap();
    assert_eq!(storage.size(), 8192);
    assert!(matches!(storage.storage_kind(), StorageKind::Disk(_)));
    assert!(path.exists());
}

#[cfg(target_os = "linux")]
#[test]
fn test_disk_storage_unregistered_no_nixl_descriptor() {
    let storage = DiskStorage::new(4096).unwrap();
    assert!(storage.nixl_descriptor().is_none());
}

#[cfg(feature = "testing-nixl")]
mod nixl_tests {
    use super::super::nixl::{NixlAgent, RegisteredView, register_with_nixl};
    use super::*;

    /// Helper function to validate NIXL descriptor consistency.
    ///
    /// For any MemoryDescriptor that returns Some from nixl_descriptor(),
    /// this validates that the descriptor's addr and size match the memory region's addr and size.
    ///
    /// # Panics
    /// Panics if descriptor values don't match memory region values.
    fn validate_nixl_descriptor<M: MemoryDescriptor>(memory: &M) {
        if let Some(desc) = memory.nixl_descriptor() {
            assert_eq!(
                desc.addr as usize,
                memory.addr(),
                "NIXL descriptor addr ({}) does not match memory region addr ({})",
                desc.addr,
                memory.addr()
            );
            assert_eq!(
                desc.size,
                memory.size(),
                "NIXL descriptor size ({}) does not match memory region size ({})",
                desc.size,
                memory.size()
            );
        }
    }

    #[test]
    fn test_system_storage_descriptor_consistency() {
        let storage = SystemStorage::new(1024).unwrap();
        let agent = NixlAgent::with_backends("test_agent", &["UCX"]).unwrap();
        let registered = register_with_nixl(storage, &agent, None).unwrap();

        assert_eq!(registered.agent_name(), "test_agent");
        assert_eq!(registered.size(), 1024);
        assert_eq!(registered.storage_kind(), StorageKind::System);
        assert!(registered.is_registered());

        // Validate descriptor consistency
        validate_nixl_descriptor(&registered);

        // Get descriptor and validate fields
        let desc = registered.descriptor();
        assert_eq!(desc.addr as usize, registered.addr());
        assert_eq!(desc.size, registered.size());
        assert_eq!(desc.mem_type, nixl_sys::MemType::Dram);
        assert_eq!(desc.device_id, 0);
    }

    // Note: into_storage() test removed due to implementation issue
    // The current implementation uses mem::zeroed() which is invalid for types with NonNull
    // TODO: Fix NixlRegistered::into_storage() implementation

    // Disk Storage Tests (Linux only)
    #[cfg(target_os = "linux")]
    #[test]
    fn test_disk_storage_descriptor_consistency() {
        let storage = DiskStorage::new(8192).unwrap();
        let agent = NixlAgent::with_backends("test_agent", &["POSIX"]).unwrap();
        let registered = register_with_nixl(storage, &agent, None).unwrap();

        assert_eq!(registered.agent_name(), "test_agent");
        assert_eq!(registered.size(), 8192);
        assert!(matches!(registered.storage_kind(), StorageKind::Disk(_)));
        assert!(registered.is_registered());

        // Validate descriptor consistency
        validate_nixl_descriptor(&registered);

        // Get descriptor and validate fields
        let desc = registered.descriptor();
        assert_eq!(desc.size, registered.size());
        assert_eq!(desc.mem_type, nixl_sys::MemType::File);
    }

    // Type Erasure Tests
    #[test]
    fn test_type_erasure_preserves_nixl_descriptor() {
        let storage = SystemStorage::new(1024).unwrap();
        let agent = NixlAgent::with_backends("test_agent", &["UCX"]).unwrap();
        let registered = register_with_nixl(storage, &agent, None).unwrap();

        let buffer = create_buffer(registered);

        // Validate descriptor through type erasure
        validate_nixl_descriptor(&buffer);

        // Verify descriptor is Some and has correct values
        let desc = buffer.nixl_descriptor().unwrap();
        assert_eq!(desc.addr as usize, buffer.addr());
        assert_eq!(desc.size, buffer.size());
    }
}

// Arena allocator tests with NIXL registration
#[cfg(feature = "testing-nixl")]
mod arena_nixl_tests {
    use super::super::arena::ArenaAllocator;
    use super::super::nixl::{NixlAgent, register_with_nixl};
    use super::*;

    const PAGE_SIZE: usize = 4096;
    const PAGE_COUNT: usize = 10;
    const TOTAL_SIZE: usize = PAGE_SIZE * PAGE_COUNT;

    #[test]
    fn test_arena_with_registered_storage_multiple_allocations() {
        let storage = SystemStorage::new(TOTAL_SIZE).unwrap();
        let agent = NixlAgent::with_backends("test_agent", &["UCX"]).unwrap();
        let registered = register_with_nixl(storage, &agent, None).unwrap();
        let base_addr = registered.addr();

        let allocator = ArenaAllocator::new(registered, PAGE_SIZE).unwrap();

        // Allocate three buffers
        let buffer1 = allocator.allocate(PAGE_SIZE).unwrap();
        let buffer2 = allocator.allocate(PAGE_SIZE * 2).unwrap();
        let buffer3 = allocator.allocate(PAGE_SIZE).unwrap();

        assert_eq!(buffer1.agent_name(), "test_agent");

        // Validate first buffer (starts at base, uses 1 page)
        assert_eq!(buffer1.size(), PAGE_SIZE);
        assert_eq!(buffer1.addr(), base_addr);

        // Validate second buffer (starts after buffer1, uses 2 pages)
        assert_eq!(buffer2.size(), PAGE_SIZE * 2);
        assert_eq!(buffer2.addr(), base_addr + PAGE_SIZE);

        // Validate third buffer (starts after buffer2, uses 1 page)
        assert_eq!(buffer3.size(), PAGE_SIZE);
        assert_eq!(buffer3.addr(), base_addr + PAGE_SIZE * 3);

        // Validate descriptors for all buffers
        let desc1 = buffer1.registered_descriptor();
        assert_eq!(desc1.addr as usize, buffer1.addr());
        assert_eq!(desc1.size, PAGE_SIZE);

        let desc2 = buffer2.registered_descriptor();
        assert_eq!(desc2.addr as usize, buffer2.addr());
        assert_eq!(desc2.size, PAGE_SIZE * 2);

        let desc3 = buffer3.registered_descriptor();
        assert_eq!(desc3.addr as usize, buffer3.addr());
        assert_eq!(desc3.size, PAGE_SIZE);
    }

    #[test]
    fn test_arena_reallocation_after_drop() {
        let storage = SystemStorage::new(TOTAL_SIZE).unwrap();
        let agent = NixlAgent::with_backends("test_agent", &["UCX"]).unwrap();
        let registered = register_with_nixl(storage, &agent, None).unwrap();
        let base_addr = registered.addr();

        let allocator = ArenaAllocator::new(registered, PAGE_SIZE).unwrap();

        // Allocate and drop
        {
            let buffer = allocator.allocate(PAGE_SIZE * 5).unwrap();
            assert_eq!(buffer.addr(), base_addr);

            let desc = buffer.registered_descriptor();
            assert_eq!(desc.addr as usize, base_addr);
            assert_eq!(desc.size, PAGE_SIZE * 5);
        } // buffer dropped here

        // Reallocate same size - should reuse the space
        let buffer2 = allocator.allocate(PAGE_SIZE * 5).unwrap();
        assert_eq!(buffer2.addr(), base_addr);

        // Validate new descriptor
        let desc2 = buffer2.registered_descriptor();
        assert_eq!(desc2.addr as usize, base_addr);
        assert_eq!(desc2.size, PAGE_SIZE * 5);
    }
}
