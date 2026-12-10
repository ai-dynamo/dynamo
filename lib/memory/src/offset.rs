// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{
    Any, Buffer, MemoryDescriptor, Result, StorageError, StorageKind, nixl::NixlDescriptor,
};

/// An [`OffsetBuffer`] is a new [`Buffer`]-like object that represents a sub-region (still contiguous)
/// within an existing [`Buffer`].
#[derive(Clone)]
pub struct OffsetBuffer {
    base: Buffer,
    offset: usize,
    size: usize,
}

impl std::fmt::Debug for OffsetBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OffsetBuffer")
            .field("base", &self.base)
            .field("offset", &self.offset)
            .field("size", &self.size)
            .finish()
    }
}

impl OffsetBuffer {
    /// Create a new offset view into an existing memory region.
    ///
    /// Returns an error if the offset and length exceed the bounds of the base region.
    pub fn new(base: Buffer, offset: usize, size: usize) -> Result<Self> {
        let end = offset
            .checked_add(size)
            .ok_or_else(|| StorageError::Unsupported("offset overflow".into()))?;
        if end > base.size() {
            return Err(StorageError::Unsupported(
                "offset region exceeds base allocation bounds".into(),
            ));
        }
        Ok(Self { base, offset, size })
    }

    /// Creates an offset buffer from an absolute address within the base region.
    pub fn from_inner_address(base: Buffer, address: usize, size: usize) -> Result<Self> {
        // Use checked arithmetic to prevent overflow
        let end = address
            .checked_add(size)
            .ok_or_else(|| StorageError::Unsupported("address + size overflow".into()))?;
        let base_end = base
            .addr()
            .checked_add(base.size())
            .ok_or_else(|| StorageError::Unsupported("base address + size overflow".into()))?;

        // Verify address is within the base region
        if address < base.addr() || end > base_end {
            return Err(StorageError::Unsupported("address out of bounds".into()));
        }

        let offset = address - base.addr();
        Self::new(base, offset, size)
    }

    /// Get the offset relative to the base mapping.
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// Access the underlying base region.
    pub fn base(&self) -> &Buffer {
        &self.base
    }
}

impl MemoryDescriptor for OffsetBuffer {
    fn addr(&self) -> usize {
        self.base.addr() + self.offset
    }

    fn size(&self) -> usize {
        self.size
    }

    fn storage_kind(&self) -> StorageKind {
        self.base.storage_kind()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn nixl_descriptor(&self) -> Option<NixlDescriptor> {
        let mut descriptor = self.base.nixl_descriptor()?;
        descriptor.addr = self.addr() as u64;
        descriptor.size = self.size();
        Some(descriptor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SystemStorage;

    fn create_test_buffer(size: usize) -> Buffer {
        Buffer::new(SystemStorage::new(size).expect("allocation failed"))
    }

    #[test]
    fn offset_buffer_new_bounds() {
        let base = create_test_buffer(1024);
        let base_addr = base.addr();

        for (offset, size) in [(100, 200), (0, 1024), (1024, 0)] {
            let offset_buf = OffsetBuffer::new(base.clone(), offset, size).expect("should succeed");
            assert_eq!(offset_buf.offset(), offset);
            assert_eq!(offset_buf.size(), size);
            assert_eq!(offset_buf.addr(), base_addr + offset);
        }

        // Out-of-bounds offset, out-of-bounds size, and offset + size overflow
        for (offset, size) in [(1025, 0), (100, 1000), (usize::MAX, 1)] {
            assert!(OffsetBuffer::new(base.clone(), offset, size).is_err());
        }
    }

    #[test]
    fn offset_buffer_from_inner_address_bounds() {
        let base = create_test_buffer(1024);
        let base_addr = base.addr();

        for (addr, size, expected_offset) in [(base_addr + 100, 200, 100), (base_addr, 1024, 0)] {
            let offset_buf =
                OffsetBuffer::from_inner_address(base.clone(), addr, size).expect("should succeed");
            assert_eq!(offset_buf.offset(), expected_offset);
            assert_eq!(offset_buf.size(), size);
            assert_eq!(offset_buf.addr(), addr);
        }

        // Overflow, before base region, and end beyond base region
        for (addr, size) in [
            (usize::MAX, 1),
            (base_addr.saturating_sub(1), 100),
            (base_addr + 900, 200),
        ] {
            assert!(OffsetBuffer::from_inner_address(base.clone(), addr, size).is_err());
        }
    }

    #[test]
    fn offset_buffer_descriptors_and_traits() {
        let base = create_test_buffer(1024);
        let base_addr = base.addr();
        let base_kind = base.storage_kind();
        let offset_buf = OffsetBuffer::new(base, 256, 512).expect("should succeed");

        assert_eq!(offset_buf.offset(), 256);
        assert_eq!(offset_buf.base().addr(), base_addr);
        assert_eq!(offset_buf.base().size(), 1024);
        assert_eq!(offset_buf.addr(), base_addr + 256);
        assert_eq!(offset_buf.size(), 512);
        assert_eq!(offset_buf.storage_kind(), base_kind);
        assert!(offset_buf.as_any().downcast_ref::<OffsetBuffer>().is_some());
        // Should return None since base SystemStorage has no NIXL descriptor
        assert!(offset_buf.nixl_descriptor().is_none());

        let cloned = offset_buf.clone();
        assert_eq!(offset_buf.addr(), cloned.addr());
        assert_eq!(offset_buf.size(), cloned.size());
        assert_eq!(offset_buf.offset(), cloned.offset());

        let debug_str = format!("{:?}", offset_buf);
        assert!(debug_str.contains("OffsetBuffer"));
        assert!(debug_str.contains("offset"));
        assert!(debug_str.contains("size"));
    }
}
