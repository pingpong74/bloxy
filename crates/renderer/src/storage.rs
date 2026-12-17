use std::collections::HashMap;

use offset_allocator::{Allocation, Allocator};
use sgpu::{Buffer, BufferCopyRegion, BufferDescription, BufferUsage, CommandBuffer, MemoryType, buffer_as_slice_mut, create_buffer};

pub struct StorageBufferAllocation {
    allocation: Allocation,
    size: u64,
    buffer: Buffer,
}

impl StorageBufferAllocation {
    pub fn offset(&self) -> u32 {
        self.allocation.offset
    }

    pub fn size(&self) -> u64 {
        self.size
    }
}

pub struct StorageBuffer {
    buffer: Buffer,
    allocator: Allocator,
}

impl StorageBuffer {
    pub fn new(desc: &BufferDescription) -> Self {
        assert!(desc.size <= u32::MAX as u64);
        Self {
            buffer: create_buffer(desc),
            allocator: Allocator::new(desc.size as u32),
        }
    }

    pub fn buffer(&self) -> Buffer {
        self.buffer
    }

    pub fn allocate(&mut self, size: u64) -> Option<StorageBufferAllocation> {
        if size == 0 {
            return None;
        }
        self.allocator.allocate(size as u32).map(|allocation| StorageBufferAllocation {
            allocation,
            size,
            buffer: self.buffer(),
        })
    }

    pub fn free(&mut self, allocation: StorageBufferAllocation) {
        self.allocator.free(allocation.allocation);
    }
}

pub struct BlockBufferAllocation {
    offset: u32,
    buffer: Buffer,
}

impl BlockBufferAllocation {
    pub fn offset(&self) -> u32 {
        self.offset
    }
}

pub struct BlockBuffer {
    buffer: Buffer,
    free_indices: Vec<u32>,
    stride: u32,
    num_of_objs: u32,
}

impl BlockBuffer {
    pub fn new(stride: u32, desc: &BufferDescription) -> Self {
        assert!(desc.size <= u32::MAX as u64);
        assert!(desc.size % stride as u64 == 0);

        let num_of_objs = desc.size as u32 / stride;

        Self {
            buffer: create_buffer(desc),
            free_indices: (0..num_of_objs).rev().collect(),
            stride,
            num_of_objs,
        }
    }

    pub fn buffer(&self) -> Buffer {
        self.buffer
    }

    pub fn size(&self) -> u64 {
        self.num_of_objs as u64 * self.stride as u64
    }

    /// Returns a byte offset into the buffer.
    pub fn allocate(&mut self) -> Option<BlockBufferAllocation> {
        self.free_indices.pop().map(|index| BlockBufferAllocation {
            offset: index * self.stride,
            buffer: self.buffer(),
        })
    }

    /// Frees a previously allocated byte offset.
    pub fn free(&mut self, allocation: BlockBufferAllocation) {
        debug_assert_eq!(allocation.offset % self.stride, 0);
        assert!(self.buffer() == allocation.buffer);
        self.free_indices.push(allocation.offset / self.stride);
    }
}

pub struct StagingBuffer {
    buffer: Buffer,
    size: u64,
    head: u64,

    pending_uploads: HashMap<Buffer, Vec<BufferCopyRegion>>,
}

impl StagingBuffer {
    pub fn new(size: u64) -> Self {
        Self {
            buffer: create_buffer(&BufferDescription {
                usage: BufferUsage::TRANSFER_SRC,
                size: size,
                memory_type: MemoryType::PreferHost,
            }),
            size,
            head: 0,

            pending_uploads: HashMap::new(),
        }
    }

    pub fn remaining(&self) -> u64 {
        self.size - self.head
    }

    pub fn buffer(&self) -> Buffer {
        self.buffer
    }

    pub fn queue_upload<T: Copy>(&mut self, data: &[T], dst: Buffer, offset: u64) -> bool {
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), size_of_val(data)) };

        if bytes.len() as u64 + self.head >= self.size {
            return false;
        }

        buffer_as_slice_mut::<u8>(&self.buffer)[self.head as usize..self.head as usize + bytes.len()].copy_from_slice(bytes);

        self.pending_uploads.entry(dst).or_default().push(BufferCopyRegion {
            src_offset: self.head,
            dst_offset: offset,
            size: bytes.len() as u64,
        });

        self.head += bytes.len() as u64;

        true
    }

    pub fn get_uploads(&mut self) -> HashMap<Buffer, Vec<BufferCopyRegion>> {
        self.head = 0;
        std::mem::take(&mut self.pending_uploads)
    }

    pub fn record_uploads(&mut self, cmd_buffer: &mut CommandBuffer) {
        for (dst, regions) in self.pending_uploads.drain() {
            cmd_buffer.copy_buffer(self.buffer, dst, &regions);
        }

        self.head = 0;
    }
}
