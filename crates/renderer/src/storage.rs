use std::collections::HashMap;

use sgpu::{buffer_as_slice, buffer_as_slice_mut, create_buffer, destroy_buffer, Buffer, BufferCopyRegion, BufferDescription, BufferUsage, CommandBuffer, MemoryType};

const MIN_BUFFER_GROWTH_ALIGN: u64 = 4096;

fn round_up_to(value: u64, alignment: u64) -> u64 {
    value.div_ceil(alignment) * alignment
}

fn next_capacity(current: u64, required_growth: u64) -> Option<u64> {
    let target = current.saturating_mul(2).max(current.saturating_add(required_growth)).max(MIN_BUFFER_GROWTH_ALIGN);
    let aligned = target.checked_add(MIN_BUFFER_GROWTH_ALIGN - 1)? / MIN_BUFFER_GROWTH_ALIGN * MIN_BUFFER_GROWTH_ALIGN;
    (aligned <= u32::MAX as u64).then_some(aligned)
}

#[derive(Clone, Copy)]
pub struct BufferGrowth {
    pub old: Buffer,
    pub new: Buffer,
    pub old_size: u64,
}

/// This needes to be improved.
/// Ideally, we will reuse code from offset-allocator.
/// offset-allocator does not allow for "growing"
struct RangeAllocator {
    capacity: u32,
    /// (offset, size)
    free_ranges: Vec<(u32, u32)>,
}

impl RangeAllocator {
    fn new(capacity: u32) -> Self {
        Self {
            capacity,
            free_ranges: if capacity == 0 {
                Vec::new()
            } else {
                vec![(0, capacity)]
            },
        }
    }

    fn allocate(&mut self, size: u32, align: u32) -> Option<u32> {
        if size == 0 {
            return None;
        }
        for index in 0..self.free_ranges.len() {
            let (start, len) = self.free_ranges[index];
            let aligned = start.checked_add(align - 1)? & !(align - 1);
            let overhead = aligned - start;
            if u64::from(len) < u64::from(overhead) + u64::from(size) {
                continue;
            }
            let offset = aligned;
            let end = offset + size;
            let range_end = start + len;
            let mut replacement = Vec::new();
            if offset > start {
                replacement.push((start, offset - start));
            }
            if end < range_end {
                replacement.push((end, range_end - end));
            }
            self.free_ranges.splice(index..=index, replacement);
            return Some(offset);
        }
        None
    }

    fn free(&mut self, offset: u32, size: u32) {
        debug_assert!(size > 0);
        debug_assert!(offset.checked_add(size).is_some_and(|end| end <= self.capacity));

        let insert = self.free_ranges.partition_point(|&(start, _)| start < offset);
        self.free_ranges.insert(insert, (offset, size));

        if insert + 1 < self.free_ranges.len() && self.free_ranges[insert].0 + self.free_ranges[insert].1 == self.free_ranges[insert + 1].0 {
            let next = self.free_ranges.remove(insert + 1);
            self.free_ranges[insert].1 += next.1;
        }
        if insert > 0 && self.free_ranges[insert - 1].0 + self.free_ranges[insert - 1].1 == self.free_ranges[insert].0 {
            let current = self.free_ranges.remove(insert);
            self.free_ranges[insert - 1].1 += current.1;
        }
    }

    fn grow(&mut self, new_capacity: u32) {
        debug_assert!(new_capacity >= self.capacity);
        let old_capacity = self.capacity;
        self.capacity = new_capacity;
        if new_capacity > old_capacity {
            self.free(
                if old_capacity == 0 {
                    0
                } else {
                    old_capacity
                },
                new_capacity - old_capacity,
            );
        }
    }
}

#[derive(Clone, Copy)]
pub struct StorageBufferAllocation {
    offset: u32,
    size: u32,
}

impl StorageBufferAllocation {
    pub fn offset(&self) -> u32 {
        self.offset
    }

    pub fn size(&self) -> u32 {
        self.size
    }
}

/// Resizable storage buffer; allocations keep their offsets across growth.
pub struct StorageBuffer {
    desc: BufferDescription,
    buffer: Buffer,
    capacity: u64,
    allocator: RangeAllocator,
}

impl StorageBuffer {
    pub fn new(desc: &BufferDescription) -> Self {
        assert!(desc.size <= u32::MAX as u64);
        assert!(desc.size % 4 == 0, "storage buffer size must be 4-byte aligned for buffer copies");
        Self {
            desc: *desc,
            buffer: create_buffer(desc),
            capacity: desc.size,
            allocator: RangeAllocator::new(desc.size as u32),
        }
    }

    pub fn buffer(&self) -> Buffer {
        self.buffer
    }

    pub fn allocate(&mut self, size: u64) -> Option<StorageBufferAllocation> {
        if size == 0 || size > u32::MAX as u64 {
            return None;
        }
        let size = size as u32;
        self.allocator.allocate(size, 4).map(|offset| StorageBufferAllocation {
            offset,
            size,
        })
    }

    pub fn free(&mut self, allocation: StorageBufferAllocation) {
        self.allocator.free(allocation.offset, allocation.size);
    }

    /// Allocates a larger replacement; the caller copies old contents and retires the old buffer.
    pub fn grow(&mut self, required_growth: u64) -> Option<BufferGrowth> {
        let new_capacity = next_capacity(self.capacity, required_growth)?;

        let mut desc = self.desc;
        desc.size = new_capacity;
        let new = create_buffer(&desc);

        let old = self.buffer;
        let old_size = self.capacity;
        self.buffer = new;
        self.desc = desc;
        self.capacity = new_capacity;
        self.allocator.grow(new_capacity as u32);

        Some(BufferGrowth {
            old,
            new,
            old_size,
        })
    }
}

#[derive(Clone, Copy)]
pub struct BlockBufferAllocation {
    offset: u32,
    index: u32,
}

impl BlockBufferAllocation {
    pub fn offset(&self) -> u32 {
        self.offset
    }
}

/// Resizable array of fixed-stride blocks; growth appends new blocks.
pub struct BlockBuffer {
    desc: BufferDescription,
    buffer: Buffer,
    free_indices: Vec<u32>,
    stride: u32,
    capacity_blocks: u32,
    high_water: u32,
}

impl BlockBuffer {
    pub fn new(stride: u32, desc: &BufferDescription) -> Self {
        assert!(desc.size <= u32::MAX as u64);
        assert!(stride > 0 && stride % 4 == 0, "block stride must be 4-byte aligned");
        assert!(desc.size % stride as u64 == 0);

        let num_of_objs = (desc.size / stride as u64) as u32;

        Self {
            desc: *desc,
            buffer: create_buffer(desc),
            free_indices: (0..num_of_objs).rev().collect(),
            stride,
            capacity_blocks: num_of_objs,
            high_water: 0,
        }
    }

    pub fn buffer(&self) -> Buffer {
        self.buffer
    }

    /// Number of blocks covering every index ever allocated.
    pub fn high_water(&self) -> u32 {
        self.high_water
    }

    /// Returns a byte offset into the buffer.
    pub fn allocate(&mut self) -> Option<BlockBufferAllocation> {
        self.free_indices.pop().map(|index| {
            self.high_water = self.high_water.max(index + 1);
            BlockBufferAllocation {
                offset: index * self.stride,
                index,
            }
        })
    }

    /// Frees a previously allocated byte offset.
    pub fn free(&mut self, allocation: BlockBufferAllocation) {
        debug_assert_eq!(allocation.offset, allocation.index * self.stride);
        self.free_indices.push(allocation.index);
    }

    /// Allocates a geometrically larger buffer and appends its block indices to the free list.
    pub fn grow(&mut self) -> Option<BufferGrowth> {
        let old_blocks = self.capacity_blocks;
        let new_blocks = old_blocks.saturating_mul(2).max(1);
        let new_size = u64::from(new_blocks).checked_mul(u64::from(self.stride))?;
        if new_size > u64::from(u32::MAX) || new_blocks <= old_blocks {
            return None;
        }

        let mut desc = self.desc;
        desc.size = new_size;
        let new = create_buffer(&desc);

        let old = self.buffer;
        let old_size = self.desc.size;
        self.buffer = new;
        self.desc = desc;
        self.capacity_blocks = new_blocks;
        for index in (old_blocks..new_blocks).rev() {
            self.free_indices.push(index);
        }

        Some(BufferGrowth {
            old,
            new,
            old_size,
        })
    }
}

/// Host-visible staging buffer with a write cursor and pending copy regions.
pub struct StagingBuffer {
    desc: BufferDescription,
    buffer: Buffer,
    size: u64,
    head: u64,
    pending_uploads: HashMap<Buffer, Vec<BufferCopyRegion>>,
}

impl StagingBuffer {
    pub fn new(size: u64) -> Self {
        let size = round_up_to(size.max(8), 8);
        let desc = BufferDescription {
            usage: BufferUsage::TRANSFER_SRC,
            size,
            memory_type: MemoryType::PreferHost,
        };
        Self {
            desc,
            buffer: create_buffer(&desc),
            size,
            head: 0,
            pending_uploads: HashMap::new(),
        }
    }

    pub fn buffer(&self) -> Buffer {
        self.buffer
    }

    /// Replaces this buffer with a larger one, keeping bytes already written for the batch.
    pub fn grow(&mut self, additional_bytes: u64) {
        let used = self.head;
        let Some(needed) = used.checked_add(additional_bytes) else {
            return;
        };
        if needed <= self.size {
            return;
        }

        let new_size = round_up_to(self.size.saturating_mul(2).max(needed), MIN_BUFFER_GROWTH_ALIGN);

        let mut desc = self.desc;
        desc.size = new_size;
        let new = create_buffer(&desc);

        if used > 0 {
            let old_bytes = buffer_as_slice::<u8>(&self.buffer);
            let new_bytes = buffer_as_slice_mut::<u8>(&new);
            new_bytes[..used as usize].copy_from_slice(&old_bytes[..used as usize]);
        }

        sgpu::destroy_buffer(self.buffer);

        self.buffer = new;
        self.desc = desc;
        self.size = new_size;
    }

    pub fn rebind_destination(&mut self, old: Buffer, new: Buffer) {
        if let Some(regions) = self.pending_uploads.remove(&old) {
            self.pending_uploads.entry(new).or_default().extend(regions);
        }
    }

    pub fn drop_pending_regions(&mut self, dst: Buffer, offset: u64, size: u64) {
        let end = offset.saturating_add(size);
        let Some(regions) = self.pending_uploads.get_mut(&dst) else {
            return;
        };
        regions.retain(|region| {
            let region_end = region.dst_offset.saturating_add(region.size);
            region_end <= offset || region.dst_offset >= end
        });
        if regions.is_empty() {
            self.pending_uploads.remove(&dst);
        }
    }

    pub fn queue_upload<T: Copy>(&mut self, data: &[T], dst: Buffer, offset: u64) -> bool {
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), size_of_val(data)) };
        assert_eq!(bytes.len() % 4, 0, "buffer copy sizes must be 4-byte aligned");
        assert_eq!(offset % 4, 0, "buffer copy destination offsets must be 4-byte aligned");
        debug_assert_eq!(self.head % 4, 0, "staging writes must stay 4-byte aligned");

        if bytes.len() as u64 + self.head > self.size {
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
        std::mem::take(&mut self.pending_uploads)
    }

    pub fn record_uploads(&mut self, cmd_buffer: &mut CommandBuffer) -> bool {
        let had_uploads = !self.pending_uploads.is_empty();
        for (dst, regions) in self.pending_uploads.drain() {
            cmd_buffer.copy_buffer(self.buffer, dst, &regions);
        }
        had_uploads
    }

    fn reset_batch(&mut self) {
        debug_assert!(self.pending_uploads.is_empty(), "a completed batch must have been taken or recorded");
        self.head = 0;
    }
}

struct StagingSlot {
    buffer: StagingBuffer,
    last_batch: Option<sgpu::Counter>,
}

pub struct StagingRing {
    slots: Vec<StagingSlot>,
    active: usize,
    batch_submitted: bool,
}

impl StagingRing {
    pub fn new(frames_in_flight: usize, slot_size: u64) -> Self {
        assert!(frames_in_flight >= 1, "staging ring needs at least one slot");
        Self {
            slots: (0..frames_in_flight)
                .map(|_| StagingSlot {
                    buffer: StagingBuffer::new(slot_size),
                    last_batch: None,
                })
                .collect(),
            active: 0,
            batch_submitted: false,
        }
    }

    pub fn buffer(&self) -> Buffer {
        self.slots[self.active].buffer.buffer()
    }

    /// Waits on the last submitted counter then returns the staging buffer of the current active frame
    fn writable_slot(&mut self) -> &mut StagingBuffer {
        let slot = &mut self.slots[self.active];
        if let Some(counter) = slot.last_batch.take() {
            sgpu::wait(counter);
        }
        &mut slot.buffer
    }

    pub fn grow(&mut self, additional_bytes: u64) {
        self.writable_slot().grow(additional_bytes);
    }

    pub fn rebind_destination(&mut self, old: Buffer, new: Buffer) {
        self.slots[self.active].buffer.rebind_destination(old, new);
    }

    pub fn drop_pending_regions(&mut self, dst: Buffer, offset: u64, size: u64) {
        self.slots[self.active].buffer.drop_pending_regions(dst, offset, size);
    }

    pub fn queue_upload<T: Copy>(&mut self, data: &[T], dst: Buffer, offset: u64) -> bool {
        self.writable_slot().queue_upload(data, dst, offset)
    }

    pub fn get_uploads(&mut self) -> HashMap<Buffer, Vec<BufferCopyRegion>> {
        let uploads = self.slots[self.active].buffer.get_uploads();
        self.batch_submitted |= !uploads.is_empty();
        uploads
    }

    pub fn record_uploads(&mut self, cmd_buffer: &mut CommandBuffer) {
        let had_uploads = self.slots[self.active].buffer.record_uploads(cmd_buffer);
        self.batch_submitted |= had_uploads;
    }

    /// Finishes the active slot's batch and rotates; empty batches do not rotate.
    pub fn complete_batch(&mut self, counter: sgpu::Counter) {
        if !self.batch_submitted {
            return;
        }
        self.batch_submitted = false;
        let slot = &mut self.slots[self.active];
        slot.last_batch = Some(counter);
        slot.buffer.reset_batch();
        self.active = (self.active + 1) % self.slots.len();
    }

    pub fn destroy(&mut self) {
        for slot in &mut self.slots {
            destroy_buffer(slot.buffer.buffer());
        }
    }
}
