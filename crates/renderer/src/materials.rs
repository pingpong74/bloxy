use common_types::MaterialMetaData;
use sgpu::{AccessType, Buffer, BufferDescription, BufferUsage, GlobalBarrier, MemoryType, QueueType};

/// Maximum number of materials the GPU material buffer can hold.
pub const MAX_MATERIALS: u32 = 256;

pub struct Materials {
    buffer: Buffer,
    count: u32,
}

impl Materials {
    pub fn new(materials: &[MaterialMetaData]) -> Self {
        assert!(materials.len() <= MAX_MATERIALS as usize, "at most {MAX_MATERIALS} materials are supported, got {}", materials.len());

        let mut data = [MaterialMetaData::default(); MAX_MATERIALS as usize];
        data[..materials.len()].copy_from_slice(materials);

        let buffer = sgpu::create_buffer(&BufferDescription {
            usage: BufferUsage::TRANSFER_DST | BufferUsage::STORAGE,
            size: std::mem::size_of::<MaterialMetaData>() as u64 * MAX_MATERIALS as u64,
            memory_type: MemoryType::DeviceLocal,
        });

        // Static upload of every slot once before the render graph starts.
        let mut cmd = sgpu::record(QueueType::Graphics);
        cmd.update_buffer(buffer, 0, &data);
        cmd.global_barrier(&GlobalBarrier {
            previous_accesses: &[AccessType::TransferWrite],
            next_accesses: &[AccessType::ComputeShaderStorageRead],
        });
        sgpu::wait(sgpu::submit(&[cmd]));

        Self {
            buffer,
            count: materials.len() as u32,
        }
    }

    pub fn buffer(&self) -> Buffer {
        self.buffer
    }

    pub fn len(&self) -> u32 {
        self.count
    }

    pub fn destroy(&mut self) {
        sgpu::destroy_buffer(self.buffer);
    }
}
