use std::collections::HashMap;

use crate::{
    VoxelVolumeId, VoxelVolumeInstanceId,
    storage::{BlockBuffer, BlockBufferAllocation, StagingBuffer, StorageBuffer, StorageBufferAllocation},
};
use common_types::voxel_volume::VoxelVolume;
use glam::{Mat4, Quat, UVec3, Vec3};
use sgpu::{AccelerationStructureFlags, AccessType, Blas, BlasBuild, BlasGeometry, BlasGeometryType, BlasInstance, Buffer, BufferCopyRegion, BufferDescription, BufferUsage, GeometryFlags, InstanceFlags, QueueType, Tlas};
use shaders::{VOXEL_WIDTH, voxel_volume::VoxelVolumeMetaData};
use slotmap::{DefaultKey, SlotMap};

pub const MAX_INSTANCES_AND_BLAS: u32 = 100;
pub const VOXEL_VOLUME_BUFFER: u64 = 100000;
pub const STAGING_BUFFER_SIZE: u64 = 100000;

struct VolumeSlot {
    dimensions: UVec3,
    voxel_volume_allocation: StorageBufferAllocation,
    voxel_volume_meta_allocation: BlockBufferAllocation,
}

struct InstanceSlot {
    instance_allocation: BlockBufferAllocation,
    dimensions: UVec3,
}

pub(crate) struct AccelerationStructure {
    tlas: Tlas,
    tlas_storage_buffer: Buffer,
    tlas_scratch_buffer: Buffer,

    voxel_volume_blases: SlotMap<DefaultKey, VolumeSlot>,
    voxel_volume_instances: SlotMap<DefaultKey, InstanceSlot>,

    voxel_volume_meta_buffer: BlockBuffer,
    voxel_volume_instance_buffer: BlockBuffer,
    voxel_volume_buffer: StorageBuffer,

    // transfers and staging
    staging_buffer: StagingBuffer,

    // every instance is the same unscaled voxel volume
    blas: Blas,
    blas_storage_buffer: Buffer,
    blas_aabb_buffer: Buffer,

    pending_update: bool,
}

impl AccelerationStructure {
    pub(crate) fn new() -> Self {
        let tlas_sizes = sgpu::tlas_build_sizes(&sgpu::TlasBuildSizesDescription {
            max_instances: MAX_INSTANCES_AND_BLAS,
            flags: AccelerationStructureFlags::PREFER_FAST_BUILD | AccelerationStructureFlags::ALLOW_UPDATE,
        });

        let tlas_storage_buffer = sgpu::create_buffer(&sgpu::BufferDescription {
            usage: BufferUsage::ACCELERATION_STRUCTURE_STORAGE,
            size: tlas_sizes.as_size,
            memory_type: sgpu::MemoryType::DeviceLocal,
        });

        let tlas_scratch_buffer = sgpu::create_buffer(&sgpu::BufferDescription {
            usage: BufferUsage::STORAGE | BufferUsage::ACCELERATION_STRUCTURE_BUILD_INPUT,
            size: tlas_sizes.scratch_size,
            memory_type: sgpu::MemoryType::DeviceLocal,
        });

        let tlas = sgpu::create_tlas(&sgpu::TlasDescription {
            max_instances: MAX_INSTANCES_AND_BLAS,
            flags: AccelerationStructureFlags::PREFER_FAST_BUILD | AccelerationStructureFlags::ALLOW_UPDATE,
            buffer: tlas_storage_buffer,
            offset: 0,
        });

        let blas_size = sgpu::blas_build_sizes(&sgpu::BlasBuildSizesDescription {
            geometries: &[
                BlasGeometryType::Aabbs {
                    stride: 24,
                    primitive_count: 1,
                    flags: GeometryFlags::empty(),
                },
            ],
            flags: AccelerationStructureFlags::PREFER_FAST_TRACE,
        });

        let blas_storage_buffer = sgpu::create_buffer(&sgpu::BufferDescription {
            usage: BufferUsage::ACCELERATION_STRUCTURE_STORAGE,
            size: blas_size.as_size,
            memory_type: sgpu::MemoryType::DeviceLocal,
        });

        let blas_aabb_buffer = sgpu::create_buffer(&sgpu::BufferDescription {
            usage: BufferUsage::ACCELERATION_STRUCTURE_BUILD_INPUT | BufferUsage::TRANSFER_DST,
            size: 24,
            memory_type: sgpu::MemoryType::DeviceLocal,
        });

        let blas = sgpu::create_blas(&sgpu::BlasDescription {
            geometries: &[
                BlasGeometry::Aabbs {
                    buffer: blas_aabb_buffer,
                    buffer_offset: 0,
                    stride: 24,
                    primitive_count: 1,
                    flags: GeometryFlags::empty(),
                },
            ],
            flags: AccelerationStructureFlags::PREFER_FAST_TRACE,
            buffer: blas_storage_buffer,
            offset: 0,
        });

        assert!(blas_size.scratch_size < tlas_sizes.scratch_size);

        let mut cmd = sgpu::record(QueueType::Graphics);
        cmd.update_buffer(
            blas_aabb_buffer,
            0,
            &[
                0.0f32, 0.0, 0.0, 1.0, 1.0, 1.0,
            ],
        );
        cmd.global_barrier(&sgpu::GlobalBarrier {
            previous_accesses: &[AccessType::TransferWrite],
            next_accesses: &[AccessType::AccelerationStructureBuildInputRead],
        });
        cmd.build_blas(BlasBuild::Build(blas), tlas_scratch_buffer);
        sgpu::wait(sgpu::submit(&[cmd]));

        Self {
            // all tlas related data
            tlas,
            tlas_scratch_buffer,
            tlas_storage_buffer,

            // CPU side tracking
            voxel_volume_blases: SlotMap::default(),
            voxel_volume_instances: SlotMap::default(),

            // voxel volume and instance data
            voxel_volume_buffer: StorageBuffer::new(&sgpu::BufferDescription {
                usage: BufferUsage::TRANSFER_DST | BufferUsage::STORAGE,
                size: VOXEL_VOLUME_BUFFER,
                memory_type: sgpu::MemoryType::DeviceLocal,
            }),
            voxel_volume_meta_buffer: BlockBuffer::new(
                std::mem::size_of::<VoxelVolumeMetaData>() as u32,
                &sgpu::BufferDescription {
                    usage: BufferUsage::TRANSFER_DST | BufferUsage::STORAGE | BufferUsage::ACCELERATION_STRUCTURE_BUILD_INPUT,
                    size: std::mem::size_of::<VoxelVolumeMetaData>() as u64 * MAX_INSTANCES_AND_BLAS as u64,
                    memory_type: sgpu::MemoryType::DeviceLocal,
                },
            ),
            voxel_volume_instance_buffer: BlockBuffer::new(
                64,
                &BufferDescription {
                    usage: BufferUsage::TRANSFER_DST | BufferUsage::STORAGE | BufferUsage::ACCELERATION_STRUCTURE_BUILD_INPUT,
                    size: 64 * MAX_INSTANCES_AND_BLAS as u64,
                    memory_type: sgpu::MemoryType::DeviceLocal,
                },
            ),

            // transfers and builds
            staging_buffer: StagingBuffer::new(STAGING_BUFFER_SIZE),

            // blas data
            blas,
            blas_storage_buffer,
            blas_aabb_buffer,

            pending_update: false,
        }
    }

    pub(crate) fn new_voxel_volume(&mut self, volume: VoxelVolume) -> Option<VoxelVolumeId> {
        let data_size = volume.gpu_size();
        let meta_size = std::mem::size_of::<VoxelVolumeMetaData>() as u64;
        if data_size + meta_size > self.staging_buffer.remaining() {
            return None;
        }

        let voxel_volume_allocation = self.voxel_volume_buffer.allocate(data_size)?;
        let Some(voxel_volume_meta_allocation) = self.voxel_volume_meta_buffer.allocate() else {
            self.voxel_volume_buffer.free(voxel_volume_allocation);
            return None;
        };

        // Since we are storing index instead of byte offset
        // this needs to be converted into an index
        assert_eq!(voxel_volume_allocation.offset() % 4, 0, "voxel volume allocations must be word aligned");

        self.staging_buffer.queue_upload(&volume.raw(), self.voxel_volume_buffer.buffer(), voxel_volume_allocation.offset() as u64);
        self.staging_buffer.queue_upload(&[VoxelVolumeMetaData::new(volume.dimensions.to_array(), volume.raw_type(), voxel_volume_allocation.offset() / 4)], self.voxel_volume_meta_buffer.buffer(), voxel_volume_meta_allocation.offset() as u64);

        Some(VoxelVolumeId {
            id: self.voxel_volume_blases.insert(VolumeSlot {
                dimensions: volume.dimensions,
                voxel_volume_allocation,
                voxel_volume_meta_allocation,
            }),
        })
    }

    pub(crate) fn remove_voxel_volume(&mut self, voxel_volume_id: VoxelVolumeId) {
        let Some(voxel_volume_slot) = self.voxel_volume_blases.remove(voxel_volume_id.id) else {
            return;
        };

        self.voxel_volume_buffer.free(voxel_volume_slot.voxel_volume_allocation);
        self.voxel_volume_meta_buffer.free(voxel_volume_slot.voxel_volume_meta_allocation);
    }

    pub(crate) fn new_voxel_volume_instance(&mut self, volume_id: VoxelVolumeId, position: Vec3, rotation: Quat, scale: Vec3) -> Option<VoxelVolumeInstanceId> {
        let volume = self.voxel_volume_blases.get(volume_id.id)?;

        let record = BlasInstance {
            transform: to_row_major_3x4(Mat4::from_scale_rotation_translation(scale * volume.dimensions.as_vec3() * VOXEL_WIDTH, rotation, position)),
            custom_index: volume.voxel_volume_meta_allocation.offset() / std::mem::size_of::<VoxelVolumeMetaData>() as u32,
            mask: 0xFF,
            sbt_offset: 0,
            flags: InstanceFlags::empty(),
            blas: self.blas,
        };

        let instance_allocation = self.voxel_volume_instance_buffer.allocate()?;

        self.staging_buffer.queue_upload(&record.bytes(), self.voxel_volume_instance_buffer.buffer(), instance_allocation.offset() as u64);

        self.pending_update = true;

        Some(VoxelVolumeInstanceId {
            id: self.voxel_volume_instances.insert(InstanceSlot {
                instance_allocation,
                dimensions: volume.dimensions,
            }),
        })
    }

    pub(crate) fn update_voxel_volume_instance(&mut self, voxel_volume_instance_id: VoxelVolumeInstanceId, position: Vec3, rotation: Quat, scale: Vec3) {
        let Some(instance_slot) = self.voxel_volume_instances.get(voxel_volume_instance_id.id) else {
            return;
        };

        let new_transform = to_row_major_3x4(Mat4::from_scale_rotation_translation(scale * instance_slot.dimensions.as_vec3() * VOXEL_WIDTH, rotation, position));

        self.staging_buffer.queue_upload(&new_transform, self.voxel_volume_instance_buffer.buffer(), instance_slot.instance_allocation.offset() as u64);

        self.pending_update = true;
    }

    pub(crate) fn remove_voxel_volume_instance(&mut self, voxel_volume_instance_id: VoxelVolumeInstanceId) {
        let Some(instance_slot) = self.voxel_volume_instances.remove(voxel_volume_instance_id.id) else {
            return;
        };

        self.staging_buffer.queue_upload(&[0; 64], self.voxel_volume_instance_buffer.buffer(), instance_slot.instance_allocation.offset() as u64);

        self.pending_update = true;
    }

    pub(crate) fn get_uploads(&mut self) -> HashMap<Buffer, Vec<BufferCopyRegion>> {
        self.pending_update = false;
        self.staging_buffer.get_uploads()
    }

    /// Uploads everything and builds the acceleration structure.
    pub(crate) fn upload_and_build(&mut self) {
        let mut cmd = sgpu::record(QueueType::Graphics);

        self.staging_buffer.record_uploads(&mut cmd);
        cmd.global_barrier(&sgpu::GlobalBarrier {
            previous_accesses: &[AccessType::TransferWrite],
            next_accesses: &[AccessType::AccelerationStructureBuildInputRead],
        });
        cmd.build_tlas(sgpu::TlasBuild::Build(self.tlas), self.voxel_volume_instance_buffer.buffer(), self.tlas_scratch_buffer);

        sgpu::wait(sgpu::submit(&[cmd]));

        self.pending_update = true;
    }

    pub(crate) fn pending_update(&self) -> bool {
        self.pending_update
    }

    pub(crate) fn tlas(&self) -> Tlas {
        self.tlas
    }

    pub(crate) fn voxel_volume_buffer(&self) -> Buffer {
        self.voxel_volume_buffer.buffer()
    }

    pub(crate) fn voxel_volume_meta_buffer(&self) -> Buffer {
        self.voxel_volume_meta_buffer.buffer()
    }

    pub(crate) fn voxel_volume_instance_buffer(&self) -> Buffer {
        self.voxel_volume_instance_buffer.buffer()
    }

    pub(crate) fn staging_buffer(&self) -> Buffer {
        self.staging_buffer.buffer()
    }

    pub(crate) fn tlas_scratch_buffer(&self) -> Buffer {
        self.tlas_scratch_buffer
    }

    pub(crate) fn destroy(&mut self) {
        sgpu::destroy_blas(self.blas);
        sgpu::destroy_tlas(self.tlas);

        sgpu::destroy_buffer(self.blas_storage_buffer);
        sgpu::destroy_buffer(self.blas_aabb_buffer);
        sgpu::destroy_buffer(self.tlas_storage_buffer);
        sgpu::destroy_buffer(self.tlas_scratch_buffer);

        sgpu::destroy_buffer(self.voxel_volume_buffer.buffer());
        sgpu::destroy_buffer(self.voxel_volume_meta_buffer.buffer());
        sgpu::destroy_buffer(self.staging_buffer.buffer());
        sgpu::destroy_buffer(self.voxel_volume_instance_buffer());
    }
}

fn to_row_major_3x4(m: Mat4) -> [f32; 12] {
    let c = m.to_cols_array();
    [
        c[0], c[4], c[8], c[12], c[1], c[5], c[9], c[13], c[2], c[6], c[10], c[14],
    ]
}
