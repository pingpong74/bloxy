use std::ops::Mul;

use crate::{
    VoxelVolumeId, VoxelVolumeInstanceId,
    storage::{BlockBuffer, BlockBufferAllocation, StagingBuffer, StorageBuffer, StorageBufferAllocation},
};
use common_types::voxel_volume::VoxelVolume;
use glam::{Mat4, Quat, UVec3, Vec3};
use sgpu::{AccelerationStructureFlags, AccessType, Blas, BlasBuild, BlasGeometry, BlasGeometryType, BlasInstance, Buffer, BufferUsage, CommandBuffer, GeometryFlags, InstanceFlags, Tlas};
use shaders::{
    VOXEL_WIDTH,
    voxel_volume::{VoxelVolumeInstance, VoxelVolumeMetaData},
};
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
    voxel_volume_instance_allocation: BlockBufferAllocation,
}

pub(crate) struct AccelerationStructure {
    tlas: Tlas,
    tlas_storage_buffer: Buffer,
    tlas_scratch_buffer: Buffer,

    voxel_volume_blases: SlotMap<DefaultKey, VolumeSlot>,
    voxel_volume_instance: SlotMap<DefaultKey, InstanceSlot>,

    voxel_volume_meta_buffer: BlockBuffer,
    voxel_volume_instance_buffer: BlockBuffer,
    voxel_volume_buffer: StorageBuffer,

    // trafer and staging
    staging_buffer: StagingBuffer,
    to_build: Vec<VoxelVolumeId>,

    // I can just keep 1 BLAS and scale it about based on the voxel volume...
    // all this just remains constant through out
    blas: Blas,
    blas_storage_buffer: Buffer,
    blas_aabb_buffer: Buffer,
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
            usage: BufferUsage::ACCELERATION_STRUCTURE_BUILD_INPUT,
            size: tlas_sizes.scratch_size,
            memory_type: sgpu::MemoryType::DeviceLocal,
        });

        let tlas = sgpu::create_tlas(&sgpu::TlasDescription {
            max_instances: MAX_INSTANCES_AND_BLAS,
            flags: AccelerationStructureFlags::PREFER_FAST_BUILD | AccelerationStructureFlags::ALLOW_UPDATE,
            buffer: tlas_storage_buffer,
            offset: 0,
        });

        let voxel_volume_instance_buffer = BlockBuffer::new(
            std::mem::size_of::<VoxelVolumeInstance>() as u32,
            &sgpu::BufferDescription {
                usage: BufferUsage::TRANSFER_DST | BufferUsage::STORAGE | BufferUsage::ACCELERATION_STRUCTURE_BUILD_INPUT,
                size: std::mem::size_of::<VoxelVolumeInstance>() as u64 * MAX_INSTANCES_AND_BLAS as u64,
                memory_type: sgpu::MemoryType::DeviceLocal,
            },
        );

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
            usage: BufferUsage::ACCELERATION_STRUCTURE_BUILD_INPUT,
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

        let mut cmd = sgpu::record(sgpu::QueueType::Compute);

        cmd.fill_buffer(voxel_volume_instance_buffer.buffer(), 0, std::mem::size_of::<VoxelVolumeInstance>() as u64 * MAX_INSTANCES_AND_BLAS as u64, 0);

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

        assert!(blas_size.scratch_size < tlas_sizes.scratch_size);

        Self {
            // all tlas related data
            tlas,
            tlas_scratch_buffer,
            tlas_storage_buffer,

            // CPU side tracking
            voxel_volume_blases: SlotMap::default(),
            voxel_volume_instance: SlotMap::default(),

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
            voxel_volume_instance_buffer,

            // transfers and builds
            staging_buffer: StagingBuffer::new(STAGING_BUFFER_SIZE),
            to_build: Vec::new(),

            // blas data
            blas,
            blas_storage_buffer,
            blas_aabb_buffer,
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

        self.staging_buffer.queue_upload(&volume.raw(), self.voxel_volume_buffer.buffer(), voxel_volume_allocation.offset() as u64);
        self.staging_buffer.queue_upload(&[VoxelVolumeMetaData::new(volume.dimensions.to_array(), volume.raw_type(), voxel_volume_allocation.offset())], self.voxel_volume_meta_buffer.buffer(), voxel_volume_meta_allocation.offset() as u64);

        Some(VoxelVolumeId {
            id: self.voxel_volume_blases.insert(VolumeSlot {
                dimensions: volume.dimensions,
                voxel_volume_allocation,
                voxel_volume_meta_allocation,
            }),
        })
    }

    pub(crate) fn new_voxel_volume_instance(&mut self, volume_id: VoxelVolumeId, position: Vec3, rotation: Quat, scale: Vec3) -> Option<VoxelVolumeInstanceId> {
        let Some(voxel_volume) = self.voxel_volume_blases.get(volume_id.id) else {
            return None;
        };

        let voxel_volume_instance_allocation = self.voxel_volume_instance_buffer.allocate()?;
        self.staging_buffer.queue_upload(
            &BlasInstance {
                transform: to_row_major_3x4(Mat4::from_scale_rotation_translation(scale * voxel_volume.dimensions.as_vec3() * VOXEL_WIDTH, rotation, position)),
                custom_index: voxel_volume.voxel_volume_meta_allocation.offset() / std::mem::size_of::<VoxelVolumeMetaData>() as u32,
                mask: 0xFF,
                sbt_offset: 0,
                flags: InstanceFlags::empty(),
                blas: self.blas,
            }
            .bytes(),
            self.voxel_volume_instance_buffer.buffer(),
            voxel_volume_instance_allocation.offset() as u64,
        );

        Some(VoxelVolumeInstanceId {
            id: self.voxel_volume_instance.insert(InstanceSlot {
                voxel_volume_instance_allocation,
            }),
        })
    }

    pub(crate) fn update_voxel_volume_instance(&mut self, voxel_volume_instance_id: VoxelVolumeInstanceId, position: Vec3, rotation: Quat, scale: Vec3) {}

    pub(crate) fn copy_staged_data(&mut self, cmd_buffer: &mut CommandBuffer) {
        self.staging_buffer.record_uploads(cmd_buffer);
    }

    pub(crate) fn build_tlas(&mut self, cmd_buffer: &mut CommandBuffer) {
        cmd_buffer.build_tlas(sgpu::TlasBuild::Build(self.tlas), self.voxel_volume_instance_buffer.buffer(), self.tlas_scratch_buffer);
    }
}

fn to_row_major_3x4(m: Mat4) -> [f32; 12] {
    let c = m.to_cols_array();
    [
        c[0], c[4], c[8], c[12], c[1], c[5], c[9], c[13], c[2], c[6], c[10], c[14],
    ]
}
