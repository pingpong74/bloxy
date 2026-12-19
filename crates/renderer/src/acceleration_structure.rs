use std::collections::HashMap;

use crate::{
    VoxelVolumeId, VoxelVolumeInstanceId,
    storage::{BlockBuffer, BlockBufferAllocation, BufferGrowth, StagingRing, StorageBuffer, StorageBufferAllocation},
};
use common_types::voxel_volume::VoxelVolume;
use glam::{Mat4, Quat, UVec3, Vec3};
use sgpu::{AccelerationStructureFlags, AccessType, Blas, BlasBuild, BlasGeometry, BlasGeometryType, BlasInstance, Buffer, BufferCopyRegion, BufferDescription, BufferUsage, Counter, GeometryFlags, InstanceFlags, PipelineStage, QueueType, Tlas};
use shaders::{VOXEL_WIDTH, voxel_volume::VoxelVolumeMetaData};
use slotmap::{DefaultKey, SlotMap};

pub const MAX_INSTANCES_AND_BLAS: u32 = 100;
pub const VOXEL_VOLUME_BUFFER: u64 = 4096;
pub const STAGING_BUFFER_SIZE: u64 = 100000;
const INITIAL_VOLUME_META_SLOTS: u32 = 4;
const INITIAL_INSTANCE_SLOTS: u32 = 4;

struct VolumeSlot {
    dimensions: UVec3,
    voxel_volume_allocation: StorageBufferAllocation,
    voxel_volume_meta_allocation: BlockBufferAllocation,
}

#[derive(Clone, Copy)]
struct InstanceSlot {
    instance_allocation: BlockBufferAllocation,
    dimensions: UVec3,
    custom_index: u32,
}

#[derive(Clone, Copy)]
pub(crate) enum AccelerationStructureBuildMode {
    Update,
    Build,
    None,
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
    staging_ring: StagingRing,

    // every instance is the same unscaled voxel volume
    blas: Blas,
    blas_storage_buffer: Buffer,
    blas_aabb_buffer: Buffer,

    build_mode: AccelerationStructureBuildMode,
    pending_waits: Vec<Counter>,
    last_submitted: Option<Counter>,
}

impl AccelerationStructure {
    pub(crate) fn new(frames_in_flight: usize) -> Self {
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
                usage: BufferUsage::TRANSFER_SRC | BufferUsage::TRANSFER_DST | BufferUsage::STORAGE,
                size: VOXEL_VOLUME_BUFFER,
                memory_type: sgpu::MemoryType::DeviceLocal,
            }),
            voxel_volume_meta_buffer: BlockBuffer::new(
                std::mem::size_of::<VoxelVolumeMetaData>() as u32,
                &sgpu::BufferDescription {
                    usage: BufferUsage::TRANSFER_SRC | BufferUsage::TRANSFER_DST | BufferUsage::STORAGE | BufferUsage::ACCELERATION_STRUCTURE_BUILD_INPUT,
                    size: std::mem::size_of::<VoxelVolumeMetaData>() as u64 * INITIAL_VOLUME_META_SLOTS as u64,
                    memory_type: sgpu::MemoryType::DeviceLocal,
                },
            ),
            voxel_volume_instance_buffer: BlockBuffer::new(
                64,
                &BufferDescription {
                    usage: BufferUsage::TRANSFER_SRC | BufferUsage::TRANSFER_DST | BufferUsage::STORAGE | BufferUsage::ACCELERATION_STRUCTURE_BUILD_INPUT,
                    size: 64 * INITIAL_INSTANCE_SLOTS as u64,
                    memory_type: sgpu::MemoryType::DeviceLocal,
                },
            ),

            // transfers and builds
            staging_ring: StagingRing::new(frames_in_flight, (STAGING_BUFFER_SIZE / frames_in_flight as u64).max(8)),

            // blas data
            blas,
            blas_storage_buffer,
            blas_aabb_buffer,

            build_mode: AccelerationStructureBuildMode::None,
            pending_waits: Vec::new(),
            last_submitted: None,
        }
    }

    // Copies the contents of the old buffer into the new buffer
    // And adds a counter for that operation
    fn apply_gpu_growth(&mut self, growth: BufferGrowth) {
        self.staging_ring.rebind_destination(growth.old, growth.new);

        let mut cmd = sgpu::record(QueueType::Transfer);

        if let Some(counter) = self.pending_waits.last().copied().or(self.last_submitted) {
            cmd.wait_for(counter, sgpu::PipelineStage::ALL_COMMANDS);
        }

        cmd.copy_buffer(
            growth.old,
            growth.new,
            &[BufferCopyRegion {
                src_offset: 0,
                dst_offset: 0,
                size: growth.old_size,
            }],
        );
        cmd.destroy_buffer(growth.old);

        self.pending_waits.push(sgpu::submit(&[cmd]));
    }

    pub(crate) fn new_voxel_volume(&mut self, volume: VoxelVolume) -> Option<VoxelVolumeId> {
        let data_size = volume.gpu_size();
        let meta_size = std::mem::size_of::<VoxelVolumeMetaData>() as u64;
        if data_size == 0 || data_size.checked_add(meta_size)? > u32::MAX as u64 {
            return None;
        }

        self.staging_ring.grow(data_size + meta_size);

        let voxel_volume_meta_allocation = self.voxel_volume_meta_buffer.allocate().or_else(|| {
            self.voxel_volume_meta_buffer
                .grow()
                .map(|growth| {
                    self.apply_gpu_growth(growth);
                    self.voxel_volume_meta_buffer.allocate()
                })
                .flatten()
        })?;

        let Some(voxel_volume_allocation) = self.voxel_volume_buffer.allocate(data_size).or_else(|| {
            self.voxel_volume_buffer
                .grow(data_size)
                .map(|growth| {
                    self.apply_gpu_growth(growth);
                    self.voxel_volume_buffer.allocate(data_size)
                })
                .flatten()
        }) else {
            self.voxel_volume_meta_buffer.free(voxel_volume_meta_allocation);
            return None;
        };

        let meta = VoxelVolumeMetaData::new(volume.dimensions.to_array(), volume.raw_type(), voxel_volume_allocation.offset() / 4);

        // the not path should not really be hit as we have grown staging buffer before
        if !self.staging_ring.queue_upload(&volume.raw(), self.voxel_volume_buffer.buffer(), voxel_volume_allocation.offset() as u64) {
            self.voxel_volume_meta_buffer.free(voxel_volume_meta_allocation);
            self.voxel_volume_buffer.free(voxel_volume_allocation);

            return None;
        }

        if !self.staging_ring.queue_upload(&[meta], self.voxel_volume_meta_buffer.buffer(), voxel_volume_meta_allocation.offset() as u64) {
            self.voxel_volume_meta_buffer.free(voxel_volume_meta_allocation);
            self.voxel_volume_buffer.free(voxel_volume_allocation);
            self.staging_ring.drop_pending_regions(self.voxel_volume_buffer.buffer(), voxel_volume_allocation.offset() as u64, voxel_volume_allocation.size() as u64);

            return None;
        }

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

        self.staging_ring.drop_pending_regions(self.voxel_volume_buffer.buffer(), voxel_volume_slot.voxel_volume_allocation.offset() as u64, voxel_volume_slot.voxel_volume_allocation.size() as u64);
        self.staging_ring.drop_pending_regions(self.voxel_volume_meta_buffer.buffer(), voxel_volume_slot.voxel_volume_meta_allocation.offset() as u64, std::mem::size_of::<VoxelVolumeMetaData>() as u64);

        self.voxel_volume_buffer.free(voxel_volume_slot.voxel_volume_allocation);
        self.voxel_volume_meta_buffer.free(voxel_volume_slot.voxel_volume_meta_allocation);
    }

    pub(crate) fn new_voxel_volume_instance(&mut self, volume_id: VoxelVolumeId, position: Vec3, rotation: Quat) -> Option<VoxelVolumeInstanceId> {
        self.staging_ring.grow(64);

        let instance_allocation = self.voxel_volume_instance_buffer.allocate().or_else(|| {
            self.voxel_volume_instance_buffer
                .grow()
                .map(|growth| {
                    self.apply_gpu_growth(growth);
                    self.voxel_volume_instance_buffer.allocate()
                })
                .flatten()
        })?;

        let volume = self.voxel_volume_blases.get(volume_id.id)?;
        let custom_index = volume.voxel_volume_meta_allocation.offset() / std::mem::size_of::<VoxelVolumeMetaData>() as u32;

        let record = BlasInstance {
            transform: to_row_major_3x4(Mat4::from_scale_rotation_translation(volume.dimensions.as_vec3() * VOXEL_WIDTH, rotation, position)),
            custom_index,
            mask: 0xFF,
            sbt_offset: 0,
            flags: InstanceFlags::empty(),
            blas: self.blas,
        };

        self.staging_ring.drop_pending_regions(self.voxel_volume_instance_buffer.buffer(), instance_allocation.offset() as u64, 64);
        if !self.staging_ring.queue_upload(&record.bytes(), self.voxel_volume_instance_buffer.buffer(), instance_allocation.offset() as u64) {
            self.voxel_volume_instance_buffer.free(instance_allocation);
            return None;
        }

        self.build_mode = AccelerationStructureBuildMode::Build;

        Some(VoxelVolumeInstanceId {
            id: self.voxel_volume_instances.insert(InstanceSlot {
                instance_allocation,
                dimensions: volume.dimensions,
                custom_index,
            }),
        })
    }

    pub(crate) fn update_voxel_volume_instance(&mut self, voxel_volume_instance_id: VoxelVolumeInstanceId, position: Vec3, rotation: Quat) {
        let Some(instance_slot) = self.voxel_volume_instances.get(voxel_volume_instance_id.id).map(|i| *i) else {
            return;
        };

        let record = BlasInstance {
            transform: to_row_major_3x4(Mat4::from_scale_rotation_translation(instance_slot.dimensions.as_vec3() * VOXEL_WIDTH, rotation, position)),
            custom_index: instance_slot.custom_index,
            mask: 0xFF,
            sbt_offset: 0,
            flags: InstanceFlags::empty(),
            blas: self.blas,
        };

        self.staging_ring.grow(64);

        self.staging_ring.drop_pending_regions(self.voxel_volume_instance_buffer.buffer(), instance_slot.instance_allocation.offset() as u64, 64);
        assert!(self.staging_ring.queue_upload(&record.bytes(), self.voxel_volume_instance_buffer.buffer(), instance_slot.instance_allocation.offset() as u64));

        self.build_mode = AccelerationStructureBuildMode::Update;
    }

    pub(crate) fn remove_voxel_volume_instance(&mut self, voxel_volume_instance_id: VoxelVolumeInstanceId) {
        let Some(instance_slot) = self.voxel_volume_instances.remove(voxel_volume_instance_id.id) else {
            return;
        };

        self.staging_ring.grow(64);
        self.staging_ring.drop_pending_regions(self.voxel_volume_instance_buffer.buffer(), instance_slot.instance_allocation.offset() as u64, 64);
        assert!(self.staging_ring.queue_upload(&[0_u8; 64], self.voxel_volume_instance_buffer.buffer(), instance_slot.instance_allocation.offset() as u64));

        self.voxel_volume_instance_buffer.free(instance_slot.instance_allocation);

        self.build_mode = AccelerationStructureBuildMode::Build;
    }

    pub(crate) fn get_uploads(&mut self) -> HashMap<Buffer, Vec<BufferCopyRegion>> {
        self.build_mode = AccelerationStructureBuildMode::None;
        self.staging_ring.get_uploads()
    }

    pub(crate) fn upload_and_build(&mut self) {
        let mut cmd = sgpu::record(QueueType::Graphics);

        for counter in self.pending_waits.drain(..) {
            cmd.wait_for(counter, PipelineStage::ALL_COMMANDS);
        }

        self.staging_ring.record_uploads(&mut cmd);

        cmd.global_barrier(&sgpu::GlobalBarrier {
            previous_accesses: &[AccessType::TransferWrite],
            next_accesses: &[AccessType::AccelerationStructureBuildInputRead],
        });
        let instance_count = self.instance_count();
        let build_tlas = instance_count > 0;

        if build_tlas {
            cmd.build_tlas(sgpu::TlasBuild::Build(self.tlas), self.voxel_volume_instance_buffer.buffer(), instance_count, self.tlas_scratch_buffer);
        }

        let counter = sgpu::submit(&[cmd]);
        sgpu::wait(counter);

        self.staging_ring.complete_batch(counter);
        self.last_submitted = Some(counter);

        self.build_mode = AccelerationStructureBuildMode::None;
    }

    pub(crate) fn complete_staging_batch(&mut self, counter: Counter) {
        self.staging_ring.complete_batch(counter);
    }

    pub(crate) fn take_external_waits(&mut self) -> Vec<Counter> {
        std::mem::take(&mut self.pending_waits)
    }

    pub(crate) fn set_last_submitted(&mut self, counter: Counter) {
        self.last_submitted = Some(counter);
    }

    pub(crate) fn build_mode(&self) -> AccelerationStructureBuildMode {
        self.build_mode
    }

    pub(crate) fn instance_count(&self) -> u32 {
        self.voxel_volume_instance_buffer.high_water().min(MAX_INSTANCES_AND_BLAS)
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
        self.staging_ring.buffer()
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
        self.staging_ring.destroy();
        sgpu::destroy_buffer(self.voxel_volume_instance_buffer.buffer());
    }
}

fn to_row_major_3x4(m: Mat4) -> [f32; 12] {
    let c = m.to_cols_array();
    [
        c[0], c[4], c[8], c[12], c[1], c[5], c[9], c[13], c[2], c[6], c[10], c[14],
    ]
}
