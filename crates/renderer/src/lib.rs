use common_types::voxel_volume::{VoxelVolume, test_volume};
use sgpu_taskgraph::{PassBufferId, PassImageId, PassTlasId};
use slotmap::DefaultKey;

use crate::acceleration_structure::AccelerationStructure;
use glam::{Mat4, Quat, UVec3, Vec3};

mod acceleration_structure;
mod passes;
mod storage;

#[derive(Clone, Copy)]
pub struct VoxelVolumeId {
    pub(crate) id: DefaultKey,
}

#[derive(Clone, Copy)]
pub struct VoxelVolumeInstanceId {
    pub(crate) id: DefaultKey,
}

pub struct FrameData {
    pub width: u32,
    pub height: u32,
    pub inv_view_proj: Mat4,
}

pub struct Renderer {
    acceleration_structure: AccelerationStructure,
}

impl Renderer {
    pub fn new() -> Self {
        let mut acceleration_structure = AccelerationStructure::new();

        let voxel_volume_id = acceleration_structure.new_voxel_volume(test_volume(UVec3::new(20, 20, 10))).unwrap();
        let voxel_volume_instance_id = acceleration_structure.new_voxel_volume_instance(voxel_volume_id, Vec3::ZERO, Quat::from_euler(glam::EulerRot::XYX, 0.0, 0.0, 0.0), Vec3::ONE).unwrap();

        let mut cmd = sgpu::record(sgpu::QueueType::Compute);

        acceleration_structure.copy_staged_data(&mut cmd);
        acceleration_structure.build_tlas(&mut cmd);

        sgpu::wait(sgpu::submit(&[cmd]));

        Self {
            acceleration_structure: AccelerationStructure::new(),
        }
    }

    pub fn render(&mut self, frame_data: FrameData) {}

    pub fn resize(&mut self, width: u32, height: u32) {}

    /// This creates a new voxel volume on the GPU. However, it has not yet been instantiated (uploads at the start of next frame)
    pub fn new_volume(&mut self, voxel_volume: VoxelVolume) -> Option<VoxelVolumeId> {
        self.acceleration_structure.new_voxel_volume(voxel_volume)
    }

    /// This creates an instance of a goven voxel volume
    pub fn new_voxel_volume_instance(&mut self, volume_id: VoxelVolumeId, position: Vec3, rotation: Quat, scale: Vec3) -> Option<VoxelVolumeInstanceId> {
        self.acceleration_structure.new_voxel_volume_instance(volume_id, position, rotation, scale)
    }

    /// Updates the transform (position, rotation and scale) of the given voxel volume instance.
    pub fn update_voxel_volume_instance(&mut self, instance_id: VoxelVolumeInstanceId) {}
}

pub(crate) struct Resources {
    pub(crate) tlas: PassTlasId,

    pub(crate) voxel_volume_meta_buffer: PassBufferId,
    pub(crate) voxel_volume_instance_buffer: PassBufferId,
    pub(crate) voxel_volume_buffer: PassBufferId,

    pub(crate) output_img: PassImageId,
}
