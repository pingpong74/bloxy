use common_types::voxel_volume::VoxelVolume;
use slotmap::DefaultKey;

use crate::acceleration_structure::AccelerationStructure;
use glam::{Quat, Vec3};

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

pub struct Renderer {
    acceleration_structure: AccelerationStructure,
}

// Rendering functions
impl Renderer {
    pub fn new() -> Self {
        Self {
            acceleration_structure: AccelerationStructure::new(),
        }
    }

    pub fn render() {}

    pub fn resize() {}

    /// This creates a new voxel volume on the GPU. However, it has not yet been instantiated (uploads at the start of next frame)
    pub fn new_volume(&mut self, voxel_volume: VoxelVolume) -> Option<VoxelVolumeId> {
        self.acceleration_structure.new_voxel_volume(voxel_volume)
    }

    /// This creates an instance of a goven voxel volume
    pub fn new_voxel_volume_instance(&mut self, volume_id: VoxelVolumeId, position: Vec3, rotation: Quat, scale: Vec3) -> Option<VoxelVolumeInstanceId> {
        self.acceleration_structure.new_voxel_volume_instance(volume_id, position, rotation, scale)
    }

    /// Updates the transform (position, rotation and scale) of the given voxel volume instance.
    pub fn update_voxel_volume_instance(instance_id: VoxelVolumeInstanceId) {}
}
