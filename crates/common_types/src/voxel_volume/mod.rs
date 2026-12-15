use glam::UVec3;

mod grid;

pub use grid::*;

pub struct VoxelVolume {
    pub dimensions: UVec3,
    pub voxel_data: VoxelVolumeData,
}

impl VoxelVolume {
    pub fn gpu_size(&self) -> u64 {
        match &self.voxel_data {
            VoxelVolumeData::Grid(grid) => (grid.materials.len() + grid.voxels.len() + 1) as u64 * 4,
        }
    }

    pub fn raw(&self) -> Vec<u32> {
        match &self.voxel_data {
            VoxelVolumeData::Grid(grid) => {
                let mut data = Vec::with_capacity(self.gpu_size() as usize / 4);

                data.push(grid.materials.len() as u32);
                data.extend(grid.materials.iter().map(|mat_id| mat_id.id));
                data.extend(grid.voxels.iter());

                data
            }
        }
    }

    pub fn raw_type(&self) -> u32 {
        match self.voxel_data {
            VoxelVolumeData::Grid(_) => 0,
        }
    }
}

pub enum VoxelVolumeData {
    Grid(PalletedGrid),
}
