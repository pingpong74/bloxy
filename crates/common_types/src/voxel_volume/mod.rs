use glam::UVec3;

mod grid;

pub use grid::*;

use crate::MaterialId;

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

pub fn test_volume(dimensions: UVec3) -> VoxelVolume {
    let total_voxels = (dimensions.x * dimensions.y * dimensions.z) as usize;
    let mut voxels = vec![0u32; total_voxels];

    let materials = vec![
        MaterialId { id: 0 }, // 0: Air / Empty
        MaterialId { id: 1 }, // 1: Floor / Base material
        MaterialId { id: 2 }, // 2: Wall / Border material
        MaterialId { id: 3 }, // 3: Center marker material
    ];

    let center = dimensions / 2;

    for z in 0..dimensions.z {
        for y in 0..dimensions.y {
            for x in 0..dimensions.x {
                let idx = (x + y * dimensions.x + z * dimensions.x * dimensions.y) as usize;

                let is_floor = y == 0;
                let is_edge = (x == 0 || x == dimensions.x - 1) && (z == 0 || z == dimensions.z - 1);
                let is_center = x == center.x && y == center.y && z == center.z;

                voxels[idx] = if is_center {
                    3
                } else if is_floor {
                    1
                } else if is_edge {
                    2
                } else {
                    0
                };
            }
        }
    }

    VoxelVolume {
        dimensions,
        voxel_data: VoxelVolumeData::Grid(PalletedGrid {
            materials,
            voxels,
        }),
    }
}
