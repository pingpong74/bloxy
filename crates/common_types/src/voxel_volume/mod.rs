use glam::UVec3;

mod brick_map;
mod grid;
mod sixty_four_tree;

pub use brick_map::*;
pub use grid::*;
pub use sixty_four_tree::*;

/// Poer of 2 based packing for bits.
/// This way, everything enatly fits into 1 u32 and we do not need to
/// do weird stuff to access data
/// (beching showed a 10% imprvement in frames, however it also took 33% more space things to consider)
pub(crate) fn packed_palette_bits(count: usize) -> u32 {
    if count <= 2 {
        1
    } else if count <= 4 {
        2
    } else if count <= 16 {
        4
    } else if count <= 256 {
        8
    } else {
        panic!("voxel formats support at most 256 palette materials, got {count}");
    }
}

pub struct VoxelVolume {
    pub dimensions: UVec3,
    pub voxel_data: VoxelVolumeData,
}

impl VoxelVolume {
    pub fn gpu_size(&self) -> u64 {
        match &self.voxel_data {
            VoxelVolumeData::Grid(grid) => (grid.materials.len() + grid.voxels.len() + 1) as u64 * 4,
            VoxelVolumeData::BrickMap(brick_map) => brick_map.gpu_size(),
            VoxelVolumeData::SixtyFourTree(tree) => tree.gpu_size(),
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
            VoxelVolumeData::BrickMap(brick_map) => brick_map.raw().to_vec(),
            VoxelVolumeData::SixtyFourTree(tree) => tree.raw().to_vec(),
        }
    }

    pub fn raw_type(&self) -> u32 {
        match self.voxel_data {
            VoxelVolumeData::Grid(_) => 0,
            VoxelVolumeData::BrickMap(_) => 1,
            VoxelVolumeData::SixtyFourTree(_) => 2,
        }
    }
}

pub enum VoxelVolumeData {
    Grid(PalletedGrid),
    BrickMap(BrickMap),
    SixtyFourTree(SixtyFourTree),
}
