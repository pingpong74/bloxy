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
    let air = MaterialId { id: 0 };
    let bedrock = MaterialId { id: 1 };
    let grass = MaterialId { id: 2 };
    let stone = MaterialId { id: 3 };
    let gold = MaterialId { id: 4 };
    let crystal = MaterialId { id: 5 };

    // 6 materials -> 3 bits per voxel (packed tightly in-place)
    let mut grid = PalletedGrid::new(
        dimensions,
        vec![
            air, bedrock, grass, stone, gold, crystal,
        ],
    );

    let center = dimensions.as_vec3() * 0.5;
    let min_dim = dimensions.x.min(dimensions.y).min(dimensions.z) as f32;
    let sphere_radius = min_dim * 0.24;
    let sphere_center = glam::Vec3::new(center.x, dimensions.y as f32 * 0.62, center.z);

    for z in 0..dimensions.z {
        for y in 0..dimensions.y {
            for x in 0..dimensions.x {
                let pos = UVec3::new(x, y, z);
                let p = pos.as_vec3() + 0.5;

                // 1. Undulating terrain floor (heights 1..=4)
                let wave = ((x as f32 * 0.25).sin() + (z as f32 * 0.25).cos()) * 1.5 + 2.5;
                let terrain_height = (wave as u32).clamp(1, (dimensions.y / 4).max(1));

                // 2. Corner pillars (2x2) with perimeter arches near the top
                let in_x_border = x < 2 || x >= dimensions.x.saturating_sub(2);
                let in_z_border = z < 2 || z >= dimensions.z.saturating_sub(2);
                let is_pillar = in_x_border && in_z_border && y < (dimensions.y * 3) / 4;

                let arch_y = (dimensions.y * 3) / 4;
                let is_arch_beam = (in_x_border || in_z_border) && (y == arch_y || y == arch_y + 1) && ((x + z) % 4 != 0); // Castellated / slotted arch pattern

                // 3. Stepped central pedestal
                let dx_c = (p.x - center.x).abs();
                let dz_c = (p.z - center.z).abs();
                let pedestal_dist = dx_c.max(dz_c);
                let is_pedestal = y >= terrain_height && y < terrain_height + 3 && pedestal_dist < (min_dim * 0.18) - (y - terrain_height) as f32 * 1.5;

                // 4. Floating hollow wireframe sphere above the pedestal
                let dist_to_sphere = p.distance(sphere_center);
                let on_shell = (dist_to_sphere - sphere_radius).abs() < 0.85;
                let is_wireframe = on_shell && ((x % 3 == 0) || (y % 3 == 0) || (z % 3 == 0));

                let mat = if is_wireframe {
                    crystal
                } else if is_pedestal {
                    gold
                } else if is_pillar || is_arch_beam {
                    stone
                } else if y < terrain_height.saturating_sub(1) {
                    bedrock
                } else if y < terrain_height {
                    grass
                } else {
                    continue; // Already initialized to palette index 0 (air)
                };

                grid.set(pos, mat);
            }
        }
    }

    VoxelVolume {
        dimensions,
        voxel_data: VoxelVolumeData::Grid(grid),
    }
}
