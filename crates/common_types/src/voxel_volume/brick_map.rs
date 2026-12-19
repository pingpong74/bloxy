use super::PalletedGrid;
use glam::UVec3;

pub(crate) const BRICK_SIZE_LOG2: u32 = 3;
pub(crate) const BRICK_SIZE: i32 = 1 << BRICK_SIZE_LOG2;
const BRICK_VOXELS: usize = (BRICK_SIZE * BRICK_SIZE * BRICK_SIZE) as usize;

/// Laid out as [num_materials, brick_size_log2, bits_per_voxel, dir_x, dir_y, dir_z, palette_start, palette..., directory..., bricks...]
/// A directory cell is 0 (empty), 0x8000_0000 | palette_idx (uniform), or (brick_idx + 1).
pub struct BrickMap {
    pub dimensions: UVec3,
    raw: Vec<u32>,
}

impl BrickMap {
    pub fn from_grid(grid: &PalletedGrid) -> Self {
        let dimensions = grid.dimensions;
        let materials: Vec<u32> = grid.materials.iter().map(|mat| mat.raw()).collect();
        let num_materials = materials.len() as u32;
        let bits_per_voxel = super::packed_palette_bits(materials.len());
        let brick_words = (BRICK_VOXELS * bits_per_voxel as usize).div_ceil(32);
        let material = |idx: u32| materials.get(idx as usize).copied().unwrap_or(0);

        let brick_dimensions = UVec3::new(dimensions.x.div_ceil(BRICK_SIZE as u32), dimensions.y.div_ceil(BRICK_SIZE as u32), dimensions.z.div_ceil(BRICK_SIZE as u32));
        let brick_count = (brick_dimensions.x * brick_dimensions.y * brick_dimensions.z) as usize;
        let mut directory = vec![0u32; brick_count];
        let mut brick_pool: Vec<u32> = Vec::new();

        let air_palette_index = materials.iter().position(|&mat| mat == 0).unwrap_or(0) as u32;
        let mask = (1u32 << bits_per_voxel) - 1;
        let mut palette_indices = [0u32; BRICK_VOXELS];
        let mut packed_brick = vec![0u32; brick_words];

        for bz in 0..brick_dimensions.z {
            for by in 0..brick_dimensions.y {
                for bx in 0..brick_dimensions.x {
                    let (base_x, base_y, base_z) = (bx as i32 * BRICK_SIZE, by as i32 * BRICK_SIZE, bz as i32 * BRICK_SIZE);

                    let mut all_air = true;
                    let mut all_same = true;
                    let mut first = 0u32;

                    let mut local = 0usize;
                    for lz in 0..BRICK_SIZE {
                        for ly in 0..BRICK_SIZE {
                            for lx in 0..BRICK_SIZE {
                                let gx = base_x + lx;
                                let gy = base_y + ly;
                                let gz = base_z + lz;
                                let palette_index = if gx >= 0 && gy >= 0 && gz >= 0 && (gx as u32) < dimensions.x && (gy as u32) < dimensions.y && (gz as u32) < dimensions.z {
                                    grid.get_palette_index(UVec3::new(gx as u32, gy as u32, gz as u32))
                                } else {
                                    air_palette_index
                                };
                                if material(palette_index) != 0 {
                                    all_air = false;
                                }
                                if local == 0 {
                                    first = palette_index;
                                } else if palette_index != first {
                                    all_same = false;
                                }
                                palette_indices[local] = palette_index;
                                local += 1;
                            }
                        }
                    }

                    directory[(bx + brick_dimensions.x * (by + brick_dimensions.y * bz)) as usize] = if all_air {
                        0
                    } else if all_same && material(first) != 0 {
                        0x8000_0000 | first
                    } else {
                        packed_brick.fill(0);
                        for (i, &palette_index) in palette_indices.iter().enumerate() {
                            let bit_offset = i * bits_per_voxel as usize;
                            packed_brick[bit_offset >> 5] |= (palette_index & mask) << ((bit_offset & 31) as u32);
                        }
                        let brick_idx = (brick_pool.len() / brick_words) as u32;
                        assert!(brick_idx + 1 < 0x8000_0000, "brick pool exceeds addressable range");
                        brick_pool.extend_from_slice(&packed_brick);
                        brick_idx + 1
                    };
                }
            }
        }

        const PALETTE_START: u32 = 7;
        let bricks_start = PALETTE_START + num_materials + brick_count as u32;
        let mut raw = Vec::with_capacity(bricks_start as usize + brick_pool.len());
        raw.extend_from_slice(&[
            num_materials,
            BRICK_SIZE_LOG2,
            bits_per_voxel,
            brick_dimensions.x,
            brick_dimensions.y,
            brick_dimensions.z,
            PALETTE_START,
        ]);
        raw.extend_from_slice(&materials);
        raw.extend_from_slice(&directory);
        raw.extend_from_slice(&brick_pool);
        debug_assert_eq!(raw.len(), bricks_start as usize + brick_pool.len());

        Self {
            dimensions,
            raw,
        }
    }

    #[inline]
    pub fn raw(&self) -> &[u32] {
        &self.raw
    }

    #[inline]
    pub fn gpu_size(&self) -> u64 {
        self.raw.len() as u64 * std::mem::size_of::<u32>() as u64
    }
}
