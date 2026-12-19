use crate::MaterialId;
use glam::UVec3;

pub struct PalletedGrid {
    pub dimensions: UVec3,
    pub materials: Vec<MaterialId>,
    pub voxels: Vec<u32>,
}

impl PalletedGrid {
    pub fn new(dimensions: UVec3, materials: Vec<MaterialId>) -> Self {
        let bits = Self::bits_for_len(materials.len());

        Self {
            dimensions,
            materials,
            voxels: vec![0; (dimensions.x * dimensions.y * dimensions.z * bits).div_ceil(32) as usize],
        }
    }

    #[inline]
    pub fn bits_per_voxel(&self) -> u32 {
        Self::bits_for_len(self.materials.len())
    }

    // Power-of-two bit widths keep reads to a shift and mask, no word crossing.
    #[inline]
    fn bits_for_len(count: usize) -> u32 {
        if count <= 1 {
            0
        } else {
            super::packed_palette_bits(count)
        }
    }

    #[inline]
    fn linear_index(&self, pos: UVec3) -> usize {
        debug_assert!(pos.x < self.dimensions.x && pos.y < self.dimensions.y && pos.z < self.dimensions.z, "Voxel coordinate {pos:?} out of bounds for {:?}", self.dimensions);
        (pos.x + pos.y * self.dimensions.x + pos.z * self.dimensions.x * self.dimensions.y) as usize
    }

    pub fn set(&mut self, pos: UVec3, mat_id: MaterialId) {
        let palette_idx = match self.materials.iter().position(|&m| m == mat_id) {
            Some(idx) => idx as u32,
            None => {
                let old_bits = self.bits_per_voxel();
                self.materials.push(mat_id);
                let new_bits = self.bits_per_voxel();

                if new_bits > old_bits {
                    self.repack(old_bits, new_bits);
                }
                (self.materials.len() - 1) as u32
            }
        };

        self.set_palette_index(pos, palette_idx);
    }

    pub fn get(&self, pos: UVec3) -> MaterialId {
        let idx = self.get_palette_index(pos) as usize;
        self.materials[idx]
    }

    fn set_palette_index(&mut self, pos: UVec3, palette_idx: u32) {
        let bits = self.bits_per_voxel();
        if bits == 0 {
            return;
        }

        let mask = u32::MAX >> (32 - bits);
        let bit_offset = self.linear_index(pos) * bits as usize;
        let word = bit_offset >> 5;
        let shift = (bit_offset & 31) as u32;
        let value = palette_idx & mask;

        self.voxels[word] = (self.voxels[word] & !(mask << shift)) | (value << shift);
        if shift + bits > 32 {
            let spill = (shift + bits) - 32;
            let high_mask = (1u32 << spill) - 1;
            self.voxels[word + 1] = (self.voxels[word + 1] & !high_mask) | (value >> (32 - shift));
        }
    }

    pub(crate) fn get_palette_index(&self, pos: UVec3) -> u32 {
        let bits = self.bits_per_voxel();
        if bits == 0 {
            return 0;
        }

        let mask = u32::MAX >> (32 - bits);
        let bit_offset = self.linear_index(pos) * bits as usize;
        let word = bit_offset >> 5;
        let shift = (bit_offset & 31) as u32;

        let mut val = (self.voxels[word] >> shift) & mask;
        if shift + bits > 32 {
            let spill = (shift + bits) - 32;
            let high_mask = (1u32 << spill) - 1;
            val |= (self.voxels[word + 1] & high_mask) << (32 - shift);
        }
        val
    }

    fn repack(&mut self, old_bits: u32, new_bits: u32) {
        let total_voxels = (self.dimensions.x * self.dimensions.y * self.dimensions.z) as usize;
        let mut new_voxels = vec![0u32; (total_voxels * new_bits as usize).div_ceil(32)];

        if old_bits == 0 {
            // Every voxel was implicitly palette index 0, which is already all-zeros in `new_voxels`
            self.voxels = new_voxels;
            return;
        }

        let old_mask = u32::MAX >> (32 - old_bits);
        let new_mask = u32::MAX >> (32 - new_bits);

        for i in 0..total_voxels {
            let old_bit = i * old_bits as usize;
            let old_word = old_bit >> 5;
            let old_shift = (old_bit & 31) as u32;
            let mut val = (self.voxels[old_word] >> old_shift) & old_mask;
            if old_shift + old_bits > 32 {
                let spill = (old_shift + old_bits) - 32;
                val |= (self.voxels[old_word + 1] & ((1u32 << spill) - 1)) << (32 - old_shift);
            }

            let new_bit = i * new_bits as usize;
            let new_word = new_bit >> 5;
            let new_shift = (new_bit & 31) as u32;
            new_voxels[new_word] |= (val & new_mask) << new_shift;
            if new_shift + new_bits > 32 {
                new_voxels[new_word + 1] |= (val & new_mask) >> (32 - new_shift);
            }
        }

        self.voxels = new_voxels;
    }
}
