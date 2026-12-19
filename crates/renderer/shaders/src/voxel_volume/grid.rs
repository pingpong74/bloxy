use super::{Ray, RayHit, Traversable, intersect_aabb, intersect_dense_block};
use spirv_std::glam::{IVec3, UVec3, Vec3};

/// In raw memory, this MUST MUST MUST
/// be laid out as:
/// [num_of_materials][materials_array][voxel_data]
pub struct PalettedGrid<'a> {
    dims: UVec3,
    raw: &'a [u32],
    materials_start: u32,
    num_materials: u32,
    voxels_start: u32,
    bits_per_voxel: u32,
}

impl<'a> Traversable<'a> for PalettedGrid<'a> {
    fn from_raw(raw: &'a [u32], offset: u32, dims: UVec3) -> Self {
        let num_materials = raw[offset as usize];
        let bits_per_voxel = if num_materials <= 1 {
            0
        } else if num_materials <= 2 {
            1
        } else if num_materials <= 4 {
            2
        } else if num_materials <= 16 {
            4
        } else {
            8
        };

        Self {
            dims,
            raw,
            materials_start: offset + 1,
            num_materials,
            voxels_start: offset + 1 + num_materials,
            bits_per_voxel,
        }
    }

    fn intersect(&self, ray: Ray, t_min: f32, committed_t: f32) -> Option<RayHit> {
        let (t_enter, t_exit, normal) = intersect_aabb(&ray, Vec3::ZERO, self.dims.as_vec3(), t_min, committed_t)?;
        intersect_dense_block(&ray, self.raw, self.voxels_start, IVec3::ZERO, self.dims, self.bits_per_voxel, self.materials_start, self.num_materials, t_enter, t_exit, normal)
    }
}
