use super::{Ray, RayHit, Traversable, intersect_aabb};
use spirv_std::glam::{IVec3, UVec3, Vec3};

/// In raw memory, this MUST MUST MUST
/// be laid out as:
/// [num_of_materials][materials_array][voxel_data]
pub struct PalettedGrid<'a> {
    dims: UVec3,
    materials: &'a [u32],
    voxel_data: &'a [u32],
}

impl<'a> PalettedGrid<'a> {
    #[inline]
    fn get_voxel_material(&self, pos: UVec3) -> u32 {
        let num_of_materials = self.materials.len();
        if num_of_materials <= 1 {
            return self.materials.first().copied().unwrap_or(0);
        }

        let bits_per_voxel = (usize::BITS - (num_of_materials - 1).leading_zeros()) as usize;
        let flat_idx = pos.x as usize + self.dims.x as usize * (pos.y as usize + self.dims.y as usize * pos.z as usize);

        let bit_offset = flat_idx * bits_per_voxel;
        let word_idx = bit_offset >> 5;
        let bit_in_word = bit_offset & 31;

        let mut palette_idx = self.voxel_data.get(word_idx).copied().unwrap_or(0) >> bit_in_word;
        if bit_in_word + bits_per_voxel > 32 {
            let high = self.voxel_data.get(word_idx + 1).copied().unwrap_or(0);
            palette_idx |= high << (32 - bit_in_word);
        }

        palette_idx &= (1u32 << bits_per_voxel) - 1;

        self.materials.get(palette_idx as usize).copied().unwrap_or(0)
    }
}

impl<'a> Traversable<'a> for PalettedGrid<'a> {
    fn from_raw(raw: &'a [u32], offset: u32, dims: UVec3) -> Self {
        let start = offset as usize;
        let num_materials = raw[start] as usize;
        let mat_end = start + 1 + num_materials;

        let bits = if num_materials <= 1 {
            0
        } else {
            (usize::BITS - (num_materials - 1).leading_zeros()) as usize
        };
        let voxel_words = (dims.element_product() as usize * bits + 31) / 32;

        Self {
            dims,
            materials: &raw[start + 1..mat_end],
            voxel_data: &raw[mat_end..mat_end + voxel_words],
        }
    }

    fn intersect(&self, ray: Ray, t_min: f32, committed_t: f32) -> Option<RayHit> {
        let (mut t, t_exit, mut normal) = intersect_aabb(&ray, Vec3::ZERO, self.dims.as_vec3(), t_min, committed_t)?;
        let bounds = self.dims.as_ivec3();

        let voxel_eps = 1e-4 * ray.direction.length_recip();
        let entry = ray.origin + ray.direction * (t + voxel_eps).min(t_exit);
        let mut voxel = entry.floor().as_ivec3().clamp(IVec3::ZERO, bounds - IVec3::ONE);

        let step = IVec3::new(
            if ray.direction.x >= 0.0 {
                1
            } else {
                -1
            },
            if ray.direction.y >= 0.0 {
                1
            } else {
                -1
            },
            if ray.direction.z >= 0.0 {
                1
            } else {
                -1
            },
        );
        let next_boundary = (voxel + step.max(IVec3::ZERO)).as_vec3();

        let mut t_max = (next_boundary - ray.origin) * ray.inv_direction;
        let t_delta = ray.inv_direction.abs();

        while voxel.cmpge(IVec3::ZERO).all() && voxel.cmplt(bounds).all() && t <= committed_t {
            let material = self.get_voxel_material(voxel.as_uvec3());
            if material != 0 {
                return Some(RayHit {
                    t,
                    material,
                    normal,
                });
            }

            if t_max.x < t_max.y && t_max.x < t_max.z {
                t = t_max.x;
                t_max.x += t_delta.x;
                voxel.x += step.x;
                normal = Vec3::new(-step.x as f32, 0.0, 0.0);
            } else if t_max.y < t_max.z {
                t = t_max.y;
                t_max.y += t_delta.y;
                voxel.y += step.y;
                normal = Vec3::new(0.0, -step.y as f32, 0.0);
            } else {
                t = t_max.z;
                t_max.z += t_delta.z;
                voxel.z += step.z;
                normal = Vec3::new(0.0, 0.0, -step.z as f32);
            }
        }

        None
    }
}
