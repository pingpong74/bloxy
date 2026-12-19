use super::{Ray, RayHit, Traversable, intersect_aabb, intersect_dense_block};
use spirv_std::glam::{IVec3, UVec3, Vec3};

/// Sparse 8x8x8 brick map. Matches `common_types::voxel_volume::BrickMap`.
pub struct BrickMap<'a> {
    dims: UVec3,
    raw: &'a [u32],
    num_materials: u32,
    brick_size_log2: u32,
    bits_per_voxel: u32,
    dir: UVec3,
    palette_start: u32,
    bricks_start: u32,
    brick_words: u32,
}

impl<'a> Traversable<'a> for BrickMap<'a> {
    fn from_raw(raw: &'a [u32], offset: u32, dims: UVec3) -> Self {
        let num_materials = raw[offset as usize];
        let brick_size_log2 = raw[(offset + 1) as usize];
        let bits_per_voxel = raw[(offset + 2) as usize];
        let dir = UVec3::new(raw[(offset + 3) as usize], raw[(offset + 4) as usize], raw[(offset + 5) as usize]);

        let palette_start = offset + raw[(offset + 6) as usize];
        let dir_count = dir.x * dir.y * dir.z;
        let bricks_start = palette_start + num_materials + dir_count;
        let brick_side = 1u32 << brick_size_log2;
        let brick_words = (brick_side * brick_side * brick_side * bits_per_voxel).div_ceil(32);

        Self {
            dims,
            raw,
            num_materials,
            brick_size_log2,
            bits_per_voxel,
            dir,
            palette_start,
            bricks_start,
            brick_words,
        }
    }

    /// 2 Level DDA algorithm
    /// Perform DDA on the root
    /// At each leaf we hit, perform DDA on that
    fn intersect(&self, ray: Ray, t_min: f32, committed_t: f32) -> Option<RayHit> {
        let (t_enter, t_exit, entry_normal) = intersect_aabb(&ray, Vec3::ZERO, self.dims.as_vec3(), t_min, committed_t)?;
        let brick_side_i = 1i32 << self.brick_size_log2;
        let brick_side_f = brick_side_i as f32;
        let dir_i = self.dir.as_ivec3();
        let dir_start = self.palette_start + self.num_materials;

        let start_pos = ray.origin + ray.direction * (t_enter + ray.eps).min(t_exit);
        let mut brick = (start_pos / brick_side_f).floor().as_ivec3().clamp(IVec3::ZERO, dir_i - IVec3::ONE);

        let step = ray.step;
        let next_boundary = (brick + step.max(IVec3::ZERO)).as_vec3() * brick_side_f;
        let mut t_max = (next_boundary - ray.origin) * ray.inv_direction;
        let t_delta = ray.inv_direction_abs * brick_side_f;

        let mut t = t_enter;
        let mut normal = entry_normal;

        while brick.cmpge(IVec3::ZERO).all() && brick.cmplt(dir_i).all() && t <= t_exit {
            let dir_idx = dir_start + (brick.x + dir_i.x * (brick.y + dir_i.y * brick.z)) as u32;
            let cell = self.raw[dir_idx as usize];

            if cell != 0 {
                // If the leaf node is uniform just return that
                // Otherwise, we perform DDA on it and do it
                if (cell & 0x8000_0000) != 0 {
                    let palette_index = cell & 0x7fff_ffff;
                    let material = if palette_index < self.num_materials {
                        self.raw[(self.palette_start + palette_index) as usize]
                    } else {
                        0
                    };
                    if material != 0 {
                        return Some(RayHit {
                            t,
                            material,
                            normal,
                        });
                    }
                } else {
                    let brick_voxels_start = self.bricks_start + (cell - 1) * self.brick_words;
                    let brick_origin = brick * brick_side_i;
                    let brick_end = t_max.x.min(t_max.y).min(t_max.z).min(t_exit);
                    if let Some(hit) = intersect_dense_block(&ray, self.raw, brick_voxels_start, brick_origin, UVec3::splat(brick_side_i as u32), self.bits_per_voxel, self.palette_start, self.num_materials, t, brick_end, normal) {
                        return Some(hit);
                    }
                }
            }

            if t_max.x < t_max.y && t_max.x < t_max.z {
                t = t_max.x;
                t_max.x += t_delta.x;
                brick.x += step.x;
                normal = Vec3::new(-step.x as f32, 0.0, 0.0);
            } else if t_max.y < t_max.z {
                t = t_max.y;
                t_max.y += t_delta.y;
                brick.y += step.y;
                normal = Vec3::new(0.0, -step.y as f32, 0.0);
            } else {
                t = t_max.z;
                t_max.z += t_delta.z;
                brick.z += step.z;
                normal = Vec3::new(0.0, 0.0, -step.z as f32);
            }
        }

        None
    }
}
