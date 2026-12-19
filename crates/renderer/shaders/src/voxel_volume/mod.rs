mod brick_map;
mod grid;
mod sixty_four_tree;

pub use brick_map::*;
pub use grid::*;
pub use sixty_four_tree::*;
use spirv_std::glam::{IVec3, UVec3, Vec3};

/// Exactly matches `VkAccelerationStructureInstanceKHR`
/// Custom index points to VoxelVolumeMetaData
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VoxelVolumeInstance {
    pub transform: [[f32; 4]; 3],
    /// [custom_index 24 bits, visibility_mask 8 bits]
    pub custom_index_and_mask: u32,
    /// [sbt_offset 24 bits, instance_flags 8 bits]
    pub sbt_offset_and_flags: u32,
    pub _blas_device_address: [u32; 2],
}

/// Rendering data for one material. Must match `common_types::MaterialMetaData`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MaterialMetaData {
    pub base_color: [f32; 3],
    pub emissive: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VoxelVolumeMetaData {
    pub(crate) dimensions: [u32; 3],
    pub(crate) voxel_volume_type: u32,
    pub(crate) offset: u32,
}

impl VoxelVolumeMetaData {
    pub fn new(dimensions: [u32; 3], voxel_volume_type: u32, offset: u32) -> Self {
        Self {
            dimensions,
            voxel_volume_type,
            offset,
        }
    }

    pub(crate) fn dimensions(&self) -> UVec3 { UVec3::from_array(self.dimensions) }
}

pub struct Ray {
    pub origin: Vec3,
    pub direction: Vec3,
    pub inv_direction: Vec3,
    pub inv_direction_abs: Vec3,
    pub step: IVec3,
    pub eps: f32,
}

impl Ray {
    #[inline]
    pub fn new(origin: Vec3, direction: Vec3) -> Self {
        let inv_direction = Vec3::new(sanitize_inverse(direction.x), sanitize_inverse(direction.y), sanitize_inverse(direction.z));
        Self {
            origin,
            direction,
            inv_direction,
            inv_direction_abs: inv_direction.abs(),
            step: direction_step(direction),
            eps: 1e-4 * direction.length_recip(),
        }
    }
}

pub struct RayHit {
    pub t: f32,
    pub material: u32,
    pub normal: Vec3,
}

pub trait Traversable<'a> {
    /// Build the relevant Traversable structure from raw buffer
    fn from_raw(raw: &'a [u32], offset: u32, dimension: UVec3) -> Self;

    /// Intersect a ray with the given volume
    /// The intersetion is performed in LOCAL SPACE
    fn intersect(&self, ray: Ray, t_min: f32, t_max: f32) -> Option<RayHit>;
}

/// Returns (t_enter, t_exit, entry_normal) clamped between t_min nd t_max.
#[inline]
pub fn intersect_aabb(ray: &Ray, box_min: Vec3, box_max: Vec3, t_min: f32, t_max: f32) -> Option<(f32, f32, Vec3)> {
    let t0 = (box_min - ray.origin) * ray.inv_direction;
    let t1 = (box_max - ray.origin) * ray.inv_direction;

    let t_smaller = t0.min(t1);
    let t_larger = t0.max(t1);

    let t_enter = t_smaller.max_element().max(t_min);
    let t_exit = t_larger.min_element().min(t_max);

    if t_enter > t_exit {
        return None;
    }

    let neg_sign = Vec3::select(ray.direction.cmpge(Vec3::ZERO), Vec3::NEG_ONE, Vec3::ONE);
    let normal = if t_smaller.x >= t_smaller.y && t_smaller.x >= t_smaller.z {
        Vec3::new(neg_sign.x, 0.0, 0.0)
    } else if t_smaller.y >= t_smaller.z {
        Vec3::new(0.0, neg_sign.y, 0.0)
    } else {
        Vec3::new(0.0, 0.0, neg_sign.z)
    };

    Some((t_enter, t_exit, normal))
}

#[inline]
fn sanitize_inverse(direction_component: f32) -> f32 {
    if direction_component.abs() < 1e-12 {
        if direction_component >= 0.0 {
            1e30
        } else {
            -1e30
        }
    } else {
        1.0 / direction_component
    }
}

#[inline]
fn direction_step(direction: Vec3) -> IVec3 {
    IVec3::new(
        if direction.x >= 0.0 {
            1
        } else {
            -1
        },
        if direction.y >= 0.0 {
            1
        } else {
            -1
        },
        if direction.z >= 0.0 {
            1
        } else {
            -1
        },
    )
}

/// Amantides Woo DDA ray traversla algorithm
/// Grid just calls it directly
/// Brick map and 64Tree uses it for traversing leaf nodes
fn intersect_dense_block(ray: &Ray, raw: &[u32], voxels_start: u32, block_origin: IVec3, block_dims: UVec3, bits_per_voxel: u32, palette_start: u32, num_materials: u32, t_start: f32, t_end: f32, entry_normal: Vec3) -> Option<RayHit> {
    if t_start > t_end {
        return None;
    }

    if bits_per_voxel == 0 {
        let material = if num_materials > 0 {
            raw[palette_start as usize]
        } else {
            0
        };
        return if material != 0 {
            Some(RayHit {
                t: t_start,
                material,
                normal: entry_normal,
            })
        } else {
            None
        };
    }

    let sample_t = (t_start + ray.eps).min(t_end);
    let local_pos = ray.origin + ray.direction * sample_t - block_origin.as_vec3();
    let dims = block_dims.as_ivec3();
    let mut voxel = local_pos.floor().as_ivec3().clamp(IVec3::ZERO, dims - IVec3::ONE);

    let step = ray.step;
    let next_boundary = block_origin.as_vec3() + (voxel + step.max(IVec3::ZERO)).as_vec3();
    let mut t_max = (next_boundary - ray.origin) * ray.inv_direction;
    let t_delta = ray.inv_direction_abs;

    let mask = (1u32 << bits_per_voxel) - 1;
    let stride_y = block_dims.x as usize;
    let stride_z = stride_y * block_dims.y as usize;
    let mut flat_idx = voxel.x as usize + stride_y * (voxel.y as usize + block_dims.y as usize * voxel.z as usize);

    let mut t = t_start;
    let mut normal = entry_normal;

    while voxel.cmpge(IVec3::ZERO).all() && voxel.cmplt(dims).all() && t <= t_end {
        let bit_offset = flat_idx * bits_per_voxel as usize;
        let word_idx = (bit_offset >> 5) as u32;
        let bit_in_word = (bit_offset & 31) as u32;
        let palette_index = (raw[(voxels_start + word_idx) as usize] >> bit_in_word) & mask;
        let material = if palette_index < num_materials {
            raw[(palette_start + palette_index) as usize]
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

        if t_max.x < t_max.y && t_max.x < t_max.z {
            t = t_max.x;
            t_max.x += t_delta.x;
            voxel.x += step.x;
            flat_idx = if step.x > 0 {
                flat_idx.wrapping_add(1)
            } else {
                flat_idx.wrapping_sub(1)
            };
            normal = Vec3::new(-step.x as f32, 0.0, 0.0);
        } else if t_max.y < t_max.z {
            t = t_max.y;
            t_max.y += t_delta.y;
            voxel.y += step.y;
            flat_idx = if step.y > 0 {
                flat_idx.wrapping_add(stride_y)
            } else {
                flat_idx.wrapping_sub(stride_y)
            };
            normal = Vec3::new(0.0, -step.y as f32, 0.0);
        } else {
            t = t_max.z;
            t_max.z += t_delta.z;
            voxel.z += step.z;
            flat_idx = if step.z > 0 {
                flat_idx.wrapping_add(stride_z)
            } else {
                flat_idx.wrapping_sub(stride_z)
            };
            normal = Vec3::new(0.0, 0.0, -step.z as f32);
        }
    }

    None
}
