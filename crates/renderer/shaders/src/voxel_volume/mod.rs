mod grid;

pub use grid::*;
use spirv_std::glam::{UVec3, Vec3};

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
    pub blas_device_address: u64,
}

/// The first 2 fields match `VkAabbPositionsKHR`
/// used for builds with stride of 32
/// Moreover, the aabbs are pretty much just unscaled voxel volume
/// uses the default voxel width to calculate the dimensions (This is ensured as all voxel scaling comes via `VoxelVolumeInstance`)
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VoxelVolumeMetaData {
    dimensions: UVec3,
    voxel_volume_type: u32,
    offset: u32,
}

impl VoxelVolumeMetaData {
    pub fn new(dimensions: [u32; 3], voxel_volume_type: u32, offset: u32) -> Self {
        Self {
            dimensions: UVec3::from_array(dimensions),
            voxel_volume_type,
            offset,
        }
    }

    pub fn dimensions(&self) -> UVec3 {
        self.dimensions
    }

    pub fn offset(&self) -> u32 {
        self.offset
    }

    pub fn voxel_volume_type(&self) -> u32 {
        self.voxel_volume_type
    }
}

pub struct Ray {
    pub origin: Vec3,
    pub direction: Vec3,
    pub inv_direction: Vec3,
}

impl Ray {
    #[inline]
    pub fn new(origin: Vec3, direction: Vec3) -> Self {
        Self {
            origin,
            direction,
            inv_direction: Vec3::ONE / direction,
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
