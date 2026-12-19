use sgpu_shaders::{
    BufferId, Read, ReadOnlyBuffer, StorageImageId, TlasId, Write, get_rw_2d_f,
    ray_query::{Candidate, RayQueryState},
};
use spirv_std::{
    glam::{UVec2, UVec3, Vec2, Vec3, Vec3Swizzles},
    ray_tracing::{RayFlags, RayQuery},
    spirv,
};

use crate::voxel_volume::{BrickMap, MaterialMetaData, PalettedGrid, Ray, SixtyFourTree, Traversable, VoxelVolumeInstance, VoxelVolumeMetaData};

const FAR: f32 = 10_000.0;
const LIGHT_DIR: Vec3 = Vec3::new(0.4, 0.8, 0.3);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PushConstants {
    pub tlas: TlasId,
    pub voxel_volume_meta_data_buffer: BufferId<Read>,
    pub voxel_volume_instance_buffer: BufferId<Read>,
    pub voxel_volume_buffer: BufferId<Read>,
    pub material_buffer: BufferId<Read>,
    pub output: StorageImageId<Write>,

    pub camera_pos: [f32; 3],
    pub forward: [f32; 3],
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub fov_scale: f32,
    pub aspect: f32,
    pub resolution: [u32; 2],
    pub num_materials: u32,
    pub _pad: u32,
}

#[spirv(compute(threads(8, 8, 1)))]
pub fn primary_main(#[spirv(global_invocation_id)] id: UVec3, #[spirv(push_constant)] pc: &PushConstants) {
    let resolution = UVec2::from_array(pc.resolution);
    let pixel = id.xy();
    if pixel.x >= resolution.x || pixel.y >= resolution.y {
        return;
    }

    // Vulkan NDC has y pointing down, so the up axis is subtracted.
    let ndc = (pixel.as_vec2() + Vec2::splat(0.5)) / resolution.as_vec2() * 2.0 - Vec2::ONE;
    let direction = (Vec3::from_array(pc.forward) + Vec3::from_array(pc.right) * (ndc.x * pc.aspect * pc.fov_scale) - Vec3::from_array(pc.up) * (ndc.y * pc.fov_scale)).normalize();
    let ray = Ray::new(Vec3::from_array(pc.camera_pos), direction);

    let meta_buf = ReadOnlyBuffer::<VoxelVolumeMetaData>::get(pc.voxel_volume_meta_data_buffer);
    let inst_buf = ReadOnlyBuffer::<VoxelVolumeInstance>::get(pc.voxel_volume_instance_buffer);
    let raw_voxels = ReadOnlyBuffer::<u32>::get(pc.voxel_volume_buffer);
    let material_buf = ReadOnlyBuffer::<MaterialMetaData>::get(pc.material_buffer);

    let tlas = pc.tlas.get_tlas();

    // A committed hit only updates the shading state when it is nearer than
    // everything already found; the hardware ignores farther generated hits.
    let mut best_t = FAR;
    let mut hit_material = 0u32;
    let mut world_normal = Vec3::ZERO;

    spirv_std::ray_query!(let mut ray_query);
    let mut ray_query_state = RayQueryState::new(ray_query, &tlas, RayFlags::NONE, 0xFF, ray.origin, 0.01, ray.direction, FAR);

    while let Some(candiate) = ray_query_state.proceed(&ray_query) {
        match candiate {
            Candidate::Aabb(aabb_candidate) => {
                let (obj_origin, obj_direction) = aabb_candidate.object_ray(&ray_query);
                let ray_primitive = aabb_candidate.primitive(&ray_query);

                let meta = meta_buf.load_indexed(ray_primitive.instance_custom_index);
                let dims = meta.dimensions();
                let dims_f = dims.as_vec3();

                let voxel_ray = Ray::new(obj_origin * dims_f, obj_direction * dims_f);

                // this is not yet a part of sgpu
                let t_min = unsafe { ray_query.get_ray_t_min() };

                let hit = match meta.voxel_volume_type {
                    0 => PalettedGrid::from_raw(raw_voxels.as_slice(), meta.offset, dims).intersect(voxel_ray, t_min, best_t),
                    1 => BrickMap::from_raw(raw_voxels.as_slice(), meta.offset, dims).intersect(voxel_ray, t_min, best_t),
                    2 => SixtyFourTree::from_raw(raw_voxels.as_slice(), meta.offset, dims).intersect(voxel_ray, t_min, best_t),
                    _ => None,
                };

                match hit {
                    Some(hit) if hit.t < best_t => {
                        aabb_candidate.generate(&ray_query, hit.t);
                        hit_material = hit.material;
                        best_t = hit.t;

                        let inst = inst_buf.load_indexed(ray_primitive.instance_id);
                        let t = inst.transform;
                        world_normal = Vec3::new(t[0][0] * hit.normal.x + t[0][1] * hit.normal.y + t[0][2] * hit.normal.z, t[1][0] * hit.normal.x + t[1][1] * hit.normal.y + t[1][2] * hit.normal.z, t[2][0] * hit.normal.x + t[2][1] * hit.normal.y + t[2][2] * hit.normal.z).normalize_or_zero();
                    }
                    _ => {}
                }
            }
            _ => continue,
        }
    }

    let color = if hit_material != 0 && hit_material < pc.num_materials {
        let material = material_buf.load_indexed(hit_material);
        let base_color = Vec3::from_array(material.base_color);
        let emissive = Vec3::from_array(material.emissive);
        let n_dot_l = world_normal.dot(LIGHT_DIR.normalize()).max(0.0);
        base_color * (0.25 + 0.75 * n_dot_l) + emissive * (0.65 + 0.35 * n_dot_l)
    } else {
        Vec3::new(0.05, 0.07, 0.1)
    };

    unsafe {
        get_rw_2d_f(pc.output).write(pixel, color.extend(1.0));
    }
}
