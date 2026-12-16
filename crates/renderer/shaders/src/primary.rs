use sgpu_shaders::{BufferId, RayQueryTraversal, Read, ReadOnlyBuffer, StorageImageId, TlasId, Write, get_rw_2d_f};
use spirv_std::{
    glam::{Mat4, UVec2, UVec3, Vec3, Vec3Swizzles, Vec4},
    ray_tracing::{CandidateIntersection, RayFlags},
    spirv,
};

use crate::voxel_volume::{PalettedGrid, Ray, Traversable, VoxelVolumeInstance, VoxelVolumeMetaData};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PushConstants {
    pub tlas: TlasId,
    pub voxel_volume_meta_data_buffer: BufferId<Read>,
    pub voxel_volume_instance_buffer: BufferId<Read>,
    pub voxel_volume_buffer: BufferId<Read>,
    pub output: StorageImageId<Write>,

    pub inv_view_proj: [f32; 16],
    pub resolution: [u32; 2],
    pub _pad: [u32; 2],
}

fn ray(pixel: UVec2, inv_view_proj: Mat4, resolution: UVec2) -> Ray {
    let ndc = (pixel.as_vec2() + 0.5) / resolution.as_vec2() * 2.0 - 1.0;
    let near = inv_view_proj * Vec4::new(ndc.x, ndc.y, 0.0, 1.0);
    let far = inv_view_proj * Vec4::new(ndc.x, ndc.y, 1.0, 1.0);
    let origin = near.truncate() / near.w;
    let direction = (far.truncate() / far.w - origin).normalize();

    Ray::new(origin, direction)
}

// probably need to fix the thread count
#[spirv(compute(threads(8, 8, 1)))]
pub fn primary_main(#[spirv(global_invocation_id)] id: UVec3, #[spirv(push_constant)] pc: &PushConstants) {
    let pixel = id.xy();
    let resolution = UVec2::from_array(pc.resolution);
    let inv_view_proj = Mat4::from_cols_array(&pc.inv_view_proj);
    if pixel.x >= resolution.x || pixel.y >= resolution.y {
        return;
    }

    let ray = ray(pixel, inv_view_proj, resolution);

    let meta_buf = ReadOnlyBuffer::<VoxelVolumeMetaData>::get(pc.voxel_volume_meta_data_buffer);
    let inst_buf = ReadOnlyBuffer::<VoxelVolumeInstance>::get(pc.voxel_volume_instance_buffer);
    let raw_voxels = ReadOnlyBuffer::<u32>::get(pc.voxel_volume_buffer);

    let ray_query = RayQueryTraversal::new(&pc.tlas.get_tlas(), RayFlags::NONE, 0xFF, ray.origin, 0.01, ray.direction, 10000.0);

    let mut hit_material = 0u32;
    let mut world_normal = Vec3::ZERO;

    while ray_query.proceed() {
        if ray_query.candidate() != CandidateIntersection::AABB {
            continue;
        }

        let q = ray_query.query();
        let meta_idx = unsafe { q.get_candidate_intersection_instance_custom_index() };
        let instance_id = unsafe { q.get_candidate_intersection_instance_id() };
        let t_min = unsafe { q.get_ray_t_min() };
        let committed_t = unsafe { q.get_committed_intersection_t() };

        // This is in blas space with is 0 to 1 we need to scale to get too 0 to dim
        // weird
        let obj_origin = unsafe { q.get_candidate_intersection_object_ray_origin() };
        let obj_dir = unsafe { q.get_candidate_intersection_object_ray_direction() };

        let meta = meta_buf.load_indexed(meta_idx);
        let dims = meta.dimensions();
        let dims_f = dims.as_vec3();

        let voxel_ray = Ray::new(obj_origin * dims_f, obj_dir * dims_f);
        let grid = PalettedGrid::from_raw(raw_voxels.as_slice(), meta.offset(), dims);

        if let Some(hit) = grid.intersect(voxel_ray, t_min, committed_t) {
            ray_query.generate_intersection(hit.t);
            hit_material = hit.material;

            // Transform local face normal to world space using the instance's 3x4 upper-left basis
            let inst = inst_buf.load_indexed(instance_id);
            let t = inst.transform;
            world_normal = Vec3::new(t[0][0] * hit.normal.x + t[0][1] * hit.normal.y + t[0][2] * hit.normal.z, t[1][0] * hit.normal.x + t[1][1] * hit.normal.y + t[1][2] * hit.normal.z, t[2][0] * hit.normal.x + t[2][1] * hit.normal.y + t[2][2] * hit.normal.z).normalize_or_zero();
        }
    }

    let color = if hit_material != 0 {
        let n_dot_l = world_normal.dot(Vec3::new(0.4, 0.8, 0.3).normalize()).max(0.15);
        Vec4::new(n_dot_l, n_dot_l, n_dot_l, 1.0)
    } else {
        Vec4::new(0.05, 0.07, 0.1, 1.0)
    };

    unsafe {
        get_rw_2d_f(pc.output).write(pixel, color);
    }
}
