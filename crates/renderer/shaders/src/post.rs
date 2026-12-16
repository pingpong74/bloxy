use sgpu_shaders::{SampledImageId, get_sampled_2d_f};
use spirv_std::glam::{IVec2, Vec2, Vec4};
use spirv_std::spirv;

#[spirv(vertex)]
pub fn fullscreen_vs(#[spirv(vertex_index)] vertex_id: u32, #[spirv(position)] out_position: &mut Vec4) {
    let uv = Vec2::new(((vertex_id << 1) & 2) as f32, (vertex_id & 2) as f32);
    *out_position = Vec4::new(uv.x * 2.0 - 1.0, uv.y * 2.0 - 1.0, 0.0, 1.0);
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PresentPushConstants {
    pub image: SampledImageId,
}

#[spirv(fragment)]
pub fn present_fs(#[spirv(frag_coord)] frag: Vec4, #[spirv(push_constant)] push: &PresentPushConstants, output: &mut Vec4) { *output = get_sampled_2d_f(push.image).fetch(IVec2::new(frag.x as i32, frag.y as i32)); }
