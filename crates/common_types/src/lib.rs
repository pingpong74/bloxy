pub mod voxel_volume;

pub const VOXEL_WIDTH: f32 = 0.1;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MaterialId {
    id: u32,
}
