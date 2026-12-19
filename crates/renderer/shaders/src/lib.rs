#![no_std]
#![cfg_attr(target_arch = "spirv", feature(asm_experimental_arch))]

pub mod post;
pub mod primary;
pub mod voxel_volume;

/// Voxel edge length in metres: every voxel is a 10 cm cube.
pub const VOXEL_WIDTH: f32 = 0.1;
