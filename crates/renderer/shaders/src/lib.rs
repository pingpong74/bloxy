#![no_std]
#![cfg_attr(target_arch = "spirv", feature(asm_experimental_arch))]

pub mod post;
pub mod primary;
pub mod voxel_volume;

pub const VOXEL_WIDTH: f32 = 0.1;
