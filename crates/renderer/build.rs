use cargo_gpu_install::install::Install;
use cargo_gpu_install::spirv_builder::{Capability, ShaderPanicStrategy, SpirvMetadata};
use std::path::PathBuf;

pub fn main() -> Result<(), Box<dyn std::error::Error>> {
    let manifest_dir = env!("CARGO_MANIFEST_DIR");
    let crate_path = [
        manifest_dir,
        "shaders",
    ]
    .iter()
    .copied()
    .collect::<PathBuf>();

    let output_dir = [manifest_dir, "out"].iter().copied().collect::<PathBuf>().join("shaders.spv");

    let target = "spirv-unknown-vulkan1.3";
    let install = Install::from_shader_crate(crate_path.clone()).within_build_script().run()?;

    let mut builder = install
        .to_spirv_builder(crate_path, target)
        .capability(Capability::RayQueryKHR)
        .capability(Capability::StorageImageWriteWithoutFormat)
        .extension("SPV_KHR_ray_query")
        .capability(Capability::RuntimeDescriptorArray)
        .shader_panic_strategy(ShaderPanicStrategy::SilentExit)
        .spirv_metadata(SpirvMetadata::Full);
    builder.build_script.defaults = true;

    let shader_module = builder.build()?;
    let shader_module = shader_module.module.unwrap_single();
    std::fs::copy(&shader_module, &output_dir)?;

    println!("cargo::rustc-env=SHADERS_SPV={}", shader_module.display());
    Ok(())
}
