use crate::generation::*;
use common_types::MaterialMetaData;
use glam::{EulerRot, Quat, UVec3, Vec3};
use renderer::{Renderer, VOXEL_WIDTH, VoxelVolumeInstanceId};

/// Materials matching the palette used by `common_types::voxel_volume::floating_island`
/// and `asteroid`. Slot 0 is air and is never shaded.
pub fn materials() -> Vec<MaterialMetaData> {
    vec![
        // 0: air
        MaterialMetaData::new([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        // 1: dirt
        MaterialMetaData::new([0.36, 0.24, 0.14], [0.0, 0.0, 0.0]),
        // 2: grass
        MaterialMetaData::new([0.22, 0.52, 0.17], [0.0, 0.0, 0.0]),
        // 3: stone
        MaterialMetaData::new([0.42, 0.42, 0.47], [0.0, 0.0, 0.0]),
        // 4: wood
        MaterialMetaData::new([0.36, 0.23, 0.13], [0.0, 0.0, 0.0]),
        // 5: leaves
        MaterialMetaData::new([0.20, 0.50, 0.16], [0.0, 0.0, 0.0]),
        // 6: gold
        MaterialMetaData::new([0.95, 0.72, 0.20], [0.04, 0.03, 0.0]),
        // 7: crystal (emissive)
        MaterialMetaData::new([0.18, 0.55, 0.95], [0.05, 0.22, 0.48]),
    ]
}

const ISLAND_DIMENSIONS: UVec3 = UVec3::new(64, 48, 64);
const ISLAND_CENTER: Vec3 = Vec3::new(0.0, 0.15, 0.0);

struct Orbiter {
    instance: VoxelVolumeInstanceId,
    dimensions: UVec3,
    radius: f32,
    speed: f32,
    phase: f32,
    orbit_rotation: Quat,
    scale: f32,
    tumble: Vec3,
}

impl Orbiter {
    /// Transform (position, rotation, scale) that puts the volume's local center
    /// at `center` with rotation `rotation`, instead of rotating around its corner.
    fn centered(center: Vec3, rotation: Quat, scale: f32, dimensions: UVec3) -> (Vec3, Quat, Vec3) {
        let half = dimensions.as_vec3() * (0.5 * VOXEL_WIDTH * scale);
        (center - rotation * half, rotation, Vec3::splat(scale))
    }
}

/// A small animated showcase scene: a floating island with a tree, crystals and
/// ore, surrounded by tumbling asteroids orbiting it.
pub struct TestScene {
    island: VoxelVolumeInstanceId,
    orbiters: Vec<Orbiter>,
}

impl TestScene {
    pub fn new(renderer: &mut Renderer) -> Self {
        let island_volume = renderer.new_voxel_volume(floating_island(ISLAND_DIMENSIONS)).expect("staging buffer is large enough for the island volume");
        let crystal_rock = renderer.new_voxel_volume(asteroid(UVec3::new(9, 8, 9), 0x00a1_1ce5, common_types::MaterialId::CRYSTAL)).expect("staging buffer has room for the crystal asteroid");
        let gold_rock = renderer.new_voxel_volume(asteroid(UVec3::new(8, 7, 8), 0x00b0_bb1e, common_types::MaterialId::GOLD)).expect("staging buffer has room for the gold asteroid");
        let stone_rock = renderer.new_voxel_volume(asteroid(UVec3::new(7, 7, 7), 0x00c0_ffee, common_types::MaterialId::STONE)).expect("staging buffer has room for the stone asteroid");

        let (island_pos, island_rot, island_scale) = Orbiter::centered(ISLAND_CENTER, Quat::IDENTITY, 1.0, ISLAND_DIMENSIONS);
        let island = renderer.new_voxel_volume_instance(island_volume, island_pos, island_rot, island_scale).expect("instance buffer has room for the island");

        // (volume, dimensions, radius, speed, phase, orbit tilt x/z, scale, tumble angular speed xyz)
        let orbiter_specs: [(_, UVec3, f32, f32, f32, [f32; 2], f32, Vec3); 5] = [
            (crystal_rock, UVec3::new(9, 8, 9), 4.5, 0.55, 0.4, [0.22, 0.10], 1.55, Vec3::new(0.5, 0.7, 0.3)),
            (gold_rock, UVec3::new(8, 7, 8), 5.4, -0.42, 2.1, [-0.16, 0.24], 1.35, Vec3::new(-0.4, 0.9, 0.5)),
            (stone_rock, UVec3::new(7, 7, 7), 5.0, 0.48, 4.3, [0.30, -0.18], 2.05, Vec3::new(0.6, 0.5, -0.4)),
            (stone_rock, UVec3::new(7, 7, 7), 3.8, -0.66, 5.5, [-0.26, -0.22], 1.15, Vec3::new(-0.7, 0.4, 0.6)),
            (crystal_rock, UVec3::new(9, 8, 9), 6.1, 0.34, 1.3, [0.12, -0.30], 1.05, Vec3::new(0.3, -0.6, 0.8)),
        ];

        let mut orbiters = Vec::with_capacity(orbiter_specs.len());
        for (volume, dimensions, radius, speed, phase, [tilt_x, tilt_z], scale, tumble) in orbiter_specs {
            let orbit_rotation = Quat::from_euler(EulerRot::XYZ, tilt_x, 0.0, tilt_z);
            let (pos, rot, scl) = Orbiter::centered(ISLAND_CENTER, orbit_rotation, scale, dimensions);
            let instance = renderer.new_voxel_volume_instance(volume, pos, rot, scl).expect("instance buffer has room for the orbiting asteroids");
            orbiters.push(Orbiter {
                instance,
                dimensions,
                radius,
                speed,
                phase,
                orbit_rotation,
                scale,
                tumble,
            });
        }

        renderer.upload_and_build();

        Self {
            island,
            orbiters,
        }
    }

    pub fn update(&self, time: f32, renderer: &mut Renderer) {
        // Island: slow bob and gentle yaw sway around its center.
        let island_center = ISLAND_CENTER + Vec3::new(0.0, 0.09 * (time * 0.9).sin(), 0.0);
        let island_rot = Quat::from_rotation_y(0.07 * (time * 0.35).sin());
        let (pos, rot, scale) = Orbiter::centered(island_center, island_rot, 1.0, ISLAND_DIMENSIONS);
        renderer.update_voxel_volume_instance(self.island, pos, rot, scale);

        for orbiter in &self.orbiters {
            let angle = time * orbiter.speed + orbiter.phase;
            let u = orbiter.orbit_rotation * Vec3::X;
            let v = orbiter.orbit_rotation * Vec3::Z;
            let bob = 0.18 * (time * 1.1 + orbiter.phase).sin();
            let center = ISLAND_CENTER + (u * angle.cos() + v * angle.sin()) * orbiter.radius + Vec3::new(0.0, bob, 0.0);

            let spin = orbiter.tumble * time + Vec3::splat(orbiter.phase);
            let rotation = Quat::from_euler(EulerRot::YXZ, spin.x, spin.y, spin.z);
            let pulse = 1.0 + 0.05 * (time * 1.7 + orbiter.phase * 2.0).sin();
            let (pos, rot, scale) = Orbiter::centered(center, rotation, orbiter.scale * pulse, orbiter.dimensions);
            renderer.update_voxel_volume_instance(orbiter.instance, pos, rot, scale);
        }
    }
}
