use std::collections::{BTreeMap, BTreeSet};
use std::f32::consts::TAU;

use common_types::voxel_volume::{BrickMap, PalletedGrid, SixtyFourTree, VoxelVolume, VoxelVolumeData};
use common_types::{MaterialId, MaterialMetaData};
use glam::{Quat, UVec3, Vec2, Vec3};
use renderer::{Renderer, VOXEL_WIDTH, VoxelVolumeId, VoxelVolumeInstanceId};

use crate::vox_models::{ModelId, VoxModel};

const BASE_MATERIAL_COUNT: u32 = 16;
const MAX_MATERIALS: usize = 256;

const SHOWCASE_MODELS: [ModelId; 4] = [ModelId::CapelaSantoAmaro, ModelId::GrassLand, ModelId::House, ModelId::SpaceMarine];
const SCATTER_MODELS: [ModelId; 14] = [
    ModelId::Tree4,
    ModelId::Tree5,
    ModelId::Tree6,
    ModelId::Tree7,
    ModelId::Tree8,
    ModelId::Bush1,
    ModelId::Bush2,
    ModelId::Bush3,
    ModelId::Stone1,
    ModelId::Stone2,
    ModelId::Stone3,
    ModelId::Stone4,
    ModelId::Stone5,
    ModelId::Stone6,
];
const SCATTER_COUNTS: [usize; 14] = [2, 2, 2, 2, 2, 3, 3, 3, 2, 2, 2, 2, 2, 2];
const SCATTER_SEED: u32 = 0x9e37_79b9;
const SCATTER_ATTEMPTS: usize = 512;
const SCATTER_EDGE_MARGIN: f32 = 0.2;
const SCATTER_SPACING: f32 = 0.12;
const KEEP_OUT_MARGIN: f32 = 0.25;

const CHAPEL_CENTER_X: f32 = -6.5;
const CHAPEL_CENTER_Z: f32 = 0.0;
const PLATFORM_CENTER_X: f32 = 6.6;
const MARINE_CENTER_X: f32 = 0.35;
const MARINE_CENTER_Z: f32 = 1.5;
const HOUSE_CLEARANCE: f32 = 4.0;

const HOUSE_SPLIT: [u32; 3] = [4, 4, 4];
const GRASS_TILES_X: u32 = 4;
const GRASS_TILES_Z: u32 = 3;

const CYCLE_SECONDS: f32 = 9.0;
const BREAK_START: f32 = 2.4;
const BREAK_DURATION: f32 = 1.4;
const REJOIN_START: f32 = 6.9;
const REJOIN_DURATION: f32 = 1.4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[allow(dead_code)]
pub enum VoxelFormat {
    #[default]
    Grid,
    BrickMap,
    SixtyFourTree,
}

fn pack_volume(dimensions: UVec3, grid: PalletedGrid, format: VoxelFormat) -> VoxelVolume {
    let voxel_data = match format {
        VoxelFormat::Grid => VoxelVolumeData::Grid(grid),
        VoxelFormat::BrickMap => VoxelVolumeData::BrickMap(BrickMap::from_grid(&grid)),
        VoxelFormat::SixtyFourTree => VoxelVolumeData::SixtyFourTree(SixtyFourTree::from_grid(&grid)),
    };
    VoxelVolume { dimensions, voxel_data }
}

/// The per-scene materials: the shared 16-entry palette followed by one flat
/// material per distinct source colour across the embedded models.
pub fn materials() -> Vec<MaterialMetaData> {
    let mut materials = base_materials();
    assert_eq!(materials.len(), BASE_MATERIAL_COUNT as usize, "base palette size changed");

    for color in color_table().into_keys() {
        let base_color = [color[0] as f32 / 255.0, color[1] as f32 / 255.0, color[2] as f32 / 255.0];
        materials.push(MaterialMetaData::new(base_color, [0.0, 0.0, 0.0]));
    }

    assert!(materials.len() <= MAX_MATERIALS, "material buffer supports at most {MAX_MATERIALS} entries");
    materials
}

fn base_materials() -> Vec<MaterialMetaData> {
    vec![
        // 0: air
        MaterialMetaData::new([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        // 1: dirt
        MaterialMetaData::new([0.36, 0.24, 0.14], [0.0, 0.0, 0.0]),
        // 2: grass
        MaterialMetaData::new([0.20, 0.52, 0.16], [0.0, 0.0, 0.0]),
        // 3: stone
        MaterialMetaData::new([0.42, 0.42, 0.47], [0.0, 0.0, 0.0]),
        // 4: wood
        MaterialMetaData::new([0.38, 0.24, 0.13], [0.0, 0.0, 0.0]),
        // 5: leaves
        MaterialMetaData::new([0.14, 0.38, 0.11], [0.0, 0.0, 0.0]),
        // 6: gold
        MaterialMetaData::new([0.95, 0.72, 0.20], [0.04, 0.03, 0.0]),
        // 7: crystal (emissive)
        MaterialMetaData::new([0.18, 0.55, 0.95], [0.05, 0.22, 0.48]),
        // 8: moss
        MaterialMetaData::new([0.16, 0.42, 0.13], [0.0, 0.0, 0.0]),
        // 9: leaves_light
        MaterialMetaData::new([0.30, 0.62, 0.19], [0.0, 0.0, 0.0]),
        // 10: blossom
        MaterialMetaData::new([0.92, 0.48, 0.62], [0.06, 0.015, 0.03]),
        // 11: slate
        MaterialMetaData::new([0.30, 0.33, 0.39], [0.0, 0.0, 0.0]),
        // 12: sand
        MaterialMetaData::new([0.76, 0.68, 0.44], [0.0, 0.0, 0.0]),
        // 13: water
        MaterialMetaData::new([0.10, 0.36, 0.62], [0.01, 0.06, 0.12]),
        // 14: autumn leaves
        MaterialMetaData::new([0.80, 0.36, 0.08], [0.03, 0.01, 0.0]),
        // 15: rose crystal (emissive)
        MaterialMetaData::new([0.82, 0.26, 0.62], [0.30, 0.04, 0.18]),
    ]
}

/// Maps each distinct model colour to a material slot after the shared palette.
fn color_table() -> BTreeMap<[u8; 3], MaterialId> {
    let mut colors = BTreeSet::new();
    for id in SHOWCASE_MODELS.iter().chain(SCATTER_MODELS.iter()) {
        for voxel in &id.get().voxels {
            colors.insert(voxel.color);
        }
    }

    colors
        .into_iter()
        .enumerate()
        .map(|(index, color)| (color, MaterialId::new(BASE_MATERIAL_COUNT + index as u32)))
        .collect()
}

/// One tightly cropped part of a model, in renderer coordinates (`y` up).
struct ChunkGrid {
    grid: PalletedGrid,
    /// Where this part's origin sits inside the whole cropped model.
    origin: UVec3,
}

fn model_dimensions(model: &VoxModel) -> UVec3 {
    UVec3::new((model.max[0] - model.min[0] + 1) as u32, (model.max[2] - model.min[2] + 1) as u32, (model.max[1] - model.min[1] + 1) as u32)
}

/// Converts a MagicaVoxel model (Z up) into renderer space (Y up) and splits
/// it into a `parts` grid of non-empty, tightly cropped chunk grids.
fn split_model_grid(model: &VoxModel, colors: &BTreeMap<[u8; 3], MaterialId>, parts: [u32; 3]) -> (UVec3, Vec<ChunkGrid>) {
    let dimensions = model_dimensions(model);
    let mut groups: BTreeMap<[u32; 3], Vec<(UVec3, MaterialId)>> = BTreeMap::new();

    for voxel in &model.voxels {
        let position = UVec3::new((voxel.x - model.min[0]) as u32, (voxel.z - model.min[2]) as u32, (voxel.y - model.min[1]) as u32);
        let cell = [
            position.x * parts[0] / dimensions.x,
            position.y * parts[1] / dimensions.y,
            position.z * parts[2] / dimensions.z,
        ];
        groups.entry(cell).or_default().push((position, colors[&voxel.color]));
    }

    let mut chunks = Vec::with_capacity(groups.len());
    for voxels in groups.into_values() {
        let mut bounds_min = UVec3::splat(u32::MAX);
        let mut bounds_max = UVec3::splat(0);
        let mut palette = vec![MaterialId::AIR];
        for &(position, material) in &voxels {
            bounds_min = bounds_min.min(position);
            bounds_max = bounds_max.max(position);
            if !palette.contains(&material) {
                palette.push(material);
            }
        }

        let chunk_dimensions = bounds_max - bounds_min + UVec3::ONE;
        let mut grid = PalletedGrid::new(chunk_dimensions, palette);
        for (position, material) in voxels {
            grid.set(position - bounds_min, material);
        }

        chunks.push(ChunkGrid {
            grid,
            origin: bounds_min,
        });
    }

    (dimensions, chunks)
}

fn create_model_volume(renderer: &mut Renderer, id: ModelId, colors: &BTreeMap<[u8; 3], MaterialId>, format: VoxelFormat) -> (VoxelVolumeId, UVec3) {
    let (_, mut chunks) = split_model_grid(id.get(), colors, [1, 1, 1]);
    let chunk = chunks.pop().expect("model has voxels");
    let dimensions = chunk.grid.dimensions;
    let volume = pack_volume(dimensions, chunk.grid, format);
    let volume_id = renderer.new_voxel_volume(volume).expect("staging buffer can grow to hold model volume");
    (volume_id, dimensions)
}

/// Tiles the solid interior of the grass model into one large, seamless lawn
/// volume so every model stands on a single connected field. The source's
/// sparse outer ring is trimmed away, leaving the full-height 62x62 interior.
fn tiled_grass_grid(colors: &BTreeMap<[u8; 3], MaterialId>) -> PalletedGrid {
    let model = ModelId::GrassLand.get();
    let (_, mut chunks) = split_model_grid(model, colors, [1, 1, 1]);
    let source = chunks.pop().expect("grass model has voxels").grid;
    let tile_dimensions = UVec3::new(source.dimensions.x - 2, source.dimensions.y, source.dimensions.z - 2);
    let dimensions = UVec3::new(tile_dimensions.x * GRASS_TILES_X, tile_dimensions.y, tile_dimensions.z * GRASS_TILES_Z);
    let mut grid = PalletedGrid::new(dimensions, source.materials.clone());

    for tile_z in 0..GRASS_TILES_Z {
        for tile_x in 0..GRASS_TILES_X {
            for z in 0..tile_dimensions.z {
                for y in 0..tile_dimensions.y {
                    for x in 0..tile_dimensions.x {
                        let material = source.get(UVec3::new(x + 1, y, z + 1));
                        if material != MaterialId::AIR {
                            let position = UVec3::new(x + tile_x * tile_dimensions.x, y, z + tile_z * tile_dimensions.z);
                            grid.set(position, material);
                        }
                    }
                }
            }
        }
    }

    grid
}

struct GrassArea {
    center_x: f32,
    min_x: f32,
    max_x: f32,
    min_z: f32,
    max_z: f32,
}

fn grass_area(dimensions: UVec3) -> GrassArea {
    let width = dimensions.x as f32 * VOXEL_WIDTH;
    let depth = dimensions.z as f32 * VOXEL_WIDTH;
    let tile_width = width / GRASS_TILES_X as f32;
    let center_x = PLATFORM_CENTER_X - 0.5 * (GRASS_TILES_X as f32 - 1.0) * tile_width;
    GrassArea {
        center_x,
        min_x: center_x - width * 0.5,
        max_x: center_x + width * 0.5,
        min_z: -depth * 0.5,
        max_z: depth * 0.5,
    }
}

fn add_grass_field(renderer: &mut Renderer, colors: &BTreeMap<[u8; 3], MaterialId>, format: VoxelFormat) -> GrassArea {
    let grid = tiled_grass_grid(colors);
    let dimensions = grid.dimensions;
    let area = grass_area(dimensions);
    let center = Vec3::new(area.center_x, -(dimensions.y as f32) * 0.5 * VOXEL_WIDTH, 0.0);

    let volume = pack_volume(dimensions, grid, format);
    let volume_id = renderer.new_voxel_volume(volume).expect("staging buffer can grow to hold grass field");
    let half = dimensions.as_vec3() * (0.5 * VOXEL_WIDTH);
    renderer.new_voxel_volume_instance(volume_id, center - half, Quat::IDENTITY).expect("instance buffer can grow for grass field");
    area
}

/// Builds a single model volume and places it with its center at `center`.
fn add_static_model(renderer: &mut Renderer, id: ModelId, colors: &BTreeMap<[u8; 3], MaterialId>, center: Vec3, format: VoxelFormat) {
    let (volume_id, dimensions) = create_model_volume(renderer, id, colors, format);
    let half = dimensions.as_vec3() * (0.5 * VOXEL_WIDTH);
    renderer.new_voxel_volume_instance(volume_id, center - half, Quat::IDENTITY).expect("instance buffer can grow for showcase model");
}

struct Rect {
    min_x: f32,
    max_x: f32,
    min_z: f32,
    max_z: f32,
}

fn rect_around(center_x: f32, center_z: f32, dimensions: UVec3) -> Rect {
    let half_x = dimensions.x as f32 * 0.5 * VOXEL_WIDTH;
    let half_z = dimensions.z as f32 * 0.5 * VOXEL_WIDTH;
    Rect {
        min_x: center_x - half_x,
        max_x: center_x + half_x,
        min_z: center_z - half_z,
        max_z: center_z + half_z,
    }
}

fn building_keepouts() -> [Rect; 2] {
    [
        rect_around(CHAPEL_CENTER_X, CHAPEL_CENTER_Z, model_dimensions(ModelId::CapelaSantoAmaro.get())),
        rect_around(MARINE_CENTER_X, MARINE_CENTER_Z, model_dimensions(ModelId::SpaceMarine.get())),
    ]
}

#[derive(Clone, Copy)]
struct ScatterPlacement {
    model: ModelId,
    x: f32,
    z: f32,
    yaw: f32,
    radius: f32,
}

fn model_footprint(id: ModelId) -> (f32, f32) {
    let dimensions = model_dimensions(id.get());
    (dimensions.x as f32 * VOXEL_WIDTH, dimensions.z as f32 * VOXEL_WIDTH)
}

fn model_radius(id: ModelId) -> f32 {
    let (width, depth) = model_footprint(id);
    0.5 * (width * width + depth * depth).sqrt()
}

fn next_unit(state: &mut u32) -> f32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    (*state & 0x00ff_ffff) as f32 / 16_777_216.0
}

fn circle_clear_of_rect(x: f32, z: f32, radius: f32, rect: &Rect, margin: f32) -> bool {
    let pad = radius + margin;
    x <= rect.min_x - pad || x >= rect.max_x + pad || z <= rect.min_z - pad || z >= rect.max_z + pad
}

fn scatter_placement_allowed(x: f32, z: f32, radius: f32, area: &GrassArea, keepouts: &[Rect], house_center: Vec2, placed: &[ScatterPlacement]) -> bool {
    if x - radius < area.min_x + SCATTER_EDGE_MARGIN
        || x + radius > area.max_x - SCATTER_EDGE_MARGIN
        || z - radius < area.min_z + SCATTER_EDGE_MARGIN
        || z + radius > area.max_z - SCATTER_EDGE_MARGIN
    {
        return false;
    }
    if !keepouts.iter().all(|rect| circle_clear_of_rect(x, z, radius, rect, KEEP_OUT_MARGIN)) {
        return false;
    }
    if Vec2::new(x, z).distance(house_center) < HOUSE_CLEARANCE + radius {
        return false;
    }
    placed.iter().all(|other| {
        let min_distance = radius + other.radius + SCATTER_SPACING;
        let dx = x - other.x;
        let dz = z - other.z;
        dx * dx + dz * dz >= min_distance * min_distance
    })
}

/// Deterministic scatter of small trees, bushes and stones over the open grass,
/// keeping clear of the buildings, the house's break-apart volume and each other.
fn scatter_placements(area: &GrassArea, keepouts: &[Rect], house_center: Vec2) -> Vec<ScatterPlacement> {
    let mut state = SCATTER_SEED;
    let mut placements = Vec::new();
    for (index, model) in SCATTER_MODELS.iter().copied().enumerate() {
        let radius = model_radius(model);
        let min_x = area.min_x + radius + SCATTER_EDGE_MARGIN;
        let max_x = area.max_x - radius - SCATTER_EDGE_MARGIN;
        let min_z = area.min_z + radius + SCATTER_EDGE_MARGIN;
        let max_z = area.max_z - radius - SCATTER_EDGE_MARGIN;

        for _ in 0..SCATTER_COUNTS[index] {
            let mut chosen = None;
            for _ in 0..SCATTER_ATTEMPTS {
                let x = min_x + (max_x - min_x) * next_unit(&mut state);
                let z = min_z + (max_z - min_z) * next_unit(&mut state);
                let yaw = next_unit(&mut state) * TAU;
                if scatter_placement_allowed(x, z, radius, area, keepouts, house_center, &placements) {
                    chosen = Some(ScatterPlacement { model, x, z, yaw, radius });
                    break;
                }
            }
            placements.push(chosen.expect("scatter layout has room for every placement"));
        }
    }
    placements
}

fn add_scatter(renderer: &mut Renderer, colors: &BTreeMap<[u8; 3], MaterialId>, format: VoxelFormat, area: &GrassArea) {
    let placements = scatter_placements(area, &building_keepouts(), Vec2::new(PLATFORM_CENTER_X, 0.0));
    for model in SCATTER_MODELS {
        let mut items = placements.iter().filter(|placement| placement.model == model).peekable();
        if items.peek().is_none() {
            continue;
        }

        let (volume_id, dimensions) = create_model_volume(renderer, model, colors, format);
        let half = dimensions.as_vec3() * (0.5 * VOXEL_WIDTH);
        let center_y = dimensions.y as f32 * 0.5 * VOXEL_WIDTH;
        for placement in items {
            let rotation = Quat::from_rotation_y(placement.yaw);
            let center = Vec3::new(placement.x, center_y, placement.z);
            renderer.new_voxel_volume_instance(volume_id, center - rotation * half, rotation).expect("instance buffer can hold scatter instance");
        }
    }
}

struct Chunk {
    instance: VoxelVolumeInstanceId,
    dimensions: UVec3,
    /// World position of the chunk's center when the model is assembled.
    rest_center: Vec3,
    /// Offset from the assembled pose to the fully separated pose.
    offset: Vec3,
    axis: Vec3,
    angle: f32,
    phase: f32,
}

fn smooth(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// 0 = assembled, 1 = fully separated.
fn separation(time: f32) -> f32 {
    let t = time.rem_euclid(CYCLE_SECONDS);
    if t < BREAK_START {
        0.0
    } else if t < BREAK_START + BREAK_DURATION {
        smooth((t - BREAK_START) / BREAK_DURATION)
    } else if t < REJOIN_START {
        1.0
    } else if t < REJOIN_START + REJOIN_DURATION {
        1.0 - smooth((t - REJOIN_START) / REJOIN_DURATION)
    } else {
        0.0
    }
}

fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

fn hash_unit(seed: u32) -> f32 {
    (hash_u32(seed) & 0x00ff_ffff) as f32 / 16_777_216.0
}

/// Showcase scene: the chapel, connected grass field, space marine and scattered
/// small plants and stones stay static while the house breaks into chunks,
/// floats apart and reassembles on a timed cycle.
pub struct ModelScene {
    chunks: Vec<Chunk>,
}

impl ModelScene {
    pub fn new(renderer: &mut Renderer, format: VoxelFormat) -> Self {
        let colors = color_table();

        let chapel_dims = model_dimensions(ModelId::CapelaSantoAmaro.get());
        add_static_model(renderer, ModelId::CapelaSantoAmaro, &colors, Vec3::new(CHAPEL_CENTER_X, chapel_dims.y as f32 * 0.5 * VOXEL_WIDTH, CHAPEL_CENTER_Z), format);

        let grass = add_grass_field(renderer, &colors, format);

        let marine_dims = model_dimensions(ModelId::SpaceMarine.get());
        add_static_model(renderer, ModelId::SpaceMarine, &colors, Vec3::new(MARINE_CENTER_X, marine_dims.y as f32 * 0.5 * VOXEL_WIDTH, MARINE_CENTER_Z), format);

        add_scatter(renderer, &colors, format, &grass);

        let house_model = ModelId::House.get();
        let (house_dims, chunk_grids) = split_model_grid(house_model, &colors, HOUSE_SPLIT);
        let house_center = Vec3::new(PLATFORM_CENTER_X, house_dims.y as f32 * 0.5 * VOXEL_WIDTH, 0.0);
        let house_origin = Vec3::new(PLATFORM_CENTER_X - house_dims.x as f32 * 0.5 * VOXEL_WIDTH, 0.0, -(house_dims.z as f32) * 0.5 * VOXEL_WIDTH);

        let mut chunks = Vec::with_capacity(chunk_grids.len());
        for (index, chunk) in chunk_grids.into_iter().enumerate() {
            let dimensions = chunk.grid.dimensions;
            let volume = pack_volume(dimensions, chunk.grid, format);
            let volume_id = renderer.new_voxel_volume(volume).expect("staging buffer can grow to hold house chunk");

            let center_voxels = chunk.origin.as_vec3() + dimensions.as_vec3() * 0.5;
            let rest_center = house_origin + center_voxels * VOXEL_WIDTH;
            let half = dimensions.as_vec3() * (0.5 * VOXEL_WIDTH);
            let instance = renderer.new_voxel_volume_instance(volume_id, rest_center - half, Quat::IDENTITY).expect("instance buffer can grow for house chunk");

            let seed = 0x51ed_270b ^ (index as u32).wrapping_mul(0x9e37_79b9);
            let h0 = hash_unit(seed ^ 0x1111_1111);
            let h1 = hash_unit(seed ^ 0x2222_2222);
            let h2 = hash_unit(seed ^ 0x3333_3333);
            let h3 = hash_unit(seed ^ 0x4444_4444);

            let relative = rest_center - house_center;
            let horizontal = Vec3::new(relative.x, 0.0, relative.z);
            let horizontal_dir = if horizontal.length_squared() > 1e-4 {
                horizontal.normalize()
            } else {
                let angle = h0 * TAU;
                Vec3::new(angle.cos(), 0.0, angle.sin())
            };
            let direction = (horizontal_dir + Vec3::new(0.0, 0.55 + 0.5 * h1, 0.0)).normalize();
            let distance = 1.8 + 1.5 * h2;
            let offset = direction * distance;

            let raw_axis = Vec3::new(h0 * 2.0 - 1.0, h1 * 2.0 - 1.0, h2 * 2.0 - 1.0);
            let axis = if raw_axis.length_squared() > 1e-4 { raw_axis.normalize() } else { Vec3::Y };

            chunks.push(Chunk {
                instance,
                dimensions,
                rest_center,
                offset,
                axis,
                angle: 1.2 + 2.4 * h3,
                phase: h0 * TAU,
            });
        }

        renderer.upload_and_build();

        Self { chunks }
    }

    pub fn update(&mut self, time: f32, renderer: &mut Renderer) {
        let progress = separation(time);
        for chunk in &self.chunks {
            let drift = (time * 1.5 + chunk.phase).sin() * 0.05 * progress;
            let center = chunk.rest_center + chunk.offset * progress + Vec3::new(0.0, drift, 0.0);
            let rotation = Quat::from_axis_angle(chunk.axis, chunk.angle * progress);
            let half = chunk.dimensions.as_vec3() * (0.5 * VOXEL_WIDTH);
            renderer.update_voxel_volume_instance(chunk.instance, center - rotation * half, rotation);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scatter_layout() -> (GrassArea, Vec<ScatterPlacement>) {
        let colors = color_table();
        let grid = tiled_grass_grid(&colors);
        let area = grass_area(grid.dimensions);
        let placements = scatter_placements(&area, &building_keepouts(), Vec2::new(PLATFORM_CENTER_X, 0.0));
        (area, placements)
    }

    #[test]
    fn materials_include_base_palette_and_model_colors() {
        let materials = materials();
        assert_eq!(materials.len(), 16 + color_table().len());
        assert!(materials.len() <= MAX_MATERIALS);
        let table = color_table();
        for (index, (color, material)) in table.iter().enumerate() {
            assert_eq!(material.raw(), BASE_MATERIAL_COUNT + index as u32);
            let entry = materials[material.raw() as usize];
            assert_eq!(entry.base_color, [color[0] as f32 / 255.0, color[1] as f32 / 255.0, color[2] as f32 / 255.0]);
            assert_eq!(entry.emissive, [0.0, 0.0, 0.0]);
        }
    }

    #[test]
    fn house_chunks_reassemble_into_the_original_model() {
        let colors = color_table();
        let model = ModelId::House.get();
        let (dimensions, chunks) = split_model_grid(model, &colors, HOUSE_SPLIT);
        assert!(chunks.len() > 1 && chunks.len() <= (HOUSE_SPLIT[0] * HOUSE_SPLIT[1] * HOUSE_SPLIT[2]) as usize);

        let mut expected: BTreeMap<[u32; 3], MaterialId> = BTreeMap::new();
        for voxel in &model.voxels {
            let position = [
                (voxel.x - model.min[0]) as u32,
                (voxel.z - model.min[2]) as u32,
                (voxel.y - model.min[1]) as u32,
            ];
            expected.insert(position, colors[&voxel.color]);
        }

        let mut assembled = 0usize;
        for chunk in &chunks {
            let d = chunk.grid.dimensions;
            for z in 0..d.z {
                for y in 0..d.y {
                    for x in 0..d.x {
                        let material = chunk.grid.get(UVec3::new(x, y, z));
                        if material == MaterialId::AIR {
                            continue;
                        }
                        assembled += 1;
                        let position = chunk.origin + UVec3::new(x, y, z);
                        assert!(position.x < dimensions.x && position.y < dimensions.y && position.z < dimensions.z);
                        assert_eq!(expected.get(&position.to_array()), Some(&material), "chunk voxel at {position:?}");
                    }
                }
            }
        }
        assert_eq!(assembled, expected.len(), "every model voxel is covered by exactly one chunk");
    }

    #[test]
    fn tiled_grass_field_has_no_seams_or_gaps() {
        let colors = color_table();
        let grid = tiled_grass_grid(&colors);
        let dimensions = grid.dimensions;
        for z in 0..dimensions.z {
            for x in 0..dimensions.x {
                for y in 0..dimensions.y {
                    assert_ne!(grid.get(UVec3::new(x, y, z)), MaterialId::AIR, "gap in grass field at ({x}, {y}, {z})");
                }
            }
        }
    }

    #[test]
    fn scatter_stays_on_grass_clear_of_buildings_and_within_budget() {
        let colors = color_table();
        let (area, placements) = scatter_layout();
        let keepouts = building_keepouts();
        let house_center = Vec2::new(PLATFORM_CENTER_X, 0.0);

        for (index, model) in SCATTER_MODELS.iter().enumerate() {
            assert_eq!(placements.iter().filter(|p| p.model == *model).count(), SCATTER_COUNTS[index], "{model:?} count");
        }

        for placement in &placements {
            let (width, depth) = model_footprint(placement.model);
            let rotation = Quat::from_rotation_y(placement.yaw);
            for corner in [Vec3::new(-width * 0.5, 0.0, -depth * 0.5), Vec3::new(width * 0.5, 0.0, -depth * 0.5), Vec3::new(-width * 0.5, 0.0, depth * 0.5), Vec3::new(width * 0.5, 0.0, depth * 0.5)] {
                let world = rotation * corner;
                let x = placement.x + world.x;
                let z = placement.z + world.z;
                assert!(x >= area.min_x && x <= area.max_x && z >= area.min_z && z <= area.max_z, "{:?} overhangs grass at ({x}, {z})", placement.model);
            }
            for rect in &keepouts {
                assert!(circle_clear_of_rect(placement.x, placement.z, placement.radius, rect, KEEP_OUT_MARGIN), "{:?} overlaps a building", placement.model);
            }
            assert!(Vec2::new(placement.x, placement.z).distance(house_center) >= HOUSE_CLEARANCE + placement.radius - 1e-4, "{:?} intrudes on house clearance", placement.model);
        }

        for (i, a) in placements.iter().enumerate() {
            for b in &placements[i + 1..] {
                let min_distance = a.radius + b.radius + SCATTER_SPACING;
                assert!(Vec2::new(a.x, a.z).distance(Vec2::new(b.x, b.z)) >= min_distance - 1e-4, "{:?} overlaps {:?}", a.model, b.model);
            }
        }

        let (_, house_chunks) = split_model_grid(ModelId::House.get(), &colors, HOUSE_SPLIT);
        let total_instances = 3 + house_chunks.len() + placements.len();
        assert!(total_instances <= 100, "{total_instances} instances exceed the renderer's 100-instance capacity");
    }

    #[test]
    fn packing_supports_all_voxel_formats() {
        let colors = color_table();
        for format in [VoxelFormat::Grid, VoxelFormat::BrickMap, VoxelFormat::SixtyFourTree] {
            let (_, mut chunks) = split_model_grid(ModelId::Bush1.get(), &colors, [1, 1, 1]);
            let chunk = chunks.pop().unwrap();
            let dimensions = chunk.grid.dimensions;
            let volume = pack_volume(dimensions, chunk.grid, format);
            assert_eq!(volume.dimensions, dimensions, "{format:?} dimensions");
            assert!(!volume.raw().is_empty(), "{format:?} produced empty data");
        }
    }

    #[test]
    fn separation_returns_to_rest() {
        assert_eq!(separation(0.0), 0.0);
        assert_eq!(separation(BREAK_START + BREAK_DURATION), 1.0);
        assert_eq!(separation(REJOIN_START + REJOIN_DURATION), 0.0);
        assert_eq!(separation(CYCLE_SECONDS), 0.0);
    }
}
