use std::sync::OnceLock;

/// One solid voxel of a parsed MagicaVoxel model, in model-local coordinates
/// (`z` is up) with its source RGB colour resolved through the file palette.
#[derive(Clone, Copy, Debug)]
pub struct ModelVoxel {
    pub x: i32,
    pub y: i32,
    pub z: i32,
    pub color: [u8; 3],
}

#[derive(Debug)]
pub struct VoxModel {
    pub min: [i32; 3],
    pub max: [i32; 3],
    pub voxels: Vec<ModelVoxel>,
}

fn read_u32(data: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([data[offset], data[offset + 1], data[offset + 2], data[offset + 3]])
}

/// Minimal MagicaVoxel `.vox` reader: SIZE, XYZI and RGBA chunks inside MAIN.
pub fn parse_vox(data: &[u8]) -> VoxModel {
    assert!(data.len() >= 20 && &data[0..4] == b"VOX ", "not a MagicaVoxel file");
    assert_eq!(&data[8..12], b"MAIN", "VOX file has no MAIN chunk");

    let main_content = read_u32(data, 12) as usize;
    let main_children = read_u32(data, 16) as usize;
    let mut pos = 20 + main_content;
    let end = (pos + main_children).min(data.len());

    let mut palette = [[255u8; 3]; 256];
    let mut raw_voxels: Vec<(i32, i32, i32, u8)> = Vec::new();

    while pos + 12 <= end {
        let id = &data[pos..pos + 4];
        let content_size = read_u32(data, pos + 4) as usize;
        let children_size = read_u32(data, pos + 8) as usize;
        let body_start = pos + 12;
        let body_end = body_start + content_size;
        assert!(body_end <= data.len(), "truncated VOX chunk");
        let body = &data[body_start..body_end];

        match id {
            b"XYZI" => {
                let count = read_u32(body, 0) as usize;
                raw_voxels.clear();
                raw_voxels.reserve(count);
                for i in 0..count {
                    let o = 4 + i * 4;
                    raw_voxels.push((body[o] as i32, body[o + 1] as i32, body[o + 2] as i32, body[o + 3]));
                }
            }
            b"RGBA" => {
                for (i, slot) in palette.iter_mut().enumerate() {
                    let o = i * 4;
                    *slot = [body[o], body[o + 1], body[o + 2]];
                }
            }
            _ => {}
        }

        pos = body_end + children_size;
    }

    assert!(!raw_voxels.is_empty(), "VOX model contains no voxels");

    let mut min = [i32::MAX; 3];
    let mut max = [i32::MIN; 3];
    let mut voxels = Vec::with_capacity(raw_voxels.len());
    for (x, y, z, color_index) in raw_voxels {
        let color = palette[(color_index as usize).saturating_sub(1).min(255)];
        min[0] = min[0].min(x);
        min[1] = min[1].min(y);
        min[2] = min[2].min(z);
        max[0] = max[0].max(x);
        max[1] = max[1].max(y);
        max[2] = max[2].max(z);
        voxels.push(ModelVoxel { x, y, z, color });
    }

    VoxModel { min, max, voxels }
}

/// Voxel models embedded from `assets/vox`: small trees, bushes and stones
/// from Kytric's "Voxel Path And Terrain", and the four showcase models added
/// directly under `assets/vox/`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelId {
    Tree4,
    Tree5,
    Tree6,
    Tree7,
    Tree8,
    Bush1,
    Bush2,
    Bush3,
    Stone1,
    Stone2,
    Stone3,
    Stone4,
    Stone5,
    Stone6,
    CapelaSantoAmaro,
    GrassLand,
    House,
    SpaceMarine,
}

const ALL_MODELS: [ModelId; 18] = [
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
    ModelId::CapelaSantoAmaro,
    ModelId::GrassLand,
    ModelId::House,
    ModelId::SpaceMarine,
];

impl ModelId {
    fn bytes(self) -> &'static [u8] {
        match self {
            ModelId::Tree4 => include_bytes!("../assets/vox/kytric/tree-4.vox"),
            ModelId::Tree5 => include_bytes!("../assets/vox/kytric/tree-5.vox"),
            ModelId::Tree6 => include_bytes!("../assets/vox/kytric/tree-6.vox"),
            ModelId::Tree7 => include_bytes!("../assets/vox/kytric/tree-7.vox"),
            ModelId::Tree8 => include_bytes!("../assets/vox/kytric/tree-8.vox"),
            ModelId::Bush1 => include_bytes!("../assets/vox/kytric/bush-1.vox"),
            ModelId::Bush2 => include_bytes!("../assets/vox/kytric/bush-2.vox"),
            ModelId::Bush3 => include_bytes!("../assets/vox/kytric/bush-3.vox"),
            ModelId::Stone1 => include_bytes!("../assets/vox/kytric/stone-1.vox"),
            ModelId::Stone2 => include_bytes!("../assets/vox/kytric/stone-2.vox"),
            ModelId::Stone3 => include_bytes!("../assets/vox/kytric/stone-3.vox"),
            ModelId::Stone4 => include_bytes!("../assets/vox/kytric/stone-4.vox"),
            ModelId::Stone5 => include_bytes!("../assets/vox/kytric/stone-5.vox"),
            ModelId::Stone6 => include_bytes!("../assets/vox/kytric/stone-6.vox"),
            ModelId::CapelaSantoAmaro => include_bytes!("../assets/vox/capela-santo-amaro.vox"),
            ModelId::GrassLand => include_bytes!("../assets/vox/Grass Land.vox"),
            ModelId::House => include_bytes!("../assets/vox/house.vox"),
            ModelId::SpaceMarine => include_bytes!("../assets/vox/Updated Space Marine.vox"),
        }
    }

    pub fn get(self) -> &'static VoxModel {
        static MODELS: OnceLock<Vec<VoxModel>> = OnceLock::new();
        let models = MODELS.get_or_init(|| ALL_MODELS.iter().map(|id| parse_vox(id.bytes())).collect());
        &models[self as usize]
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    fn dimensions(model: &VoxModel) -> [i32; 3] {
        [
            model.max[0] - model.min[0] + 1,
            model.max[1] - model.min[1] + 1,
            model.max[2] - model.min[2] + 1,
        ]
    }

    #[test]
    fn embedded_models_parse_with_expected_bounds() {
        assert_eq!(dimensions(ModelId::Tree8.get()), [12, 12, 26]);
        assert_eq!(dimensions(ModelId::Bush3.get()), [6, 6, 5]);
        assert_eq!(dimensions(ModelId::Stone6.get()), [16, 16, 8]);

        let showcase = [
            (ModelId::CapelaSantoAmaro, [100, 87, 58], 136_897, 37),
            (ModelId::GrassLand, [64, 64, 13], 50_783, 15),
            (ModelId::House, [32, 34, 39], 8_957, 96),
            (ModelId::SpaceMarine, [33, 22, 43], 6_598, 13),
        ];
        for (id, expected_dims, expected_voxels, expected_colors) in showcase {
            let model = id.get();
            assert_eq!(dimensions(model), expected_dims, "{id:?} bounds");
            assert_eq!(model.voxels.len(), expected_voxels, "{id:?} voxel count");
            let colors: BTreeSet<[u8; 3]> = model.voxels.iter().map(|v| v.color).collect();
            assert_eq!(colors.len(), expected_colors, "{id:?} colour count");
        }
    }
}
