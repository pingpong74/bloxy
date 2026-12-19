pub mod voxel_volume;

/// Voxel edge length in metres: every voxel is a 10 cm cube.
pub const VOXEL_WIDTH: f32 = 0.1;

/// Identifier of a material. The id is an index into the GPU material buffer.
/// Id 0 is reserved for air and is never shaded.
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct MaterialId {
    pub(crate) id: u32,
}

impl MaterialId {
    pub const AIR: Self = Self { id: 0 };
    pub const DIRT: Self = Self { id: 1 };
    pub const GRASS: Self = Self { id: 2 };
    pub const STONE: Self = Self { id: 3 };
    pub const WOOD: Self = Self { id: 4 };
    pub const LEAVES: Self = Self { id: 5 };
    pub const GOLD: Self = Self { id: 6 };
    pub const CRYSTAL: Self = Self { id: 7 };
    pub const MOSS: Self = Self { id: 8 };
    pub const LEAVES_LIGHT: Self = Self { id: 9 };
    pub const BLOSSOM: Self = Self { id: 10 };
    pub const SLATE: Self = Self { id: 11 };
    pub const SAND: Self = Self { id: 12 };
    pub const WATER: Self = Self { id: 13 };
    pub const AUTUMN: Self = Self { id: 14 };
    pub const CRYSTAL_ROSE: Self = Self { id: 15 };

    pub const fn new(id: u32) -> Self {
        Self { id }
    }

    pub const fn raw(self) -> u32 {
        self.id
    }
}

/// Rendering data for one material. Must match the layout of
/// `shaders::voxel_volume::MaterialMetaData`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaterialMetaData {
    pub base_color: [f32; 3],
    pub emissive: [f32; 3],
}

impl MaterialMetaData {
    pub const fn new(base_color: [f32; 3], emissive: [f32; 3]) -> Self {
        Self { base_color, emissive }
    }
}

impl Default for MaterialMetaData {
    fn default() -> Self {
        Self::new([0.8, 0.8, 0.8], [0.0, 0.0, 0.0])
    }
}

const _: () = assert!(std::mem::size_of::<MaterialMetaData>() == 24);
