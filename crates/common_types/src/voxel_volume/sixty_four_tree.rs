use super::PalletedGrid;
use glam::UVec3;

const TAG_SHIFT: u32 = 30;
const PAYLOAD_MASK: u32 = (1 << TAG_SHIFT) - 1;
const UNIFORM_TAG: u32 = 1 << TAG_SHIFT;
const LEAF_TAG: u32 = 2 << TAG_SHIFT;
const EMPTY_TAG: u32 = 3 << TAG_SHIFT;

const LEAF_SIDE: u32 = 4;
const LEAF_VOXELS: usize = (LEAF_SIDE * LEAF_SIDE * LEAF_SIDE) as usize;
const MAX_TREE_LEVEL: u32 = 8;

#[derive(Clone, Copy)]
enum Child {
    Empty,
    Uniform(u32),
    Leaf(u32),
    Node(u32),
}

#[derive(Clone)]
struct BuildNode {
    children: [Child; 64],
}

/// Sparse 64-ary voxel tree (4x4x4 subdivision per node) over a `PalletedGrid`'s palette.
///
/// Layout is [num_materials, root_level, bits_per_voxel, root_descriptor, leaves_start, leaf_stride_words, palette..., nodes..., leaves...]
/// Descriptor tags: `00` node (payload = word offset), `01` uniform (palette index), `10` leaf (leaf index), `11` empty.
pub struct SixtyFourTree {
    pub dimensions: UVec3,
    raw: Vec<u32>,
}

impl SixtyFourTree {
    pub fn from_grid(grid: &PalletedGrid) -> Self {
        let dimensions = grid.dimensions;
        let materials: Vec<u32> = grid.materials.iter().map(|mat| mat.raw()).collect();
        let num_materials = materials.len() as u32;
        let bits_per_voxel = super::packed_palette_bits(materials.len());
        let leaf_stride_words = ((LEAF_VOXELS * bits_per_voxel as usize).div_ceil(32)) as u32;
        let material = |idx: u32| materials.get(idx as usize).copied().unwrap_or(0);

        let max_dim = dimensions.x.max(dimensions.y).max(dimensions.z);
        assert!(max_dim > 0, "voxel volume dimensions must be non-zero");
        let mut root_level = 1u32;
        let mut root_side = 4u32;
        while root_side < max_dim {
            root_side *= 4;
            root_level += 1;
        }
        assert!(root_level <= MAX_TREE_LEVEL, "volume side {max_dim} exceeds supported 4^{MAX_TREE_LEVEL}");
        assert!(leaf_stride_words < 1 << TAG_SHIFT);

        let air_palette_index = materials.iter().position(|&mat| mat == 0).unwrap_or(0) as u32;
        let mask = (1u32 << bits_per_voxel) - 1;

        let mut leaf_data: Vec<u32> = Vec::new();
        let mut palette_indices = [0u32; LEAF_VOXELS];
        let mut packed_leaf = [0u32; 16];

        // Build 4x4x4 leaves first, then coalesce bottom-up.
        let level1_side = 1u32 << (2 * (root_level - 1));
        let mut prev = vec![Child::Empty; (level1_side * level1_side * level1_side) as usize];

        for cz in 0..level1_side {
            for cy in 0..level1_side {
                for cx in 0..level1_side {
                    let (base_x, base_y, base_z) = (cx * LEAF_SIDE, cy * LEAF_SIDE, cz * LEAF_SIDE);

                    let mut all_air = true;
                    let mut all_same = true;
                    let mut first = 0u32;

                    for lz in 0..LEAF_SIDE {
                        for ly in 0..LEAF_SIDE {
                            for lx in 0..LEAF_SIDE {
                                let (gx, gy, gz) = (base_x + lx, base_y + ly, base_z + lz);
                                let palette_index = if gx < dimensions.x && gy < dimensions.y && gz < dimensions.z {
                                    grid.get_palette_index(UVec3::new(gx, gy, gz))
                                } else {
                                    air_palette_index
                                };
                                if material(palette_index) != 0 {
                                    all_air = false;
                                }
                                let local = (lx | (ly << 2) | (lz << 4)) as usize;
                                if local == 0 {
                                    first = palette_index;
                                } else if palette_index != first {
                                    all_same = false;
                                }
                                palette_indices[local] = palette_index;
                            }
                        }
                    }

                    prev[(cx + level1_side * (cy + level1_side * cz)) as usize] = if all_air {
                        Child::Empty
                    } else if all_same && material(first) != 0 {
                        Child::Uniform(first)
                    } else {
                        packed_leaf.fill(0);
                        for (i, &palette_index) in palette_indices.iter().enumerate() {
                            let bit_offset = i * bits_per_voxel as usize;
                            packed_leaf[bit_offset >> 5] |= (palette_index & mask) << ((bit_offset & 31) as u32);
                        }
                        let leaf_idx = (leaf_data.len() / leaf_stride_words as usize) as u32;
                        assert!(leaf_idx < 1 << TAG_SHIFT, "leaf pool exceeds addressable range");
                        leaf_data.extend_from_slice(&packed_leaf[..leaf_stride_words as usize]);
                        Child::Leaf(leaf_idx)
                    };
                }
            }
        }

        let mut nodes: Vec<BuildNode> = Vec::new();
        let mut prev_side = level1_side;
        for _ in 2..=root_level {
            let cur_side = prev_side / 4;
            let mut cur = vec![Child::Empty; (cur_side * cur_side * cur_side) as usize];
            for cz in 0..cur_side {
                for cy in 0..cur_side {
                    for cx in 0..cur_side {
                        let mut children = [Child::Empty; 64];
                        for dlz in 0..4 {
                            for dly in 0..4 {
                                for dlx in 0..4 {
                                    let (px, py, pz) = (cx * 4 + dlx, cy * 4 + dly, cz * 4 + dlz);
                                    children[(dlx | (dly << 2) | (dlz << 4)) as usize] = prev[(px + prev_side * (py + prev_side * pz)) as usize];
                                }
                            }
                        }

                        let mut all_empty = true;
                        let mut all_same = true;
                        let mut first = None;
                        for child in &children {
                            match *child {
                                Child::Empty => all_same = false,
                                Child::Uniform(palette_index) => {
                                    all_empty = false;
                                    match first {
                                        Some(existing) if existing != palette_index => all_same = false,
                                        None => first = Some(palette_index),
                                        _ => {}
                                    }
                                }
                                Child::Leaf(_) | Child::Node(_) => {
                                    all_empty = false;
                                    all_same = false;
                                }
                            }
                        }

                        cur[(cx + cur_side * (cy + cur_side * cz)) as usize] = if all_empty {
                            Child::Empty
                        } else if all_same && first.is_some_and(|p| material(p) != 0) {
                            Child::Uniform(first.unwrap())
                        } else {
                            let node_idx = nodes.len() as u32;
                            nodes.push(BuildNode { children });
                            Child::Node(node_idx)
                        };
                    }
                }
            }
            prev = cur;
            prev_side = cur_side;
        }

        // Reserve header + palette, then serialize nodes and append leaves.
        let mut raw = vec![0u32; 6 + materials.len()];
        raw[6..6 + materials.len()].copy_from_slice(&materials);
        let root_descriptor = match prev[0] {
            Child::Empty => EMPTY_TAG,
            Child::Uniform(palette_index) => UNIFORM_TAG | (palette_index & PAYLOAD_MASK),
            Child::Leaf(leaf_idx) => LEAF_TAG | (leaf_idx & PAYLOAD_MASK),
            Child::Node(node_idx) => serialize_node(node_idx, &nodes, &mut raw),
        };
        let leaves_start = raw.len() as u32;
        raw.extend_from_slice(&leaf_data);

        raw[0] = num_materials;
        raw[1] = root_level;
        raw[2] = bits_per_voxel;
        raw[3] = root_descriptor;
        raw[4] = leaves_start;
        raw[5] = leaf_stride_words;

        Self {
            dimensions,
            raw,
        }
    }

    #[inline]
    pub fn raw(&self) -> &[u32] {
        &self.raw
    }

    #[inline]
    pub fn gpu_size(&self) -> u64 {
        self.raw.len() as u64 * std::mem::size_of::<u32>() as u64
    }
}

fn serialize_node(node_idx: u32, nodes: &[BuildNode], raw: &mut Vec<u32>) -> u32 {
    let children = &nodes[node_idx as usize].children;

    let (mut mask_lo, mut mask_hi) = (0u32, 0u32);
    let mut occupied_count = 0usize;
    for (ci, child) in children.iter().enumerate() {
        if matches!(child, Child::Empty) {
            continue;
        }
        if ci < 32 {
            mask_lo |= 1u32 << ci;
        } else {
            mask_hi |= 1u32 << (ci - 32);
        }
        occupied_count += 1;
    }

    let node_offset = raw.len() as u32;
    assert!(node_offset < 1 << TAG_SHIFT, "node pool exceeds addressable range");
    raw.extend_from_slice(&[mask_lo, mask_hi]);
    let descriptor_start = raw.len();
    raw.resize(descriptor_start + occupied_count, 0);

    let mut descriptor_pos = descriptor_start;
    for child in children {
        if matches!(child, Child::Empty) {
            continue;
        }
        raw[descriptor_pos] = match *child {
            Child::Empty => unreachable!(),
            Child::Uniform(palette_index) => UNIFORM_TAG | (palette_index & PAYLOAD_MASK),
            Child::Leaf(leaf_idx) => LEAF_TAG | (leaf_idx & PAYLOAD_MASK),
            Child::Node(child_idx) => serialize_node(child_idx, nodes, raw),
        };
        descriptor_pos += 1;
    }

    node_offset
}
