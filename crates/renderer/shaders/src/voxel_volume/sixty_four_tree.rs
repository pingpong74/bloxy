use super::{Ray, RayHit, Traversable, intersect_aabb, intersect_dense_block};
use spirv_std::glam::{IVec3, UVec3, Vec3};

const TAG_SHIFT: u32 = 30;
const PAYLOAD_MASK: u32 = (1 << TAG_SHIFT) - 1;
const UNIFORM_TAG: u32 = 1;
const LEAF_TAG: u32 = 2;
const EMPTY_TAG: u32 = 3;

const MAX_TREE_DEPTH: usize = 8;

#[derive(Clone, Copy)]
struct Frame {
    node_off: u32,
    origin: IVec3,
    level: u32,
    cell: IVec3,
    t_max: Vec3,
    t: f32,
    normal: Vec3,
}

impl Frame {
    const fn empty() -> Self {
        Self {
            node_off: 0,
            origin: IVec3::ZERO,
            level: 0,
            cell: IVec3::ZERO,
            t_max: Vec3::ZERO,
            t: 0.0,
            normal: Vec3::ZERO,
        }
    }
}

/// Sparse 64-ary voxel tree (4x4x4 subdivision). Matches `common_types::voxel_volume::SixtyFourTree`.
pub struct SixtyFourTree<'a> {
    dims: UVec3,
    raw: &'a [u32],
    base: u32,
    num_materials: u32,
    root_level: u32,
    bits_per_voxel: u32,
    root_descriptor: u32,
    leaves_start: u32,
    leaf_stride_words: u32,
    palette_start: u32,
}

impl<'a> SixtyFourTree<'a> {
    #[inline]
    fn palette_material(&self, palette_index: u32) -> u32 {
        if palette_index < self.num_materials {
            self.raw[(self.palette_start + palette_index) as usize]
        } else {
            0
        }
    }

    #[inline]
    fn leaf_voxels_start(&self, leaf_idx: u32) -> u32 { self.base + self.leaves_start + leaf_idx * self.leaf_stride_words }
}

impl<'a> Traversable<'a> for SixtyFourTree<'a> {
    fn from_raw(raw: &'a [u32], offset: u32, dims: UVec3) -> Self {
        let base = offset;
        Self {
            dims,
            raw,
            base,
            num_materials: raw[base as usize],
            root_level: raw[(base + 1) as usize],
            bits_per_voxel: raw[(base + 2) as usize],
            root_descriptor: raw[(base + 3) as usize],
            leaves_start: raw[(base + 4) as usize],
            leaf_stride_words: raw[(base + 5) as usize],
            palette_start: base + 6,
        }
    }

    fn intersect(&self, ray: Ray, t_min: f32, committed_t: f32) -> Option<RayHit> {
        let (t_enter, t_exit, entry_normal) = intersect_aabb(&ray, Vec3::ZERO, self.dims.as_vec3(), t_min, committed_t)?;
        let root_tag = self.root_descriptor >> TAG_SHIFT;

        // If the root is smt simple, get it out of the way
        if root_tag == EMPTY_TAG {
            return None;
        }
        if root_tag == UNIFORM_TAG {
            let material = self.palette_material(self.root_descriptor & PAYLOAD_MASK);
            return if material != 0 {
                Some(RayHit {
                    t: t_enter,
                    material,
                    normal: entry_normal,
                })
            } else {
                None
            };
        }
        if root_tag == LEAF_TAG {
            let leaf_idx = self.root_descriptor & PAYLOAD_MASK;
            return intersect_dense_block(&ray, self.raw, self.leaf_voxels_start(leaf_idx), IVec3::ZERO, UVec3::splat(4), self.bits_per_voxel, self.palette_start, self.num_materials, t_enter, t_exit, entry_normal);
        }

        let mut node_off = self.base + (self.root_descriptor & PAYLOAD_MASK);
        let mut node_origin = IVec3::ZERO;
        let mut node_level = self.root_level;
        let mut t_entry = t_enter;
        let mut normal = entry_normal;

        let mut stack = [Frame::empty(); MAX_TREE_DEPTH];
        let mut stack_len = 0usize;

        let inv_abs = ray.inv_direction_abs;
        let step = ray.step;
        let eps = ray.eps;

        loop {
            let mut cell_size = 1i32 << (2 * (node_level - 1));
            let mut cell_size_f = cell_size as f32;
            let mut node_origin_f = node_origin.as_vec3();

            let start_pos = ray.origin + ray.direction * (t_entry + eps).min(t_exit);
            let mut cell = ((start_pos - node_origin_f) / cell_size_f).floor().as_ivec3().clamp(IVec3::ZERO, IVec3::splat(3));
            let next_boundary = node_origin_f + (cell + step.max(IVec3::ZERO)).as_vec3() * cell_size_f;
            let mut t_max = (next_boundary - ray.origin) * ray.inv_direction;
            let mut t_delta = Vec3::splat(cell_size_f) * inv_abs;

            let mut t = t_entry;
            let mut cell_normal = normal;
            let mut mask_lo = self.raw[node_off as usize];
            let mut mask_lo_count = mask_lo.count_ones();
            let mut mask_hi = self.raw[(node_off + 1) as usize];

            loop {
                if !(cell.cmpge(IVec3::ZERO).all() && cell.cmplt(IVec3::splat(4)).all()) || t > t_exit {
                    if stack_len == 0 {
                        return None;
                    }
                    stack_len -= 1;
                    let frame = stack[stack_len];
                    node_off = frame.node_off;
                    node_origin = frame.origin;
                    node_level = frame.level;
                    cell = frame.cell;
                    t_max = frame.t_max;
                    t = frame.t;
                    cell_normal = frame.normal;
                    cell_size = 1i32 << (2 * (node_level - 1));
                    cell_size_f = cell_size as f32;
                    node_origin_f = node_origin.as_vec3();
                    t_delta = Vec3::splat(cell_size_f) * inv_abs;
                    mask_lo = self.raw[node_off as usize];
                    mask_lo_count = mask_lo.count_ones();
                    mask_hi = self.raw[(node_off + 1) as usize];
                    continue;
                }

                let child_index = (cell.x | (cell.y << 2) | (cell.z << 4)) as u32;
                let occupied = if child_index < 32 {
                    ((mask_lo >> child_index) & 1) != 0
                } else {
                    ((mask_hi >> (child_index - 32)) & 1) != 0
                };

                if occupied {
                    let rank = if child_index < 32 {
                        (mask_lo & ((1u32 << child_index) - 1)).count_ones()
                    } else {
                        let bit = child_index - 32;
                        mask_lo_count + (mask_hi & ((1u32 << bit) - 1)).count_ones()
                    };
                    let child_desc = self.raw[(node_off + 2 + rank) as usize];
                    let child_tag = child_desc >> TAG_SHIFT;

                    if child_tag == UNIFORM_TAG {
                        let material = self.palette_material(child_desc & PAYLOAD_MASK);
                        if material != 0 {
                            return Some(RayHit {
                                t,
                                material,
                                normal: cell_normal,
                            });
                        }
                    } else if child_tag == LEAF_TAG {
                        let leaf_idx = child_desc & PAYLOAD_MASK;
                        let leaf_origin = node_origin + cell * cell_size;
                        let cell_exit = t_max.x.min(t_max.y).min(t_max.z).min(t_exit);
                        if let Some(hit) = intersect_dense_block(&ray, self.raw, self.leaf_voxels_start(leaf_idx), leaf_origin, UVec3::splat(4), self.bits_per_voxel, self.palette_start, self.num_materials, t, cell_exit, cell_normal) {
                            return Some(hit);
                        }
                    } else if child_tag == 0 {
                        let child_off = self.base + (child_desc & PAYLOAD_MASK);
                        let child_origin = node_origin + cell * cell_size;
                        let child_level = node_level - 1;
                        let child_t_entry = t;
                        let child_normal = cell_normal;

                        let mut next_t_max = t_max;
                        let mut next_cell = cell;
                        let (next_t, next_normal) = if t_max.x < t_max.y && t_max.x < t_max.z {
                            next_t_max.x = t_max.x + t_delta.x;
                            next_cell.x += step.x;
                            (t_max.x, Vec3::new(-step.x as f32, 0.0, 0.0))
                        } else if t_max.y < t_max.z {
                            next_t_max.y = t_max.y + t_delta.y;
                            next_cell.y += step.y;
                            (t_max.y, Vec3::new(0.0, -step.y as f32, 0.0))
                        } else {
                            next_t_max.z = t_max.z + t_delta.z;
                            next_cell.z += step.z;
                            (t_max.z, Vec3::new(0.0, 0.0, -step.z as f32))
                        };

                        if stack_len < MAX_TREE_DEPTH {
                            stack[stack_len] = Frame {
                                node_off,
                                origin: node_origin,
                                level: node_level,
                                cell: next_cell,
                                t_max: next_t_max,
                                t: next_t,
                                normal: next_normal,
                            };
                            stack_len += 1;
                        } else {
                            return None;
                        }

                        node_off = child_off;
                        node_origin = child_origin;
                        node_level = child_level;
                        t_entry = child_t_entry;
                        normal = child_normal;
                        break;
                    }
                }

                if t_max.x < t_max.y && t_max.x < t_max.z {
                    t = t_max.x;
                    t_max.x += t_delta.x;
                    cell.x += step.x;
                    cell_normal = Vec3::new(-step.x as f32, 0.0, 0.0);
                } else if t_max.y < t_max.z {
                    t = t_max.y;
                    t_max.y += t_delta.y;
                    cell.y += step.y;
                    cell_normal = Vec3::new(0.0, -step.y as f32, 0.0);
                } else {
                    t = t_max.z;
                    t_max.z += t_delta.z;
                    cell.z += step.z;
                    cell_normal = Vec3::new(0.0, 0.0, -step.z as f32);
                }
            }
        }
    }
}
