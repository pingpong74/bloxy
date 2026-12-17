use glam::{UVec3, Vec3};

use common_types::MaterialId;
use common_types::voxel_volume::{PalletedGrid, VoxelVolume, VoxelVolumeData};

#[inline]
fn hash2(x: i32, z: i32, seed: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x8da6_b343) ^ (z as u32).wrapping_mul(0xd816_3841) ^ seed.wrapping_mul(0xcb1a_b31f);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a_2d39);
    h ^= h >> 15;
    (h & 0x00ff_ffff) as f32 / 16_777_215.0
}

#[inline]
fn hash3(x: i32, y: i32, z: i32, seed: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x8da6_b343) ^ (y as u32).wrapping_mul(0x9e37_79b9) ^ (z as u32).wrapping_mul(0xd816_3841) ^ seed.wrapping_mul(0xcb1a_b31f);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297a_2d39);
    h ^= h >> 15;
    (h & 0x00ff_ffff) as f32 / 16_777_215.0
}

#[inline]
fn smooth(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn value_noise2(x: f32, z: f32, seed: u32) -> f32 {
    let xi = x.floor();
    let zi = z.floor();
    let u = smooth(x - xi);
    let v = smooth(z - zi);
    let x0 = xi as i32;
    let z0 = zi as i32;

    let a = hash2(x0, z0, seed);
    let b = hash2(x0 + 1, z0, seed);
    let c = hash2(x0, z0 + 1, seed);
    let d = hash2(x0 + 1, z0 + 1, seed);

    lerp(lerp(a, b, u), lerp(c, d, u), v)
}

fn value_noise3(x: f32, y: f32, z: f32, seed: u32) -> f32 {
    let xi = x.floor();
    let yi = y.floor();
    let zi = z.floor();
    let u = smooth(x - xi);
    let v = smooth(y - yi);
    let w = smooth(z - zi);
    let x0 = xi as i32;
    let y0 = yi as i32;
    let z0 = zi as i32;

    let c000 = hash3(x0, y0, z0, seed);
    let c100 = hash3(x0 + 1, y0, z0, seed);
    let c010 = hash3(x0, y0 + 1, z0, seed);
    let c110 = hash3(x0 + 1, y0 + 1, z0, seed);
    let c001 = hash3(x0, y0, z0 + 1, seed);
    let c101 = hash3(x0 + 1, y0, z0 + 1, seed);
    let c011 = hash3(x0, y0 + 1, z0 + 1, seed);
    let c111 = hash3(x0 + 1, y0 + 1, z0 + 1, seed);

    let x00 = lerp(c000, c100, u);
    let x10 = lerp(c010, c110, u);
    let x01 = lerp(c001, c101, u);
    let x11 = lerp(c011, c111, u);

    lerp(lerp(x00, x10, v), lerp(x01, x11, v), w)
}

fn fbm2(x: f32, z: f32, seed: u32, octaves: u32) -> f32 {
    let mut sum = 0.0;
    let mut norm = 0.0;
    let mut amplitude = 0.5;
    let mut fx = x;
    let mut fz = z;
    for i in 0..octaves {
        sum += value_noise2(fx, fz, seed.wrapping_add(i.wrapping_mul(0x9e37))) * amplitude;
        norm += amplitude;
        fx *= 2.03;
        fz *= 2.03;
        amplitude *= 0.5;
    }
    sum / norm
}

fn fbm3(x: f32, y: f32, z: f32, seed: u32, octaves: u32) -> f32 {
    let mut sum = 0.0;
    let mut norm = 0.0;
    let mut amplitude = 0.5;
    let mut fx = x;
    let mut fy = y;
    let mut fz = z;
    for i in 0..octaves {
        sum += value_noise3(fx, fy, fz, seed.wrapping_add(i.wrapping_mul(0x9e37))) * amplitude;
        norm += amplitude;
        fx *= 2.03;
        fy *= 2.03;
        fz *= 2.03;
        amplitude *= 0.5;
    }
    sum / norm
}

/// Places one faceted crystal shard: a prism with a tapering, pointed tip.
fn crystal_shard(grid: &mut PalletedGrid, base: Vec3, direction: Vec3, length: f32, radius: f32) {
    if length <= 0.5 || radius <= 0.0 {
        return;
    }

    let dir = direction.normalize();
    let tip_start = (length * 0.60).max(length - radius * 2.2);
    let end = base + dir * length;
    let dims = grid.dimensions;

    let pad = radius + 1.5;
    let min = base.min(end) - Vec3::splat(pad);
    let max = base.max(end) + Vec3::splat(pad);
    let min_x = (min.x.floor() as i32).max(0);
    let max_x = (max.x.ceil() as i32).min(dims.x as i32 - 1);
    let min_y = (min.y.floor() as i32).max(0);
    let max_y = (max.y.ceil() as i32).min(dims.y as i32 - 1);
    let min_z = (min.z.floor() as i32).max(0);
    let max_z = (max.z.ceil() as i32).min(dims.z as i32 - 1);

    for y in min_y..=max_y {
        for z in min_z..=max_z {
            for x in min_x..=max_x {
                let p = Vec3::new(x as f32 + 0.5, y as f32 + 0.5, z as f32 + 0.5);
                let rel = p - base;
                let t = rel.dot(dir);
                if t < 0.0 || t > length {
                    continue;
                }

                let radial = rel - dir * t;
                let r = if t <= tip_start {
                    radius
                } else {
                    radius * (length - t) / (length - tip_start)
                };
                if radial.length_squared() <= r * r {
                    grid.set(UVec3::new(x as u32, y as u32, z as u32), MaterialId::CRYSTAL);
                }
            }
        }
    }
}

/// A floating island with grass, dirt, stone with gold veins, hanging crystal
/// stalactites, surface boulders, crystal clusters and a tree.
pub fn floating_island(dimensions: UVec3) -> VoxelVolume {
    let palette = vec![
        MaterialId::AIR,
        MaterialId::DIRT,
        MaterialId::GRASS,
        MaterialId::STONE,
        MaterialId::WOOD,
        MaterialId::LEAVES,
        MaterialId::GOLD,
        MaterialId::CRYSTAL,
    ];
    let mut grid = PalletedGrid::new(dimensions, palette);

    let nx = dimensions.x as i32;
    let ny = dimensions.y as i32;
    let nz = dimensions.z as i32;
    let cx = nx as f32 * 0.5;
    let cz = nz as f32 * 0.5;
    let base_radius = (nx.min(nz) as f32 * 0.42).max(6.0);
    let surface_base = ny as f32 * 0.43;
    let max_depth = ny as f32 * 0.36;

    let mut top_map = vec![0i32; (nx * nz) as usize];
    let mut bottom_map = vec![0i32; (nx * nz) as usize];
    let mut solid = vec![false; (nx * nz) as usize];

    for z in 0..nz {
        for x in 0..nx {
            let idx = (x + z * nx) as usize;
            let fx = x as f32 + 0.5;
            let fz = z as f32 + 0.5;
            let sx = (fx - cx) / base_radius;
            let sz = (fz - cz) / base_radius;
            let r = (sx * sx + sz * sz).sqrt();
            let coast = 0.70 + 0.36 * fbm2(sx * 2.0, sz * 2.0, 0x1111_2222, 4);
            if r > coast {
                continue;
            }

            let t = (r / coast).clamp(0.0, 1.0);
            let hill = fbm2(sx * 1.8 + 3.7, sz * 1.8 + 1.3, 0x3333_4444, 4);
            let top_f = surface_base + (hill - 0.5) * ny as f32 * 0.16 - t * t * ny as f32 * 0.05;
            let top_y = top_f.round() as i32;

            let radial = (1.0 - t * t).max(0.0);
            let under_noise = fbm2(sx * 4.5 + 7.1, sz * 4.5 + 2.9, 0x5555_6666, 3);
            let depth = max_depth * radial.sqrt() * (0.55 + 0.9 * under_noise) + 0.8;
            let base_bottom = ((top_f - depth).round() as i32).max(1);

            for y in base_bottom..=top_y {
                let from_top = top_y - y;
                let material = if from_top == 0 {
                    MaterialId::GRASS
                } else if from_top <= 2 {
                    MaterialId::DIRT
                } else {
                    let ore = value_noise3(fx / base_radius * 3.2, y as f32 / base_radius * 3.2, fz / base_radius * 3.2, 0x9999_aaaa);
                    if ore > 0.82 {
                        MaterialId::GOLD
                    } else {
                        MaterialId::STONE
                    }
                };
                grid.set(UVec3::new(x as u32, y as u32, z as u32), material);
            }

            top_map[idx] = top_y;
            bottom_map[idx] = base_bottom;
            solid[idx] = true;
        }
    }

    // Hanging crystal clusters under the island.
    let hanging_specs: [(f32, f32, f32); 4] = [
        (-0.36, 0.18, 0.17),
        (0.26, -0.32, 0.14),
        (0.08, 0.38, 0.12),
        (-0.14, -0.40, 0.11),
    ];
    let hanging_shards: [(i32, i32, f32, f32); 5] = [
        (0, 0, 1.0, 1.5),
        (1, 0, 0.66, 1.05),
        (-1, 0, 0.56, 0.95),
        (0, 1, 0.60, 1.0),
        (0, -1, 0.50, 0.9),
    ];
    for (ci, &(ox, oz, lf)) in hanging_specs.iter().enumerate() {
        let ax = (cx + ox * base_radius).round() as i32;
        let az = (cz + oz * base_radius).round() as i32;
        let main_len = (ny as f32 * lf).max(3.0);
        for (si, &(dx, dz, len_f, radius)) in hanging_shards.iter().enumerate() {
            let gx = ax + dx;
            let gz = az + dz;
            if gx < 0 || gx >= nx || gz < 0 || gz >= nz {
                continue;
            }
            let idx = (gx + gz * nx) as usize;
            if !solid[idx] {
                continue;
            }
            let jitter = hash2(gx, gz, 0x71c1_5a11 ^ (ci as u32 * 131 + si as u32 * 17)) - 0.5;
            let base = Vec3::new(gx as f32 + 0.5, bottom_map[idx] as f32 + 1.4, gz as f32 + 0.5);
            let lean = if si == 0 {
                0.05
            } else {
                0.24 + 0.10 * (jitter + 0.5)
            };
            let dir = Vec3::new(dx as f32 * lean + jitter * 0.14, -1.0, dz as f32 * lean - jitter * 0.12);
            let len = main_len * len_f * (1.0 + jitter * 0.3);
            crystal_shard(&mut grid, base, dir, len, radius);
        }
    }

    let tx = nx / 2;
    let tz = nz / 2;

    // Surface boulders: (x offset, z offset, radius) as fractions of base radius.
    let boulder_specs: [(f32, f32, f32); 6] = [
        (-0.48, 0.10, 0.085),
        (0.25, 0.42, 0.075),
        (0.26, -0.46, 0.095),
        (-0.26, -0.48, 0.06),
        (0.62, 0.02, 0.07),
        (-0.08, 0.60, 0.065),
    ];
    for &(ox, oz, rf) in &boulder_specs {
        let bx = cx + ox * base_radius;
        let bz = cz + oz * base_radius;
        let radius = (base_radius * rf).max(1.2);
        let reach = radius.ceil() as i32 + 1;
        let bx_i = bx.round() as i32;
        let bz_i = bz.round() as i32;
        for dz in -reach..=reach {
            for dx in -reach..=reach {
                let gx = bx_i + dx;
                let gz = bz_i + dz;
                if gx < 0 || gx >= nx || gz < 0 || gz >= nz {
                    continue;
                }
                let idx = (gx + gz * nx) as usize;
                if !solid[idx] {
                    continue;
                }
                let horizontal = ((dx * dx + dz * dz) as f32).sqrt() / radius;
                if horizontal >= 1.0 {
                    continue;
                }
                let lump = 0.85 + 0.35 * value_noise3(gx as f32 * 0.5, 0.0, gz as f32 * 0.5, 0x1234_5678);
                let height = (1.0 - horizontal * horizontal).sqrt() * radius * lump;
                let ground = top_map[idx];
                let top = (ground as f32 + height).round() as i32;
                for y in ground..=top.min(ny - 1) {
                    grid.set(UVec3::new(gx as u32, y as u32, gz as u32), MaterialId::STONE);
                }
            }
        }
    }

    // Pointed crystal clusters growing out of the grass.
    let surface_specs: [(f32, f32, f32); 5] = [
        (0.42, 0.22, 0.20),
        (-0.40, 0.30, 0.15),
        (0.60, -0.20, 0.13),
        (-0.58, -0.28, 0.11),
        (0.10, 0.68, 0.12),
    ];
    // (dx, dz, length factor, radius, lean x, lean z)
    let surface_shards: [(i32, i32, f32, f32, f32, f32); 5] = [
        (0, 0, 1.0, 1.5, 0.04, -0.03),
        (1, 0, 0.68, 1.05, 0.24, 0.08),
        (-1, 1, 0.55, 0.95, -0.18, 0.20),
        (0, -1, 0.62, 1.0, 0.10, -0.24),
        (-1, -1, 0.45, 0.85, -0.22, -0.18),
    ];
    for (ci, &(ox, oz, hf)) in surface_specs.iter().enumerate() {
        let ax = (cx + ox * base_radius).round() as i32;
        let az = (cz + oz * base_radius).round() as i32;
        let main_len = (ny as f32 * hf).max(2.5);
        for (si, &(dx, dz, len_f, radius, lean_x, lean_z)) in surface_shards.iter().enumerate() {
            let gx = ax + dx;
            let gz = az + dz;
            if gx < 0 || gx >= nx || gz < 0 || gz >= nz {
                continue;
            }
            let idx = (gx + gz * nx) as usize;
            if !solid[idx] {
                continue;
            }
            let jitter = hash2(gx, gz, 0x51f1_c7a1 ^ (ci as u32 * 173 + si as u32 * 29)) - 0.5;
            let base = Vec3::new(gx as f32 + 0.5, top_map[idx] as f32 + 0.9, gz as f32 + 0.5);
            let dir = Vec3::new(lean_x + jitter * 0.14, 1.0, lean_z - jitter * 0.12);
            let len = main_len * len_f * (1.0 + jitter * 0.3);
            crystal_shard(&mut grid, base, dir, len, radius);
        }
    }

    // Tree: flared 2x2 trunk, branches and a lumpy canopy scaled with the island.
    let center_idx = (tx + tz * nx) as usize;
    let base_y = top_map[center_idx] + 1;
    let tree_scale = (base_radius / 14.0).clamp(0.9, 1.8);
    let main_r = Vec3::new(5.4 * tree_scale, 3.3 * tree_scale, 5.4 * tree_scale);
    let sub_r = Vec3::new(2.6 * tree_scale, 2.0 * tree_scale, 2.6 * tree_scale);

    // Keep the canopy inside the volume even on tall terrain.
    let headroom = (ny - base_y) as f32;
    let desired_trunk = 10.0 * tree_scale;
    let max_trunk = (headroom - main_r.y - 1.0).max(6.0);
    let trunk_height = desired_trunk.min(max_trunk).round() as i32;

    let trunk_x0 = tx - 1;
    let trunk_z0 = tz - 1;
    for y in base_y..(base_y + trunk_height).min(ny) {
        for dz in 0..2 {
            for dx in 0..2 {
                grid.set(UVec3::new((trunk_x0 + dx) as u32, y as u32, (trunk_z0 + dz) as u32), MaterialId::WOOD);
            }
        }
    }

    // Root flare: chunky 4x4 base with clipped corners hugging the terrain.
    let center_top = top_map[center_idx];
    for dz in -1..=2 {
        for dx in -1..=2 {
            let corner = (dx == -1 || dx == 2) && (dz == -1 || dz == 2);
            if corner {
                continue;
            }
            let gx = tx - 1 + dx;
            let gz = tz - 1 + dz;
            if gx < 0 || gx >= nx || gz < 0 || gz >= nz {
                continue;
            }
            let idx = (gx + gz * nx) as usize;
            if !solid[idx] || top_map[idx] < center_top - 2 || top_map[idx] > center_top + 1 {
                continue;
            }
            let ground = top_map[idx];
            for y in ground..=(ground + 1).min(ny - 1) {
                grid.set(UVec3::new(gx as u32, y as u32, gz as u32), MaterialId::WOOD);
            }
        }
    }

    let branch_len = ((3.0 * tree_scale).round() as i32).max(2);
    let branch_base_y = base_y + (trunk_height as f32 * 0.55).round() as i32;
    let branch_dirs: [(i32, i32); 8] = [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (1, -1),
        (-1, 1),
        (1, 1),
    ];
    let mut branch_tips = [Vec3::ZERO; 8];
    for (i, &(dx, dz)) in branch_dirs.iter().enumerate() {
        let diagonal = dx != 0 && dz != 0;
        let len = if diagonal {
            (branch_len * 3) / 4
        } else {
            branch_len
        }
        .max(2);
        let start_y = branch_base_y + (i as i32 % 3);
        let start_x = if dx < 0 {
            tx - 1
        } else if dx > 0 {
            tx
        } else {
            tx - 1 + (i as i32 % 2)
        };
        let start_z = if dz < 0 {
            tz - 1
        } else if dz > 0 {
            tz
        } else {
            tz - 1 + (i as i32 % 2)
        };
        for step in 1..=len {
            let bx = start_x + dx * step;
            let bz = start_z + dz * step;
            let by = start_y + (step + 1) / 2;
            if bx >= 0 && bx < nx && bz >= 0 && bz < nz && by >= 0 && by < ny {
                grid.set(UVec3::new(bx as u32, by as u32, bz as u32), MaterialId::WOOD);
            }
        }
        branch_tips[i] = Vec3::new((start_x + dx * len) as f32 + 0.5, (start_y + (len + 1) / 2) as f32 + 0.5, (start_z + dz * len) as f32 + 0.5);
    }

    let canopy_center = Vec3::new(tx as f32, base_y as f32 + trunk_height as f32 - 0.5, tz as f32);
    let reach = (main_r.x.max(branch_len as f32 + sub_r.x) + 2.0).ceil() as i32;
    let y_min = (canopy_center.y - main_r.y - 1.5).floor() as i32;
    let y_max = (canopy_center.y + main_r.y + 1.5).ceil() as i32;
    let lump_freq = 0.35 / tree_scale.sqrt();

    for gz in (tz - reach).max(0)..=(tz + reach).min(nz - 1) {
        for gx in (tx - reach).max(0)..=(tx + reach).min(nx - 1) {
            for gy in y_min.max(0)..=y_max.min(ny - 1) {
                let px = gx as f32 + 0.5;
                let py = gy as f32 + 0.5;
                let pz = gz as f32 + 0.5;
                let lump = (fbm3(px * lump_freq, py * lump_freq, pz * lump_freq, 0xabcd_1234, 2) - 0.5) * 0.62;

                let mdx = (px - canopy_center.x) / main_r.x;
                let mdy = (py - canopy_center.y) / main_r.y;
                let mdz = (pz - canopy_center.z) / main_r.z;
                let mut inside = mdx * mdx + mdy * mdy + mdz * mdz <= 1.0 + lump;

                if !inside {
                    for tip in &branch_tips {
                        let sdx = (px - tip.x) / sub_r.x;
                        let sdy = (py - tip.y) / sub_r.y;
                        let sdz = (pz - tip.z) / sub_r.z;
                        if sdx * sdx + sdy * sdy + sdz * sdz <= 1.0 + lump {
                            inside = true;
                            break;
                        }
                    }
                }

                if inside {
                    let pos = UVec3::new(gx as u32, gy as u32, gz as u32);
                    let existing = grid.get(pos);
                    if existing == MaterialId::AIR || existing == MaterialId::LEAVES {
                        grid.set(pos, MaterialId::LEAVES);
                    }
                }
            }
        }
    }

    VoxelVolume {
        dimensions,
        voxel_data: VoxelVolumeData::Grid(grid),
    }
}

/// An irregular boulder with a scattered accent material (e.g. gold or crystal).
pub fn asteroid(dimensions: UVec3, seed: u32, accent: MaterialId) -> VoxelVolume {
    let palette = if accent == MaterialId::STONE {
        vec![
            MaterialId::AIR,
            MaterialId::STONE,
        ]
    } else {
        vec![
            MaterialId::AIR,
            MaterialId::STONE,
            accent,
        ]
    };
    let mut grid = PalletedGrid::new(dimensions, palette);

    let nx = dimensions.x as i32;
    let ny = dimensions.y as i32;
    let nz = dimensions.z as i32;
    let cx = (nx as f32 - 1.0) * 0.5;
    let cy = (ny as f32 - 1.0) * 0.5;
    let cz = (nz as f32 - 1.0) * 0.5;
    let rx = nx as f32 * 0.44;
    let ry = ny as f32 * 0.44;
    let rz = nz as f32 * 0.44;
    let accent_threshold = if accent == MaterialId::CRYSTAL {
        0.60
    } else {
        0.76
    };

    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let dx = (x as f32 - cx) / rx;
                let dy = (y as f32 - cy) / ry;
                let dz = (z as f32 - cz) / rz;
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                let noise = fbm3(x as f32 * 0.42, y as f32 * 0.42, z as f32 * 0.42, seed, 3);
                let shape = dist + (noise - 0.5) * 0.75;
                if shape > 1.0 {
                    continue;
                }

                let material = if accent != MaterialId::STONE {
                    let patch = value_noise3(x as f32 * 0.55, y as f32 * 0.55, z as f32 * 0.55, seed ^ 0x5a5a_5a5a);
                    if patch > accent_threshold && dist > 0.35 {
                        accent
                    } else {
                        MaterialId::STONE
                    }
                } else {
                    MaterialId::STONE
                };
                grid.set(UVec3::new(x as u32, y as u32, z as u32), material);
            }
        }
    }

    VoxelVolume {
        dimensions,
        voxel_data: VoxelVolumeData::Grid(grid),
    }
}
