//! Unstructured zone mesh: grid points, zones, zone groups, and grid-point sets.

use std::collections::BTreeMap;

/// Zone shapes. Node ordering follows VTK and Gmsh.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ZoneType {
    Hex = 0,
    Tet = 1,
    Wedge = 2,
    Pyramid = 3,
}

impl ZoneType {
    pub fn node_count(self) -> usize {
        match self {
            ZoneType::Hex => 8,
            ZoneType::Tet => 4,
            ZoneType::Wedge => 6,
            ZoneType::Pyramid => 5,
        }
    }

    /// Faces as local node indices (3 or 4 nodes each).
    pub fn faces(self) -> &'static [&'static [usize]] {
        match self {
            ZoneType::Hex => &[
                &[0, 3, 2, 1],
                &[4, 5, 6, 7],
                &[0, 1, 5, 4],
                &[1, 2, 6, 5],
                &[2, 3, 7, 6],
                &[3, 0, 4, 7],
            ],
            ZoneType::Tet => &[&[0, 2, 1], &[0, 1, 3], &[1, 2, 3], &[0, 3, 2]],
            ZoneType::Wedge => &[
                &[0, 2, 1],
                &[3, 4, 5],
                &[0, 1, 4, 3],
                &[1, 2, 5, 4],
                &[2, 0, 3, 5],
            ],
            ZoneType::Pyramid => &[
                &[0, 3, 2, 1],
                &[0, 1, 4],
                &[1, 2, 4],
                &[2, 3, 4],
                &[3, 0, 4],
            ],
        }
    }

    /// VTK cell type code.
    pub fn vtk_code(self) -> u8 {
        match self {
            ZoneType::Hex => 12,
            ZoneType::Tet => 10,
            ZoneType::Wedge => 13,
            ZoneType::Pyramid => 14,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Mesh {
    pub nodes: Vec<[f64; 3]>,
    pub zone_type: Vec<ZoneType>,
    /// Zone node indices, padded to 8 (unused slots repeat the first node).
    pub zone_nodes: Vec<[u64; 8]>,
    /// Zone group index into `group_names`.
    pub zone_group: Vec<u32>,
    pub group_names: Vec<String>,
    /// Named grid-point sets (for example Gmsh physical surfaces).
    pub node_sets: BTreeMap<String, Vec<u64>>,
}

/// Share of a face's outward area vector carried by each of its nodes. A
/// quadrilateral is split into triangles along both diagonals (as the two
/// zone overlays split it), each triangle giving a third to its nodes. The
/// outward side is the side away from `centroid` (of the zone).
pub fn face_node_areas(pts: &[[f64; 3]], centroid: [f64; 3]) -> Vec<[f64; 3]> {
    let tri = |a: usize, b: usize, c: usize| {
        let (p, q, r) = (pts[a], pts[b], pts[c]);
        let (u, v) = (
            [q[0] - p[0], q[1] - p[1], q[2] - p[2]],
            [r[0] - p[0], r[1] - p[1], r[2] - p[2]],
        );
        [
            0.5 * (u[1] * v[2] - u[2] * v[1]),
            0.5 * (u[2] * v[0] - u[0] * v[2]),
            0.5 * (u[0] * v[1] - u[1] * v[0]),
        ]
    };
    let (tris, weight): (&[[usize; 3]], f64) = if pts.len() == 4 {
        (&[[0, 1, 2], [0, 2, 3], [0, 1, 3], [1, 2, 3]], 1.0 / 6.0)
    } else {
        (&[[0, 1, 2]], 1.0 / 3.0)
    };
    let mut out = vec![[0.0; 3]; pts.len()];
    let mut total = [0.0; 3];
    for t in tris {
        let a = tri(t[0], t[1], t[2]);
        for &k in t {
            for c in 0..3 {
                out[k][c] += weight * a[c];
            }
        }
        for c in 0..3 {
            total[c] += weight * a[c];
        }
    }
    let mut fc = [0.0; 3];
    for p in pts {
        for c in 0..3 {
            fc[c] += p[c] / pts.len() as f64;
        }
    }
    let dot: f64 = (0..3).map(|c| total[c] * (fc[c] - centroid[c])).sum();
    if dot < 0.0 {
        for v in &mut out {
            *v = v.map(|x| -x);
        }
    }
    out
}

impl Mesh {
    pub fn zone_count(&self) -> usize {
        self.zone_type.len()
    }

    pub fn zone_node_slice(&self, z: usize) -> &[u64] {
        &self.zone_nodes[z][..self.zone_type[z].node_count()]
    }

    pub fn centroid(&self, z: usize) -> [f64; 3] {
        let ids = self.zone_node_slice(z);
        let mut c = [0.0; 3];
        for &n in ids {
            for a in 0..3 {
                c[a] += self.nodes[n as usize][a];
            }
        }
        c.map(|v| v / ids.len() as f64)
    }

    pub fn bounds(&self) -> ([f64; 3], [f64; 3]) {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in &self.nodes {
            for a in 0..3 {
                lo[a] = lo[a].min(p[a]);
                hi[a] = hi[a].max(p[a]);
            }
        }
        (lo, hi)
    }

    pub fn group_index(&mut self, name: &str) -> u32 {
        if let Some(i) = self.group_names.iter().position(|g| g == name) {
            return i as u32;
        }
        self.group_names.push(name.to_string());
        (self.group_names.len() - 1) as u32
    }

    pub fn push_zone(&mut self, t: ZoneType, ids: &[u64], group: u32) {
        let mut z = [ids[0]; 8];
        z[..ids.len()].copy_from_slice(ids);
        self.zone_type.push(t);
        self.zone_nodes.push(z);
        self.zone_group.push(group);
    }

    /// Box of hexahedral zones: `zones` divisions along x, y, z.
    pub fn brick(origin: [f64; 3], size: [f64; 3], zones: [usize; 3]) -> Mesh {
        let [nx, ny, nz] = zones;
        let mut m = Mesh::default();
        let g = m.group_index("default");
        let id = |i: usize, j: usize, k: usize| (i + (nx + 1) * (j + (ny + 1) * k)) as u64;
        for k in 0..=nz {
            for j in 0..=ny {
                for i in 0..=nx {
                    m.nodes.push([
                        origin[0] + size[0] * i as f64 / nx as f64,
                        origin[1] + size[1] * j as f64 / ny as f64,
                        origin[2] + size[2] * k as f64 / nz as f64,
                    ]);
                }
            }
        }
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let ids = [
                        id(i, j, k),
                        id(i + 1, j, k),
                        id(i + 1, j + 1, k),
                        id(i, j + 1, k),
                        id(i, j, k + 1),
                        id(i + 1, j, k + 1),
                        id(i + 1, j + 1, k + 1),
                        id(i, j + 1, k + 1),
                    ];
                    m.push_zone(ZoneType::Hex, &ids, g);
                }
            }
        }
        m
    }

    /// Check zone types and node indices.
    pub fn validate(&self) -> anyhow::Result<()> {
        let nn = self.nodes.len() as u64;
        for z in 0..self.zone_count() {
            for &n in self.zone_node_slice(z) {
                anyhow::ensure!(
                    n < nn,
                    "zone {} refers to missing grid point {}",
                    z + 1,
                    n + 1
                );
            }
        }
        anyhow::ensure!(self.zone_count() > 0, "the mesh has no zones");
        Ok(())
    }
}
