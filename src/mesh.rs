//! Unstructured cell mesh: nodes, cells, cell groups, and node sets.

use std::collections::BTreeMap;

/// Cell shapes. Node ordering follows VTK and Gmsh.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CellType {
    Hex = 0,
    Tet = 1,
    Wedge = 2,
    Pyramid = 3,
}

impl CellType {
    pub fn node_count(self) -> usize {
        match self {
            CellType::Hex => 8,
            CellType::Tet => 4,
            CellType::Wedge => 6,
            CellType::Pyramid => 5,
        }
    }

    /// Faces as local node indices (3 or 4 nodes each).
    pub fn faces(self) -> &'static [&'static [usize]] {
        match self {
            CellType::Hex => &[
                &[0, 3, 2, 1],
                &[4, 5, 6, 7],
                &[0, 1, 5, 4],
                &[1, 2, 6, 5],
                &[2, 3, 7, 6],
                &[3, 0, 4, 7],
            ],
            CellType::Tet => &[&[0, 2, 1], &[0, 1, 3], &[1, 2, 3], &[0, 3, 2]],
            CellType::Wedge => &[
                &[0, 2, 1],
                &[3, 4, 5],
                &[0, 1, 4, 3],
                &[1, 2, 5, 4],
                &[2, 0, 3, 5],
            ],
            CellType::Pyramid => &[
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
            CellType::Hex => 12,
            CellType::Tet => 10,
            CellType::Wedge => 13,
            CellType::Pyramid => 14,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Mesh {
    pub nodes: Vec<[f64; 3]>,
    pub cell_type: Vec<CellType>,
    /// Cell node indices, padded to 8 (unused slots repeat the first node).
    pub cell_nodes: Vec<[u64; 8]>,
    /// Cell group index into `group_names`.
    pub cell_group: Vec<u32>,
    pub group_names: Vec<String>,
    /// Named node sets (for example Gmsh physical surfaces).
    pub node_sets: BTreeMap<String, Vec<u64>>,
}

/// Share of a face's outward area vector carried by each of its nodes. A
/// quadrilateral is split into triangles along both diagonals (as the two
/// cell overlays split it), each triangle giving a third to its nodes. The
/// outward side is the side away from `centroid` (of the cell).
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
    pub fn cell_count(&self) -> usize {
        self.cell_type.len()
    }

    pub fn cell_node_slice(&self, z: usize) -> &[u64] {
        &self.cell_nodes[z][..self.cell_type[z].node_count()]
    }

    pub fn centroid(&self, z: usize) -> [f64; 3] {
        let ids = self.cell_node_slice(z);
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

    pub fn push_cell(&mut self, t: CellType, ids: &[u64], group: u32) {
        let mut z = [ids[0]; 8];
        z[..ids.len()].copy_from_slice(ids);
        self.cell_type.push(t);
        self.cell_nodes.push(z);
        self.cell_group.push(group);
    }

    /// Box of hexahedral cells: `cells` divisions along x, y, z.
    pub fn box_grid(origin: [f64; 3], size: [f64; 3], cells: [usize; 3]) -> Mesh {
        let [nx, ny, nz] = cells;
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
                    m.push_cell(CellType::Hex, &ids, g);
                }
            }
        }
        m
    }

    /// Check cell types and node indices.
    pub fn validate(&self) -> anyhow::Result<()> {
        let nn = self.nodes.len() as u64;
        for z in 0..self.cell_count() {
            for &n in self.cell_node_slice(z) {
                anyhow::ensure!(
                    n < nn,
                    "cell {} refers to missing node {}",
                    z + 1,
                    n + 1
                );
            }
        }
        anyhow::ensure!(self.cell_count() > 0, "the mesh has no cells");
        Ok(())
    }
}
