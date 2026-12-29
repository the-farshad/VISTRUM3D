//! Domain decomposition. Each rank holds a `Part`: its own zones, their grid
//! points, and one layer of "ghost" zones of other ranks that touch those
//! grid points, so no rank needs the whole mesh. Brick meshes are generated
//! directly in parts; other meshes are split by recursive coordinate
//! bisection, either in every rank after reading the mesh or once
//! beforehand with `vistrum partition`, which writes one file per rank.

use crate::mesh::{Mesh, ZoneType, face_node_areas};
use crate::model::{GroupSpec, InterfaceSpec, MeshSpec, Model, Range, Selector};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::io::{Read, Write};
use std::path::Path;

/// Zone-to-part map from recursive coordinate bisection of zone centroids.
pub fn rcb(mesh: &Mesh, parts: usize) -> Vec<u32> {
    let cents: Vec<[f64; 3]> = (0..mesh.zone_count()).map(|z| mesh.centroid(z)).collect();
    let mut part = vec![0u32; mesh.zone_count()];
    let mut ids: Vec<usize> = (0..mesh.zone_count()).collect();
    split(&cents, &mut ids, 0, parts, &mut part);
    part
}

fn split(c: &[[f64; 3]], ids: &mut [usize], first: usize, parts: usize, out: &mut [u32]) {
    if parts <= 1 || ids.len() <= 1 {
        for &z in ids.iter() {
            out[z] = first as u32;
        }
        return;
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for &z in ids.iter() {
        for a in 0..3 {
            lo[a] = lo[a].min(c[z][a]);
            hi[a] = hi[a].max(c[z][a]);
        }
    }
    let axis = (0..3)
        .max_by(|&a, &b| (hi[a] - lo[a]).total_cmp(&(hi[b] - lo[b])))
        .unwrap();
    let left_parts = parts / 2;
    let k = ids.len() * left_parts / parts;
    ids.select_nth_unstable_by(k, |&a, &b| c[a][axis].total_cmp(&c[b][axis]).then(a.cmp(&b)));
    let (l, r) = ids.split_at_mut(k);
    split(c, l, first, left_parts, out);
    split(c, r, first + left_parts, parts - left_parts, out);
}

/// Grid points shared with one neighboring rank.
#[derive(Clone, Debug)]
pub struct Neighbor {
    pub rank: usize,
    /// Local grid-point indices, ordered by global index.
    pub nodes: Vec<i32>,
}

/// How the per-corner values of zones (forces, masses, loads) are totaled
/// at grid points. Every rank adds the values at a grid point in the order
/// of the global zone index, using the values of neighboring ranks' zones
/// for shared grid points, so all copies of a grid point get bitwise the
/// same total and results do not depend on the number of ranks.
#[derive(Clone, Debug, Default)]
pub struct Assembly {
    /// Zone corners (local zone * 8 + corner) whose values are sent,
    /// neighbor after neighbor.
    pub send: Vec<i64>,
    /// Entries for each neighbor in the send and receive buffers
    /// (4 values per entry): `send_off[i]..send_off[i + 1]`.
    pub send_off: Vec<usize>,
    pub recv_off: Vec<usize>,
    /// Shared local grid points.
    pub nodes: Vec<i32>,
    /// Terms of each shared grid point: `src[off[i]..off[i + 1]]`.
    pub off: Vec<i32>,
    /// In global zone order: >= 0 a local zone corner, < 0 the received
    /// entry -(src + 1).
    pub src: Vec<i64>,
}

impl Assembly {
    /// Copy the values of the sent zone corners (4 per corner in `corner`)
    /// into the send buffer.
    pub fn pack(&self, corner: &[f64], buf: &mut [f64]) {
        for (i, &c) in self.send.iter().enumerate() {
            buf[4 * i..4 * i + 4].copy_from_slice(&corner[4 * c as usize..4 * c as usize + 4]);
        }
    }

    /// Totals at the grid points of `part` of the first `comps` of the 4
    /// values per zone corner, with `recv` from the neighbors.
    pub fn assemble(&self, part: &Part, corner: &[f64], comps: usize, recv: &[f64]) -> Vec<f64> {
        let nn = part.node_count();
        let mut out = vec![0.0; comps * nn];
        for n in 0..nn {
            for k in part.off[n] as usize..part.off[n + 1] as usize {
                let c = part.adj[k] as usize;
                for a in 0..comps {
                    out[comps * n + a] += corner[4 * c + a];
                }
            }
        }
        for (i, &n) in self.nodes.iter().enumerate() {
            let n = n as usize;
            let mut acc = [0.0; 4];
            for &src in &self.src[self.off[i] as usize..self.off[i + 1] as usize] {
                let v = if src >= 0 {
                    &corner[4 * src as usize..]
                } else {
                    &recv[4 * (-src - 1) as usize..]
                };
                for a in 0..comps {
                    acc[a] += v[a];
                }
            }
            out[comps * n..comps * n + comps].copy_from_slice(&acc[..comps]);
        }
        out
    }
}

/// A face on the boundary of the active zones, belonging to a local zone.
#[derive(Clone, Debug)]
pub struct Face {
    /// Local zone.
    pub zone: usize,
    /// Local grid points.
    pub nodes: Vec<u32>,
    /// Sorted global grid-point indices (identifies the face on every rank).
    pub key: Vec<u64>,
    /// Share of the outward area vector carried by each face node.
    pub node_area: Vec<[f64; 3]>,
}

/// The part of the mesh handled by one rank, in device-ready arrays.
#[derive(Clone, Debug, Default)]
pub struct Part {
    pub rank: usize,
    pub size: usize,
    /// Zones and grid points of the whole model.
    pub global_zones: u64,
    pub global_nodes: u64,
    /// Bounding box of the whole model.
    pub bounds: ([f64; 3], [f64; 3]),
    pub group_names: Vec<String>,
    /// Global index of each local grid point (ascending).
    pub node_gid: Vec<u64>,
    pub pos: Vec<f64>,
    /// 1 if this rank owns the grid point (lowest rank touching it).
    pub owned: Vec<i32>,
    /// Named grid-point sets: sorted local indices.
    pub node_sets: BTreeMap<String, Vec<u32>>,
    /// Global index of each local zone (ascending).
    pub zone_gid: Vec<u64>,
    pub ztype: Vec<i32>,
    /// 8 local grid-point indices per zone (unused slots repeat the first).
    pub znodes: Vec<i32>,
    pub zone_group: Vec<u32>,
    /// Grid point -> zone corners (zone * 8 + corner), compressed rows.
    pub off: Vec<i64>,
    pub adj: Vec<i64>,
    pub neighbors: Vec<Neighbor>,
    /// Ghost zones: zones of other ranks that touch local grid points.
    pub ghost_type: Vec<ZoneType>,
    /// Global grid-point indices of each ghost zone (padded like `znodes`).
    pub ghost_nodes: Vec<[u64; 8]>,
    pub ghost_centroid: Vec<[f64; 3]>,
    pub ghost_group: Vec<u32>,
    /// Global index and rank of each ghost zone.
    pub ghost_gid: Vec<u64>,
    pub ghost_rank: Vec<u32>,
    /// Corner positions of each ghost zone (padded like `ghost_nodes`).
    pub ghost_pos: Vec<[[f64; 3]; 8]>,
    /// Grid points separated along interfaces (see `separate`): the copies
    /// of grid point g have global indices g + k * split_base (k = 1, 2,
    /// ...), so g % split_base identifies the original (0: no separation).
    pub split_base: u64,
    /// Faces of the interfaces at local grid points, in the order of their
    /// original grid points (sorted), and the pairs of grid-point copies.
    pub iface: Vec<IFace>,
    pub ipairs: Vec<IPair>,
}

/// Zones (local, then ghosts after the local ones) with a face index.
type FaceZones = Vec<(usize, usize)>;

/// A face between two zones on an interface.
#[derive(Clone, Debug)]
pub struct IFace {
    /// Interface index.
    pub iface: u32,
    /// The zones on its two sides, lower global index first: local zone
    /// (>= 0) or ghost zone -(g + 1).
    pub zones: [i64; 2],
    /// The face's corners in the first zone, in the zone's face order.
    pub corners: Vec<u8>,
    /// Per face corner: the pair of grid-point copies there (-1 where the
    /// sides stay joined, as at the edge of an interface inside the mesh),
    /// and whether the first zone is on the pair's first side.
    pub pair: Vec<i32>,
    pub first: Vec<bool>,
}

/// The copies of a grid point on two sides of an interface (local grid
/// points, the first side's copy first).
#[derive(Clone, Debug)]
pub struct IPair {
    pub nodes: [u32; 2],
    /// Interface index (the lowest of its faces').
    pub iface: u32,
}

fn group_id(names: &[String], name: &str) -> Result<u32> {
    names
        .iter()
        .position(|g| g == name)
        .map(|i| i as u32)
        .with_context(|| {
            format!(
                "unknown zone group \"{name}\" (groups: {})",
                names.join(", ")
            )
        })
}

fn zone_type_of(code: i32) -> ZoneType {
    match code {
        0 => ZoneType::Hex,
        1 => ZoneType::Tet,
        2 => ZoneType::Wedge,
        _ => ZoneType::Pyramid,
    }
}

impl Part {
    pub fn zone_count(&self) -> usize {
        self.ztype.len()
    }

    pub fn node_count(&self) -> usize {
        self.node_gid.len()
    }

    pub fn zone_type(&self, lz: usize) -> ZoneType {
        zone_type_of(self.ztype[lz])
    }

    /// Local grid points of a local zone.
    pub fn zone_nodes(&self, lz: usize) -> &[i32] {
        &self.znodes[8 * lz..8 * lz + self.zone_type(lz).node_count()]
    }

    pub fn point(&self, n: usize) -> [f64; 3] {
        [self.pos[3 * n], self.pos[3 * n + 1], self.pos[3 * n + 2]]
    }

    /// Centroid of a local zone (the same arithmetic as `Mesh::centroid`, so
    /// every rank evaluates a range on a zone in the same way).
    pub fn centroid(&self, lz: usize) -> [f64; 3] {
        let ids = self.zone_nodes(lz);
        let mut c = [0.0; 3];
        for &n in ids {
            let p = self.point(n as usize);
            for a in 0..3 {
                c[a] += p[a];
            }
        }
        c.map(|v| v / ids.len() as f64)
    }

    /// Local index of a global grid point, if it is local.
    pub fn local_node(&self, gid: u64) -> Option<usize> {
        self.node_gid.binary_search(&gid).ok()
    }

    /// The assembly of zone-corner values at shared grid points (see
    /// `Assembly`).
    pub fn assembly(&self) -> Assembly {
        let mut a = Assembly {
            send_off: vec![0],
            recv_off: vec![0],
            off: vec![0],
            ..Default::default()
        };
        for nb in &self.neighbors {
            for &n in &nb.nodes {
                let n = n as usize;
                a.send.extend(&self.adj[self.off[n] as usize..self.off[n + 1] as usize]);
            }
            a.send_off.push(a.send.len());
        }
        // Ghost zones at each local grid point: (zone index, rank).
        let mut around: HashMap<usize, Vec<(u64, u32)>> = HashMap::new();
        for g in 0..self.ghost_type.len() {
            for &gid in &self.ghost_nodes[g][..self.ghost_type[g].node_count()] {
                if let Some(n) = self.local_node(gid) {
                    around
                        .entry(n)
                        .or_default()
                        .push((self.ghost_gid[g], self.ghost_rank[g]));
                }
            }
        }
        for v in around.values_mut() {
            v.sort_unstable();
        }
        // Received entries: per neighbor, per shared grid point, the
        // neighbor's zones there in zone order (as the neighbor sends them).
        let mut entry: HashMap<(usize, u64), i64> = HashMap::new();
        let mut e = 0i64;
        for nb in &self.neighbors {
            for &n in &nb.nodes {
                for &(z, q) in around.get(&(n as usize)).into_iter().flatten() {
                    if q as usize == nb.rank {
                        entry.insert((n as usize, z), e);
                        e += 1;
                    }
                }
            }
            a.recv_off.push(e as usize);
        }
        let mut shared: Vec<i32> = self.neighbors.iter().flat_map(|nb| nb.nodes.iter().copied()).collect();
        shared.sort_unstable();
        shared.dedup();
        for &n in &shared {
            let n = n as usize;
            let mut terms: Vec<(u64, i64)> = (self.off[n] as usize..self.off[n + 1] as usize)
                .map(|k| (self.zone_gid[self.adj[k] as usize / 8], self.adj[k]))
                .collect();
            for &(z, _) in around.get(&n).into_iter().flatten() {
                terms.push((z, -(entry[&(n, z)] + 1)));
            }
            terms.sort_unstable();
            a.src.extend(terms.iter().map(|t| t.1));
            a.off.push(a.src.len() as i32);
        }
        a.nodes = shared;
        a
    }

    /// Build the grid point -> zone corner rows from `znodes`.
    fn finish(&mut self) {
        let nn = self.node_count();
        let mut count = vec![0i64; nn + 1];
        for lz in 0..self.zone_count() {
            for &n in self.zone_nodes(lz) {
                count[n as usize + 1] += 1;
            }
        }
        for i in 0..nn {
            count[i + 1] += count[i];
        }
        let mut fill = count.clone();
        let mut adj = vec![0i64; count[nn] as usize];
        for lz in 0..self.zone_count() {
            let k = self.zone_type(lz).node_count();
            for c in 0..k {
                let n = self.znodes[8 * lz + c] as usize;
                adj[fill[n] as usize] = (lz * 8 + c) as i64;
                fill[n] += 1;
            }
        }
        self.off = count;
        self.adj = adj;
    }

    /// Zones (local and ghost) selected by a range.
    pub fn zone_masks(&self, sel: &Selector, r: &Range) -> Result<(Vec<bool>, Vec<bool>)> {
        ensure!(
            r.set.is_none(),
            "zone ranges cannot use \"set\" (use \"group\")"
        );
        let gi = match &r.group {
            Some(g) => Some(group_id(&self.group_names, g)?),
            None => None,
        };
        let local = (0..self.zone_count())
            .map(|lz| {
                gi.is_none_or(|g| self.zone_group[lz] == g) && sel.geometric(r, self.centroid(lz))
            })
            .collect();
        let ghost = (0..self.ghost_type.len())
            .map(|i| {
                gi.is_none_or(|g| self.ghost_group[i] == g)
                    && sel.geometric(r, self.ghost_centroid[i])
            })
            .collect();
        Ok((local, ghost))
    }

    /// Local grid points selected by a range.
    pub fn node_mask(&self, sel: &Selector, r: &Range) -> Result<Vec<bool>> {
        let nn = self.node_count();
        let mut mask: Vec<bool> = (0..nn).map(|n| sel.geometric(r, self.point(n))).collect();
        if let Some(s) = &r.set {
            let set = self.node_sets.get(s).with_context(|| {
                let names: Vec<&str> = self.node_sets.keys().map(String::as_str).collect();
                format!(
                    "unknown grid-point set \"{s}\" (sets: {})",
                    names.join(", ")
                )
            })?;
            let mut inset = vec![false; nn];
            for &n in set {
                inset[n as usize] = true;
            }
            for (m, i) in mask.iter_mut().zip(inset) {
                *m &= i;
            }
        }
        if let Some(g) = &r.group {
            // Grid points of the group's zones, on this rank or a neighbor.
            let gi = group_id(&self.group_names, g)?;
            let mut ing = vec![false; nn];
            for lz in 0..self.zone_count() {
                if self.zone_group[lz] == gi {
                    for &n in self.zone_nodes(lz) {
                        ing[n as usize] = true;
                    }
                }
            }
            for i in 0..self.ghost_type.len() {
                if self.ghost_group[i] == gi {
                    for &g in &self.ghost_nodes[i][..self.ghost_type[i].node_count()] {
                        if let Some(n) = self.local_node(g) {
                            ing[n] = true;
                        }
                    }
                }
            }
            for (m, i) in mask.iter_mut().zip(ing) {
                *m &= i;
            }
        }
        Ok(mask)
    }

    /// Apply `[[group]]` ranges in order. Group conditions in the ranges
    /// refer to the groups of the mesh, before these assignments.
    pub fn apply_groups(&mut self, groups: &[GroupSpec], sel: &Selector) -> Result<()> {
        let mut local = self.zone_group.clone();
        let mut ghost = self.ghost_group.clone();
        for g in groups {
            let (ml, mg) = self.zone_masks(sel, &g.range)?;
            let gi = match self.group_names.iter().position(|n| n == &g.name) {
                Some(i) => i as u32,
                None => {
                    self.group_names.push(g.name.clone());
                    (self.group_names.len() - 1) as u32
                }
            };
            for (z, on) in ml.into_iter().enumerate() {
                if on {
                    local[z] = gi;
                }
            }
            for (z, on) in mg.into_iter().enumerate() {
                if on {
                    ghost[z] = gi;
                }
            }
        }
        self.zone_group = local;
        self.ghost_group = ghost;
        Ok(())
    }

    /// Faces of active local zones that no other active zone (local or
    /// ghost) shares. The two sides of an interface share their faces
    /// (until one side's zones are removed).
    pub fn boundary_faces(&self, active: &[bool], ghost_active: &[bool]) -> Vec<Face> {
        let canonical = |mut key: Vec<u64>| {
            if self.split_base > 0 {
                for g in key.iter_mut() {
                    *g %= self.split_base;
                }
            }
            key.sort_unstable();
            key
        };
        let mut count: HashMap<Vec<u64>, (u32, usize, usize)> = HashMap::new();
        for lz in 0..self.zone_count() {
            if !active[lz] {
                continue;
            }
            let ids = &self.znodes[8 * lz..];
            for (fi, f) in self.zone_type(lz).faces().iter().enumerate() {
                let key = canonical(f.iter().map(|&c| self.node_gid[ids[c] as usize]).collect());
                count
                    .entry(key)
                    .and_modify(|e| e.0 += 1)
                    .or_insert((1, lz, fi));
            }
        }
        for g in 0..self.ghost_type.len() {
            if !ghost_active[g] {
                continue;
            }
            for f in self.ghost_type[g].faces() {
                let key = canonical(f.iter().map(|&c| self.ghost_nodes[g][c]).collect());
                if let Some(e) = count.get_mut(&key) {
                    e.0 += 1;
                }
            }
        }
        let mut faces: Vec<Face> = count
            .into_values()
            .filter(|e| e.0 == 1)
            .map(|(_, lz, fi)| {
                let nodes: Vec<u32> = self.zone_type(lz).faces()[fi]
                    .iter()
                    .map(|&c| self.znodes[8 * lz + c] as u32)
                    .collect();
                let mut key: Vec<u64> = nodes.iter().map(|&n| self.node_gid[n as usize]).collect();
                key.sort_unstable();
                let pts: Vec<[f64; 3]> = nodes.iter().map(|&n| self.point(n as usize)).collect();
                let node_area = face_node_areas(&pts, self.centroid(lz));
                Face {
                    zone: lz,
                    nodes,
                    key,
                    node_area,
                }
            })
            .collect();
        faces.sort_by(|a, b| (a.zone, &a.key).cmp(&(b.zone, &b.key)));
        faces
    }

    /// Separate the grid along interfaces. At each local grid point on an
    /// interface face, the zones around the grid point fall into sides,
    /// joined across the faces that are not on an interface; the first side
    /// (with the lowest zone index) keeps the grid point and every other
    /// side gets a copy of it. Every rank that holds a grid point holds all
    /// its copies, shared with the same ranks, so it evaluates the springs
    /// between them like every other rank. Returns the number of owned
    /// copies added.
    pub fn separate(&mut self, specs: &[InterfaceSpec], sel: &Selector) -> Result<usize> {
        if specs.is_empty() {
            return Ok(0);
        }
        ensure!(
            self.ghost_pos.len() == self.ghost_type.len(),
            "interfaces need the positions of the ghost zones, which part files of older versions lack (split the mesh again with `vistrum partition`)"
        );
        let n0 = self.global_nodes;
        ensure!(
            self.node_gid.iter().all(|&g| g < n0),
            "grid-point indices exceed the grid-point count"
        );
        let (nl, ng, nn) = (self.zone_count(), self.ghost_type.len(), self.node_count());
        // Zones 0..nl are local, nl.. ghosts.
        let ztype = |z: usize| if z < nl { self.zone_type(z) } else { self.ghost_type[z - nl] };
        let zgid = |z: usize| if z < nl { self.zone_gid[z] } else { self.ghost_gid[z - nl] };
        let zgroup = |z: usize| if z < nl { self.zone_group[z] } else { self.ghost_group[z - nl] };
        let cgid = |z: usize, c: usize| {
            if z < nl {
                self.node_gid[self.znodes[8 * z + c] as usize]
            } else {
                self.ghost_nodes[z - nl][c]
            }
        };
        let cpos = |z: usize, c: usize| {
            if z < nl {
                self.point(self.znodes[8 * z + c] as usize)
            } else {
                self.ghost_pos[z - nl][c]
            }
        };
        let sorted_key = |z: usize, f: &[usize]| {
            let mut key: Vec<u64> = f.iter().map(|&c| cgid(z, c)).collect();
            key.sort_unstable();
            key
        };

        // Interface faces with a local grid point: grid points -> interface
        // and the two zones with their face index (the first interface
        // that selects a face takes it).
        let mut faces: HashMap<Vec<u64>, (u32, FaceZones)> = HashMap::new();
        for (si, spec) in specs.iter().enumerate() {
            let groups = match &spec.between {
                Some([a, b]) => Some([group_id(&self.group_names, a)?, group_id(&self.group_names, b)?]),
                None => None,
            };
            let side = |z: usize| match groups {
                Some(gs) if zgroup(z) == gs[0] => 1u8,
                Some(gs) if zgroup(z) == gs[1] => 2,
                Some(_) => 0,
                None => 3,
            };
            // Between groups: only faces whose grid points all touch zones
            // of both groups can be between them.
            let mut touch = vec![0u8; if groups.is_some() { nn } else { 0 }];
            let mut touch_ghost: HashMap<u64, u8> = HashMap::new();
            if groups.is_some() {
                for z in 0..nl + ng {
                    let bit = side(z);
                    if bit == 0 {
                        continue;
                    }
                    for c in 0..ztype(z).node_count() {
                        let g = cgid(z, c);
                        match self.local_node(g) {
                            Some(n) => touch[n] |= bit,
                            None => *touch_ghost.entry(g).or_default() |= bit,
                        }
                    }
                }
            }
            let mut mine: HashMap<Vec<u64>, FaceZones> = HashMap::new();
            for z in 0..nl + ng {
                if side(z) == 0 {
                    continue;
                }
                for (fi, f) in ztype(z).faces().iter().enumerate() {
                    let mut local = false;
                    let mut ok = true;
                    for &c in f.iter() {
                        let g = cgid(z, c);
                        let l = self.local_node(g);
                        local |= l.is_some();
                        if groups.is_some() {
                            let t = l.map_or_else(|| touch_ghost.get(&g).copied().unwrap_or(0), |n| touch[n]);
                            ok &= t == 3;
                        }
                        if let Some(r) = &spec.range {
                            ok &= sel.geometric(r, cpos(z, c));
                        }
                    }
                    if ok && local {
                        mine.entry(sorted_key(z, f)).or_default().push((z, fi));
                    }
                }
            }
            for (key, zs) in mine {
                if zs.len() == 2 && (groups.is_none() || side(zs[0].0) != side(zs[1].0)) {
                    faces.entry(key).or_insert((si as u32, zs));
                }
            }
        }

        // The sides around each local grid point on an interface face.
        let mut inodes: Vec<usize> = faces
            .keys()
            .flatten()
            .filter_map(|&g| self.local_node(g))
            .collect();
        inodes.sort_unstable();
        inodes.dedup();
        let mut ghosts_at: HashMap<usize, Vec<usize>> = HashMap::new();
        for g in 0..ng {
            for &gid in &self.ghost_nodes[g][..self.ghost_type[g].node_count()] {
                if let Some(n) = self.local_node(gid)
                    && inodes.binary_search(&n).is_ok()
                {
                    ghosts_at.entry(n).or_default().push(nl + g);
                }
            }
        }
        // Per split grid point: the zones around it and their sides.
        let mut split: BTreeMap<usize, (usize, Vec<(usize, usize)>)> = BTreeMap::new();
        for &x in &inodes {
            let gx = self.node_gid[x];
            let mut zs: Vec<usize> = (self.off[x] as usize..self.off[x + 1] as usize)
                .map(|k| self.adj[k] as usize / 8)
                .chain(ghosts_at.get(&x).into_iter().flatten().copied())
                .collect();
            zs.sort_by_key(|&z| zgid(z));
            zs.dedup();
            let mut parent: Vec<usize> = (0..zs.len()).collect();
            fn root(p: &mut [usize], mut i: usize) -> usize {
                while p[i] != i {
                    p[i] = p[p[i]];
                    i = p[i];
                }
                i
            }
            let mut at: HashMap<Vec<u64>, Vec<usize>> = HashMap::new();
            for (i, &z) in zs.iter().enumerate() {
                for f in ztype(z).faces() {
                    if f.iter().any(|&c| cgid(z, c) == gx) {
                        at.entry(sorted_key(z, f)).or_default().push(i);
                    }
                }
            }
            for (key, v) in &at {
                if v.len() == 2 && !faces.contains_key(key) {
                    let (a, b) = (root(&mut parent, v[0]), root(&mut parent, v[1]));
                    // Join under the lower index, so each side's root is its
                    // first zone.
                    parent[a.max(b)] = a.min(b);
                }
            }
            let mut label = vec![usize::MAX; zs.len()];
            let mut sides = 0;
            let mut of = Vec::with_capacity(zs.len());
            for (i, &z) in zs.iter().enumerate() {
                let r = root(&mut parent, i);
                if label[r] == usize::MAX {
                    label[r] = sides;
                    sides += 1;
                }
                of.push((z, label[r]));
            }
            if sides > 1 {
                of.sort_unstable();
                split.insert(x, (sides, of));
            }
        }
        let side_at = |x: usize, z: usize| -> Option<usize> {
            let (_, of) = split.get(&x)?;
            of.binary_search_by_key(&z, |e| e.0).ok().map(|i| of[i].1)
        };

        // The copies, in order of their global index.
        let mut copies: Vec<(u64, usize, usize)> = split
            .iter()
            .flat_map(|(&x, (sides, _))| (1..*sides).map(move |k| (x, k)))
            .map(|(x, k)| (self.node_gid[x] + k as u64 * n0, x, k))
            .collect();
        copies.sort_unstable();
        let copy_index: HashMap<(usize, usize), usize> =
            copies.iter().enumerate().map(|(i, &(_, x, k))| ((x, k), nn + i)).collect();
        let local_copy = |x: usize, k: usize| if k == 0 { x } else { copy_index[&(x, k)] };

        // Interface faces and the pairs of copies on them, in the order of
        // their grid points; the zones of each face by global index.
        let mut keyed: Vec<(Vec<u64>, (u32, FaceZones))> = faces.into_iter().collect();
        keyed.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        let mut pair_of: BTreeMap<(u64, u64), (usize, usize, u32)> = BTreeMap::new();
        let mut raw = Vec::with_capacity(keyed.len());
        for (_, (si, zs)) in keyed.iter_mut() {
            zs.sort_by_key(|&(z, _)| zgid(z));
            let (zones, fis) = ([zs[0].0, zs[1].0], [zs[0].1, zs[1].1]);
            let corners: Vec<usize> = ztype(zones[0]).faces()[fis[0]].to_vec();
            let mut ends = Vec::with_capacity(corners.len());
            for &c in &corners {
                let g = cgid(zones[0], c);
                let end = self.local_node(g).and_then(|x| {
                    let (ka, kb) = (side_at(x, zones[0])?, side_at(x, zones[1])?);
                    (ka != kb).then(|| {
                        let (lo, hi) = (ka.min(kb), ka.max(kb));
                        let key = (g + lo as u64 * n0, g + hi as u64 * n0);
                        let e = pair_of.entry(key).or_insert((local_copy(x, lo), local_copy(x, hi), *si));
                        e.2 = e.2.min(*si);
                        (key, ka < kb)
                    })
                });
                ends.push(end);
            }
            raw.push((*si, zones, corners, ends));
        }
        let pair_index: HashMap<(u64, u64), i32> =
            pair_of.keys().enumerate().map(|(i, &k)| (k, i as i32)).collect();
        let ipairs: Vec<IPair> = pair_of
            .values()
            .map(|&(a, b, si)| IPair {
                nodes: [a as u32, b as u32],
                iface: si,
            })
            .collect();
        let zone_ref = |z: usize| if z < nl { z as i64 } else { -((z - nl) as i64 + 1) };
        let iface: Vec<IFace> = raw
            .into_iter()
            .map(|(si, zones, corners, ends)| IFace {
                iface: si,
                zones: [zone_ref(zones[0]), zone_ref(zones[1])],
                corners: corners.iter().map(|&c| c as u8).collect(),
                pair: ends.iter().map(|e| e.map_or(-1, |(k, _)| pair_index[&k])).collect(),
                first: ends.iter().map(|e| e.is_some_and(|(_, f)| f)).collect(),
            })
            .collect();

        // Renumber the zones of the other sides to the copies, and add the
        // copies with the position, owner and sharing of their originals.
        let mut znodes = std::mem::take(&mut self.znodes);
        let mut ghost_nodes = std::mem::take(&mut self.ghost_nodes);
        for (&x, (_, of)) in &split {
            let gx = self.node_gid[x];
            for &(z, k) in of.iter().filter(|e| e.1 > 0) {
                let (lx, g) = (copy_index[&(x, k)], gx + k as u64 * n0);
                if z < nl {
                    for v in &mut znodes[8 * z..8 * z + 8] {
                        if *v as usize == x {
                            *v = lx as i32;
                        }
                    }
                } else {
                    for v in ghost_nodes[z - nl].iter_mut() {
                        if *v == gx {
                            *v = g;
                        }
                    }
                }
            }
        }
        self.znodes = znodes;
        self.ghost_nodes = ghost_nodes;
        let mut owned = 0;
        for &(g, x, _) in &copies {
            let p = self.point(x);
            self.node_gid.push(g);
            self.pos.extend(p);
            self.owned.push(self.owned[x]);
            owned += self.owned[x] as usize;
        }
        for nb in &mut self.neighbors {
            let add: Vec<i32> = copies
                .iter()
                .enumerate()
                .filter(|(_, c)| nb.nodes.binary_search(&(c.1 as i32)).is_ok())
                .map(|(i, _)| (nn + i) as i32)
                .collect();
            nb.nodes.extend(add);
        }
        for set in self.node_sets.values_mut() {
            let add: Vec<u32> = copies
                .iter()
                .enumerate()
                .filter(|(_, c)| set.binary_search(&(c.1 as u32)).is_ok())
                .map(|(i, _)| (nn + i) as u32)
                .collect();
            set.extend(add);
        }
        self.split_base = n0;
        self.iface = iface;
        self.ipairs = ipairs;
        self.finish();
        Ok(owned)
    }

    /// Box of hexahedral zones (`n` divisions along x, y, z), generated
    /// directly as part `rank` of `size`: the box is bisected recursively
    /// along its longest side, with cells in proportion to the ranks.
    pub fn brick(origin: [f64; 3], size: [f64; 3], n: [usize; 3], rank: usize, nranks: usize) -> Part {
        let [nx, ny, nz] = n;
        let tree = BrickTree::new(n, size, nranks);
        let (lo, hi) = tree.blocks[rank];
        let coord = |i: usize, a: usize| origin[a] + size[a] * i as f64 / n[a] as f64;
        let node_id = |i: usize, j: usize, k: usize| (i + (nx + 1) * (j + (ny + 1) * k)) as u64;
        let mut p = Part {
            rank,
            size: nranks,
            global_zones: (nx * ny * nz) as u64,
            global_nodes: ((nx + 1) * (ny + 1) * (nz + 1)) as u64,
            bounds: (origin, [origin[0] + size[0], origin[1] + size[1], origin[2] + size[2]]),
            group_names: vec!["default".into()],
            ..Default::default()
        };
        if (0..3).any(|a| lo[a] >= hi[a]) {
            p.finish();
            return p;
        }
        let ext = [hi[0] - lo[0] + 1, hi[1] - lo[1] + 1];
        let local = |i: usize, j: usize, k: usize| {
            ((i - lo[0]) + ext[0] * ((j - lo[1]) + ext[1] * (k - lo[2]))) as i32
        };
        let mut nbr: BTreeMap<usize, Vec<i32>> = BTreeMap::new();
        for k in lo[2]..=hi[2] {
            for j in lo[1]..=hi[1] {
                for i in lo[0]..=hi[0] {
                    p.node_gid.push(node_id(i, j, k));
                    p.pos.extend([coord(i, 0), coord(j, 1), coord(k, 2)]);
                    let mut owner = rank;
                    let on_side = i == lo[0] || i == hi[0] || j == lo[1] || j == hi[1] || k == lo[2] || k == hi[2];
                    if on_side {
                        let mut ranks: Vec<usize> = Vec::with_capacity(8);
                        for dk in 0..2 {
                            for dj in 0..2 {
                                for di in 0..2 {
                                    let (ci, cj, ck) = (i + di, j + dj, k + dk);
                                    if ci == 0 || cj == 0 || ck == 0 || ci > nx || cj > ny || ck > nz {
                                        continue;
                                    }
                                    ranks.push(tree.rank_of([ci - 1, cj - 1, ck - 1]));
                                }
                            }
                        }
                        ranks.sort_unstable();
                        ranks.dedup();
                        for &q in &ranks {
                            owner = owner.min(q);
                            if q != rank {
                                nbr.entry(q).or_default().push(local(i, j, k));
                            }
                        }
                    }
                    p.owned.push((owner == rank) as i32);
                }
            }
        }
        p.neighbors = nbr
            .into_iter()
            .map(|(rank, nodes)| Neighbor { rank, nodes })
            .collect();
        let hex = |i: usize, j: usize, k: usize| {
            [
                (i, j, k),
                (i + 1, j, k),
                (i + 1, j + 1, k),
                (i, j + 1, k),
                (i, j, k + 1),
                (i + 1, j, k + 1),
                (i + 1, j + 1, k + 1),
                (i, j + 1, k + 1),
            ]
        };
        for k in lo[2]..hi[2] {
            for j in lo[1]..hi[1] {
                for i in lo[0]..hi[0] {
                    p.zone_gid.push((i + nx * (j + ny * k)) as u64);
                    p.ztype.push(ZoneType::Hex as i32);
                    p.znodes.extend(hex(i, j, k).map(|(a, b, c)| local(a, b, c)));
                    p.zone_group.push(0);
                }
            }
        }
        // Ghost layer: cells around the block.
        let glo = [lo[0].saturating_sub(1), lo[1].saturating_sub(1), lo[2].saturating_sub(1)];
        let ghi = [(hi[0] + 1).min(nx), (hi[1] + 1).min(ny), (hi[2] + 1).min(nz)];
        for k in glo[2]..ghi[2] {
            for j in glo[1]..ghi[1] {
                for i in glo[0]..ghi[0] {
                    let inside = (lo[0]..hi[0]).contains(&i) && (lo[1]..hi[1]).contains(&j) && (lo[2]..hi[2]).contains(&k);
                    if inside {
                        continue;
                    }
                    let corners = hex(i, j, k);
                    let mut c = [0.0; 3];
                    for &(a, b, d) in &corners {
                        let q = [coord(a, 0), coord(b, 1), coord(d, 2)];
                        for x in 0..3 {
                            c[x] += q[x];
                        }
                    }
                    p.ghost_type.push(ZoneType::Hex);
                    p.ghost_nodes.push(corners.map(|(a, b, d)| node_id(a, b, d)));
                    p.ghost_centroid.push(c.map(|v| v / 8.0));
                    p.ghost_group.push(0);
                    p.ghost_gid.push((i + nx * (j + ny * k)) as u64);
                    p.ghost_rank.push(tree.rank_of([i, j, k]) as u32);
                    p.ghost_pos.push(corners.map(|(a, b, d)| [coord(a, 0), coord(b, 1), coord(d, 2)]));
                }
            }
        }
        p.finish();
        p
    }

    /// Write this part to a file (see `vistrum partition`).
    pub fn save(&self, path: &Path) -> Result<()> {
        let mut w = std::io::BufWriter::new(
            std::fs::File::create(path).with_context(|| format!("creating {}", path.display()))?,
        );
        w.write_all(PART_MAGIC)?;
        put_u64s(&mut w, &[self.rank as u64, self.size as u64, self.node_count() as u64, self.zone_count() as u64, self.ghost_type.len() as u64, self.neighbors.len() as u64, self.node_sets.len() as u64])?;
        put_u64s(&mut w, &self.node_gid)?;
        put_f64s(&mut w, &self.pos)?;
        put_i32s(&mut w, &self.owned)?;
        put_u64s(&mut w, &self.zone_gid)?;
        put_i32s(&mut w, &self.ztype)?;
        put_i32s(&mut w, &self.znodes)?;
        put_u32s(&mut w, &self.zone_group)?;
        for nb in &self.neighbors {
            put_u64s(&mut w, &[nb.rank as u64, nb.nodes.len() as u64])?;
            put_i32s(&mut w, &nb.nodes)?;
        }
        let gt: Vec<i32> = self.ghost_type.iter().map(|&t| t as i32).collect();
        put_i32s(&mut w, &gt)?;
        let gn: Vec<u64> = self.ghost_nodes.iter().flatten().copied().collect();
        put_u64s(&mut w, &gn)?;
        let gc: Vec<f64> = self.ghost_centroid.iter().flatten().copied().collect();
        put_f64s(&mut w, &gc)?;
        put_u32s(&mut w, &self.ghost_group)?;
        put_u64s(&mut w, &self.ghost_gid)?;
        put_u32s(&mut w, &self.ghost_rank)?;
        let gp: Vec<f64> = self.ghost_pos.iter().flatten().flatten().copied().collect();
        put_f64s(&mut w, &gp)?;
        for nodes in self.node_sets.values() {
            put_u64s(&mut w, &[nodes.len() as u64])?;
            put_u32s(&mut w, nodes)?;
        }
        w.flush()?;
        Ok(())
    }

    /// Read part `rank` of a mesh split by `vistrum partition`.
    pub fn load(dir: &Path, rank: usize, size: usize) -> Result<Part> {
        let info: PartsInfo = serde_json::from_slice(
            &std::fs::read(dir.join("parts.json"))
                .with_context(|| format!("reading {}", dir.join("parts.json").display()))?,
        )?;
        ensure!(
            info.ranks == size,
            "the mesh in {} is split for {} ranks; this run has {size}",
            dir.display(),
            info.ranks
        );
        let path = dir.join(format!("part_{rank:05}.bin"));
        let mut r = std::io::BufReader::new(
            std::fs::File::open(&path).with_context(|| format!("opening {}", path.display()))?,
        );
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        ensure!(
            &magic == PART_MAGIC || &magic == PART_MAGIC_1,
            "{} is not a VISTRUM part file",
            path.display()
        );
        let h = get_u64s(&mut r, 7)?;
        ensure!(h[0] as usize == rank && h[1] as usize == size, "{} belongs to another run size", path.display());
        let (nn, nz, ng, nnb, nsets) = (h[2] as usize, h[3] as usize, h[4] as usize, h[5] as usize, h[6] as usize);
        let mut p = Part {
            rank,
            size,
            global_zones: info.zones,
            global_nodes: info.gridpoints,
            bounds: (info.bounds[0], info.bounds[1]),
            group_names: info.groups.clone(),
            ..Default::default()
        };
        p.node_gid = get_u64s(&mut r, nn)?;
        p.pos = get_f64s(&mut r, 3 * nn)?;
        p.owned = get_i32s(&mut r, nn)?;
        p.zone_gid = get_u64s(&mut r, nz)?;
        p.ztype = get_i32s(&mut r, nz)?;
        p.znodes = get_i32s(&mut r, 8 * nz)?;
        p.zone_group = get_u32s(&mut r, nz)?;
        for _ in 0..nnb {
            let h = get_u64s(&mut r, 2)?;
            p.neighbors.push(Neighbor {
                rank: h[0] as usize,
                nodes: get_i32s(&mut r, h[1] as usize)?,
            });
        }
        p.ghost_type = get_i32s(&mut r, ng)?.into_iter().map(zone_type_of).collect();
        let gn = get_u64s(&mut r, 8 * ng)?;
        p.ghost_nodes = gn.chunks_exact(8).map(|c| c.try_into().unwrap()).collect();
        let gc = get_f64s(&mut r, 3 * ng)?;
        p.ghost_centroid = gc.chunks_exact(3).map(|c| c.try_into().unwrap()).collect();
        p.ghost_group = get_u32s(&mut r, ng)?;
        p.ghost_gid = get_u64s(&mut r, ng)?;
        p.ghost_rank = get_u32s(&mut r, ng)?;
        // Format 1 lacks the ghost zones' corner positions (needed only by
        // interfaces).
        if &magic == PART_MAGIC {
            let gp = get_f64s(&mut r, 24 * ng)?;
            p.ghost_pos = gp
                .chunks_exact(24)
                .map(|c| std::array::from_fn(|k| [c[3 * k], c[3 * k + 1], c[3 * k + 2]]))
                .collect();
        }
        ensure!(info.sets.len() == nsets, "{} does not match parts.json", path.display());
        for name in &info.sets {
            let n = get_u64s(&mut r, 1)?[0] as usize;
            p.node_sets.insert(name.clone(), get_u32s(&mut r, n)?);
        }
        p.finish();
        Ok(p)
    }
}

/// The part of a model's mesh for `rank` of `size`, with the model's
/// `[[group]]` ranges applied.
pub fn build(model: &Model, rank: usize, size: usize) -> Result<Part> {
    model.check_mesh_spec()?;
    let mut p = match &model.mesh {
        MeshSpec::Brick {
            origin,
            size: s,
            zones,
        } => Part::brick(*origin, *s, *zones, rank, size),
        MeshSpec::Gmsh { file } => {
            let mesh = crate::gmsh::read(&model.base_dir.join(file))?;
            Splitter::new(&mesh, size).part(rank)
        }
        MeshSpec::Parts { dir } => Part::load(&model.base_dir.join(dir), rank, size)?,
        MeshSpec::Extrusion { points, blocks, arcs, extrude } => {
            let mesh = crate::sketch::extrusion(points, blocks, arcs, extrude)?;
            Splitter::new(&mesh, size).part(rank)
        }
    };
    let sel = Selector::from_bounds(p.bounds);
    p.apply_groups(&model.group, &sel)?;
    Ok(p)
}

/// Format 2 adds the corner positions of the ghost zones.
const PART_MAGIC: &[u8; 8] = b"VSTRPRT2";
const PART_MAGIC_1: &[u8; 8] = b"VSTRPRT1";

/// Index of a mesh split into parts (`parts.json`).
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct PartsInfo {
    pub ranks: usize,
    pub zones: u64,
    pub gridpoints: u64,
    pub bounds: [[f64; 3]; 2],
    pub groups: Vec<String>,
    pub sets: Vec<String>,
}

fn put_u64s(w: &mut impl Write, v: &[u64]) -> std::io::Result<()> {
    v.iter().try_for_each(|x| w.write_all(&x.to_le_bytes()))
}
fn put_u32s(w: &mut impl Write, v: &[u32]) -> std::io::Result<()> {
    v.iter().try_for_each(|x| w.write_all(&x.to_le_bytes()))
}
fn put_i32s(w: &mut impl Write, v: &[i32]) -> std::io::Result<()> {
    v.iter().try_for_each(|x| w.write_all(&x.to_le_bytes()))
}
fn put_f64s(w: &mut impl Write, v: &[f64]) -> std::io::Result<()> {
    v.iter().try_for_each(|x| w.write_all(&x.to_le_bytes()))
}
fn get_bytes<const N: usize>(r: &mut impl Read, n: usize) -> Result<Vec<[u8; N]>> {
    let mut buf = vec![0u8; N * n];
    r.read_exact(&mut buf).context("truncated part file")?;
    Ok(buf.chunks_exact(N).map(|c| c.try_into().unwrap()).collect())
}
fn get_u64s(r: &mut impl Read, n: usize) -> Result<Vec<u64>> {
    Ok(get_bytes::<8>(r, n)?.into_iter().map(u64::from_le_bytes).collect())
}
fn get_u32s(r: &mut impl Read, n: usize) -> Result<Vec<u32>> {
    Ok(get_bytes::<4>(r, n)?.into_iter().map(u32::from_le_bytes).collect())
}
fn get_i32s(r: &mut impl Read, n: usize) -> Result<Vec<i32>> {
    Ok(get_bytes::<4>(r, n)?.into_iter().map(i32::from_le_bytes).collect())
}
fn get_f64s(r: &mut impl Read, n: usize) -> Result<Vec<f64>> {
    Ok(get_bytes::<8>(r, n)?.into_iter().map(f64::from_le_bytes).collect())
}

/// Split of a structured box into blocks, one per rank.
struct BrickTree {
    /// Cell ranges [lo, hi) per rank (empty when there are more ranks than cells).
    blocks: Vec<([usize; 3], [usize; 3])>,
    nodes: Vec<TreeNode>,
}

enum TreeNode {
    Leaf(usize),
    Split {
        axis: usize,
        cut: usize,
        left: usize,
        right: usize,
    },
}

impl BrickTree {
    fn new(n: [usize; 3], size: [f64; 3], parts: usize) -> BrickTree {
        let mut t = BrickTree {
            blocks: vec![([0; 3], [0; 3]); parts],
            nodes: Vec::new(),
        };
        let h = [size[0] / n[0] as f64, size[1] / n[1] as f64, size[2] / n[2] as f64];
        t.build([0; 3], n, 0, parts, h);
        t
    }

    fn build(&mut self, lo: [usize; 3], hi: [usize; 3], first: usize, parts: usize, h: [f64; 3]) -> usize {
        let axis = (0..3)
            .filter(|&a| hi[a] - lo[a] >= 2)
            .max_by(|&a, &b| {
                (((hi[a] - lo[a]) as f64) * h[a])
                    .total_cmp(&(((hi[b] - lo[b]) as f64) * h[b]))
                    .then(b.cmp(&a))
            });
        let id = self.nodes.len();
        match axis {
            Some(axis) if parts > 1 => {
                self.nodes.push(TreeNode::Leaf(0));
                let left_parts = parts / 2;
                let cells = hi[axis] - lo[axis];
                let cut = lo[axis]
                    + ((cells as f64 * left_parts as f64 / parts as f64).round() as usize)
                        .clamp(1, cells - 1);
                let (mut lhi, mut rlo) = (hi, lo);
                lhi[axis] = cut;
                rlo[axis] = cut;
                let left = self.build(lo, lhi, first, left_parts, h);
                let right = self.build(rlo, hi, first + left_parts, parts - left_parts, h);
                self.nodes[id] = TreeNode::Split { axis, cut, left, right };
            }
            _ => {
                // One rank takes the box; any others get nothing.
                self.nodes.push(TreeNode::Leaf(first));
                self.blocks[first] = (lo, hi);
            }
        }
        id
    }

    fn rank_of(&self, cell: [usize; 3]) -> usize {
        let mut i = 0;
        loop {
            match self.nodes[i] {
                TreeNode::Leaf(r) => return r,
                TreeNode::Split { axis, cut, left, right } => {
                    i = if cell[axis] < cut { left } else { right };
                }
            }
        }
    }
}

/// Splits a mesh read in full into parts (each part's work is proportional
/// to its own size, so all parts can be written in one go).
pub struct Splitter<'m> {
    mesh: &'m Mesh,
    part: Vec<u32>,
    zones_of: Vec<Vec<usize>>,
    /// Grid point -> zones, compressed rows.
    node_off: Vec<usize>,
    node_zones: Vec<usize>,
}

impl<'m> Splitter<'m> {
    pub fn new(mesh: &'m Mesh, parts: usize) -> Splitter<'m> {
        let part = if parts > 1 {
            rcb(mesh, parts)
        } else {
            vec![0; mesh.zone_count()]
        };
        let mut zones_of = vec![Vec::new(); parts];
        for (z, &p) in part.iter().enumerate() {
            zones_of[p as usize].push(z);
        }
        let nn = mesh.nodes.len();
        let mut node_off = vec![0usize; nn + 1];
        for z in 0..mesh.zone_count() {
            for &n in mesh.zone_node_slice(z) {
                node_off[n as usize + 1] += 1;
            }
        }
        for i in 0..nn {
            node_off[i + 1] += node_off[i];
        }
        let mut fill = node_off.clone();
        let mut node_zones = vec![0usize; node_off[nn]];
        for z in 0..mesh.zone_count() {
            for &n in mesh.zone_node_slice(z) {
                node_zones[fill[n as usize]] = z;
                fill[n as usize] += 1;
            }
        }
        Splitter {
            mesh,
            part,
            zones_of,
            node_off,
            node_zones,
        }
    }

    pub fn info(&self) -> PartsInfo {
        let (lo, hi) = self.mesh.bounds();
        PartsInfo {
            ranks: self.zones_of.len(),
            zones: self.mesh.zone_count() as u64,
            gridpoints: self.mesh.nodes.len() as u64,
            bounds: [lo, hi],
            groups: self.mesh.group_names.clone(),
            sets: self.mesh.node_sets.keys().cloned().collect(),
        }
    }

    pub fn part(&self, rank: usize) -> Part {
        let mesh = self.mesh;
        let size = self.zones_of.len();
        let zones = &self.zones_of[rank];
        let (lo, hi) = mesh.bounds();
        let mut p = Part {
            rank,
            size,
            global_zones: mesh.zone_count() as u64,
            global_nodes: mesh.nodes.len() as u64,
            bounds: (lo, hi),
            group_names: mesh.group_names.clone(),
            ..Default::default()
        };
        let mut nodes: Vec<u64> = zones
            .iter()
            .flat_map(|&z| mesh.zone_node_slice(z).iter().copied())
            .collect();
        nodes.sort_unstable();
        nodes.dedup();
        let local = |g: u64| nodes.binary_search(&g).unwrap() as i32;
        for &z in zones {
            p.zone_gid.push(z as u64);
            p.ztype.push(mesh.zone_type[z] as i32);
            p.znodes.extend(mesh.zone_nodes[z].map(local));
            p.zone_group.push(mesh.zone_group[z]);
        }
        let mut ghosts = Vec::new();
        let mut shared: Vec<(usize, u64)> = Vec::new();
        for &g in &nodes {
            let around = &self.node_zones[self.node_off[g as usize]..self.node_off[g as usize + 1]];
            let mut owner = rank;
            for &z in around {
                let q = self.part[z] as usize;
                if q != rank {
                    ghosts.push(z);
                    shared.push((q, g));
                    owner = owner.min(q);
                }
            }
            p.owned.push((owner == rank) as i32);
            p.pos.extend(mesh.nodes[g as usize]);
        }
        ghosts.sort_unstable();
        ghosts.dedup();
        for z in ghosts {
            p.ghost_type.push(mesh.zone_type[z]);
            p.ghost_nodes.push(mesh.zone_nodes[z]);
            p.ghost_centroid.push(mesh.centroid(z));
            p.ghost_group.push(mesh.zone_group[z]);
            p.ghost_gid.push(z as u64);
            p.ghost_rank.push(self.part[z]);
            p.ghost_pos.push(mesh.zone_nodes[z].map(|g| mesh.nodes[g as usize]));
        }
        shared.sort_unstable();
        shared.dedup();
        for (q, g) in shared {
            if p.neighbors.last().map(|nb| nb.rank) != Some(q) {
                p.neighbors.push(Neighbor {
                    rank: q,
                    nodes: Vec::new(),
                });
            }
            p.neighbors.last_mut().unwrap().nodes.push(local(g));
        }
        for (name, ids) in &mesh.node_sets {
            let mut l: Vec<u32> = ids
                .iter()
                .filter_map(|&g| nodes.binary_search(&g).ok().map(|i| i as u32))
                .collect();
            l.sort_unstable();
            p.node_sets.insert(name.clone(), l);
        }
        p.node_gid = nodes;
        p.finish();
        p
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_parts(parts: &[Part], zones: usize, nodes: usize) {
        let owned: i32 = parts.iter().map(|s| s.owned.iter().sum::<i32>()).sum();
        assert_eq!(owned as usize, nodes, "every grid point has one owner");
        let mut all: Vec<u64> = parts.iter().flat_map(|p| p.zone_gid.iter().copied()).collect();
        all.sort_unstable();
        assert_eq!(all, (0..zones as u64).collect::<Vec<_>>(), "zones are split");
        // Shared lists are symmetric.
        for s in parts {
            for nb in &s.neighbors {
                let other = parts[nb.rank]
                    .neighbors
                    .iter()
                    .find(|o| o.rank == s.rank)
                    .unwrap();
                let a: Vec<u64> = nb.nodes.iter().map(|&l| s.node_gid[l as usize]).collect();
                let b: Vec<u64> = other
                    .nodes
                    .iter()
                    .map(|&l| parts[nb.rank].node_gid[l as usize])
                    .collect();
                assert_eq!(a, b);
            }
        }
    }

    #[test]
    fn rcb_balances_and_covers() {
        let m = Mesh::brick([0.0; 3], [4.0, 2.0, 1.0], [8, 4, 2]);
        let part = rcb(&m, 4);
        let mut counts = [0usize; 4];
        for &p in &part {
            counts[p as usize] += 1;
        }
        assert_eq!(counts, [16, 16, 16, 16]);
        let sp = Splitter::new(&m, 4);
        let parts: Vec<Part> = (0..4).map(|r| sp.part(r)).collect();
        check_parts(&parts, m.zone_count(), m.nodes.len());
    }

    #[test]
    fn brick_parts_match_the_split_mesh() {
        let (origin, size, n) = ([1.0, -2.0, 0.5], [4.0, 2.0, 3.0], [7, 3, 5]);
        let m = Mesh::brick(origin, size, n);
        for ranks in [1, 2, 3, 5, 8, 200] {
            let parts: Vec<Part> = (0..ranks).map(|r| Part::brick(origin, size, n, r, ranks)).collect();
            check_parts(&parts, m.zone_count(), m.nodes.len());
            for p in &parts {
                for lz in 0..p.zone_count() {
                    let g = p.zone_gid[lz] as usize;
                    let ids: Vec<u64> = p.zone_nodes(lz).iter().map(|&l| p.node_gid[l as usize]).collect();
                    assert_eq!(ids, m.zone_node_slice(g), "zone {g} nodes");
                    assert_eq!(p.centroid(lz), m.centroid(g));
                }
                for (i, gn) in p.ghost_nodes.iter().enumerate() {
                    let g = gn[0];
                    let z = (0..m.zone_count()).find(|&z| m.zone_nodes[z] == *gn).unwrap();
                    assert!(!p.zone_gid.contains(&(z as u64)), "ghost {g} is not local");
                    assert_eq!(p.ghost_centroid[i], m.centroid(z));
                }
                for n in 0..p.node_count() {
                    assert_eq!(p.point(n), m.nodes[p.node_gid[n] as usize]);
                }
            }
        }
    }
}
