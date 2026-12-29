//! Contact that follows large sliding along interfaces (`sliding =
//! "large"`): the grid points of the first group's faces (the contact
//! points) meet the faces of the second group (the targets) wherever the
//! two sides have moved, and a contact point that slides off the targets
//! is free. Every rank holds the contact grid points of the whole model and
//! computes the contacts alike from their gathered velocities (as for the
//! structures), so results do not depend on the number of ranks.
//!
//! The normal stress follows the gap between a contact point and the
//! nearest target face (absolute, opening positive); the shear stress
//! follows the relative sliding increments, limited by Coulomb friction,
//! as for the springs of small sliding (`interface_pair` in the kernels).

use std::collections::{BTreeMap, HashMap, HashSet};

use anyhow::Result;

use crate::comm::Comm;
use crate::device::{IP_STRIDE, IV_NORMAL, IV_SHEAR, IV_SLIP, IV_STATE, IV_STRIDE, ST_SHEAR_NOW, ST_SHEAR_PAST, ST_TENSION_NOW, ST_TENSION_PAST};
use crate::model::{InterfaceSpec, Selector};
use crate::partition::Part;

const IV_OPEN: usize = 0;
const IV_DILATION: usize = 1;
/// Per contact grid point: its position, then its contact state (IV_* as
/// for the pairs of small sliding).
pub const CV_STRIDE: usize = 3 + IV_STRIDE;
/// State bit of the contact points (not written): evaluated since its
/// interface became active. A point that did not touch the targets then
/// has no bond (it never carries tension).
const CS_SEEN: i32 = 1 << 12;

/// Target faces in search cells (by cell index).
type Cells = HashMap<[i64; 3], Vec<u32>>;
/// A contact point's nearest target: face, distance, nearest point, weights
/// of the face's corners there, and the face's unit normal.
type Nearest = (u32, f64, [f64; 3], [f64; 4], [f64; 3]);

/// A face of a contact surface.
#[derive(Clone, Debug)]
pub struct CFace {
    /// Interface (index in the model).
    pub iface: u32,
    /// 1: of the first group (its corners are contact points); 2: of the
    /// second (a target).
    pub side: u8,
    /// Global index of its zone.
    pub zone_gid: u64,
    /// Its corners (contact grid points), in the zone's face order.
    pub corners: Vec<u32>,
    /// +1 or -1: the outward normal is `sign` times the normal by the order
    /// of the corners.
    pub sign: f64,
}

/// A contact point of a stage: grid point, interface and the first-side
/// faces around it.
#[derive(Clone, Debug)]
pub struct CPoint {
    pub point: u32,
    pub iface: u32,
    pub faces: Vec<u32>,
    pub area: f64,
}

#[derive(Clone, Debug, Default)]
pub struct Contacts {
    /// Interfaces with large sliding (indices in the model).
    pub large: Vec<usize>,
    /// The contact grid points of the whole model (by global index), their
    /// local grid point on this rank (-1: none) and whether this rank owns
    /// them.
    pub gid: Vec<u64>,
    pub local: Vec<i32>,
    pub owned: Vec<bool>,
    /// CV_STRIDE values per contact grid point.
    pub state: Vec<f64>,
    /// The faces and contact points of the current stage.
    pub faces: Vec<CFace>,
    pub points: Vec<CPoint>,
    /// IP_STRIDE properties per interface of the model.
    pub props: Vec<[f64; IP_STRIDE]>,
    /// Per interface: the size of the search cells (the mean width of its
    /// target faces).
    cell: Vec<f64>,
    /// Velocity and pore pressure of every contact grid point (4 each) from
    /// the last gather.
    host: Vec<f64>,
    /// The device's list of this rank's contact grid points: contact grid
    /// point of each entry.
    pub listed: Vec<u32>,
    /// The host data are not those of the current state.
    pub stale: bool,
    water: bool,
}

/// Concatenate the rows (`stride` values each) of all ranks, in rank order
/// (each slot is summed from one rank only, so the values are exact).
fn all_rows(comm: &dyn Comm, rows: &[f64], stride: usize) -> Vec<f64> {
    let (rank, size) = (comm.rank(), comm.size());
    let mut counts = vec![0.0; size];
    counts[rank] = (rows.len() / stride) as f64;
    comm.sum(&mut counts);
    let start: usize = counts[..rank].iter().map(|&c| c as usize).sum();
    let total: usize = counts.iter().map(|&c| c as usize).sum();
    let mut all = vec![0.0; total * stride];
    all[start * stride..start * stride + rows.len()].copy_from_slice(rows);
    comm.sum(&mut all);
    all
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

/// Area vector of a face by the order of its corners (a quadrilateral's by
/// its diagonals).
fn area_vector(p: &[[f64; 3]]) -> [f64; 3] {
    let c = if p.len() == 4 { cross(sub(p[2], p[0]), sub(p[3], p[1])) } else { cross(sub(p[1], p[0]), sub(p[2], p[0])) };
    c.map(|v| 0.5 * v)
}

/// The point of triangle (a, b, c) nearest to p, and its barycentric
/// coordinates.
fn nearest_on_triangle(p: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let (ab, ac, ap) = (sub(b, a), sub(c, a), sub(p, a));
    let (d1, d2) = (dot(ab, ap), dot(ac, ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0]);
    }
    let bp = sub(p, b);
    let (d3, d4) = (dot(ab, bp), dot(ac, bp));
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return ([0, 1, 2].map(|k| a[k] + v * ab[k]), [1.0 - v, v, 0.0]);
    }
    let cp = sub(p, c);
    let (d5, d6) = (dot(ab, cp), dot(ac, cp));
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return ([0, 1, 2].map(|k| a[k] + w * ac[k]), [1.0 - w, 0.0, w]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return ([0, 1, 2].map(|k| b[k] + w * (c[k] - b[k])), [0.0, 1.0 - w, w]);
    }
    let denom = 1.0 / (va + vb + vc);
    let (v, w) = (vb * denom, vc * denom);
    ([0, 1, 2].map(|k| a[k] + ab[k] * v + ac[k] * w), [1.0 - v - w, v, w])
}

/// The point of a face nearest to p (a quadrilateral as four triangles
/// around its center), its distance and the weights of the corners there.
fn nearest_on_face(p: [f64; 3], c: &[[f64; 3]]) -> ([f64; 3], f64, [f64; 4]) {
    if c.len() == 3 {
        let (q, l) = nearest_on_triangle(p, c[0], c[1], c[2]);
        return (q, norm(sub(p, q)), [l[0], l[1], l[2], 0.0]);
    }
    let m = [0, 1, 2].map(|k| 0.25 * (c[0][k] + c[1][k] + c[2][k] + c[3][k]));
    let mut best = ([0.0; 3], f64::INFINITY, [0.0; 4]);
    for k in 0..4 {
        let (q, l) = nearest_on_triangle(p, c[k], c[(k + 1) % 4], m);
        let d = norm(sub(p, q));
        if d < best.1 {
            let mut w = [0.25 * l[2]; 4];
            w[k] += l[0];
            w[(k + 1) % 4] += l[1];
            best = (q, d, w);
        }
    }
    best
}

/// Gershgorin row sums of a spring of area `a` and normal `n` (normal and
/// shear stiffness kn, ks) per unit of the force it adds.
fn spring_rows(a: f64, n: [f64; 3], kn: f64, ks: f64) -> [f64; 3] {
    [0, 1, 2].map(|i| (0..3).map(|j| (a * (kn * n[i] * n[j] + ks * (if i == j { 1.0 } else { 0.0 } - n[i] * n[j]))).abs()).sum())
}

impl Contacts {
    /// The contact grid points of the interfaces with large sliding: those
    /// in the interface's range that touch zones of its groups, or (without
    /// a range) those on the faces between the groups.
    pub fn new(specs: &[InterfaceSpec], part: &Part, sel: &Selector, comm: &dyn Comm) -> Result<Contacts> {
        let large: Vec<usize> = (0..specs.len()).filter(|&i| specs[i].large()).collect();
        let mut c = Contacts {
            large: large.clone(),
            ..Default::default()
        };
        if large.is_empty() {
            return Ok(c);
        }
        let (nl, nn) = (part.zone_count(), part.node_count());
        let mut mark = vec![false; nn];
        for &si in &large {
            let spec = &specs[si];
            match &spec.range {
                Some(r) => {
                    let groups = groups_of(part, spec)?;
                    let mut touch = vec![false; nn];
                    for z in 0..nl {
                        if groups.contains(&part.zone_group[z]) {
                            for &n in part.zone_nodes(z) {
                                touch[n as usize] = true;
                            }
                        }
                    }
                    for g in 0..part.ghost_type.len() {
                        if groups.contains(&part.ghost_group[g]) {
                            for &id in &part.ghost_nodes[g][..part.ghost_type[g].node_count()] {
                                if let Some(n) = part.local_node(id) {
                                    touch[n] = true;
                                }
                            }
                        }
                    }
                    for n in 0..nn {
                        mark[n] |= touch[n] && sel.geometric(r, part.point(n));
                    }
                }
                None => {
                    for f in part.iface.iter().filter(|f| f.iface as usize == si) {
                        for (i, &corner) in f.corners.iter().enumerate() {
                            let z = f.zones[0];
                            let n = if z >= 0 {
                                Some(part.znodes[8 * z as usize + corner as usize] as usize)
                            } else {
                                part.local_node(part.ghost_nodes[(-z - 1) as usize][corner as usize])
                            };
                            if let Some(n) = n {
                                mark[n] = true;
                            }
                            if f.pair[i] >= 0 {
                                for &m in &part.ipairs[f.pair[i] as usize].nodes {
                                    mark[m as usize] = true;
                                }
                            }
                        }
                    }
                }
            }
        }
        let mut rows = Vec::new();
        for (n, &m) in mark.iter().enumerate() {
            if m && part.owned[n] == 1 {
                rows.push(part.node_gid[n] as f64);
                rows.extend(part.point(n));
            }
        }
        let all = all_rows(comm, &rows, 4);
        let mut pts: Vec<(u64, [f64; 3])> = all.chunks(4).map(|r| (r[0] as u64, [r[1], r[2], r[3]])).collect();
        pts.sort_unstable_by_key(|p| p.0);
        c.gid = pts.iter().map(|p| p.0).collect();
        c.local = c.gid.iter().map(|&g| part.local_node(g).map_or(-1, |n| n as i32)).collect();
        c.owned = c.local.iter().map(|&n| n >= 0 && part.owned[n as usize] == 1).collect();
        c.state = vec![0.0; CV_STRIDE * pts.len()];
        for (i, p) in pts.iter().enumerate() {
            c.state[CV_STRIDE * i..CV_STRIDE * i + 3].copy_from_slice(&p.1);
        }
        c.listed = (0..pts.len() as u32).filter(|&i| c.local[i as usize] >= 0).collect();
        c.stale = true;
        Ok(c)
    }

    /// Contacts in the current stage.
    pub fn active(&self) -> bool {
        !self.points.is_empty()
    }

    /// The device's list of this rank's contact grid points.
    pub fn device_nodes(&self) -> Vec<i32> {
        self.listed.iter().map(|&i| self.local[i as usize]).collect()
    }

    /// The state of another run (empty: keep this one).
    pub fn load(&mut self, state: &[f64]) {
        if state.len() == self.state.len() && !state.is_empty() {
            self.state.copy_from_slice(state);
            self.stale = true;
        }
    }

    /// The faces and contact points of a stage: faces of the non-null
    /// zones of each interface's groups on the boundary of the grid (or
    /// separated from the other side) whose corners are contact grid points
    /// and, without a range, on the faces between the groups.
    #[allow(clippy::too_many_arguments)]
    pub fn set_stage(
        &mut self,
        specs: &[InterfaceSpec],
        part: &Part,
        zmat: &[i32],
        ghost_zmat: &[i32],
        water: bool,
        comm: &dyn Comm,
    ) -> Result<()> {
        self.faces.clear();
        self.points.clear();
        self.props = specs.iter().map(|s| s.properties()).collect();
        self.water = water;
        self.stale = true;
        if self.large.is_empty() {
            return Ok(());
        }
        let nl = part.zone_count();
        let point = |g: u64| self.gid.binary_search(&g).ok();
        // Faces of the non-null zones, by their grid points.
        let mut count: HashMap<Vec<u64>, u32> = HashMap::new();
        let key = |mut k: Vec<u64>| {
            k.sort_unstable();
            k
        };
        for (z, &mat) in zmat.iter().enumerate().take(nl) {
            if mat != 0 {
                let ids = &part.znodes[8 * z..];
                for f in part.zone_type(z).faces() {
                    *count.entry(key(f.iter().map(|&c| part.node_gid[ids[c] as usize]).collect())).or_default() += 1;
                }
            }
        }
        for (g, &mat) in ghost_zmat.iter().enumerate() {
            if mat != 0 {
                for f in part.ghost_type[g].faces() {
                    *count.entry(key(f.iter().map(|&c| part.ghost_nodes[g][c]).collect())).or_default() += 1;
                }
            }
        }
        let canonical = |k: &[u64]| key(k.iter().map(|&g| if part.split_base > 0 { g % part.split_base } else { g }).collect());
        let mut rows = Vec::new();
        for &si in &self.large {
            let spec = &specs[si];
            let groups = groups_of(part, spec)?;
            let between: HashSet<Vec<u64>> = if spec.range.is_none() {
                part.iface
                    .iter()
                    .filter(|f| f.iface as usize == si)
                    .map(|f| {
                        let z = f.zones[0];
                        let g: Vec<u64> = f
                            .corners
                            .iter()
                            .map(|&c| if z >= 0 { part.node_gid[part.znodes[8 * z as usize + c as usize] as usize] } else { part.ghost_nodes[(-z - 1) as usize][c as usize] })
                            .collect();
                        canonical(&g)
                    })
                    .collect()
            } else {
                HashSet::new()
            };
            for (z, &mat) in zmat.iter().enumerate().take(nl) {
                let Some(side) = groups.iter().position(|&g| g == part.zone_group[z]) else { continue };
                if mat == 0 {
                    continue;
                }
                let ids = &part.znodes[8 * z..];
                let centroid = part.centroid(z);
                for (fi, f) in part.zone_type(z).faces().iter().enumerate() {
                    let gids: Vec<u64> = f.iter().map(|&c| part.node_gid[ids[c] as usize]).collect();
                    if count.get(&key(gids.clone())) != Some(&1) || gids.iter().any(|&g| point(g).is_none()) {
                        continue;
                    }
                    if spec.range.is_none() && !between.contains(&canonical(&gids)) {
                        continue;
                    }
                    let p: Vec<[f64; 3]> = f.iter().map(|&c| part.point(ids[c] as usize)).collect();
                    let mid = [0, 1, 2].map(|k| p.iter().map(|q| q[k]).sum::<f64>() / p.len() as f64);
                    let sign = if dot(area_vector(&p), sub(mid, centroid)) < 0.0 { -1.0 } else { 1.0 };
                    rows.extend([si as f64, (side + 1) as f64, part.zone_gid[z] as f64, fi as f64, gids.len() as f64]);
                    for k in 0..4 {
                        rows.push(gids.get(k).map_or(0.0, |&g| g as f64));
                    }
                    rows.push(sign);
                }
            }
        }
        let all = all_rows(comm, &rows, 10);
        let mut recs: Vec<&[f64]> = all.chunks(10).collect();
        recs.sort_by(|a, b| a[..4].iter().zip(&b[..4]).map(|(x, y)| x.total_cmp(y)).find(|o| o.is_ne()).unwrap_or(std::cmp::Ordering::Equal));
        for r in recs {
            let nc = r[4] as usize;
            self.faces.push(CFace {
                iface: r[0] as u32,
                side: r[1] as u8,
                zone_gid: r[2] as u64,
                corners: r[5..5 + nc].iter().map(|&g| point(g as u64).unwrap() as u32).collect(),
                sign: r[9],
            });
        }
        // Contact points: the corners of the first sides' faces.
        let mut at: BTreeMap<(u32, u32), Vec<u32>> = BTreeMap::new();
        for (k, f) in self.faces.iter().enumerate() {
            if f.side == 1 {
                for &c in &f.corners {
                    at.entry((f.iface, c)).or_default().push(k as u32);
                }
            }
        }
        self.points = at.into_iter().map(|((iface, point), faces)| CPoint { point, iface, faces, area: 0.0 }).collect();
        self.cell = vec![0.0; specs.len()];
        let mut n = vec![0usize; specs.len()];
        for f in &self.faces {
            if f.side == 2 {
                let p = self.corners(f);
                let mid = [0, 1, 2].map(|k| p.iter().map(|q| q[k]).sum::<f64>() / p.len() as f64);
                let r = p.iter().map(|&q| norm(sub(q, mid))).fold(0.0, f64::max);
                self.cell[f.iface as usize] += 2.0 * r;
                n[f.iface as usize] += 1;
            }
        }
        for (c, &n) in self.cell.iter_mut().zip(&n) {
            *c = if n > 0 { *c / n as f64 } else { 0.0 };
        }
        self.update_areas();
        Ok(())
    }

    /// Current positions of a face's corners.
    fn corners(&self, f: &CFace) -> Vec<[f64; 3]> {
        f.corners.iter().map(|&c| self.position(c as usize)).collect()
    }

    fn position(&self, i: usize) -> [f64; 3] {
        let s = &self.state[CV_STRIDE * i..];
        [s[0], s[1], s[2]]
    }

    /// Outward area vector of a face at the current positions, and the
    /// share of each corner.
    fn face_areas(&self, f: &CFace) -> ([f64; 3], Vec<[f64; 3]>) {
        let p = self.corners(f);
        let a = area_vector(&p).map(|v| f.sign * v);
        let mid = [0, 1, 2].map(|k| p.iter().map(|q| q[k]).sum::<f64>() / p.len() as f64);
        let behind = [0, 1, 2].map(|k| mid[k] - a[k]);
        (a, crate::mesh::face_node_areas(&p, behind))
    }

    /// The contact points' areas at the current positions.
    pub fn update_areas(&mut self) {
        let mut areas = vec![0.0; self.points.len()];
        for (k, c) in self.points.iter().enumerate() {
            for &fi in &c.faces {
                let f = &self.faces[fi as usize];
                let (_, shares) = self.face_areas(f);
                let i = f.corners.iter().position(|&q| q == c.point).unwrap();
                areas[k] += norm(shares[i]);
            }
        }
        for (c, a) in self.points.iter_mut().zip(areas) {
            c.area = a;
        }
    }

    /// The device's gather (`listed` order) of this step: the velocities
    /// and pore pressures of every contact grid point from the ranks that
    /// own them; with `dt`, the points then move by their velocities.
    pub fn set_host(&mut self, gathered: &[f64], comm: &dyn Comm, dt: Option<f64>) {
        let mut host = vec![0.0; 4 * self.gid.len()];
        for (k, &i) in self.listed.iter().enumerate() {
            if self.owned[i as usize] {
                host[4 * i as usize..4 * i as usize + 4].copy_from_slice(&gathered[4 * k..4 * k + 4]);
            }
        }
        // +0.0 normalizes signed zeros (sums from other ranks).
        comm.sum(&mut host);
        if let Some(dt) = dt {
            for i in 0..self.gid.len() {
                for a in 0..3 {
                    self.state[CV_STRIDE * i + a] += host[4 * i + a] * dt;
                }
            }
        }
        self.host = host;
        self.stale = false;
    }

    /// Contact forces of this step (3 per listed grid point), updating the
    /// contact states with the sliding over `dt`.
    pub fn forces(&mut self, dt: f64) -> Vec<f64> {
        let np = self.gid.len();
        let mut force = vec![0.0; 3 * np];
        // Target faces of each interface in search cells (with the reach).
        let mut grids: HashMap<u32, (f64, Cells)> = HashMap::new();
        for (k, f) in self.faces.iter().enumerate() {
            if f.side != 2 {
                continue;
            }
            let h = self.cell[f.iface as usize];
            let g = &mut grids.entry(f.iface).or_insert_with(|| (h, HashMap::new())).1;
            let p = self.corners(f);
            let lo = [0, 1, 2].map(|a| p.iter().map(|q| q[a]).fold(f64::INFINITY, f64::min) - 0.5 * h);
            let hi = [0, 1, 2].map(|a| p.iter().map(|q| q[a]).fold(f64::NEG_INFINITY, f64::max) + 0.5 * h);
            let (a, b) = (lo.map(|v| (v / h).floor() as i64), hi.map(|v| (v / h).floor() as i64));
            for x in a[0]..=b[0] {
                for y in a[1]..=b[1] {
                    for z in a[2]..=b[2] {
                        g.entry([x, y, z]).or_default().push(k as u32);
                    }
                }
            }
        }
        for c in 0..self.points.len() {
            let cp = &self.points[c];
            let (i, si) = (cp.point as usize, cp.iface as usize);
            let x = self.position(i);
            let mut nrm = [0.0; 3];
            for &fi in &cp.faces {
                let a = self.face_areas(&self.faces[fi as usize]).0;
                for k in 0..3 {
                    nrm[k] += a[k];
                }
            }
            let len = norm(nrm);
            // The nearest target face that faces the point.
            let mut best: Option<Nearest> = None;
            if let Some((h, g)) = grids.get(&cp.iface)
                && len > 0.0
            {
                let cell = x.map(|v| (v / h).floor() as i64);
                if let Some(cands) = g.get(&cell) {
                    for &fi in cands {
                        let f = &self.faces[fi as usize];
                        if f.corners.contains(&cp.point) {
                            continue;
                        }
                        let a = self.face_areas(f).0;
                        let la = norm(a);
                        if la == 0.0 || dot(a, nrm) >= 0.0 {
                            continue;
                        }
                        let (q, d, w) = nearest_on_face(x, &self.corners(f));
                        if d <= 0.5 * h && best.is_none_or(|b| d < b.1 || (d == b.1 && fi < b.0)) {
                            best = Some((fi, d, q, w, a.map(|v| v / la)));
                        }
                    }
                }
            }
            let p = self.props[si];
            let (kn, ks, tanphi, coh, tanpsi, tension) = (p[0], p[1], p[2], p[3], p[4], p[5]);
            let s0 = CV_STRIDE * i + 3;
            let mut st = self.state[s0 + IV_STATE] as i32 & (ST_SHEAR_PAST | ST_TENSION_PAST | CS_SEEN);
            let Some((fi, _, q, w, n)) = best else {
                // Off the targets: free.
                let s = &mut self.state[s0..s0 + IV_STRIDE];
                if st & CS_SEEN == 0 {
                    st |= CS_SEEN | ST_TENSION_PAST;
                }
                s[IV_SHEAR..IV_SHEAR + 3].fill(0.0);
                s[IV_NORMAL] = 0.0;
                s[IV_STATE] = (st | ST_TENSION_NOW | ST_TENSION_PAST) as f64;
                continue;
            };
            let f = &self.faces[fi as usize];
            let gap = dot(sub(x, q), n);
            let vi = [0, 1, 2].map(|a| self.host[4 * i + a]);
            let mut vt = [0.0; 3];
            let mut pt = 0.0;
            for (k, &j) in f.corners.iter().enumerate() {
                for (a, v) in vt.iter_mut().enumerate() {
                    *v += w[k] * self.host[4 * j as usize + a];
                }
                pt += w[k] * self.host[4 * j as usize + 3];
            }
            let d = [0, 1, 2].map(|a| (vt[a] - vi[a]) * dt);
            let dn = dot(d, n);
            let s = &mut self.state[s0..s0 + IV_STRIDE];
            if st & CS_SEEN == 0 {
                st |= CS_SEEN;
                if gap > 1e-6 * self.cell[si] {
                    st |= ST_TENSION_PAST;
                }
            }
            // The previous shear stress turned into the target's plane.
            let old = [s[IV_SHEAR], s[IV_SHEAR + 1], s[IV_SHEAR + 2]];
            let along = dot(old, n);
            let mut tau = [0, 1, 2].map(|a| old[a] - along * n[a]);
            let (lo, lt) = (norm(old), norm(tau));
            if lt > 0.0 {
                tau = tau.map(|v| v * lo / lt);
            }
            for a in 0..3 {
                tau[a] += ks * (d[a] - dn * n[a]);
            }
            s[IV_OPEN] = gap;
            let mut sn = -kn * (gap - s[IV_DILATION]);
            let ten = if st & ST_TENSION_PAST != 0 { 0.0 } else { tension };
            if sn < -ten {
                sn = 0.0;
                tau = [0.0; 3];
                st |= ST_TENSION_NOW | ST_TENSION_PAST;
            } else {
                let pw = if self.water { 0.5 * (self.host[4 * i + 3] + pt) } else { 0.0 };
                let smax = (coh + tanphi * (sn - pw)).max(0.0);
                let t = norm(tau);
                if t > smax {
                    let slip = (t - smax) / ks;
                    tau = tau.map(|v| v * smax / t);
                    s[IV_SLIP] += slip;
                    s[IV_DILATION] += tanpsi * slip;
                    st |= ST_SHEAR_NOW | ST_SHEAR_PAST;
                }
            }
            s[IV_SHEAR..IV_SHEAR + 3].copy_from_slice(&tau);
            s[IV_NORMAL] = sn;
            s[IV_STATE] = st as f64;
            let fc = [0, 1, 2].map(|a| cp.area * (tau[a] + sn * n[a]));
            for a in 0..3 {
                force[3 * i + a] += fc[a];
            }
            for (k, &j) in f.corners.iter().enumerate() {
                for a in 0..3 {
                    force[3 * j as usize + a] -= w[k] * fc[a];
                }
            }
        }
        let mut out = Vec::with_capacity(3 * self.listed.len());
        for &i in &self.listed {
            out.extend_from_slice(&force[3 * i as usize..3 * i as usize + 3]);
        }
        out
    }

    /// Add the springs' stiffness times `factor` to the grid points' mass
    /// rows (local grid points, 3 per point): the contact points' own, and
    /// their targets' at twice their area (contact points may crowd onto
    /// them).
    pub fn rows(&self, factor: f64, rows: &mut [f64]) {
        let mut r = vec![0.0; 3 * self.gid.len()];
        for c in &self.points {
            let p = self.props[c.iface as usize];
            let mut nrm = [0.0; 3];
            for &fi in &c.faces {
                let a = self.face_areas(&self.faces[fi as usize]).0;
                for k in 0..3 {
                    nrm[k] += a[k];
                }
            }
            let l = norm(nrm);
            if l > 0.0 {
                let s = spring_rows(c.area, nrm.map(|v| v / l), p[0], p[1]);
                for a in 0..3 {
                    r[3 * c.point as usize + a] += 2.0 * s[a];
                }
            }
        }
        for f in self.faces.iter().filter(|f| f.side == 2) {
            let p = self.props[f.iface as usize];
            let (a, shares) = self.face_areas(f);
            let l = norm(a);
            if l == 0.0 {
                continue;
            }
            for (k, &j) in f.corners.iter().enumerate() {
                let s = spring_rows(norm(shares[k]), a.map(|v| v / l), p[0], p[1]);
                for b in 0..3 {
                    r[3 * j as usize + b] += 4.0 * s[b];
                }
            }
        }
        for (i, &n) in self.local.iter().enumerate() {
            if n >= 0 {
                for a in 0..3 {
                    rows[3 * n as usize + a] += factor * r[3 * i + a];
                }
            }
        }
    }

    /// Per interface of the model: contact points, those slipping and those
    /// open now.
    pub fn status(&self, interfaces: usize) -> Vec<[u64; 3]> {
        let mut c = vec![[0u64; 3]; interfaces];
        for p in &self.points {
            let st = self.state[CV_STRIDE * p.point as usize + 3 + IV_STATE] as i32;
            let e = &mut c[p.iface as usize];
            e[0] += 1;
            e[1] += (st & ST_SHEAR_NOW != 0) as u64;
            e[2] += (st & ST_TENSION_NOW != 0) as u64;
        }
        c
    }

    /// Normal and shear stress, slip and state of the contact points of the
    /// state `cvar` at this rank's grid points (into the arrays of all grid
    /// points).
    pub fn values(&self, cvar: &[f64], sn: &mut [f64], ss: &mut [f64], slip: &mut [f64], state: &mut [i32]) {
        if cvar.len() != self.state.len() {
            return;
        }
        for p in &self.points {
            let i = p.point as usize;
            let n = self.local[i];
            if n < 0 {
                continue;
            }
            let s = &cvar[CV_STRIDE * i + 3..CV_STRIDE * (i + 1)];
            let n = n as usize;
            sn[n] = s[IV_NORMAL];
            ss[n] = norm([s[IV_SHEAR], s[IV_SHEAR + 1], s[IV_SHEAR + 2]]);
            slip[n] = s[IV_SLIP];
            state[n] = s[IV_STATE] as i32 & !CS_SEEN;
        }
    }
}

/// Reset the contact states of `cvar` (keeping the positions) for a
/// factor-of-safety trial from the start of a stage (`elastic`: without
/// stresses).
pub fn reset(cvar: &mut [f64], elastic: bool) {
    if elastic {
        for s in cvar.chunks_mut(CV_STRIDE) {
            s[3..].fill(0.0);
        }
    }
}

/// The groups of an interface (first, second).
fn groups_of(part: &Part, spec: &InterfaceSpec) -> Result<[u32; 2]> {
    let [a, b] = spec.between.as_ref().ok_or_else(|| anyhow::anyhow!("large sliding needs `between`"))?;
    let id = |name: &str| {
        part.group_names
            .iter()
            .position(|g| g == name)
            .map(|i| i as u32)
            .ok_or_else(|| anyhow::anyhow!("interface \"{}\": no zone group \"{name}\"", spec.name))
    };
    Ok([id(a)?, id(b)?])
}
