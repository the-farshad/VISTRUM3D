//! Meshes drawn as a cross-section and extruded (`[mesh] type =
//! "extrusion"`): quadrilateral blocks of zones between points of the x-z
//! plane, with straight or circular sides, extruded along y.
//!
//! Each side of a block is split into its zones (with a size ratio between
//! consecutive zones); blocks that share a side share its grid points, so
//! they must split it alike. The inside of a block follows its four sides
//! (transfinite interpolation).

use std::collections::HashMap;

use anyhow::{Result, ensure};

use crate::mesh::{Mesh, ZoneType};
use crate::model::{Extrude, SketchArc, SketchBlock};

/// Parameters 0..1 of the n + 1 points splitting a side into n zones whose
/// sizes grow by `ratio` from the start.
fn split(n: usize, ratio: f64) -> Vec<f64> {
    let sizes: Vec<f64> = (0..n).map(|i| ratio.powi(i as i32)).collect();
    let total: f64 = sizes.iter().sum();
    let mut t = vec![0.0; n + 1];
    for i in 0..n {
        t[i + 1] = t[i] + sizes[i] / total;
    }
    t[n] = 1.0;
    t
}

/// The grid points of a side, with the zones and ratio that made them and
/// the block.
type SideSplit = (Vec<[f64; 2]>, usize, f64, usize);

/// A side between two points: straight, or an arc around a center.
struct Side {
    a: [f64; 2],
    b: [f64; 2],
    center: Option<[f64; 2]>,
}

impl Side {
    fn at(&self, t: f64) -> [f64; 2] {
        match self.center {
            None => [self.a[0] + t * (self.b[0] - self.a[0]), self.a[1] + t * (self.b[1] - self.a[1])],
            Some(c) => {
                let (ra, rb) = ((self.a[0] - c[0]).hypot(self.a[1] - c[1]), (self.b[0] - c[0]).hypot(self.b[1] - c[1]));
                let (ta, tb) = ((self.a[1] - c[1]).atan2(self.a[0] - c[0]), (self.b[1] - c[1]).atan2(self.b[0] - c[0]));
                let mut d = tb - ta;
                if d > std::f64::consts::PI {
                    d -= 2.0 * std::f64::consts::PI;
                } else if d <= -std::f64::consts::PI {
                    d += 2.0 * std::f64::consts::PI;
                }
                let (r, th) = (ra + t * (rb - ra), ta + t * d);
                [c[0] + r * th.cos(), c[1] + r * th.sin()]
            }
        }
    }
}

/// The mesh of a cross-section of `points` [x, z] and `blocks`, with the
/// sides in `arcs` circular, extruded along y.
pub fn extrusion(points: &[[f64; 2]], blocks: &[SketchBlock], arcs: &[SketchArc], extrude: &Extrude) -> Result<Mesh> {
    ensure!(!blocks.is_empty(), "the extrusion has no blocks");
    ensure!(extrude.zones > 0 && extrude.y[1] > extrude.y[0], "extrude needs zones > 0 and y = [from, to] with to > from");
    ensure!(extrude.ratio > 0.0, "extrude ratio must be positive");
    let np = points.len();
    let mut centers: HashMap<(usize, usize), [f64; 2]> = HashMap::new();
    for (k, a) in arcs.iter().enumerate() {
        let [p, q] = a.points;
        ensure!(p < np && q < np && p != q, "arc {}: points must be two different points of the sketch", k + 1);
        let (rp, rq) = ((points[p][0] - a.center[0]).hypot(points[p][1] - a.center[1]), (points[q][0] - a.center[0]).hypot(points[q][1] - a.center[1]));
        ensure!(rp > 0.0 && (rp - rq).abs() <= 1e-6 * rp, "arc {}: the center must be as far from both points", k + 1);
        centers.insert((p.min(q), p.max(q)), a.center);
    }
    // The points of each side, from its lower to its higher point index,
    // with the zones and ratio that made them (and the block).
    let mut sides: HashMap<(usize, usize), SideSplit> = HashMap::new();
    let mut nodes: Vec<[f64; 2]> = points.to_vec();
    for (bi, b) in blocks.iter().enumerate() {
        let c = b.corners;
        ensure!(c.iter().all(|&p| p < np), "block {}: corners must be points of the sketch", bi + 1);
        ensure!((0..4).all(|i| (i + 1..4).all(|j| c[i] != c[j])), "block {}: corners must differ", bi + 1);
        ensure!(b.zones.iter().all(|&n| n > 0) && b.ratio.iter().all(|&r| r > 0.0), "block {}: zones and ratio must be positive", bi + 1);
        // Sides 0 (c0 to c1) and 2 (c3 to c2) along u, 1 (c1 to c2) and 3
        // (c0 to c3) along v.
        let ends = [(c[0], c[1], 0), (c[1], c[2], 1), (c[3], c[2], 0), (c[0], c[3], 1)];
        for &(p, q, dir) in &ends {
            let (n, r) = (b.zones[dir], b.ratio[dir]);
            let key = (p.min(q), p.max(q));
            // The ratio from the lower point index.
            let r_low = if p < q { r } else { 1.0 / r };
            let entry = sides.entry(key).or_insert_with(|| {
                let side = Side { a: points[key.0], b: points[key.1], center: centers.get(&key).copied() };
                let pts: Vec<[f64; 2]> = split(n, r_low).iter().map(|&t| side.at(t)).collect();
                (pts, n, r_low, bi)
            });
            ensure!(
                entry.1 == n && (entry.2 / r_low - 1.0).abs() < 1e-12,
                "blocks {} and {} share the side between points {} and {} but split it differently (zones and ratio along it must match)",
                entry.3 + 1,
                bi + 1,
                key.0,
                key.1
            );
        }
    }
    // Grid points inside the sides: once per side.
    let mut side_ids: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    let mut keys: Vec<&(usize, usize)> = sides.keys().collect();
    keys.sort_unstable();
    for key in keys {
        let pts = &sides[key].0;
        let mut ids = vec![key.0];
        for p in &pts[1..pts.len() - 1] {
            ids.push(nodes.len());
            nodes.push(*p);
        }
        ids.push(key.1);
        side_ids.insert(*key, ids);
    }
    let side_points = |p: usize, q: usize| -> Vec<usize> {
        let mut ids = side_ids[&(p.min(q), p.max(q))].clone();
        if p > q {
            ids.reverse();
        }
        ids
    };
    // Each block's grid: (nu + 1) x (nv + 1) grid points.
    let mut cells: Vec<(usize, Vec<usize>, usize, usize)> = Vec::new();
    for (bi, b) in blocks.iter().enumerate() {
        let c = b.corners;
        let [nu, nv] = b.zones;
        let (bottom, right, top, left) = (side_points(c[0], c[1]), side_points(c[1], c[2]), side_points(c[3], c[2]), side_points(c[0], c[3]));
        let param = |ids: &[usize]| -> Vec<f64> {
            let mut s = vec![0.0];
            for w in ids.windows(2) {
                let (a, b) = (nodes[w[0]], nodes[w[1]]);
                s.push(s.last().unwrap() + (b[0] - a[0]).hypot(b[1] - a[1]));
            }
            let l = *s.last().unwrap();
            s.iter().map(|v| v / l).collect()
        };
        let (pb, pt, pl, pr) = (param(&bottom), param(&top), param(&left), param(&right));
        let cp = c.map(|k| nodes[k]);
        let corner = |k: usize| cp[k];
        let mut ids = vec![usize::MAX; (nu + 1) * (nv + 1)];
        for j in 0..=nv {
            for i in 0..=nu {
                let id = if j == 0 {
                    bottom[i]
                } else if j == nv {
                    top[i]
                } else if i == 0 {
                    left[j]
                } else if i == nu {
                    right[j]
                } else {
                    let (u, v) = (0.5 * (pb[i] + pt[i]), 0.5 * (pl[j] + pr[j]));
                    let (bp, tp, lp, rp) = (nodes[bottom[i]], nodes[top[i]], nodes[left[j]], nodes[right[j]]);
                    let x = [0, 1].map(|a| {
                        (1.0 - v) * bp[a] + v * tp[a] + (1.0 - u) * lp[a] + u * rp[a]
                            - ((1.0 - u) * (1.0 - v) * corner(0)[a] + u * (1.0 - v) * corner(1)[a] + u * v * corner(2)[a] + (1.0 - u) * v * corner(3)[a])
                    });
                    nodes.push(x);
                    nodes.len() - 1
                };
                ids[i + (nu + 1) * j] = id;
            }
        }
        // Counterclockwise in (z, x), so that the extrusion along y makes
        // hexahedra of positive volume.
        let area: f64 = (0..4)
            .map(|k| {
                let (p, q) = (corner(k), corner((k + 1) % 4));
                p[0] * q[1] - q[0] * p[1]
            })
            .sum();
        ensure!(area != 0.0, "block {} has no area", bi + 1);
        cells.push((bi, ids, nu, nv));
    }
    // Extrude.
    let ys: Vec<f64> = split(extrude.zones, extrude.ratio).iter().map(|&t| extrude.y[0] + t * (extrude.y[1] - extrude.y[0])).collect();
    // Only the grid points of blocks (points of the sketch that no block
    // uses are left out).
    let mut index = vec![usize::MAX; nodes.len()];
    let mut kept = Vec::new();
    for (_, ids, _, _) in &cells {
        for &n in ids {
            if index[n] == usize::MAX {
                index[n] = kept.len();
                kept.push(n);
            }
        }
    }
    let n2 = kept.len();
    let mut m = Mesh::default();
    for &y in &ys {
        for &n in &kept {
            m.nodes.push([nodes[n][0], y, nodes[n][1]]);
        }
    }
    for (bi, ids, nu, nv) in cells {
        let b = &blocks[bi];
        let g = m.group_index(b.group.as_deref().unwrap_or("default"));
        let c = b.corners;
        let area: f64 = (0..4).map(|k| nodes[c[k]][0] * nodes[c[(k + 1) % 4]][1] - nodes[c[(k + 1) % 4]][0] * nodes[c[k]][1]).sum();
        for k in 0..extrude.zones {
            for j in 0..nv {
                for i in 0..nu {
                    let q = |i: usize, j: usize| ids[i + (nu + 1) * j];
                    let mut f = [q(i, j), q(i + 1, j), q(i + 1, j + 1), q(i, j + 1)];
                    if area > 0.0 {
                        f = [f[0], f[3], f[2], f[1]];
                    }
                    let at = |n: usize, l: usize| (l * n2 + index[n]) as u64;
                    let hex = [at(f[0], k), at(f[1], k), at(f[2], k), at(f[3], k), at(f[0], k + 1), at(f[1], k + 1), at(f[2], k + 1), at(f[3], k + 1)];
                    m.push_zone(ZoneType::Hex, &hex, g);
                }
            }
        }
    }
    m.validate()?;
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(corners: [usize; 4], zones: [usize; 2]) -> SketchBlock {
        SketchBlock { corners, zones, ratio: [1.0, 1.0], group: None }
    }

    const EXTRUDE: Extrude = Extrude { y: [0.0, 2.0], zones: 2, ratio: 1.0 };

    /// Signed volume of a hexahedron's corner at grid point 0.
    fn corner_volume(m: &Mesh, z: usize) -> f64 {
        let p = |k: usize| m.nodes[m.zone_nodes[z][k] as usize];
        let d = |k: usize| [0, 1, 2].map(|a| p(k)[a] - p(0)[a]);
        let (a, b, c) = (d(1), d(3), d(4));
        a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])
    }

    #[test]
    fn blocks_share_the_grid_points_of_their_common_side() {
        // Two squares side by side, one drawn clockwise (and a point that no
        // block uses, which is left out).
        let pts = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0], [5.0, 5.0]];
        let m = extrusion(&pts, &[block([0, 1, 4, 3], [2, 3]), block([1, 4, 5, 2], [3, 2])], &[], &EXTRUDE).unwrap();
        assert_eq!(m.zone_count(), 2 * 6 * 2);
        assert_eq!(m.nodes.len(), 5 * 4 * 3);
        assert!((0..m.zone_count()).all(|z| corner_volume(&m, z) > 0.0));
        // A shared side split differently is refused.
        let e = extrusion(&pts, &[block([0, 1, 4, 3], [2, 3]), block([1, 2, 5, 4], [2, 2])], &[], &EXTRUDE).unwrap_err();
        assert!(e.to_string().contains("split it differently"), "{e}");
    }

    #[test]
    fn arcs_put_their_grid_points_on_the_circle() {
        // A quarter ring between radii 1 and 2.
        let pts = [[1.0, 0.0], [2.0, 0.0], [0.0, 2.0], [0.0, 1.0]];
        let arcs = [SketchArc { points: [1, 2], center: [0.0, 0.0] }, SketchArc { points: [0, 3], center: [0.0, 0.0] }];
        let m = extrusion(&pts, &[SketchBlock { corners: [0, 1, 2, 3], zones: [4, 8], ratio: [1.2, 1.0], group: Some("ring".into()) }], &arcs, &EXTRUDE).unwrap();
        let r: Vec<f64> = m.nodes.iter().map(|p| p[0].hypot(p[2])).collect();
        assert_eq!(r.iter().filter(|&&r| (r - 1.0).abs() < 1e-12).count(), 9 * 3);
        assert_eq!(r.iter().filter(|&&r| (r - 2.0).abs() < 1e-12).count(), 9 * 3);
        assert!((0..m.zone_count()).all(|z| corner_volume(&m, z) > 0.0));
        assert_eq!(m.group_names, ["ring"]);
        // Radial zone sizes grow by 1.2.
        let mut radii: Vec<f64> = r.iter().copied().filter(|r| (r - 1.0).abs() > 1e-9).collect();
        radii.sort_by(f64::total_cmp);
        radii.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
        let sizes: Vec<f64> = std::iter::once(radii[0] - 1.0).chain(radii.windows(2).map(|w| w[1] - w[0])).collect();
        assert!(sizes.windows(2).all(|w| (w[1] / w[0] - 1.2).abs() < 1e-9), "{sizes:?}");
    }
}
