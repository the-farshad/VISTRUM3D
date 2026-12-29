//! Structural elements: cables, beams and piles along polylines, linked to
//! the zones they lie in.
//!
//! Structures are small next to the grid, so every rank holds all of them
//! and computes them alike. Each link takes the motion of a point of its
//! zone (from the rank that owns the zone, summed over all ranks so that
//! every rank has it) and gives back a force, which every rank adds to its
//! own grid points of the zone in link order. Results therefore do not
//! depend on the number of ranks.
//!
//! Nodes have three translations and three rotations. Element forces and
//! coupling springs are incremental (from velocities times the time step),
//! so a structure installed in a deformed model starts without load. In
//! large strain the nodes carry their coordinates along and the element
//! axes turn with them; the end forces, kept in the element axes, turn too.

use crate::comm::Comm;
use crate::device::{self, LinkData, MAX_TETS};
use crate::model::StructureSpec;
use crate::partition::Part;
use std::collections::{BTreeMap, HashMap};

/// State per node: displacement and velocity (3 translations and 3
/// rotations each), coupling force per unit length along the axis (1) and
/// normal to it (3), and flags (SLIP_*).
pub const SN_STRIDE: usize = 17;
pub const SN_U: usize = 0;
pub const SN_V: usize = 6;
pub const SN_FS: usize = 12;
pub const SN_FN: usize = 13;
pub const SN_FLAGS: usize = 16;
/// State per element: end forces and moments in the element axes (12), and
/// flags (YIELD_*).
pub const SE_STRIDE: usize = 13;
pub const SE_FLAGS: usize = 12;
/// Node flags: the coupling slips now, slipped before.
pub const SLIP_NOW: i32 = 1;
pub const SLIP_PAST: i32 = 2;
/// Element flags: at the axial yield force (cables) or the plastic moment
/// (beams and piles) now, before.
pub const YIELD_NOW: i32 = 1;
pub const YIELD_PAST: i32 = 2;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Cable,
    Beam,
    Pile,
    Shell,
    Liner,
    Geogrid,
}

impl Kind {
    /// Elements on surfaces (triangles) instead of along lines.
    pub fn surface(self) -> bool {
        matches!(self, Kind::Shell | Kind::Liner | Kind::Geogrid)
    }

    /// Nodes that turn (bending): all but cables and geogrids.
    fn rotates(self) -> bool {
        !matches!(self, Kind::Cable | Kind::Geogrid)
    }
}

/// State per triangle: corner forces and moments in the element axes (18),
/// membrane forces and bending moments per unit width (6).
pub const ST_STRIDE: usize = 24;
pub const ST_RESULTANTS: usize = 18;

#[derive(Clone, Debug)]
pub struct Node {
    pub structure: usize,
    pub pos: [f64; 3],
    /// Length of the structure the node carries (half of each element at
    /// it), or on surfaces its area (a third of each triangle at it).
    pub length: f64,
    /// Unit tangent (mean direction of the elements at it), or on surfaces
    /// the unit normal (mean of the triangles').
    pub tangent: [f64; 3],
}

/// A triangle of a shell, liner or geogrid.
#[derive(Clone, Debug)]
pub struct Tri {
    pub structure: usize,
    pub nodes: [usize; 3],
    pub area: f64,
    /// Rows: the element axes x (along its first side), y, and z (its
    /// normal).
    pub axes: [[f64; 3]; 3],
    /// The x direction of the surface axes of the results (before
    /// projection on the triangle): the first side of its polygon, or the
    /// axis of its cylinder.
    pub dir: [f64; 3],
    /// Stiffness in the element axes (18 x 18), and the rows of its membrane
    /// forces and bending moments (6 x 18).
    k: Vec<[f64; 18]>,
    r: Vec<[f64; 18]>,
}

#[derive(Clone, Debug)]
pub struct Elem {
    pub structure: usize,
    pub nodes: [usize; 2],
    pub length: f64,
    /// Rows: the element axes x (along it), y and z.
    pub axes: [[f64; 3]; 3],
    /// The direction that gives the y axis (see `frame`).
    orient: [f64; 3],
    /// Stiffness in the element axes (12 x 12: force and moment at each end).
    k: Vec<[f64; 12]>,
}

/// Properties of a structure in the form the steps use.
#[derive(Clone, Debug)]
struct Props {
    kind: Kind,
    ea: f64,
    /// Axial yield forces (cables), plastic moment (beams and piles).
    yt: f64,
    yc: f64,
    mp: f64,
    /// Coupling springs along and normal to the axis: stiffness, cohesion,
    /// tan(friction) times perimeter (none: rigid).
    shear: Option<[f64; 3]>,
    normal: Option<[f64; 3]>,
    /// Mass per unit length and rotational inertia per unit length.
    rho_a: f64,
    rho_i: f64,
}

/// The links of one stage: for each node its link (-1: none), and the
/// device data.
#[derive(Clone, Debug, Default)]
pub struct Links {
    pub node_link: Vec<i32>,
    pub link_node: Vec<usize>,
    pub data: LinkData,
}

pub struct Structures {
    pub specs: Vec<StructureSpec>,
    props: Vec<Props>,
    pub installed: Vec<bool>,
    pub nodes: Vec<Node>,
    pub elems: Vec<Elem>,
    pub tris: Vec<Tri>,
    /// SN_STRIDE per node, SE_STRIDE per element, ST_STRIDE per triangle,
    /// then the coordinates of the nodes (3 each: those of `nodes`, until
    /// large strain moves them).
    pub state: Vec<f64>,
    /// Large strain: the nodes carry their coordinates along.
    pub large: bool,
    /// Nodes installed since the last links (see `place`).
    fresh: Vec<bool>,
    pub links: Links,
    /// Translational and rotational mass per node.
    mass: Vec<[f64; 2]>,
    /// Velocity (3) and confining stress (1) of each link's zone point, from
    /// the last gather.
    host: Vec<f64>,
    /// The host motion must be gathered before the next step.
    pub stale: bool,
    /// Per link of a surface node: the side of its zone along the node's
    /// normal (1 or -1; 0 for lines).
    side: Vec<f64>,
    /// Forces on the nodes from the last evaluation (6 per node), and the
    /// sum of the magnitudes of their parts.
    force: Vec<f64>,
    fmag: Vec<f64>,
    /// Unbalanced and applied force sums of the last update.
    pub sums: (f64, f64),
    /// Fixities (bits 0-2 translations, 3-5 rotations), prescribed
    /// translational velocities, and loads (force, moment) per node.
    fix: Vec<u8>,
    vfix: Vec<[f64; 3]>,
    load: Vec<[f64; 6]>,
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

/// Length and axes of an element from a to b: x along it, y the part of the
/// direction o normal to x, z = x cross y.
fn frame(a: [f64; 3], b: [f64; 3], o: [f64; 3]) -> (f64, [[f64; 3]; 3]) {
    let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let l = norm(d);
    let x_axis = d.map(|v| v / l);
    let along = dot(o, x_axis);
    let y = [0, 1, 2].map(|a| o[a] - along * x_axis[a]);
    let ny = norm(y);
    let y = y.map(|v| v / ny);
    let z = cross(x_axis, y);
    (l, [x_axis, y, z])
}

/// Unit tangents of the nodes: the mean direction of their elements (or,
/// where those point away from each other, the first one's axis).
fn set_tangents(nodes: &mut [Node], elems: &[Elem]) {
    for n in nodes.iter_mut() {
        n.tangent = [0.0; 3];
    }
    for e in elems {
        for &n in &e.nodes {
            for a in 0..3 {
                nodes[n].tangent[a] += e.axes[0][a];
            }
        }
    }
    for n in nodes.iter_mut() {
        let l = norm(n.tangent);
        if l > 1e-6 {
            n.tangent = n.tangent.map(|v| v / l);
        }
    }
    for e in elems {
        for &n in &e.nodes {
            if norm(nodes[n].tangent) < 0.5 {
                nodes[n].tangent = e.axes[0];
            }
        }
    }
}

fn kind_of(s: &StructureSpec) -> Kind {
    match s.kind.as_str() {
        "beam" => Kind::Beam,
        "pile" => Kind::Pile,
        "shell" => Kind::Shell,
        "liner" => Kind::Liner,
        "geogrid" => Kind::Geogrid,
        _ => Kind::Cable,
    }
}

/// Unit normals of the surface nodes: the mean of their triangles' normals
/// weighted by area.
fn set_normals(nodes: &mut [Node], tris: &[Tri]) {
    let mut sum = vec![[0.0; 3]; nodes.len()];
    for t in tris {
        for &n in &t.nodes {
            for (s, v) in sum[n].iter_mut().zip(t.axes[2]) {
                *s += t.area * v;
            }
        }
    }
    for (n, s) in nodes.iter_mut().zip(sum) {
        let l = norm(s);
        if l > 0.0 {
            n.tangent = s.map(|v| v / l);
        }
    }
}

/// The triangles of a structure's surfaces and cylinders (corners in the
/// order of their normal: that of the polygon's corners, outward on
/// cylinders). Points on a polygon's sides are alike from both ends, so
/// that polygons sharing a side share its nodes.
fn surface_triangles(s: &StructureSpec) -> Vec<([[f64; 3]; 3], [f64; 3])> {
    let n = s.segments;
    let lerp = |p: [f64; 3], q: [f64; 3], f: f64| [0, 1, 2].map(|a| p[a] + f * (q[a] - p[a]));
    let side = |p: [f64; 3], q: [f64; 3], k: usize| {
        if k == 0 {
            p
        } else if k == n {
            q
        } else if p.map(f64::to_bits) < q.map(f64::to_bits) {
            lerp(p, q, k as f64 / n as f64)
        } else {
            lerp(q, p, (n - k) as f64 / n as f64)
        }
    };
    let mut out = Vec::new();
    for poly in &s.surfaces {
        if let [a, b, c] = poly[..] {
            // P(i, j) = a + i/n (b - a) + j/n (c - a), i + j <= n.
            let p = |i: usize, j: usize| {
                if j == 0 {
                    side(a, b, i)
                } else if i == 0 {
                    side(a, c, j)
                } else if i + j == n {
                    side(b, c, j)
                } else {
                    let (u, v) = (i as f64 / n as f64, j as f64 / n as f64);
                    [0, 1, 2].map(|k| a[k] + u * (b[k] - a[k]) + v * (c[k] - a[k]))
                }
            };
            let dir = [0, 1, 2].map(|k| b[k] - a[k]);
            for j in 0..n {
                for i in 0..n - j {
                    out.push(([p(i, j), p(i + 1, j), p(i, j + 1)], dir));
                    if i + j + 1 < n {
                        out.push(([p(i + 1, j), p(i + 1, j + 1), p(i, j + 1)], dir));
                    }
                }
            }
        } else if let [a, b, c, d] = poly[..] {
            let p = |i: usize, j: usize| {
                if j == 0 {
                    side(a, b, i)
                } else if i == n {
                    side(b, c, j)
                } else if j == n {
                    side(d, c, i)
                } else if i == 0 {
                    side(a, d, j)
                } else {
                    let (u, v) = (i as f64 / n as f64, j as f64 / n as f64);
                    [0, 1, 2].map(|k| (1.0 - u) * (1.0 - v) * a[k] + u * (1.0 - v) * b[k] + u * v * c[k] + (1.0 - u) * v * d[k])
                }
            };
            let dir = [0, 1, 2].map(|k| b[k] - a[k]);
            for j in 0..n {
                for i in 0..n {
                    out.push(([p(i, j), p(i + 1, j), p(i + 1, j + 1)], dir));
                    out.push(([p(i, j), p(i + 1, j + 1), p(i, j + 1)], dir));
                }
            }
        }
    }
    for c in &s.cylinders {
        let d = [0, 1, 2].map(|k| c.b[k] - c.a[k]);
        let e = d.map(|v| v / norm(d));
        // u normal to the axis (from the global axis least along it), v = e x u.
        let g = (0..3).min_by(|&i, &j| e[i].abs().total_cmp(&e[j].abs())).unwrap();
        let mut w = [0.0; 3];
        w[g] = 1.0;
        let u = cross(cross(e, w), e);
        let u = u.map(|x| x / norm(u));
        let v = cross(e, u);
        let q = |k: usize, j: usize| {
            let (sn, cs) = (2.0 * std::f64::consts::PI * (k % c.around) as f64 / c.around as f64).sin_cos();
            let f = j as f64 / n as f64;
            [0, 1, 2].map(|x| c.a[x] + f * d[x] + c.radius * (cs * u[x] + sn * v[x]))
        };
        for j in 0..n {
            for k in 0..c.around {
                out.push(([q(k, j), q(k + 1, j), q(k + 1, j + 1)], e));
                out.push(([q(k, j), q(k + 1, j + 1), q(k, j + 1)], e));
            }
        }
    }
    out
}

/// Stiffness of a 3D frame element in its axes (Euler-Bernoulli bending).
fn frame_stiffness(ea: f64, gj: f64, eiy: f64, eiz: f64, l: f64) -> Vec<[f64; 12]> {
    let mut k = vec![[0.0; 12]; 12];
    let mut set = |i: usize, j: usize, v: f64| {
        k[i][j] = v;
        k[j][i] = v;
    };
    let (a, t) = (ea / l, gj / l);
    set(0, 0, a);
    set(6, 6, a);
    set(0, 6, -a);
    set(3, 3, t);
    set(9, 9, t);
    set(3, 9, -t);
    // Bending in the x-y plane (about z).
    let (b1, b2, b3, b4) = (12.0 * eiz / l.powi(3), 6.0 * eiz / l.powi(2), 4.0 * eiz / l, 2.0 * eiz / l);
    set(1, 1, b1);
    set(7, 7, b1);
    set(1, 7, -b1);
    set(1, 5, b2);
    set(1, 11, b2);
    set(5, 7, -b2);
    set(7, 11, -b2);
    set(5, 5, b3);
    set(11, 11, b3);
    set(5, 11, b4);
    // Bending in the x-z plane (about y).
    let (c1, c2, c3, c4) = (12.0 * eiy / l.powi(3), 6.0 * eiy / l.powi(2), 4.0 * eiy / l, 2.0 * eiy / l);
    set(2, 2, c1);
    set(8, 8, c1);
    set(2, 8, -c1);
    set(2, 4, -c2);
    set(2, 10, -c2);
    set(4, 8, c2);
    set(8, 10, c2);
    set(4, 4, c3);
    set(10, 10, c3);
    set(4, 10, c4);
    k
}

/// Area, axes (rows: x along the first side, y, and z the normal by the
/// order of the corners) and corner coordinates in those axes of a
/// triangle.
fn tri_frame(p: [[f64; 3]; 3]) -> (f64, [[f64; 3]; 3], [[f64; 2]; 3]) {
    let d1 = [0, 1, 2].map(|a| p[1][a] - p[0][a]);
    let d2 = [0, 1, 2].map(|a| p[2][a] - p[0][a]);
    let n = cross(d1, d2);
    let a2 = norm(n);
    let x = d1.map(|v| v / norm(d1));
    let z = n.map(|v| v / a2);
    let y = cross(z, x);
    (0.5 * a2, [x, y, z], [[0.0, 0.0], [dot(d1, x), 0.0], [dot(d2, x), dot(d2, y)]])
}

/// Plane stress (or plate) elasticity matrix times `f`.
fn plane_d(nu: f64, f: f64) -> [[f64; 3]; 3] {
    let c = f / (1.0 - nu * nu);
    [[c, c * nu, 0.0], [c * nu, c, 0.0], [0.0, 0.0, c * (1.0 - nu) / 2.0]]
}

/// Strain-displacement rows of the discrete Kirchhoff triangle (Batoz,
/// Bathe and Ho, 1980) at area coordinates (xi, eta): the curvatures from
/// (w, theta_x, theta_y) of the three corners, with theta_x = dw/dy and
/// theta_y = -dw/dx.
fn dkt_b(loc: [[f64; 2]; 3], xi: f64, eta: f64) -> [[f64; 9]; 3] {
    let [[x1, y1], [x2, y2], [x3, y3]] = loc;
    let (x12, x23, x31) = (x1 - x2, x2 - x3, x3 - x1);
    let (y12, y23, y31) = (y1 - y2, y2 - y3, y3 - y1);
    // Sides 4, 5, 6: corners 2-3, 3-1, 1-2.
    let side = |x: f64, y: f64| {
        let l2 = x * x + y * y;
        (-6.0 * x / l2, 3.0 * x * y / l2, 3.0 * y * y / l2, -6.0 * y / l2)
    };
    let (p4, q4, r4, t4) = side(x23, y23);
    let (p5, q5, r5, t5) = side(x31, y31);
    let (p6, q6, r6, t6) = side(x12, y12);
    let (a, b) = (1.0 - 2.0 * xi, 1.0 - 2.0 * eta);
    let hx_xi = [
        p6 * a + (p5 - p6) * eta,
        q6 * a - (q5 + q6) * eta,
        -4.0 + 6.0 * (xi + eta) + r6 * a - eta * (r5 + r6),
        -p6 * a + eta * (p4 + p6),
        q6 * a - eta * (q6 - q4),
        -2.0 + 6.0 * xi + r6 * a + eta * (r4 - r6),
        -eta * (p5 + p4),
        eta * (q4 - q5),
        -eta * (r5 - r4),
    ];
    let hy_xi = [
        t6 * a + eta * (t5 - t6),
        1.0 + r6 * a - eta * (r5 + r6),
        -q6 * a + eta * (q5 + q6),
        -t6 * a + eta * (t4 + t6),
        -1.0 + r6 * a + eta * (r4 - r6),
        -q6 * a - eta * (q4 - q6),
        -eta * (t5 + t4),
        eta * (r4 - r5),
        -eta * (q4 - q5),
    ];
    let hx_eta = [
        -p5 * b - xi * (p6 - p5),
        q5 * b - xi * (q5 + q6),
        -4.0 + 6.0 * (xi + eta) + r5 * b - xi * (r5 + r6),
        xi * (p4 + p6),
        xi * (q4 - q6),
        -xi * (r6 - r4),
        p5 * b - xi * (p4 + p5),
        q5 * b + xi * (q4 - q5),
        -2.0 + 6.0 * eta + r5 * b + xi * (r4 - r5),
    ];
    let hy_eta = [
        -t5 * b - xi * (t6 - t5),
        1.0 + r5 * b - xi * (r5 + r6),
        -q5 * b + xi * (q5 + q6),
        xi * (t4 + t6),
        xi * (r4 - r6),
        -xi * (q4 - q6),
        t5 * b - xi * (t4 + t5),
        -1.0 + r5 * b + xi * (r4 - r5),
        -q5 * b - xi * (q4 - q5),
    ];
    let a2 = x31 * y12 - x12 * y31;
    let mut out = [[0.0; 9]; 3];
    for i in 0..9 {
        out[0][i] = (y31 * hx_xi[i] + y12 * hx_eta[i]) / a2;
        out[1][i] = (-x31 * hy_xi[i] - x12 * hy_eta[i]) / a2;
        out[2][i] = (-x31 * hx_xi[i] - x12 * hx_eta[i] + y31 * hy_xi[i] + y12 * hy_eta[i]) / a2;
    }
    out
}

/// Stiffness of a flat triangle in its axes (18 x 18, per corner the
/// translations and rotations): constant-strain membrane, discrete
/// Kirchhoff plate bending (with `bending`) and a drilling stiffness that
/// ties the rotations about the normal to the membrane's rotation; and the
/// rows (6 x 18) of its membrane forces and its bending moments (at its
/// centroid) per unit width.
fn tri_stiffness(e: f64, nu: f64, t: f64, loc: [[f64; 2]; 3], bending: bool) -> (Vec<[f64; 18]>, Vec<[f64; 18]>) {
    let [[x1, y1], [x2, y2], [x3, y3]] = loc;
    let a2 = (x3 - x1) * (y1 - y2) - (x1 - x2) * (y3 - y1);
    let area = 0.5 * a2;
    let bx = [y2 - y3, y3 - y1, y1 - y2].map(|v| v / a2);
    let cy = [x3 - x2, x1 - x3, x2 - x1].map(|v| v / a2);
    let mut k = vec![[0.0; 18]; 18];
    let mut rows = vec![[0.0; 18]; 6];
    // Membrane: strains (exx, eyy, gxy) from (u, v) of the corners.
    let mut bm = [[0.0; 18]; 3];
    for i in 0..3 {
        bm[0][6 * i] = bx[i];
        bm[1][6 * i + 1] = cy[i];
        bm[2][6 * i] = cy[i];
        bm[2][6 * i + 1] = bx[i];
    }
    let dm = plane_d(nu, e * t);
    let add = |k: &mut Vec<[f64; 18]>, b: &[[f64; 18]; 3], d: &[[f64; 3]; 3], w: f64| {
        for i in 0..18 {
            for j in 0..18 {
                let mut v = 0.0;
                for p in 0..3 {
                    for q in 0..3 {
                        v += b[p][i] * d[p][q] * b[q][j];
                    }
                }
                k[i][j] += w * v;
            }
        }
    };
    add(&mut k, &bm, &dm, area);
    for p in 0..3 {
        for j in 0..18 {
            rows[p][j] = (0..3).map(|q| dm[p][q] * bm[q][j]).sum();
        }
    }
    if bending {
        let db = plane_d(nu, e * t * t * t / 12.0);
        let spread = |b: [[f64; 9]; 3]| {
            let mut o = [[0.0; 18]; 3];
            for r in 0..3 {
                for i in 0..3 {
                    for c in 0..3 {
                        o[r][6 * i + 2 + c] = b[r][3 * i + c];
                    }
                }
            }
            o
        };
        for (xi, eta) in [(0.5, 0.0), (0.5, 0.5), (0.0, 0.5)] {
            add(&mut k, &spread(dkt_b(loc, xi, eta)), &db, area / 3.0);
        }
        let bc = spread(dkt_b(loc, 1.0 / 3.0, 1.0 / 3.0));
        for p in 0..3 {
            for j in 0..18 {
                rows[3 + p][j] = (0..3).map(|q| db[p][q] * bc[q][j]).sum();
            }
        }
        // Drilling: (theta_z - omega) at each corner, omega the membrane's
        // rotation (dv/dx - du/dy) / 2.
        let kd = 1.0e-2 * e / (2.0 * (1.0 + nu)) * t * area / 3.0;
        for i in 0..3 {
            let mut g = [0.0; 18];
            g[6 * i + 5] = 1.0;
            for j in 0..3 {
                g[6 * j] += 0.5 * cy[j];
                g[6 * j + 1] -= 0.5 * bx[j];
            }
            for r in 0..18 {
                for c in 0..18 {
                    k[r][c] += kd * g[r] * g[c];
                }
            }
        }
    }
    (k, rows)
}

impl Structures {
    pub fn new(specs: &[StructureSpec]) -> Structures {
        let mut nodes: Vec<Node> = Vec::new();
        let mut elems: Vec<Elem> = Vec::new();
        let mut tris: Vec<Tri> = Vec::new();
        let mut props = Vec::new();
        for (si, s) in specs.iter().enumerate() {
            let kind = kind_of(s);
            let shear_mod = s.young / (2.0 * (1.0 + s.poisson));
            let [iy, iz] = s.inertia.unwrap_or([0.0; 2]);
            let j = s.polar.unwrap_or(0.0);
            let th = s.thickness.unwrap_or(0.0);
            let c = s.coupling.clone();
            // (Springs per unit length of lines, with the perimeter for the
            // friction; per unit area of surfaces.)
            let spring = |k: Option<f64>, coh: Option<f64>, phi: f64| {
                let perim = if kind.surface() { 1.0 } else { c.as_ref().map_or(0.0, |c| c.perimeter) };
                k.map(|k| [k, coh.unwrap_or(f64::INFINITY), phi.to_radians().tan() * perim])
            };
            props.push(Props {
                kind,
                ea: s.young * s.area,
                yt: s.yield_tension.unwrap_or(f64::INFINITY),
                yc: s.yield_compression.unwrap_or(f64::INFINITY),
                mp: s.plastic_moment.unwrap_or(f64::INFINITY),
                shear: c.as_ref().and_then(|c| spring(Some(c.shear_stiffness), c.shear_cohesion, c.shear_friction)),
                normal: c.as_ref().and_then(|c| spring(c.normal_stiffness, c.normal_cohesion, c.normal_friction)),
                rho_a: if kind.surface() { s.density * th } else { s.density * s.area },
                rho_i: if kind.surface() { s.density * th * th * th / 12.0 } else { s.density * iy.max(iz).max(j) },
            });
            // Nodes: the given points and the points between them (shared
            // where the polylines of the structure meet).
            let mut at: HashMap<[u64; 3], usize> = HashMap::new();
            let mut node = |p: [f64; 3], nodes: &mut Vec<Node>| {
                *at.entry(p.map(f64::to_bits)).or_insert_with(|| {
                    nodes.push(Node {
                        structure: si,
                        pos: p,
                        length: 0.0,
                        tangent: [0.0; 3],
                    });
                    nodes.len() - 1
                })
            };
            for line in &s.lines {
                for w in line.windows(2) {
                    let (p, q) = (w[0], w[1]);
                    let mut prev = node(p, &mut nodes);
                    for k in 1..=s.segments {
                        let x = if k == s.segments {
                            q
                        } else {
                            let f = k as f64 / s.segments as f64;
                            [0, 1, 2].map(|a| p[a] + f * (q[a] - p[a]))
                        };
                        let next = node(x, &mut nodes);
                        let (a, b) = (nodes[prev].pos, nodes[next].pos);
                        let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                        let vertical = (d[2] / norm(d)).abs() >= 0.999;
                        let o = s.orientation.unwrap_or(if vertical { [1.0, 0.0, 0.0] } else { [0.0, 0.0, 1.0] });
                        let (l, axes) = frame(a, b, o);
                        let k = if kind == Kind::Cable {
                            frame_stiffness(s.young * s.area, 0.0, 0.0, 0.0, l)
                        } else {
                            frame_stiffness(s.young * s.area, shear_mod * j, s.young * iy, s.young * iz, l)
                        };
                        elems.push(Elem {
                            structure: si,
                            nodes: [prev, next],
                            length: l,
                            axes,
                            orient: o,
                            k,
                        });
                        prev = next;
                    }
                }
            }
            if kind.surface() {
                for (corners, dir) in surface_triangles(s) {
                    let ids = corners.map(|p| node(p, &mut nodes));
                    if ids[0] == ids[1] || ids[1] == ids[2] || ids[0] == ids[2] {
                        continue;
                    }
                    let (area, axes, loc) = tri_frame(ids.map(|n| nodes[n].pos));
                    let (k, r) = tri_stiffness(s.young, s.poisson, th, loc, kind != Kind::Geogrid);
                    tris.push(Tri {
                        structure: si,
                        nodes: ids,
                        area,
                        axes,
                        dir,
                        k,
                        r,
                    });
                }
            }
        }
        for e in &elems {
            for &n in &e.nodes {
                nodes[n].length += 0.5 * e.length;
            }
        }
        for t in &tris {
            for &n in &t.nodes {
                nodes[n].length += t.area / 3.0;
            }
        }
        set_tangents(&mut nodes, &elems);
        set_normals(&mut nodes, &tris);
        let (nn, ne, nt) = (nodes.len(), elems.len(), tris.len());
        let mut state = vec![0.0; SN_STRIDE * nn + SE_STRIDE * ne + ST_STRIDE * nt];
        state.extend(nodes.iter().flat_map(|n| n.pos));
        Structures {
            specs: specs.to_vec(),
            props,
            installed: vec![false; specs.len()],
            mass: vec![[0.0; 2]; nn],
            force: vec![0.0; 6 * nn],
            fmag: vec![0.0; nn],
            state,
            large: false,
            fresh: vec![false; nn],
            nodes,
            elems,
            tris,
            links: Links::default(),
            host: Vec::new(),
            stale: true,
            side: Vec::new(),
            sums: (0.0, 0.0),
            fix: vec![0; nn],
            vfix: vec![[0.0; 3]; nn],
            load: vec![[0.0; 6]; nn],
        }
    }

    /// Set the fixities of the nodes of structure `name` selected by
    /// `pick` (translation and rotation bits 1 = x, 2 = y, 4 = z).
    pub fn set_fix(&mut self, name: &str, pick: impl Fn([f64; 3]) -> bool, trans: u8, rot: u8, velocity: [f64; 3]) -> usize {
        let Some(i) = self.specs.iter().position(|s| s.name == name) else {
            return 0;
        };
        let mut hits = 0;
        for n in 0..self.nodes.len() {
            if self.nodes[n].structure == i && pick(self.nodes[n].pos) {
                self.fix[n] = trans | (rot << 3);
                self.vfix[n] = velocity;
                hits += 1;
            }
        }
        hits
    }

    /// Set the loads of the nodes of structure `name` selected by `pick`.
    pub fn set_load(&mut self, name: &str, pick: impl Fn([f64; 3]) -> bool, load: [f64; 6]) -> usize {
        let Some(i) = self.specs.iter().position(|s| s.name == name) else {
            return 0;
        };
        let mut hits = 0;
        for n in 0..self.nodes.len() {
            if self.nodes[n].structure == i && pick(self.nodes[n].pos) {
                self.load[n] = load;
                hits += 1;
            }
        }
        hits
    }

    /// The node nearest to p (lowest index on ties).
    pub fn nearest(&self, p: [f64; 3]) -> Option<usize> {
        let d = |n: &Node| (0..3).map(|a| (n.pos[a] - p[a]).powi(2)).sum::<f64>();
        (0..self.nodes.len()).min_by(|&a, &b| d(&self.nodes[a]).total_cmp(&d(&self.nodes[b])).then(a.cmp(&b)))
    }

    /// Current coordinates of node n.
    pub fn position(&self, n: usize) -> [f64; 3] {
        let o = self.state.len() - 3 * (self.nodes.len() - n);
        [self.state[o], self.state[o + 1], self.state[o + 2]]
    }

    /// Take the state of the structures from `sel` (a state of this model,
    /// or one without the nodes' coordinates); false when it is none.
    pub fn load(&mut self, sel: &[f64]) -> bool {
        let n = sel.len();
        if n != self.state.len() && n + 3 * self.nodes.len() != self.state.len() {
            return false;
        }
        self.state[..n].copy_from_slice(sel);
        self.refresh_frames();
        self.fresh.fill(false);
        true
    }

    /// Place the nodes installed since the last links at the current
    /// position of their zones' points (the grid has moved since the mesh,
    /// where the structures and their links are defined).
    pub fn place(&mut self, part: &Part, comm: &dyn Comm) {
        let d = &self.links.data;
        let fresh: Vec<usize> = self.links.link_node.iter().copied().filter(|&n| self.fresh[n]).collect();
        if fresh.is_empty() {
            return;
        }
        let mut p = vec![0.0; 3 * fresh.len()];
        for (i, &n) in fresh.iter().enumerate() {
            let k = self.links.node_link[n] as usize;
            if d.lzone[k] >= 0 {
                let z = d.lzone[k] as usize;
                for (c, &w) in d.lw[8 * k..8 * k + 8].iter().enumerate() {
                    let q = part.point(part.znodes[8 * z + c] as usize);
                    for a in 0..3 {
                        p[3 * i + a] += w * q[a];
                    }
                }
            }
        }
        comm.sum(&mut p);
        let p0 = self.state.len() - 3 * self.nodes.len();
        for (i, &n) in fresh.iter().enumerate() {
            for a in 0..3 {
                self.state[p0 + 3 * n + a] = p[3 * i + a] + 0.0;
            }
        }
        self.refresh_frames();
    }

    /// The element axes and node tangents at the nodes' coordinates.
    pub fn refresh_frames(&mut self) {
        for e in 0..self.elems.len() {
            let [a, b] = self.elems[e].nodes;
            let (_, axes) = frame(self.position(a), self.position(b), self.elems[e].orient);
            self.elems[e].axes = axes;
        }
        for t in 0..self.tris.len() {
            let (_, axes, _) = tri_frame(self.tris[t].nodes.map(|n| self.position(n)));
            self.tris[t].axes = axes;
        }
        set_tangents(&mut self.nodes, &self.elems);
        set_normals(&mut self.nodes, &self.tris);
    }

    /// Any structure installed.
    pub fn active(&self) -> bool {
        self.installed.iter().any(|&i| i)
    }

    fn node_state(&self, n: usize) -> &[f64] {
        &self.state[SN_STRIDE * n..SN_STRIDE * (n + 1)]
    }

    pub fn elem_state(&self, e: usize) -> &[f64] {
        let o = SN_STRIDE * self.nodes.len();
        &self.state[o + SE_STRIDE * e..o + SE_STRIDE * (e + 1)]
    }

    /// Where the triangles' states start in a structures' state.
    pub fn tri_offset(&self) -> usize {
        SN_STRIDE * self.nodes.len() + SE_STRIDE * self.elems.len()
    }

    pub fn node_values(&self, n: usize) -> &[f64] {
        self.node_state(n)
    }

    fn on(&self, n: usize) -> bool {
        self.installed[self.nodes[n].structure]
    }

    /// Install or remove structures. A structure installed again starts
    /// from rest without load.
    pub fn set_installed(&mut self, name: &str, on: bool) {
        if let Some(i) = self.specs.iter().position(|s| s.name == name) {
            if on && !self.installed[i] {
                let ne = self.elems.len();
                let o = SN_STRIDE * self.nodes.len();
                let p0 = self.state.len() - 3 * self.nodes.len();
                for n in 0..self.nodes.len() {
                    if self.nodes[n].structure == i {
                        self.state[SN_STRIDE * n..SN_STRIDE * (n + 1)].fill(0.0);
                        self.state[p0 + 3 * n..p0 + 3 * n + 3].copy_from_slice(&self.nodes[n].pos);
                        self.fresh[n] = true;
                    }
                }
                for e in 0..ne {
                    if self.elems[e].structure == i {
                        self.state[o + SE_STRIDE * e..o + SE_STRIDE * (e + 1)].fill(0.0);
                    }
                }
                let ot = self.tri_offset();
                for t in 0..self.tris.len() {
                    if self.tris[t].structure == i {
                        self.state[ot + ST_STRIDE * t..ot + ST_STRIDE * (t + 1)].fill(0.0);
                    }
                }
                self.refresh_frames();
                self.stale = true;
            }
            self.installed[i] = on;
        }
    }

    /// Whether node n is linked along its tangent rigidly, and normal to it
    /// rigidly (beams and shells: both; cables: normal, and along it without
    /// a coupling; piles and liners: where they have no springs; geogrids:
    /// along their normal). On surfaces the tangent is the normal, along
    /// which the normal springs act, and the shear springs act normal to it.
    fn rigid(&self, n: usize) -> (bool, bool) {
        if self.links.node_link.get(n).is_none_or(|&l| l < 0) || self.fix[n] & 7 != 0 {
            return (false, false);
        }
        let p = &self.props[self.nodes[n].structure];
        if p.kind.surface() {
            (p.normal.is_none(), p.shear.is_none())
        } else {
            (p.shear.is_none(), p.normal.is_none())
        }
    }

    /// Find the zone of every node of the installed structures: the non-null
    /// zone with the lowest global index that contains it (over all ranks),
    /// and the weights of that zone's corners at the node.
    pub fn find_links(&mut self, part: &Part, zmat: &[i32], ghost_zmat: &[i32], comm: &dyn Comm) {
        let nn = self.nodes.len();
        let want: Vec<usize> = (0..nn).filter(|&n| self.on(n)).collect();
        let mut found = vec![f64::INFINITY; want.len()];
        if !want.is_empty() && part.zone_count() > 0 {
            // Zones near the structures, in buckets of a grid.
            let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
            for &n in &want {
                for a in 0..3 {
                    lo[a] = lo[a].min(self.nodes[n].pos[a]);
                    hi[a] = hi[a].max(self.nodes[n].pos[a]);
                }
            }
            let zbox = |z: usize| {
                let (mut l, mut h) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
                for &c in part.zone_nodes(z) {
                    let p = part.point(c as usize);
                    for a in 0..3 {
                        l[a] = l[a].min(p[a]);
                        h[a] = h[a].max(p[a]);
                    }
                }
                (l, h)
            };
            let near: Vec<(usize, [f64; 3], [f64; 3])> = (0..part.zone_count())
                .filter(|&z| zmat[z] != 0)
                .map(|z| {
                    let (l, h) = zbox(z);
                    (z, l, h)
                })
                .filter(|(_, l, h)| (0..3).all(|a| h[a] >= lo[a] - 1e-9 * (1.0 + lo[a].abs()) && l[a] <= hi[a] + 1e-9 * (1.0 + hi[a].abs())))
                .collect();
            if !near.is_empty() {
                let (mut glo, mut ghi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
                for (_, l, h) in &near {
                    for a in 0..3 {
                        glo[a] = glo[a].min(l[a]);
                        ghi[a] = ghi[a].max(h[a]);
                    }
                }
                let cells = (near.len() as f64).cbrt().ceil().max(1.0) as usize;
                let size = [0, 1, 2].map(|a| ((ghi[a] - glo[a]) / cells as f64).max(1e-300));
                let cell = |p: f64, a: usize| (((p - glo[a]) / size[a]).floor().max(0.0) as usize).min(cells - 1);
                let mut bucket: HashMap<[usize; 3], Vec<usize>> = HashMap::new();
                for &(z, l, h) in &near {
                    for i in cell(l[0], 0)..=cell(h[0], 0) {
                        for j in cell(l[1], 1)..=cell(h[1], 1) {
                            for k in cell(l[2], 2)..=cell(h[2], 2) {
                                bucket.entry([i, j, k]).or_default().push(z);
                            }
                        }
                    }
                }
                for (i, &n) in want.iter().enumerate() {
                    let p = self.nodes[n].pos;
                    if (0..3).any(|a| p[a] < glo[a] - 1e-9 * (1.0 + glo[a].abs()) || p[a] > ghi[a] + 1e-9 * (1.0 + ghi[a].abs())) {
                        continue;
                    }
                    let key = [cell(p[0], 0), cell(p[1], 1), cell(p[2], 2)];
                    for &z in bucket.get(&key).into_iter().flatten() {
                        let g = part.zone_gid[z] as f64;
                        if g < found[i] && weights(part.zone_type(z), |c| part.point(part.znodes[8 * z + c] as usize), p).is_some() {
                            found[i] = g;
                        }
                    }
                }
            }
        }
        comm.min(&mut found);
        // Links in node order, on every rank alike.
        let ghost_of: HashMap<u64, usize> = part.ghost_gid.iter().enumerate().map(|(g, &id)| (id, g)).collect();
        let mut links = Links {
            node_link: vec![-1; nn],
            ..Default::default()
        };
        let mut at: BTreeMap<i32, Vec<(i32, f64)>> = BTreeMap::new();
        for (i, &n) in want.iter().enumerate() {
            if !found[i].is_finite() {
                continue;
            }
            let gid = found[i] as u64;
            let k = links.link_node.len();
            links.node_link[n] = k as i32;
            links.link_node.push(n);
            let p = self.nodes[n].pos;
            let local = part.zone_gid.binary_search(&gid).ok();
            let mut w = [0.0; 8];
            let mut corners = [-1i32; 8];
            if let Some(z) = local {
                w = weights(part.zone_type(z), |c| part.point(part.znodes[8 * z + c] as usize), p).unwrap_or([0.0; 8]);
                corners.copy_from_slice(&part.znodes[8 * z..8 * z + 8]);
            } else if let Some(&g) = ghost_of.get(&gid)
                && ghost_zmat[g] != 0
            {
                w = weights(part.ghost_type[g], |c| part.ghost_pos[g][c], p).unwrap_or([0.0; 8]);
                for (c, v) in corners.iter_mut().enumerate() {
                    *v = part.local_node(part.ghost_nodes[g][c]).map_or(-1, |l| l as i32);
                }
            }
            links.data.lzone.push(local.map_or(-1, |z| z as i32));
            links.data.lw.extend_from_slice(&w);
            let surface = self.props[self.nodes[n].structure].kind.surface();
            links.data.lt.extend(self.nodes[n].tangent.map(|v| if surface { 2.0 * v } else { v }));
            let nc = match local {
                Some(z) => part.zone_type(z).node_count(),
                None => ghost_of.get(&gid).map_or(0, |&g| part.ghost_type[g].node_count()),
            };
            for c in 0..nc {
                if corners[c] >= 0 && w[c] != 0.0 {
                    at.entry(corners[c]).or_default().push((k as i32, w[c]));
                }
            }
        }
        // The side of each surface node's zone along its normal (from the
        // rank that holds the zone).
        let mut side = vec![0.0; links.link_node.len()];
        for (k, &n) in links.link_node.iter().enumerate() {
            if links.data.lzone[k] >= 0 && self.props[self.nodes[n].structure].kind.surface() {
                let z = links.data.lzone[k] as usize;
                let c = part.zone_nodes(z);
                let mut d = 0.0;
                for a in 0..3 {
                    let m = c.iter().map(|&q| part.point(q as usize)[a]).sum::<f64>() / c.len() as f64;
                    d += (m - self.nodes[n].pos[a]) * self.nodes[n].tangent[a];
                }
                side[k] = if d < 0.0 { -1.0 } else { 1.0 };
            }
        }
        comm.sum(&mut side);
        self.side = side;
        links.data.off.push(0);
        for (n, e) in at {
            links.data.nodes.push(n);
            for (k, w) in e {
                links.data.ent.push(k);
                links.data.ew.push(w);
            }
            links.data.off.push(links.data.ent.len() as i32);
        }
        self.host = vec![0.0; 4 * links.link_node.len()];
        self.links = links;
        self.stale = true;
    }

    /// Forget which nodes were installed since the last links.
    pub fn linked(&mut self) {
        self.fresh.fill(false);
    }

    /// Row sums of absolute stiffness entries per node (translations,
    /// rotations: the largest of the three) from the elements and springs.
    fn rows(&self) -> Vec<[f64; 2]> {
        let mut rows = vec![[0.0f64; 2]; self.nodes.len()];
        let mut full = vec![[0.0f64; 6]; self.nodes.len()];
        for e in &self.elems {
            if !self.installed[e.structure] {
                continue;
            }
            // Global stiffness: blocks R^T K R of the element axes R.
            let r = e.axes;
            let mut kg = [[0.0f64; 12]; 12];
            for bi in 0..4 {
                for bj in 0..4 {
                    for a in 0..3 {
                        for b in 0..3 {
                            let mut v = 0.0;
                            for p in 0..3 {
                                for q in 0..3 {
                                    v += r[p][a] * e.k[3 * bi + p][3 * bj + q] * r[q][b];
                                }
                            }
                            kg[3 * bi + a][3 * bj + b] = v;
                        }
                    }
                }
            }
            for (side, &n) in e.nodes.iter().enumerate() {
                for d in 0..6 {
                    full[n][d] += kg[6 * side + d].iter().map(|v| v.abs()).sum::<f64>();
                }
            }
        }
        for t in &self.tris {
            if !self.installed[t.structure] {
                continue;
            }
            let r = t.axes;
            for bi in 0..6 {
                for bj in 0..6 {
                    for a in 0..3 {
                        for b in 0..3 {
                            let mut v = 0.0;
                            for p in 0..3 {
                                for q in 0..3 {
                                    v += r[p][a] * t.k[3 * bi + p][3 * bj + q] * r[q][b];
                                }
                            }
                            full[t.nodes[bi / 2]][3 * (bi % 2) + a] += v.abs();
                        }
                    }
                }
            }
        }
        for (n, r) in rows.iter_mut().enumerate() {
            let p = &self.props[self.nodes[n].structure];
            let springs = 2.0 * self.nodes[n].length * (p.shear.map_or(0.0, |s| s[0]) + p.normal.map_or(0.0, |s| s[0]));
            r[0] = full[n][0].max(full[n][1]).max(full[n][2]) + if self.links.node_link[n] >= 0 { springs } else { 0.0 };
            r[1] = full[n][3].max(full[n][4]).max(full[n][5]);
        }
        rows
    }

    /// Masses of the nodes for static steps (`factor` times the row sums), and
    /// what each link adds at the grid points of its zone (per unit weight).
    pub fn static_masses(&mut self, factor: f64) -> Vec<f64> {
        let rows = self.rows();
        for (n, r) in rows.iter().enumerate() {
            self.mass[n] = [factor * r[0], factor * r[1]];
        }
        self.links.link_node.iter().map(|&n| factor * rows[n][0]).collect()
    }

    /// Real masses for dynamic steps. Returns, per link, the mass and the
    /// row sum it adds at the grid points of its zone (per unit weight),
    /// and the largest squared frequency of the free node motions.
    pub fn dynamic_masses(&mut self) -> (Vec<f64>, Vec<f64>, f64) {
        let rows = self.rows();
        let mut w2 = 0.0f64;
        for (n, r) in rows.iter().enumerate() {
            let p = &self.props[self.nodes[n].structure];
            let l = self.nodes[n].length;
            self.mass[n] = [p.rho_a * l, p.rho_i * l];
            if !self.on(n) {
                continue;
            }
            let (ra, rn) = self.rigid(n);
            if !(ra && rn) && self.mass[n][0] > 0.0 {
                w2 = w2.max(r[0] / self.mass[n][0]);
            }
            if p.kind.rotates() && self.mass[n][1] > 0.0 {
                w2 = w2.max(r[1] / self.mass[n][1]);
            }
        }
        let lm = self.links.link_node.iter().map(|&n| self.mass[n][0]).collect();
        let lr = self.links.link_node.iter().map(|&n| rows[n][0]).collect();
        (lm, lr, w2)
    }

    /// Set the motion of the links' zone points (4 per link: velocity and
    /// confining stress, summed over the ranks). On the first gather of a
    /// stage, nodes start with the velocity of their zone point.
    pub fn set_host(&mut self, g: &[f64]) {
        // (Adding zero makes the zeros of all ranks alike.)
        self.host = g.iter().map(|v| v + 0.0).collect();
        if self.stale {
            for (k, &n) in self.links.link_node.iter().enumerate() {
                let o = SN_STRIDE * n + SN_V;
                self.state[o..o + 3].copy_from_slice(&self.host[4 * k..4 * k + 3]);
            }
            self.stale = false;
        }
    }

    /// Element and coupling forces of the step from the velocities over
    /// `dt`; returns the forces on the links' zones (3 per link).
    pub fn forces(&mut self, dt: f64, gravity: [f64; 3]) -> Vec<f64> {
        let nn = self.nodes.len();
        self.force.fill(0.0);
        self.fmag.fill(0.0);
        let o = SN_STRIDE * nn;
        for (ei, e) in self.elems.iter().enumerate() {
            if !self.installed[e.structure] {
                continue;
            }
            let p = &self.props[e.structure];
            let r = e.axes;
            // Increments of the end displacements and rotations, in the
            // element axes.
            let mut d = [0.0; 12];
            for (side, &n) in e.nodes.iter().enumerate() {
                let v = &self.state[SN_STRIDE * n + SN_V..SN_STRIDE * n + SN_V + 6];
                for b in 0..2 {
                    for a in 0..3 {
                        d[6 * side + 3 * b + a] = dt * (r[a][0] * v[3 * b] + r[a][1] * v[3 * b + 1] + r[a][2] * v[3 * b + 2]);
                    }
                }
            }
            let s = &mut self.state[o + SE_STRIDE * ei..o + SE_STRIDE * (ei + 1)];
            let mut flags = s[SE_FLAGS] as i32 & YIELD_PAST;
            if p.kind == Kind::Cable {
                let mut n = s[6] + p.ea / e.length * (d[6] - d[0]);
                if n > p.yt || n < -p.yc {
                    n = n.clamp(-p.yc, p.yt);
                    flags |= YIELD_NOW | YIELD_PAST;
                }
                s[0] = -n;
                s[6] = n;
            } else {
                for (si, row) in s.iter_mut().zip(&e.k) {
                    let mut v = 0.0;
                    for (k, x) in row.iter().zip(&d) {
                        v += k * x;
                    }
                    *si += v;
                }
                // Plastic hinges: the bending moment at each end stays within
                // the plastic moment, and the shear forces balance the end
                // moments.
                let mut hinge = false;
                for end in [0, 6] {
                    let m = s[end + 4].hypot(s[end + 5]);
                    if m > p.mp {
                        s[end + 4] *= p.mp / m;
                        s[end + 5] *= p.mp / m;
                        hinge = true;
                    }
                }
                if hinge {
                    flags |= YIELD_NOW | YIELD_PAST;
                    s[7] = -(s[5] + s[11]) / e.length;
                    s[8] = (s[4] + s[10]) / e.length;
                    s[1] = -s[7];
                    s[2] = -s[8];
                }
            }
            s[SE_FLAGS] = flags as f64;
            // The element's forces on its nodes, in global axes.
            for (side, &n) in e.nodes.iter().enumerate() {
                for b in 0..2 {
                    let f = [0, 1, 2].map(|a| s[6 * side + 3 * b + a]);
                    let out = &mut self.force[6 * n + 3 * b..6 * n + 3 * b + 3];
                    for (a, o) in out.iter_mut().enumerate() {
                        *o -= r[0][a] * f[0] + r[1][a] * f[1] + r[2][a] * f[2];
                    }
                    if b == 0 {
                        self.fmag[n] += norm(f);
                    }
                }
            }
        }
        // Triangles.
        let ot = o + SE_STRIDE * self.elems.len();
        for (ti, t) in self.tris.iter().enumerate() {
            if !self.installed[t.structure] {
                continue;
            }
            let r = t.axes;
            let mut d = [0.0; 18];
            for (c, &n) in t.nodes.iter().enumerate() {
                let v = &self.state[SN_STRIDE * n + SN_V..SN_STRIDE * n + SN_V + 6];
                for b in 0..2 {
                    for a in 0..3 {
                        d[6 * c + 3 * b + a] = dt * (r[a][0] * v[3 * b] + r[a][1] * v[3 * b + 1] + r[a][2] * v[3 * b + 2]);
                    }
                }
            }
            let s = &mut self.state[ot + ST_STRIDE * ti..ot + ST_STRIDE * (ti + 1)];
            for (si, row) in s.iter_mut().zip(t.k.iter().chain(&t.r)) {
                let mut v = 0.0;
                for (k, x) in row.iter().zip(&d) {
                    v += k * x;
                }
                *si += v;
            }
            for (c, &n) in t.nodes.iter().enumerate() {
                for b in 0..2 {
                    let f = [0, 1, 2].map(|a| s[6 * c + 3 * b + a]);
                    let out = &mut self.force[6 * n + 3 * b..6 * n + 3 * b + 3];
                    for (a, o) in out.iter_mut().enumerate() {
                        *o -= r[0][a] * f[0] + r[1][a] * f[1] + r[2][a] * f[2];
                    }
                    if b == 0 {
                        self.fmag[n] += norm(f);
                    }
                }
            }
        }
        // Weight and loads.
        for n in 0..nn {
            if self.on(n) {
                let m = self.props[self.nodes[n].structure].rho_a * self.nodes[n].length;
                let load = self.load[n];
                for (a, g) in gravity.iter().enumerate() {
                    self.force[6 * n + a] += m * g + load[a];
                    self.force[6 * n + 3 + a] += load[3 + a];
                }
                self.fmag[n] += m * norm(gravity) + norm([self.load[n][0], self.load[n][1], self.load[n][2]]);
            }
        }
        // Couplings and rigid links.
        let nl = self.links.link_node.len();
        let mut lf = vec![0.0; 3 * nl];
        for k in 0..nl {
            let n = self.links.link_node[k];
            let p = self.props[self.nodes[n].structure].clone();
            let (t, l) = (self.nodes[n].tangent, self.nodes[n].length);
            let hv = [self.host[4 * k], self.host[4 * k + 1], self.host[4 * k + 2]];
            let conf = self.host[4 * k + 3].max(0.0);
            let (rig_a, rig_n) = self.rigid(n);
            let g = self.side[k];
            let s = &mut self.state[SN_STRIDE * n..SN_STRIDE * (n + 1)];
            let rel = [0, 1, 2].map(|a| dt * (hv[a] - s[SN_V + a]));
            let ra = dot(rel, t);
            let mut flags = s[SN_FLAGS] as i32 & SLIP_PAST;
            let mut spring = [0.0; 3];
            if p.kind.surface() {
                // Per unit area: the normal spring along the normal, at most
                // its tensile strength when it pulls the node towards its zone
                // (on side g), and the shear springs in the plane, at most
                // the cohesion plus the normal spring's compression (or,
                // without one, the confining stress) times tan(friction).
                let mut press = conf;
                if let Some([kn, tension, _]) = p.normal {
                    let mut f = s[SN_FS] + kn * ra;
                    if f * g > tension {
                        f = tension * g;
                        flags |= SLIP_NOW | SLIP_PAST;
                    }
                    s[SN_FS] = f;
                    press = (-f * g).max(0.0);
                    for a in 0..3 {
                        spring[a] += f * l * t[a];
                    }
                }
                if let Some([ks, c, f]) = p.shear {
                    let mut fs = [0, 1, 2].map(|a| s[SN_FN + a] + ks * (rel[a] - ra * t[a]));
                    let m = norm(fs);
                    let max = c + press * f;
                    if m > max {
                        fs = fs.map(|v| v * max / m);
                        flags |= SLIP_NOW | SLIP_PAST;
                    }
                    s[SN_FN..SN_FN + 3].copy_from_slice(&fs);
                    for a in 0..3 {
                        spring[a] += fs[a] * l;
                    }
                }
            } else if let Some([ks, c, f]) = p.shear {
                let mut fs = s[SN_FS] + ks * ra;
                let max = c + conf * f;
                if fs.abs() > max {
                    fs = max.copysign(fs);
                    flags |= SLIP_NOW | SLIP_PAST;
                }
                s[SN_FS] = fs;
                for a in 0..3 {
                    spring[a] += fs * l * t[a];
                }
            }
            if let (false, Some([kn, c, f])) = (p.kind.surface(), p.normal) {
                let mut fnv = [0, 1, 2].map(|a| s[SN_FN + a] + kn * (rel[a] - ra * t[a]));
                let m = norm(fnv);
                let max = c + conf * f;
                if m > max {
                    fnv = fnv.map(|v| v * max / m);
                    flags |= SLIP_NOW | SLIP_PAST;
                }
                s[SN_FN..SN_FN + 3].copy_from_slice(&fnv);
                for a in 0..3 {
                    spring[a] += fnv[a] * l;
                }
            }
            s[SN_FLAGS] = flags as f64;
            self.fmag[n] += norm(spring);
            // The zone takes the springs' reaction and the node's force in
            // the rigidly linked directions.
            let fnode = [0, 1, 2].map(|a| self.force[6 * n + a] + spring[a]);
            let fa = dot(fnode, t);
            for a in 0..3 {
                let along = fa * t[a];
                let mut h = -spring[a];
                if rig_a {
                    h += along;
                }
                if rig_n {
                    h += fnode[a] - along;
                }
                lf[3 * k + a] = h;
                self.force[6 * n + a] = fnode[a];
            }
        }
        lf
    }

    /// Velocities and displacements of the nodes for the step: rigidly
    /// linked directions follow the zone points (from the gather after the
    /// grid update), the others move under their forces with local damping.
    pub fn update(&mut self, dt: f64, damping: f64) {
        let (mut unb, mut app) = (0.0, 0.0);
        let damped = |v: f64, f: f64, m: f64| {
            let sgn = if v > 0.0 { 1.0 } else if v < 0.0 { -1.0 } else { 0.0 };
            v + (f - damping * f.abs() * sgn) * dt / m
        };
        for n in 0..self.nodes.len() {
            if !self.on(n) {
                continue;
            }
            let kind = self.props[self.nodes[n].structure].kind;
            let (ra, rn) = self.rigid(n);
            let t = self.nodes[n].tangent;
            let link = self.links.node_link[n];
            let hv = if link >= 0 {
                let k = link as usize;
                [self.host[4 * k], self.host[4 * k + 1], self.host[4 * k + 2]]
            } else {
                [0.0; 3]
            };
            let [mt, mr] = self.mass[n];
            let f = [0, 1, 2, 3, 4, 5].map(|i| self.force[6 * n + i]);
            let s = &mut self.state[SN_STRIDE * n..SN_STRIDE * (n + 1)];
            let mut v = [s[SN_V], s[SN_V + 1], s[SN_V + 2]];
            let mut free = [0.0; 3];
            match (ra, rn) {
                (true, true) => v = hv,
                (false, true) => {
                    // Along the tangent only.
                    let (ft, vt) = (dot([f[0], f[1], f[2]], t), dot(v, t));
                    let vt = if mt > 0.0 { damped(vt, ft, mt) } else { 0.0 };
                    let ht = dot(hv, t);
                    v = [0, 1, 2].map(|a| vt * t[a] + hv[a] - ht * t[a]);
                    free = t.map(|x| ft * x);
                }
                (true, false) => {
                    // Normal to the tangent only.
                    let (ft, vt, ht) = (dot([f[0], f[1], f[2]], t), dot(v, t), dot(hv, t));
                    for a in 0..3 {
                        let (fa, va) = (f[a] - ft * t[a], v[a] - vt * t[a]);
                        free[a] = fa;
                        v[a] = ht * t[a] + if mt > 0.0 { damped(va, fa, mt) } else { 0.0 };
                    }
                }
                (false, false) => {
                    for a in 0..3 {
                        free[a] = f[a];
                        v[a] = if mt > 0.0 { damped(v[a], f[a], mt) } else { 0.0 };
                    }
                }
            }
            let fix = self.fix[n];
            for a in 0..3 {
                if fix & (1 << a) != 0 {
                    v[a] = self.vfix[n][a];
                    free[a] = 0.0;
                }
            }
            s[SN_V..SN_V + 3].copy_from_slice(&v);
            if kind.rotates() {
                for a in 0..3 {
                    let w = s[SN_V + 3 + a];
                    s[SN_V + 3 + a] = if fix & (8 << a) != 0 || mr <= 0.0 { 0.0 } else { damped(w, f[3 + a], mr) };
                }
            }
            for i in 0..6 {
                s[SN_U + i] += dt * s[SN_V + i];
            }
            if self.large {
                let p0 = self.state.len() - 3 * (self.nodes.len() - n);
                for (x, va) in self.state[p0..p0 + 3].iter_mut().zip(v) {
                    *x += dt * va;
                }
            }
            unb += norm(free);
            app += self.fmag[n];
        }
        self.sums = (unb, app);
        if self.large {
            self.refresh_frames();
        }
    }

    /// The links' forces scaled by `w` (for masses) at the grid points of
    /// their zones: adds `per_link[k] * w` to `out` (3 per grid point).
    pub fn add_at_grid(&self, per_link: &[f64], out: &mut [f64]) {
        let d = &self.links.data;
        for m in 0..d.nodes.len() {
            let n = d.nodes[m] as usize;
            for e in d.off[m] as usize..d.off[m + 1] as usize {
                let v = d.ew[e].abs() * per_link[d.ent[e] as usize];
                for a in 0..3 {
                    out[3 * n + a] += v;
                }
            }
        }
    }

    /// The flags, forces and coupling forces for output, and the kind of
    /// each structure.
    pub fn kind(&self, s: usize) -> Kind {
        self.props[s].kind
    }

    /// The membrane forces and bending moments (xx, yy, xy per unit width)
    /// of triangle t from its resultants `f` (in its element axes), in the
    /// surface axes: x along its `dir` projected on its plane, z its normal.
    pub fn surface_resultants(&self, t: usize, f: &[f64]) -> [f64; 6] {
        let [xe, ye, ze] = self.tris[t].axes;
        let d = self.tris[t].dir;
        let p = [0, 1, 2].map(|a| d[a] - dot(d, ze) * ze[a]);
        let (c, s) = if norm(p) > 0.0 { (dot(p, xe) / norm(p), dot(p, ye) / norm(p)) } else { (1.0, 0.0) };
        let mut out = [0.0; 6];
        for (o, m) in out.chunks_mut(3).zip(f.chunks(3)) {
            o[0] = c * c * m[0] + s * s * m[1] + 2.0 * c * s * m[2];
            o[1] = s * s * m[0] + c * c * m[1] - 2.0 * c * s * m[2];
            o[2] = c * s * (m[1] - m[0]) + (c * c - s * s) * m[2];
        }
        out
    }

    /// The coupling of node n in its state `v` (SN_STRIDE values): along
    /// lines the force per unit length along the axis and the magnitude of
    /// that normal to it; on surfaces the magnitude of the shear stress and
    /// the normal stress (compression positive).
    pub fn coupling(&self, n: usize, v: &[f64]) -> (f64, f64) {
        let shear = (v[SN_FN] * v[SN_FN] + v[SN_FN + 1] * v[SN_FN + 1] + v[SN_FN + 2] * v[SN_FN + 2]).sqrt();
        if self.props[self.nodes[n].structure].kind.surface() {
            let g = self.links.node_link.get(n).filter(|&&k| k >= 0).map_or(1.0, |&k| self.side[k as usize]);
            (shear, -v[SN_FS] * g)
        } else {
            (v[SN_FS], shear)
        }
    }
}

/// State of a structure at the end of a stage.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct StructureStatus {
    pub name: String,
    /// Elements and nodes, and the nodes linked to zones.
    pub elements: usize,
    pub nodes: usize,
    pub linked: usize,
    /// Smallest and largest axial force (tension positive), largest
    /// bending moment magnitude at an element end; on surfaces, principal
    /// membrane forces and bending moments per unit width.
    pub axial_min: f64,
    pub axial_max: f64,
    pub moment_max: f64,
    /// Nodes whose coupling slips and elements at their yield force now.
    pub slipping: usize,
    pub yielding: usize,
}

impl Structures {
    /// The state of each installed structure in `state` (a structures'
    /// state).
    pub fn status(&self, state: &[f64]) -> Vec<StructureStatus> {
        let o = SN_STRIDE * self.nodes.len();
        let mut out = Vec::new();
        for (i, spec) in self.specs.iter().enumerate() {
            if !self.installed[i] || state.len() != self.state.len() {
                continue;
            }
            let mut st = StructureStatus {
                name: spec.name.clone(),
                elements: 0,
                nodes: 0,
                linked: 0,
                axial_min: f64::INFINITY,
                axial_max: f64::NEG_INFINITY,
                moment_max: 0.0,
                slipping: 0,
                yielding: 0,
            };
            for (e, el) in self.elems.iter().enumerate() {
                if el.structure != i {
                    continue;
                }
                let f = &state[o + SE_STRIDE * e..o + SE_STRIDE * (e + 1)];
                st.elements += 1;
                st.axial_min = st.axial_min.min(f[6]);
                st.axial_max = st.axial_max.max(f[6]);
                for (a, b) in [(4, 5), (10, 11)] {
                    st.moment_max = st.moment_max.max(f[a].hypot(f[b]));
                }
                st.yielding += (f[SE_FLAGS] as i32 & YIELD_NOW != 0) as usize;
            }
            let ot = self.tri_offset();
            for (t, tri) in self.tris.iter().enumerate() {
                if tri.structure != i {
                    continue;
                }
                // Principal membrane forces and moments (per unit width).
                let f = &state[ot + ST_STRIDE * t + ST_RESULTANTS..ot + ST_STRIDE * (t + 1)];
                let principal = |m: &[f64]| (0.5 * (m[0] + m[1]), (0.5 * (m[0] - m[1])).hypot(m[2]));
                st.elements += 1;
                let (c, r) = principal(&f[..3]);
                st.axial_min = st.axial_min.min(c - r);
                st.axial_max = st.axial_max.max(c + r);
                let (c, r) = principal(&f[3..6]);
                st.moment_max = st.moment_max.max(c.abs() + r);
            }
            for (n, node) in self.nodes.iter().enumerate() {
                if node.structure != i {
                    continue;
                }
                st.nodes += 1;
                st.linked += (self.links.node_link[n] >= 0) as usize;
                st.slipping += (state[SN_STRIDE * n + SN_FLAGS] as i32 & SLIP_NOW != 0) as usize;
            }
            out.push(st);
        }
        out
    }
}

/// Clear the motion (displacements and velocities) in a structures'
/// state, and with `loads` also the element and coupling forces.
pub fn reset(state: &mut [f64], nodes: usize, loads: bool) {
    for n in 0..nodes {
        state[SN_STRIDE * n..SN_STRIDE * n + 12].fill(0.0);
        if loads {
            state[SN_STRIDE * n + SN_FS..SN_STRIDE * n + SN_FLAGS].fill(0.0);
        }
    }
    if loads {
        let end = state.len() - 3 * nodes;
        state[SN_STRIDE * nodes..end].fill(0.0);
    }
}

/// Weights of a zone's corners at point p (barycentric in the first
/// tetrahedron of the zone's first overlay that contains it), or none when
/// p is outside the zone.
pub fn weights(t: crate::mesh::ZoneType, pos: impl Fn(usize) -> [f64; 3], p: [f64; 3]) -> Option<[f64; 8]> {
    let code = t as i32;
    let nt = unsafe { device::ffi::vt_tets_per_overlay(code) };
    for i in 0..nt {
        let c: [usize; 4] = std::array::from_fn(|k| unsafe { device::ffi::vt_tet_node(code, 0, i, k as i32) } as usize);
        let mut pts = [0.0; 12];
        for k in 0..4 {
            pts[3 * k..3 * k + 3].copy_from_slice(&pos(c[k]));
        }
        let mut g = [0.0; 12];
        unsafe { device::ffi::vt_tet_gradients(pts.as_ptr(), g.as_mut_ptr()) };
        let d = [p[0] - pts[0], p[1] - pts[1], p[2] - pts[2]];
        let mut lam = [0.0; 4];
        for k in 1..4 {
            lam[k] = g[3 * k] * d[0] + g[3 * k + 1] * d[1] + g[3 * k + 2] * d[2];
        }
        lam[0] = 1.0 - lam[1] - lam[2] - lam[3];
        if lam.iter().all(|&l| l >= -1e-9) {
            let mut w = [0.0; 8];
            for k in 0..4 {
                w[c[k]] += lam[k].max(0.0);
            }
            let sum: f64 = w.iter().sum();
            return Some(w.map(|v| v / sum));
        }
    }
    None
}

const _: () = assert!(MAX_TETS >= 5);

#[cfg(test)]
mod tests {
    use super::*;

    type Triangle = ([[f64; 2]; 3], Vec<[f64; 18]>, Vec<[f64; 18]>);

    /// A triangle of no particular shape, and its stiffness.
    fn triangle() -> Triangle {
        let (_, _, loc) = tri_frame([[0.3, -0.2, 0.1], [2.1, 0.4, -0.3], [0.9, 1.7, 0.5]]);
        let (k, r) = tri_stiffness(2.0e11, 0.3, 0.05, loc, true);
        (loc, k, r)
    }

    fn apply(k: &[[f64; 18]], u: &[f64; 18]) -> [f64; 18] {
        std::array::from_fn(|i| (0..18).map(|j| k[i][j] * u[j]).sum())
    }

    #[test]
    fn triangle_moves_rigidly_without_force() {
        let (loc, k, _) = triangle();
        let scale = k.iter().flatten().fold(0.0f64, |m, v| m.max(v.abs()));
        let mut modes = Vec::new();
        for a in 0..3 {
            let mut u = [0.0; 18];
            for i in 0..3 {
                u[6 * i + a] = 1.0;
            }
            modes.push(u);
        }
        // Rotations about x, y and z (in-plane): w = y, theta_x = 1; w = -x,
        // theta_y = 1; u = -y, v = x, theta_z = 1.
        let mut rx = [0.0; 18];
        let mut ry = [0.0; 18];
        let mut rz = [0.0; 18];
        for i in 0..3 {
            let [x, y] = loc[i];
            rx[6 * i + 2] = y;
            rx[6 * i + 3] = 1.0;
            ry[6 * i + 2] = -x;
            ry[6 * i + 4] = 1.0;
            rz[6 * i] = -y;
            rz[6 * i + 1] = x;
            rz[6 * i + 5] = 1.0;
        }
        modes.extend([rx, ry, rz]);
        for u in &modes {
            let f = apply(&k, u);
            assert!(f.iter().all(|v| v.abs() < 1e-12 * scale), "{f:?}");
        }
    }

    #[test]
    fn triangle_takes_constant_curvature_and_strain_exactly() {
        let (loc, k, r) = triangle();
        let area = 0.5 * ((loc[1][0] - loc[0][0]) * (loc[2][1] - loc[0][1]) - (loc[2][0] - loc[0][0]) * (loc[1][1] - loc[0][1]));
        let (e, nu, t) = (2.0e11, 0.3, 0.05);
        // w = (kx x^2 + ky y^2 + kxy x y) / 2: curvatures (-w,xx, -w,yy,
        // -2 w,xy).
        let (kx, ky, kxy) = (0.7, -0.4, 0.9);
        let mut u = [0.0; 18];
        for i in 0..3 {
            let [x, y] = loc[i];
            u[6 * i + 2] = 0.5 * (kx * x * x + ky * y * y + kxy * x * y);
            u[6 * i + 3] = ky * y + 0.5 * kxy * x;
            u[6 * i + 4] = -(kx * x + 0.5 * kxy * y);
        }
        let curv = [-kx, -ky, -kxy];
        let db = plane_d(nu, e * t * t * t / 12.0);
        let m: [f64; 3] = std::array::from_fn(|p| (0..3).map(|q| db[p][q] * curv[q]).sum());
        let energy: f64 = (0..3).map(|p| m[p] * curv[p]).sum::<f64>() * area;
        let f = apply(&k, &u);
        let work: f64 = (0..18).map(|i| f[i] * u[i]).sum();
        assert!((work / energy - 1.0).abs() < 1e-10, "bending {work} vs {energy}");
        for p in 0..3 {
            let mp: f64 = (0..18).map(|j| r[3 + p][j] * u[j]).sum();
            assert!((mp - m[p]).abs() < 1e-9 * m[0].abs(), "moment {p}: {mp} vs {}", m[p]);
        }
        // Membrane: u = ex x + g y / 2, v = ey y + g x / 2.
        let (ex, ey, g) = (1.0e-4, -3.0e-5, 2.0e-5);
        let mut u = [0.0; 18];
        for i in 0..3 {
            let [x, y] = loc[i];
            u[6 * i] = ex * x + 0.5 * g * y;
            u[6 * i + 1] = ey * y + 0.5 * g * x;
            u[6 * i + 5] = 0.0;
        }
        let dm = plane_d(nu, e * t);
        let eps = [ex, ey, g];
        let n: [f64; 3] = std::array::from_fn(|p| (0..3).map(|q| dm[p][q] * eps[q]).sum());
        let energy: f64 = (0..3).map(|p| n[p] * eps[p]).sum::<f64>() * area;
        let f = apply(&k, &u);
        let work: f64 = (0..18).map(|i| f[i] * u[i]).sum();
        assert!((work / energy - 1.0).abs() < 1e-10, "membrane {work} vs {energy}");
        for p in 0..3 {
            let np: f64 = (0..18).map(|j| r[p][j] * u[j]).sum();
            assert!((np - n[p]).abs() < 1e-9 * n[0].abs(), "force {p}: {np} vs {}", n[p]);
        }
    }
}
