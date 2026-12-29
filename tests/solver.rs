//! Verification against exact solutions, CPU/GPU agreement and restart.

use vistrum::comm::Serial;
use vistrum::device::{State, ffi};
use vistrum::model::Model;
use vistrum::output::cell_stress;
use vistrum::solver::{DeviceChoice, Options, Simulation};

fn out_dir(name: &str) -> std::path::PathBuf {
    let d = out_path(name);
    let _ = std::fs::remove_dir_all(&d);
    d
}

/// The output directory of a test run (not cleared).
fn out_path(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("vistrum_test_{}_{name}", std::process::id()))
}

fn run(src: &str, device: DeviceChoice, name: &str) -> (Simulation<'static>, State) {
    run_with(
        src,
        Options {
            device,
            output: out_dir(name),
            quiet: true,
            ..Default::default()
        },
        name,
    )
}

fn run_with(src: &str, opts: Options, name: &str) -> (Simulation<'static>, State) {
    let model = Model::parse(src).unwrap();
    let mut sim = Simulation::new(model, &Serial, opts).unwrap();
    let res = sim.run().unwrap();
    assert!(
        res.iter().all(|r| r.converged),
        "{name}: not converged: {res:?}"
    );
    let st = sim.state().unwrap();
    (sim, st)
}

fn gpu_available() -> bool {
    #[cfg(feature = "cuda")]
    {
        vistrum::cuda::device_count()
            .map(|n| n > 0)
            .unwrap_or(false)
    }
    #[cfg(not(feature = "cuda"))]
    false
}

const COLUMN: &str = r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [1.0, 1.0, 10.0]
cells = [1, 1, 20]
[settings]
gravity = [0.0, 0.0, -9.81]
[[material]]
name = "soil"
model = "elastic"
density = 2000.0
young = 1.0e8
poisson = 0.25
[[stage]]
name = "gravity"
assign = [{ material = "soil" }]
fix = [
  { region = { z = [0.0, 0.0] }, dof = "xyz" },
  { region = { x = [0.0, 0.0] }, dof = "x" },
  { region = { x = [1.0, 1.0] }, dof = "x" },
  { region = { y = [0.0, 0.0] }, dof = "y" },
  { region = { y = [1.0, 1.0] }, dof = "y" },
]
solve = { ratio = 1.0e-7 }
"#;

fn check_column(sim: &Simulation, st: &State) {
    let (rho, g, h) = (2000.0, 9.81, 10.0);
    let (k, sh) = (1.0e8 / 1.5, 1.0e8 / 2.5);
    let m = k + 4.0 * sh / 3.0;
    let nu = 0.25;
    for lz in 0..sim.part.cell_count() {
        let z = sim.part.centroid(lz)[2];
        let s = cell_stress(sim, st, lz);
        let szz = -rho * g * (h - z);
        assert!(
            (s[2] - szz).abs() < 1e-3 * rho * g * h,
            "szz {} vs {szz} at z={z}",
            s[2]
        );
        let sxx = nu / (1.0 - nu) * szz;
        assert!(
            (s[0] - sxx).abs() < 1e-3 * rho * g * h,
            "sxx {} vs {sxx}",
            s[0]
        );
    }
    let top = (0..sim.part.node_count())
        .find(|&n| sim.part.pos[3 * n + 2] == h)
        .unwrap();
    let exact = -rho * g * h * h / (2.0 * m);
    let uz = st.disp[3 * top + 2];
    assert!(
        (uz - exact).abs() < 1e-3 * exact.abs(),
        "settlement {uz} vs {exact}"
    );
}

#[test]
fn elastic_column_cpu() {
    let (sim, st) = run(COLUMN, DeviceChoice::Cpu, "column_cpu");
    check_column(&sim, &st);
}

#[test]
fn elastic_column_gpu() {
    if !gpu_available() {
        eprintln!("skipped: no GPU");
        return;
    }
    let (sim, st) = run(COLUMN, DeviceChoice::Gpu, "column_gpu");
    check_column(&sim, &st);
}

/// Mohr-Coulomb sample under lateral pressure p, compressed by a constant
/// top velocity. The axial stress must level off at -(Nphi p + 2 c sqrt(Nphi)).
fn triaxial(p: f64) -> String {
    triaxial_steps(p, 12000)
}

fn triaxial_steps(p: f64, steps: usize) -> String {
    format!(
        r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [1.0, 1.0, 2.0]
cells = [2, 2, 4]
[[material]]
name = "rock"
model = "mohr-coulomb"
young = 1.0e8
poisson = 0.25
cohesion = 1.0e5
friction = 30.0
tension = 1.0e10
[[stage]]
name = "confine"
assign = [{{ material = "rock" }}]
fix = [
  {{ region = {{ z = [0.0, 0.0] }}, dof = "z" }},
  {{ region = {{ x = [0.0, 0.0], y = [0.0, 0.0], z = [0.0, 0.0] }}, dof = "xy" }},
  {{ region = {{ x = [1.0, 1.0], y = [0.0, 0.0], z = [0.0, 0.0] }}, dof = "y" }},
]
pressure = [
  {{ region = {{ x = [0.0, 0.0] }}, value = {p} }},
  {{ region = {{ x = [1.0, 1.0] }}, value = {p} }},
  {{ region = {{ y = [0.0, 0.0] }}, value = {p} }},
  {{ region = {{ y = [1.0, 1.0] }}, value = {p} }},
  {{ region = {{ z = [2.0, 2.0] }}, value = {p} }},
]
solve = {{ ratio = 1.0e-7 }}
[[stage]]
name = "compress"
fix = [{{ region = {{ z = [2.0, 2.0] }}, dof = "z", velocity = [0.0, 0.0, -2.0e-6] }}]
solve = {{ steps = {steps} }}
"#
    )
}

fn check_triaxial(p: f64, device: DeviceChoice, name: &str) {
    let (sim, st) = run(&triaxial(p), device, name);
    let nphi = 3.0f64; // (1 + sin 30) / (1 - sin 30)
    let expected = -(nphi * p + 2.0 * 1.0e5 * nphi.sqrt());
    let mut avg = 0.0;
    for lz in 0..sim.part.cell_count() {
        avg += cell_stress(&sim, &st, lz)[2];
        assert!(
            st.zstate[lz] & 1 != 0,
            "cell {lz} should be yielding in shear"
        );
    }
    avg /= sim.part.cell_count() as f64;
    assert!(
        (avg - expected).abs() < 0.01 * expected.abs(),
        "axial stress {avg} vs {expected}"
    );
}

#[test]
fn mohr_coulomb_unconfined_cpu() {
    check_triaxial(0.0, DeviceChoice::Cpu, "ucs_cpu");
}

#[test]
fn mohr_coulomb_confined_cpu() {
    check_triaxial(1.0e5, DeviceChoice::Cpu, "triax_cpu");
}

#[test]
fn mohr_coulomb_confined_gpu() {
    if !gpu_available() {
        eprintln!("skipped: no GPU");
        return;
    }
    check_triaxial(1.0e5, DeviceChoice::Gpu, "triax_gpu");
}

#[test]
fn cpu_and_gpu_agree_bit_for_bit() {
    if !gpu_available() {
        eprintln!("skipped: no GPU");
        return;
    }
    // Through elastic loading, yield and perfectly plastic flow.
    let src = triaxial(5.0e4);
    let (_, a) = run(&src, DeviceChoice::Cpu, "agree_cpu");
    let opts = Options {
        device: DeviceChoice::Gpu,
        output: out_dir("agree_gpu"),
        exact: true,
        quiet: true,
        ..Default::default()
    };
    let (_, b) = run_with(&src, opts, "agree_gpu");
    assert!(a.disp == b.disp, "displacements differ");
    assert!(a.zsig == b.zsig, "stresses differ");
    assert!(a.zstate == b.zstate, "plastic states differ");
}

#[test]
fn restart_reproduces_continuous_run() {
    let src = triaxial(1.0e5);
    let (_, full) = run(&src, DeviceChoice::Cpu, "full");
    let dir = out_dir("restart");
    let model = Model::parse(&src).unwrap();
    let opts = Options {
        device: DeviceChoice::Cpu,
        output: dir.clone(),
        quiet: true,
        ..Default::default()
    };
    let mut sim = Simulation::new(model.clone(), &Serial, opts).unwrap();
    sim.run().unwrap();
    let opts = Options {
        device: DeviceChoice::Cpu,
        output: dir.clone(),
        quiet: true,
        restart: Some(dir.join("checkpoints").join("01_confine")),
        ..Default::default()
    };
    let mut again = Simulation::new(model, &Serial, opts).unwrap();
    let res = again.run().unwrap();
    assert_eq!(res.len(), 1);
    let st = again.state().unwrap();
    assert_eq!(st.disp, full.disp);
    assert_eq!(st.zsig, full.zsig);
}

/// Flexible strip footing on weightless undrained clay, half model in plane
/// strain. Prandtl limit pressure: (2 + pi) c. Below it the model reaches
/// equilibrium; above it the footing keeps settling.
fn footing(p: f64, max_steps: usize) -> String {
    format!(
        r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [5.0, 0.25, 5.0]
cells = [20, 1, 20]
[[material]]
name = "clay"
model = "mohr-coulomb"
bulk = 1.0e8
shear = 3.0e7
cohesion = 1.0e5
friction = 0.0
[[stage]]
name = "load"
assign = [{{ material = "clay" }}]
fix = [
  {{ region = {{ z = [0.0, 0.0] }}, dof = "xyz" }},
  {{ region = {{ x = [0.0, 0.0] }}, dof = "x" }},
  {{ region = {{ x = [5.0, 5.0] }}, dof = "x" }},
  {{ region = {{ y = [0.0, 0.0] }}, dof = "y" }},
  {{ region = {{ y = [0.25, 0.25] }}, dof = "y" }},
]
pressure = [{{ region = {{ x = [0.0, 0.5], z = [5.0, 5.0] }}, value = {p} }}]
solve = {{ ratio = 1.0e-5, max_steps = {max_steps} }}
"#
    )
}

#[test]
fn footing_holds_below_and_fails_above_prandtl_load() {
    let q = (2.0 + std::f64::consts::PI) * 1.0e5;
    let device = if gpu_available() {
        DeviceChoice::Gpu
    } else {
        DeviceChoice::Cpu
    };
    let model = Model::parse(&footing(0.9 * q, 30000)).unwrap();
    let opts = Options {
        device,
        output: out_dir("footing_low"),
        quiet: true,
        ..Default::default()
    };
    let mut sim = Simulation::new(model, &Serial, opts).unwrap();
    let low = sim.run().unwrap();
    assert!(low[0].converged, "0.9 q should reach equilibrium: {low:?}");

    let model = Model::parse(&footing(1.15 * q, 30000)).unwrap();
    let opts = Options {
        device,
        output: out_dir("footing_high"),
        quiet: true,
        ..Default::default()
    };
    let mut sim = Simulation::new(model, &Serial, opts).unwrap();
    let high = sim.run().unwrap();
    assert!(
        !high[0].converged,
        "1.15 q should not reach equilibrium: {high:?}"
    );
}

#[test]
fn cell_decompositions_fill_the_cell() {
    // Unit hexahedron, tetrahedron, wedge and pyramid in VTK node order.
    let hex = [
        [0., 0., 0.],
        [1., 0., 0.],
        [1., 1., 0.],
        [0., 1., 0.],
        [0., 0., 1.],
        [1., 0., 1.],
        [1., 1., 1.],
        [0., 1., 1.],
    ];
    let tet = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    let wedge = [
        [0., 0., 0.],
        [1., 0., 0.],
        [0., 1., 0.],
        [0., 0., 1.],
        [1., 0., 1.],
        [0., 1., 1.],
    ];
    let pyr = [
        [0., 0., 0.],
        [1., 0., 0.],
        [1., 1., 0.],
        [0., 1., 0.],
        [0.5, 0.5, 1.],
    ];
    let cases: [(i32, &[[f64; 3]], f64); 4] = [
        (0, &hex, 1.0),
        (1, &tet, 1.0 / 6.0),
        (2, &wedge, 0.5),
        (3, &pyr, 1.0 / 3.0),
    ];
    for (t, pts, vol) in cases {
        let nov = unsafe { ffi::vt_overlays(t) };
        let nt = unsafe { ffi::vt_tets_per_overlay(t) };
        for ov in 0..nov {
            let mut sum = 0.0;
            for i in 0..nt {
                let mut p = [0.0; 12];
                for k in 0..4 {
                    let c = unsafe { ffi::vt_tet_node(t, ov, i, k) } as usize;
                    p[3 * k as usize..3 * k as usize + 3].copy_from_slice(&pts[c]);
                }
                let mut g = [0.0; 12];
                sum += unsafe { ffi::vt_tet_gradients(p.as_ptr(), g.as_mut_ptr()) };
            }
            assert!(
                (sum - vol).abs() < 1e-12,
                "type {t} overlay {ov}: volume {sum} vs {vol}"
            );
        }
    }
}

#[test]
fn mohr_coulomb_return_lands_on_the_yield_surface() {
    let m = vistrum::device::material_row(
        2.0,
        1.0e8,
        6.0e7,
        1.0e5,
        35f64.to_radians(),
        0.0,
        1.0e10,
        0.0,
    );
    let mut s = [-1.0e5, -2.0e5, -3.0e5, 0.0, 0.0, 0.0];
    let de = [0.004, 0.0, -0.01, 0.002, 0.0, 0.001];
    let state = unsafe { ffi::vt_mohr_coulomb(s.as_mut_ptr(), de.as_ptr(), m.as_ptr()) };
    assert_eq!(state, 1);
    let (mut d, mut v) = ([0.0; 3], [0.0; 9]);
    unsafe { ffi::vt_eig3(s.as_ptr(), d.as_mut_ptr(), v.as_mut_ptr()) };
    let sp = 35f64.to_radians().sin();
    let nphi = (1.0 + sp) / (1.0 - sp);
    let fs = d[0] - d[2] * nphi + 2.0 * 1.0e5 * nphi.sqrt();
    assert!(fs.abs() < 1e-6 * 1.0e5, "yield function after return: {fs}");
}

/// Cell shapes for the Gmsh meshes written by the tests.
#[derive(Clone, Copy, Debug)]
enum Shape {
    Hex,
    Tet,
    Wedge,
    Pyramid,
}

/// MSH 2.2 text of the box [0, size] with `n` cells per axis. Each cell is a
/// hexahedron, 6 tetrahedra, 2 wedges or 6 pyramids (around a center point).
/// Interior nodes move by up to `distort` times the cell size, so the
/// cells are irregular while the box faces stay plane. Cells form the
/// physical volume "soil"; the nodes on the top face form "top".
fn box_msh(size: [f64; 3], n: [usize; 3], shape: Shape, distort: f64) -> String {
    let [nx, ny, nz] = n;
    let h = [
        size[0] / nx as f64,
        size[1] / ny as f64,
        size[2] / nz as f64,
    ];
    let id = |i: usize, j: usize, k: usize| i + (nx + 1) * (j + (ny + 1) * k);
    let mut pts = Vec::new();
    for k in 0..=nz {
        for j in 0..=ny {
            for i in 0..=nx {
                let ijk = [i, j, k];
                let mut p = [i as f64 * h[0], j as f64 * h[1], k as f64 * h[2]];
                for a in 0..3 {
                    if ijk[a] > 0 && ijk[a] < n[a] {
                        // Deterministic pseudo-random offset in [-1, 1].
                        let s = ((i * 73856093) ^ (j * 19349663) ^ (k * 83492791) ^ (a * 2654435761))
                            % 1000;
                        p[a] += distort * h[a] * (s as f64 / 500.0 - 1.0);
                    }
                }
                pts.push(p);
            }
        }
    }
    let mut elems: Vec<(u32, Vec<usize>)> = Vec::new();
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                // Corner b has offsets (b & 1, b >> 1 & 1, b >> 2 & 1).
                let c = |b: usize| id(i + (b & 1), j + (b >> 1 & 1), k + (b >> 2 & 1));
                let hex = [c(0), c(1), c(3), c(2), c(4), c(5), c(7), c(6)];
                match shape {
                    Shape::Hex => elems.push((5, hex.to_vec())),
                    Shape::Tet => {
                        for (a1, a2) in [(1, 2), (1, 4), (2, 1), (2, 4), (4, 1), (4, 2)] {
                            elems.push((4, vec![c(0), c(a1), c(a1 | a2), c(7)]));
                        }
                    }
                    Shape::Wedge => {
                        for tri in [[0, 1, 3], [0, 3, 2]] {
                            let mut w: Vec<usize> = tri.iter().map(|&b| c(b)).collect();
                            w.extend(tri.iter().map(|&b| c(b + 4)));
                            elems.push((6, w));
                        }
                    }
                    Shape::Pyramid => {
                        let mut ctr = [0.0; 3];
                        for &v in &hex {
                            for a in 0..3 {
                                ctr[a] += pts[v][a] / 8.0;
                            }
                        }
                        pts.push(ctr);
                        let apex = pts.len() - 1;
                        for f in vistrum::mesh::CellType::Hex.faces() {
                            // Base ordered so that its normal points to the apex.
                            let mut base: Vec<usize> = f.iter().rev().map(|&q| hex[q]).collect();
                            base.push(apex);
                            elems.push((7, base));
                        }
                    }
                }
            }
        }
    }
    let mut s = String::from(
        "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n2\n0 2 \"top\"\n3 1 \"soil\"\n$EndPhysicalNames\n",
    );
    s.push_str(&format!("$Nodes\n{}\n", pts.len()));
    for (i, p) in pts.iter().enumerate() {
        s.push_str(&format!("{} {:.17e} {:.17e} {:.17e}\n", i + 1, p[0], p[1], p[2]));
    }
    let top: Vec<usize> = (0..=ny)
        .flat_map(|j| (0..=nx).map(move |i| id(i, j, nz)))
        .collect();
    s.push_str(&format!("$EndNodes\n$Elements\n{}\n", elems.len() + top.len()));
    let mut e = 0;
    for (t, nodes) in &elems {
        e += 1;
        let ids: Vec<String> = nodes.iter().map(|&v| (v + 1).to_string()).collect();
        s.push_str(&format!("{e} {t} 2 1 1 {}\n", ids.join(" ")));
    }
    for &v in &top {
        e += 1;
        s.push_str(&format!("{e} 15 2 2 2 {}\n", v + 1));
    }
    s.push_str("$EndElements\n");
    s
}

/// Write a Gmsh mesh to a fresh directory and return the model header that
/// refers to it.
fn gmsh_model(name: &str, msh: &str) -> (std::path::PathBuf, String) {
    let dir = out_dir(&format!("{name}_mesh"));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("mesh.msh");
    std::fs::write(&file, msh).unwrap();
    let header = format!(
        "[mesh]\ntype = \"gmsh\"\nfile = \"{}\"\n",
        file.display().to_string().replace('\\', "/")
    );
    (dir, header)
}

#[test]
fn every_cell_shape_matches_the_elastic_column() {
    let body = COLUMN.split_once("[settings]").unwrap().1;
    for shape in [Shape::Hex, Shape::Tet, Shape::Wedge, Shape::Pyramid] {
        let name = format!("column_{shape:?}");
        let (_, header) = gmsh_model(&name, &box_msh([1.0, 1.0, 10.0], [1, 1, 20], shape, 0.0));
        let src = format!("{header}[settings]{body}");
        let (sim, st) = run(&src, DeviceChoice::Cpu, &name);
        // A constant-strain tetrahedron carries the stress of its cell layer
        // (not of its own centroid), so compare layer averages.
        let (rho, g, h, dz) = (2000.0, 9.81, 10.0, 0.5);
        let mut layers = vec![(0.0, 0.0, 0usize); 20];
        for lz in 0..sim.part.cell_count() {
            let z = sim.part.centroid(lz)[2];
            let s = cell_stress(&sim, &st, lz);
            let l = &mut layers[(z / dz) as usize];
            l.0 += s[2];
            l.1 += s[0];
            l.2 += 1;
        }
        for (i, &(szz, sxx, n)) in layers.iter().enumerate() {
            let exact = -rho * g * (h - (i as f64 + 0.5) * dz);
            let (szz, sxx) = (szz / n as f64, sxx / n as f64);
            assert!((szz - exact).abs() < 1e-3 * rho * g * h, "{shape:?} layer {i}: szz {szz} vs {exact}");
            assert!((sxx - exact / 3.0).abs() < 1e-3 * rho * g * h, "{shape:?} layer {i}: sxx {sxx}");
        }
        let top = (0..sim.part.node_count())
            .find(|&n| sim.part.pos[3 * n + 2] == h)
            .unwrap();
        let m = 1.0e8 / 1.5 + 4.0 * (1.0e8 / 2.5) / 3.0;
        let exact = -rho * g * h * h / (2.0 * m);
        let uz = st.disp[3 * top + 2];
        // Tetrahedra are slightly stiffer: no volumetric averaging between cells.
        let tol = if matches!(shape, Shape::Tet) { 5e-3 } else { 1e-3 };
        assert!((uz - exact).abs() < tol * exact.abs(), "{shape:?}: settlement {uz} vs {exact}");
    }
}

/// Uniform stress patch test: a box of irregular cells under different
/// normal pressures on its three pairs of faces must have the same uniform
/// stress in every cell.
#[test]
fn irregular_cells_pass_the_uniform_stress_patch_test() {
    let (px, py, pz) = (1.0e5, 2.0e5, 3.0e5);
    for shape in [Shape::Hex, Shape::Tet, Shape::Wedge, Shape::Pyramid] {
        let name = format!("patch_{shape:?}");
        let (_, header) = gmsh_model(&name, &box_msh([2.0, 3.0, 4.0], [3, 3, 3], shape, 0.25));
        let src = format!(
            r#"{header}
[[material]]
name = "rock"
model = "elastic"
young = 1.0e8
poisson = 0.3
[[stage]]
name = "load"
assign = [{{ material = "rock" }}]
fix = [
  {{ region = {{ x = [0.0, 0.0], y = [0.0, 0.0], z = [0.0, 0.0] }}, dof = "xyz" }},
  {{ region = {{ x = [2.0, 2.0], y = [0.0, 0.0], z = [0.0, 0.0] }}, dof = "yz" }},
  {{ region = {{ x = [0.0, 0.0], y = [3.0, 3.0], z = [0.0, 0.0] }}, dof = "z" }},
]
pressure = [
  {{ region = {{ x = [0.0, 0.0] }}, value = {px} }},
  {{ region = {{ x = [2.0, 2.0] }}, value = {px} }},
  {{ region = {{ y = [0.0, 0.0] }}, value = {py} }},
  {{ region = {{ y = [3.0, 3.0] }}, value = {py} }},
  {{ region = {{ z = [0.0, 0.0] }}, value = {pz} }},
  {{ region = {{ set = "top" }}, value = {pz} }},
]
solve = {{ ratio = 1.0e-10 }}
"#
        );
        let (sim, st) = run(&src, DeviceChoice::Cpu, &name);
        let expected = [-px, -py, -pz, 0.0, 0.0, 0.0];
        for lz in 0..sim.part.cell_count() {
            let s = cell_stress(&sim, &st, lz);
            for c in 0..6 {
                assert!(
                    (s[c] - expected[c]).abs() < 1e-4 * pz,
                    "{shape:?} cell {lz}: stress {s:?}"
                );
            }
        }
    }
}

#[test]
fn tension_cutoff_limits_the_largest_principal_stress() {
    let (c, phi, ten) = (1.0e5, 30f64.to_radians(), 5.0e4);
    let m = vistrum::device::material_row(2.0, 1.0e8, 6.0e7, c, phi, 0.0, ten, 0.0);
    let mut s = [0.0; 6];
    let de = [2.0e-3, 0.0, 0.0, 0.0, 0.0, 0.0];
    let state = unsafe { ffi::vt_mohr_coulomb(s.as_mut_ptr(), de.as_ptr(), m.as_ptr()) };
    assert_eq!(state, 2, "tension yield expected");
    assert!((s[0] - ten).abs() < 1e-9 * ten, "sxx {} vs {ten}", s[0]);
    // The tensile strength is capped at the apex of the shear yield surface.
    let capped = vistrum::device::material_row(2.0, 1.0e8, 6.0e7, c, phi, 0.0, 1.0e9, 0.0);
    assert!((capped[11] - c / phi.tan()).abs() < 1e-9 * c);
}

#[test]
fn shear_return_follows_the_dilation_angle() {
    let (k, g, c, phi, psi) = (1.0e8, 6.0e7, 1.0e5, 35f64.to_radians(), 10f64.to_radians());
    let m = vistrum::device::material_row(2.0, k, g, c, phi, psi, 1.0e10, 0.0);
    let s0 = [-1.0e5, -2.0e5, -3.0e5, 0.0, 0.0, 0.0];
    let de = [0.004, 0.0, -0.01, 0.0, 0.0, 0.0];
    // Elastic trial stress (principal axes stay x, y, z here).
    let lam = k - 2.0 * g / 3.0;
    let tr = de[0] + de[1] + de[2];
    let trial: Vec<f64> = (0..3).map(|a| s0[a] + lam * tr + 2.0 * g * de[a]).collect();
    let mut s = s0;
    let state = unsafe { ffi::vt_mohr_coulomb(s.as_mut_ptr(), de.as_ptr(), m.as_ptr()) };
    assert_eq!(state, 1);
    // Principal order: z most compressive (1), y intermediate (2), x least (3).
    let d1 = trial[2] - s[2];
    let d2 = trial[1] - s[1];
    let d3 = trial[0] - s[0];
    let npsi = (1.0 + psi.sin()) / (1.0 - psi.sin());
    let (a1, a2) = (k + 4.0 * g / 3.0, k - 2.0 * g / 3.0);
    let lambda = d1 / (a1 - a2 * npsi);
    assert!((d2 - lambda * a2 * (1.0 - npsi)).abs() < 1e-9 * d1.abs());
    assert!((d3 - lambda * (a2 - a1 * npsi)).abs() < 1e-9 * d1.abs());
}

#[test]
fn ranges_select_spheres_cylinders_sets_and_groups() {
    use vistrum::model::{Cylinder, Region, Selector, Sphere};
    let mut mesh = vistrum::mesh::Mesh::box_grid([0.0; 3], [4.0, 4.0, 4.0], [4, 4, 4]);
    mesh.node_sets.insert("two".into(), vec![0, 1]);
    let sel = Selector::new(&mesh);
    let count = |r: &Region| sel.nodes(&mesh, r).unwrap().iter().filter(|&&b| b).count();
    let sphere = Region {
        sphere: Some(Sphere {
            center: [2.0, 2.0, 2.0],
            radius: 1.0,
        }),
        ..Default::default()
    };
    assert_eq!(count(&sphere), 7, "center and its six neighbors");
    let cyl = Region {
        cylinder: Some(Cylinder {
            a: [2.0, 2.0, 0.0],
            b: [2.0, 2.0, 4.0],
            radius: 1.0,
        }),
        ..Default::default()
    };
    assert_eq!(count(&cyl), 5 * 5);
    let set = Region {
        set: Some("two".into()),
        x: Some([1.0, 1.0]),
        ..Default::default()
    };
    assert_eq!(count(&set), 1, "conditions combine");
    let cells = (0..mesh.cell_count())
        .filter(|&z| sel.cell(&mesh, &sphere, z).unwrap())
        .count();
    assert_eq!(cells, 8, "the eight cells around the center");
    let group = Region {
        group: Some("default".into()),
        ..Default::default()
    };
    assert_eq!(count(&group), 125);
    assert!(
        sel.nodes(&mesh, &Region {
            group: Some("missing".into()),
            ..Default::default()
        })
        .is_err()
    );
}

#[test]
fn free_releases_fixities_and_reset_clears_displacements() {
    let fixed_top = COLUMN.replace(
        "  { region = { y = [1.0, 1.0] }, dof = \"y\" },\n]",
        "  { region = { y = [1.0, 1.0] }, dof = \"y\" },\n  { region = { z = [10.0, 10.0] }, dof = \"z\" },\n]",
    );
    assert_ne!(fixed_top, COLUMN);
    // Stage 2 releases the top: the column settles as if never held.
    let two = format!(
        "{fixed_top}[[stage]]\nname = \"release\"\nfree = [{{ region = {{ z = [10.0, 10.0] }}, dof = \"z\" }}]\nsolve = {{ ratio = 1.0e-7 }}\n"
    );
    let (sim, st) = run(&two, DeviceChoice::Cpu, "free");
    check_column(&sim, &st);
    // Stage 3 only resets displacements: the model stays in equilibrium.
    let three = format!(
        "{two}[[stage]]\nname = \"reset\"\nreset_displacement = true\nsolve = {{ ratio = 1.0e-7 }}\n"
    );
    let (_, st) = run(&three, DeviceChoice::Cpu, "reset");
    let umax = st.disp.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    assert!(umax < 1e-6 * 8.175e-3, "displacement after reset {umax}");
}

#[test]
fn histories_record_settlement_and_base_reaction() {
    let src = COLUMN.replace(
        "[[material]]",
        "[history]\ninterval = 100\npoints = [[0.5, 0.5, 10.0]]\nforces = [{ name = \"base\", region = { z = [0.0, 0.0] } }]\n[[material]]",
    );
    let (sim, st) = run(&src, DeviceChoice::Cpu, "history");
    let dir = std::env::temp_dir().join(format!("vistrum_test_{}_history", std::process::id()));
    let text = std::fs::read_to_string(dir.join("history.csv")).unwrap();
    let header: Vec<&str> = text.lines().next().unwrap().split(',').collect();
    let last: Vec<f64> = text
        .lines()
        .last()
        .unwrap()
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect();
    let col = |name: &str| header.iter().position(|h| h.starts_with(name)).unwrap();
    // The nearest node to (0.5, 0.5, 10) is a top corner.
    let top = (0..sim.part.node_count())
        .find(|&n| sim.part.pos[3 * n + 2] == 10.0)
        .unwrap();
    let uz = last[col("p1_uz")];
    assert!((uz - st.disp[3 * top + 2]).abs() < 1e-4 * uz.abs(), "history uz {uz}");
    // The material pushes down on the base with its full weight.
    let weight = 2000.0 * 9.81 * 10.0;
    let fz = last[col("base_fz")];
    assert!((fz + weight).abs() < 1e-3 * weight, "base force {fz} vs {}", -weight);
}

#[test]
fn surface_pressure_compresses_a_column() {
    // No gravity; pressure p on the top of a laterally confined column.
    let p = 1.0e5;
    for shape in [Shape::Hex, Shape::Tet] {
        let name = format!("pressure_{shape:?}");
        let (_, header) = gmsh_model(&name, &box_msh([1.0, 1.0, 10.0], [1, 1, 10], shape, 0.0));
        let body = COLUMN
            .split_once("[settings]")
            .unwrap()
            .1
            .replace("gravity = [0.0, 0.0, -9.81]", "")
            .replace(
                "solve = { ratio = 1.0e-7 }",
                &format!("pressure = [{{ region = {{ set = \"top\" }}, value = {p} }}]\nsolve = {{ ratio = 1.0e-9 }}"),
            );
        let src = format!("{header}[settings]{body}");
        let (sim, st) = run(&src, DeviceChoice::Cpu, &name);
        let m = 1.0e8 / 1.5 + 4.0 * (1.0e8 / 2.5) / 3.0;
        let top = (0..sim.part.node_count())
            .find(|&n| sim.part.pos[3 * n + 2] == 10.0)
            .unwrap();
        let exact = -p * 10.0 / m;
        let uz = st.disp[3 * top + 2];
        assert!((uz - exact).abs() < 1e-4 * exact.abs(), "{shape:?}: {uz} vs {exact}");
    }
}

#[test]
fn flat_cells_stay_stable_with_local_damping() {
    // Cells 40 times wider than thick: the stiffness bound behind the mass
    // scaling is reached, and local damping must not destabilize the scheme.
    let src = COLUMN
        .replace("size = [1.0, 1.0, 10.0]", "size = [1.0, 1.0, 0.25]")
        .replace("cells = [1, 1, 20]", "cells = [1, 1, 10]")
        .replace("[[material]]", "[history]\ninterval = 10\n[[material]]");
    let (sim, st) = run(&src, DeviceChoice::Cpu, "flat");
    let (rho, g, h) = (2000.0, 9.81, 0.25);
    let m = 1.0e8 / 1.5 + 4.0 * (1.0e8 / 2.5) / 3.0;
    let top = (0..sim.part.node_count())
        .find(|&n| sim.part.pos[3 * n + 2] == h)
        .unwrap();
    let exact = -rho * g * h * h / (2.0 * m);
    let uz = st.disp[3 * top + 2];
    assert!((uz - exact).abs() < 1e-3 * exact.abs(), "settlement {uz} vs {exact}");
}

type Fields = (
    std::collections::BTreeMap<u64, Vec<f64>>,
    std::collections::BTreeMap<u64, Vec<f64>>,
);

/// Run a model on `ranks` thread ranks and gather the displacement of every
/// node and the tetrahedron stresses of every cell by global index.
/// Copies of a shared node on different ranks must be identical.
fn run_ranks(src: &str, ranks: usize, name: &str) -> Fields {
    let model = Model::parse(src).unwrap();
    let out = out_dir(name);
    let per_rank = vistrum::comm::with_threads(ranks, |comm| {
        let opts = Options {
            device: DeviceChoice::Cpu,
            output: out.clone(),
            quiet: true,
            ..Default::default()
        };
        let mut sim = Simulation::new(model.clone(), comm, opts)?;
        let res = sim.run()?;
        assert!(res.iter().all(|r| r.converged), "{name}: {res:?}");
        Ok((sim.part.node_gid.clone(), sim.part.cell_gid.clone(), sim.state()?))
    })
    .unwrap();
    let (mut disp, mut sig) = Fields::default();
    for (nodes, cells, st) in per_rank {
        for (l, &g) in nodes.iter().enumerate() {
            let d = st.disp[3 * l..3 * l + 3].to_vec();
            if let Some(prev) = disp.insert(g, d.clone()) {
                assert_eq!(prev, d, "{name}: copies of node {g} differ");
            }
        }
        for (l, &g) in cells.iter().enumerate() {
            sig.insert(g, st.zsig[l * 60..(l + 1) * 60].to_vec());
        }
    }
    (disp, sig)
}

#[test]
fn results_do_not_depend_on_the_number_of_ranks() {
    let src = r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [8.0, 8.0, 8.0]
cells = [8, 8, 8]
[settings]
gravity = [0.0, 0.0, -9.81]
[[group]]
name = "cavity"
region = { sphere = { center = [4.0, 4.0, 4.0], radius = 1.8 } }
[[material]]
name = "rock"
model = "mohr-coulomb"
density = 2000.0
young = 1.0e8
poisson = 0.25
cohesion = 1.0e5
friction = 30.0
dilation = 5.0
tension = 5.0e4
[[stage]]
name = "excavate"
assign = [{ material = "rock" }, { material = "none", region = { group = "cavity" } }]
fix = [
  { region = { z = [0.0, 0.0] }, dof = "xyz" },
  { region = { x = [0.0, 0.0] }, dof = "x" },
  { region = { x = [8.0, 8.0] }, dof = "x" },
  { region = { y = [0.0, 0.0] }, dof = "y" },
  { region = { y = [8.0, 8.0] }, dof = "y" },
]
pressure = [{ region = { sphere = { center = [4.0, 4.0, 4.0], radius = 2.2 } }, value = 6.0e5 }]
solve = { ratio = 1.0e-6 }
"#;
    let one = run_ranks(src, 1, "ranks1");
    for n in [2, 3, 5, 8] {
        let many = run_ranks(src, n, &format!("ranks{n}"));
        assert!(one.0 == many.0, "{n} ranks: displacements differ");
        assert!(one.1 == many.1, "{n} ranks: stresses differ");
    }
}

#[test]
fn split_gmsh_meshes_and_partition_files_match_one_rank() {
    let (dir, header) = gmsh_model("splitmesh", &box_msh([2.0, 2.0, 2.0], [4, 4, 4], Shape::Tet, 0.2));
    let body = r#"
[settings]
gravity = [0.0, 0.0, -9.81]
[[material]]
name = "soil"
model = "mohr-coulomb"
density = 1800.0
young = 5.0e7
poisson = 0.3
cohesion = 5.0e3
friction = 25.0
[[stage]]
name = "load"
assign = [{ material = "soil" }]
fix = [
  { region = { z = [0.0, 0.0] }, dof = "xyz" },
  { region = { x = [0.0, 0.0] }, dof = "x" },
  { region = { x = [2.0, 2.0] }, dof = "x" },
  { region = { y = [0.0, 0.0] }, dof = "y" },
  { region = { y = [2.0, 2.0] }, dof = "y" },
]
pressure = [{ region = { set = "top", x = [0.0, 1.0] }, value = 3.0e4 }]
solve = { ratio = 1.0e-6 }
"#;
    let src = format!("{header}{body}");
    let one = run_ranks(&src, 1, "split1");
    for n in [4, 7] {
        let many = run_ranks(&src, n, &format!("split{n}"));
        assert!(one == many, "{n} ranks of the Gmsh mesh differ from one rank");
    }
    // The same mesh split into files beforehand.
    let mesh = vistrum::gmsh::read(&dir.join("mesh.msh")).unwrap();
    let sp = vistrum::partition::Splitter::new(&mesh, 4);
    let parts = dir.join("parts");
    std::fs::create_dir_all(&parts).unwrap();
    for r in 0..4 {
        sp.part(r).save(&parts.join(format!("part_{r:05}.bin"))).unwrap();
    }
    std::fs::write(parts.join("parts.json"), serde_json::to_vec(&sp.info()).unwrap()).unwrap();
    let src = format!(
        "[mesh]\ntype = \"parts\"\ndir = \"{}\"\n{body}",
        parts.display().to_string().replace('\\', "/")
    );
    assert!(one == run_ranks(&src, 4, "parts4"), "partition files differ from one rank");
}

/// Sample under confining pressure p and axial pressure q (load control),
/// first elastic, then Mohr-Coulomb with cohesion c and friction 30 degrees
/// in a factor-of-safety stage.
fn safety_model(c: f64, p: f64, q: f64) -> String {
    format!(
        r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [1.0, 1.0, 2.0]
cells = [1, 1, 2]
[[material]]
name = "elastic"
model = "elastic"
young = 1.0e8
poisson = 0.25
[[material]]
name = "rock"
model = "mohr-coulomb"
young = 1.0e8
poisson = 0.25
cohesion = {c}
friction = 30.0
tension = 1.0e10
[[stage]]
name = "load"
assign = [{{ material = "elastic" }}]
fix = [
  {{ region = {{ z = [0.0, 0.0] }}, dof = "z" }},
  {{ region = {{ x = [0.0, 0.0], y = [0.0, 0.0], z = [0.0, 0.0] }}, dof = "xy" }},
  {{ region = {{ x = [1.0, 1.0], y = [0.0, 0.0], z = [0.0, 0.0] }}, dof = "y" }},
]
pressure = [
  {{ region = {{ x = [0.0, 0.0] }}, value = {p} }},
  {{ region = {{ x = [1.0, 1.0] }}, value = {p} }},
  {{ region = {{ y = [0.0, 0.0] }}, value = {p} }},
  {{ region = {{ y = [1.0, 1.0] }}, value = {p} }},
  {{ region = {{ z = [2.0, 2.0] }}, value = {q} }},
]
solve = {{ ratio = 1.0e-7 }}
[[stage]]
name = "safety"
assign = [{{ material = "rock" }}]
factor_of_safety = {{}}
"#
    )
}

/// The factor F at which the reduced strength equals q.
fn exact_safety(c: f64, p: f64, q: f64) -> f64 {
    let strength = |f: f64| {
        let phi = (30f64.to_radians().tan() / f).atan();
        let nphi = (1.0 + phi.sin()) / (1.0 - phi.sin());
        nphi * p + 2.0 * (c / f) * nphi.sqrt() - q
    };
    let (mut lo, mut hi) = (0.01, 100.0);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if strength(mid) > 0.0 { lo = mid } else { hi = mid }
    }
    lo
}

#[test]
fn factor_of_safety_matches_the_exact_strength() {
    let (p, q) = (1.0e5, 4.0e5);
    // Strong (search upward from 1) and weak (downward) samples.
    for (c, name) in [(1.0e5, "fos_strong"), (2.0e4, "fos_weak")] {
        let exact = exact_safety(c, p, q);
        let (sim, st) = run(&safety_model(c, p, q), DeviceChoice::Cpu, name);
        let idx: serde_json::Value =
            serde_json::from_slice(&std::fs::read(out_path(name).join("run.json")).unwrap()).unwrap();
        let safety = &idx["stages"][1]["safety"];
        let f = safety["factor"].as_f64().unwrap();
        let unstable = safety["unstable"].as_f64().unwrap();
        assert!(f < unstable && (unstable - f) / f <= 0.005, "{name}: bracket {f} {unstable}");
        assert!(
            (f / exact - 1.0).abs() < 0.01,
            "{name}: factor of safety {f}, exact {exact}"
        );
        assert_eq!(exact > 1.0, safety["trials"][0]["equilibrium"] == true);
        // The result shows the failure: cells yielding in shear.
        let file = out_path(name).join(idx["stages"][1]["file"].as_str().unwrap());
        let stats = vistrum::vtu::statistics(&file, None).unwrap();
        assert!(
            stats.cell_counts["state"].keys().any(|s| s & 1 != 0),
            "{name}: no shear failure in {:?}",
            stats.cell_counts
        );
        // The model continues from the state before the strength reduction.
        for lz in 0..sim.part.cell_count() {
            let s = cell_stress(&sim, &st, lz);
            assert!((s[2] + q).abs() < 1e-3 * q && (s[0] + p).abs() < 1e-3 * q, "{name}: {s:?}");
        }
    }
}

#[test]
fn initial_stresses_of_layered_ground_are_in_equilibrium() {
    // Two layers under gravity, stresses set from the weight of the ground
    // above (value at the top of each layer plus unit weight times depth).
    let (g, upper, lower) = (9.81, 1800.0, 2200.0);
    let src = format!(
        r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [1.0, 1.0, 10.0]
cells = [1, 1, 20]
[settings]
gravity = [0.0, 0.0, -{g}]
[[group]]
name = "upper"
region = {{ z = [5.0, 10.0] }}
[[group]]
name = "lower"
region = {{ z = [0.0, 5.0] }}
[[material]]
name = "upper"
model = "elastic"
density = {upper}
young = 1.0e8
poisson = 0.25
[[material]]
name = "lower"
model = "elastic"
density = {lower}
young = 1.0e8
poisson = 0.25
[[stage]]
name = "in situ"
assign = [
  {{ material = "upper", region = {{ group = "upper" }} }},
  {{ material = "lower", region = {{ group = "lower" }} }},
]
initial_stress = [
  {{ region = {{ group = "upper" }}, elevation = 10.0, zz = [0.0, {wu}], k0 = {k0}, xy = 0.0 }},
  {{ region = {{ group = "lower" }}, elevation = 5.0, zz = [{top}, {wl}], k0 = {k0} }},
]
fix = [
  {{ region = {{ z = [0.0, 0.0] }}, dof = "xyz" }},
  {{ region = {{ x = [0.0, 0.0] }}, dof = "x" }},
  {{ region = {{ x = [1.0, 1.0] }}, dof = "x" }},
  {{ region = {{ y = [0.0, 0.0] }}, dof = "y" }},
  {{ region = {{ y = [1.0, 1.0] }}, dof = "y" }},
]
solve = {{ ratio = 1.0e-6 }}
"#,
        wu = upper * g,
        wl = lower * g,
        top = -upper * g * 5.0,
        k0 = 1.0 / 3.0,
    );
    let model = Model::parse(&src).unwrap();
    let mut sim = Simulation::new(
        model,
        &Serial,
        Options {
            device: DeviceChoice::Cpu,
            output: out_dir("insitu"),
            quiet: true,
            ..Default::default()
        },
    )
    .unwrap();
    let res = sim.run().unwrap();
    assert!(res[0].converged && res[0].steps <= 50, "{res:?}");
    let st = sim.state().unwrap();
    let umax = st.disp.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    assert!(umax < 1e-9, "displacement {umax}");
    for lz in 0..sim.part.cell_count() {
        let z = sim.part.centroid(lz)[2];
        let exact = if z > 5.0 {
            -upper * g * (10.0 - z)
        } else {
            -upper * g * 5.0 - lower * g * (5.0 - z)
        };
        let s = cell_stress(&sim, &st, lz);
        assert!((s[2] - exact).abs() < 1e-6 * exact.abs(), "zz at {z}: {} vs {exact}", s[2]);
        assert!((s[0] - exact / 3.0).abs() < 1e-6 * exact.abs(), "xx at {z}: {}", s[0]);
        assert!((s[1] - exact / 3.0).abs() < 1e-6 * exact.abs(), "yy at {z}: {}", s[1]);
    }
}

#[test]
fn strain_softening_falls_from_peak_to_residual_strength() {
    // The triaxial sample with cohesion softening from 100 kPa to 20 kPa over
    // 0.2% plastic shear strain: the axial stress peaks at the strength with
    // the peak cohesion and levels off at the strength with the residual one.
    let p = 1.0e5;
    let src = triaxial_steps(p, 16000)
        .replace(
            "model = \"mohr-coulomb\"",
            "model = \"strain-softening\"\ncohesion_table = [[0.0, 1.0e5], [0.002, 2.0e4]]",
        )
        .replace(
            "[[stage]]\nname = \"confine\"",
            "[history]\ninterval = 50\nforces = [{ name = \"base\", region = { z = [0.0, 0.0] } }]\n[[stage]]\nname = \"confine\"",
        );
    let (sim, st) = run(&src, DeviceChoice::Cpu, "softening");
    let nphi = 3.0f64;
    let strength = |c: f64| nphi * p + 2.0 * c * nphi.sqrt();
    let text = std::fs::read_to_string(out_path("softening").join("history.csv")).unwrap();
    let col = text.lines().next().unwrap().split(',').position(|h| h == "base_fz").unwrap();
    let fz: Vec<f64> = text
        .lines()
        .skip(1)
        .map(|l| l.split(',').nth(col).unwrap().parse::<f64>().unwrap())
        .collect();
    let peak = fz.iter().fold(0.0f64, |m, v| m.max(-v));
    assert!((peak / strength(1.0e5) - 1.0).abs() < 0.015, "peak {peak} vs {}", strength(1.0e5));
    let last = -fz.last().unwrap();
    assert!((last / strength(2.0e4) - 1.0).abs() < 0.01, "residual {last} vs {}", strength(2.0e4));
    let mut avg = 0.0;
    for lz in 0..sim.part.cell_count() {
        avg += cell_stress(&sim, &st, lz)[2] / sim.part.cell_count() as f64;
    }
    assert!((avg / -strength(2.0e4) - 1.0).abs() < 0.01, "cell stress {avg}");
    let kmax = (0..sim.part.cell_count())
        .map(|lz| st.zvar[lz * vistrum::device::ZV_STRIDE])
        .fold(0.0f64, f64::max);
    assert!(kmax >= 0.002, "plastic shear strain {kmax}");
}

#[test]
fn kernel_sine_matches_the_library() {
    for i in 0..=900 {
        let x = (i as f64 / 10.0).to_radians();
        let s = unsafe { vistrum::device::ffi::vt_sin(x) };
        assert!((s - x.sin()).abs() <= 2.0 * f64::EPSILON, "sin {x}: {s} vs {}", x.sin());
    }
}

/// The triaxial sample with a Hoek-Brown material.
fn hoek_brown_triaxial(p: f64) -> String {
    triaxial_steps(p, 12000).replace(
        "model = \"mohr-coulomb\"",
        "model = \"hoek-brown\"\nucs = 1.0e6\nmb = 2.0\ns = 0.1\na = 0.55",
    )
}

#[test]
fn hoek_brown_sample_reaches_the_envelope() {
    // sigma1 = sigma3 + ucs (mb sigma3 / ucs + s)^a, compression positive.
    for (p, name) in [(0.0, "hb_ucs"), (1.0e5, "hb_triax")] {
        let (sim, st) = run(&hoek_brown_triaxial(p), DeviceChoice::Cpu, name);
        let expected = -(p + 1.0e6 * (2.0 * p / 1.0e6 + 0.1f64).powf(0.55));
        let n = sim.part.cell_count();
        let avg: f64 = (0..n).map(|lz| cell_stress(&sim, &st, lz)[2]).sum::<f64>() / n as f64;
        assert!((avg / expected - 1.0).abs() < 0.01, "{name}: axial stress {avg} vs {expected}");
        assert!((0..n).all(|lz| st.zstate[lz] & 1 != 0), "{name}: all cells yield in shear");
    }
}

#[test]
fn hoek_brown_constants_from_gsi() {
    let src = hoek_brown_triaxial(0.0).replace(
        "mb = 2.0\ns = 0.1\na = 0.55",
        "gsi = 50.0\nmi = 10.0\ndisturbance = 0.2",
    );
    let model = Model::parse(&src).unwrap();
    let hb = model.material[0].hoek_brown().unwrap();
    let (gsi, mi, d) = (50.0f64, 10.0, 0.2);
    let mb = mi * ((gsi - 100.0) / (28.0 - 14.0 * d)).exp();
    let s = ((gsi - 100.0) / (9.0 - 3.0 * d)).exp();
    let a = 0.5 + ((-gsi / 15.0).exp() - (-20.0f64 / 3.0).exp()) / 6.0;
    assert_eq!(hb, [1.0e6, mb, s, a]);
    assert!((a - 0.5057).abs() < 1e-4 && (mb - 1.3750).abs() < 1e-4 && (s - 0.0026).abs() < 1e-4, "{hb:?}");
}

#[test]
fn kernel_log_and_exp_match_the_library() {
    for i in 1..2000 {
        let x = i as f64 * 0.0137;
        let l = unsafe { vistrum::device::ffi::vt_log(x) };
        assert!((l - x.ln()).abs() <= 4.0 * f64::EPSILON * x.ln().abs().max(1.0), "log {x}: {l}");
        let y = (i as f64 - 1000.0) * 0.021;
        let e = unsafe { vistrum::device::ffi::vt_exp(y) };
        assert!((e / y.exp() - 1.0).abs() <= 4.0 * f64::EPSILON, "exp {y}: {e} vs {}", y.exp());
    }
}

#[test]
fn weak_plane_slips_at_the_strength_of_the_plane() {
    // A plane with its normal at 60 degrees to the axis: slip when
    // sigma1 - sigma3 = (cj + sigma3 tan phij) / (cos t (sin t - tan phij cos t)).
    let (cj, phij, t) = (5.0e4, 20f64.to_radians(), 60f64.to_radians());
    for (p, name) in [(0.0, "uj_ucs"), (1.0e5, "uj_triax")] {
        let src = triaxial_steps(p, 12000).replace(
            "model = \"mohr-coulomb\"",
            "model = \"weak-plane\"\njoint_dip = 60.0\njoint_dip_direction = 90.0\n\
             joint_cohesion = 5.0e4\njoint_friction = 20.0\njoint_tension = 1.0e10",
        ).replace("cohesion = 1.0e5", "cohesion = 1.0e7");
        let (sim, st) = run(&src, DeviceChoice::Cpu, name);
        let mu = phij.tan();
        let expected = -(p + (cj + mu * p) / (t.cos() * (t.sin() - mu * t.cos())));
        let n = sim.part.cell_count();
        let avg: f64 = (0..n).map(|lz| cell_stress(&sim, &st, lz)[2]).sum::<f64>() / n as f64;
        assert!((avg / expected - 1.0).abs() < 0.01, "{name}: axial stress {avg} vs {expected}");
        assert!(
            (0..n).all(|lz| st.zstate[lz] & vistrum::device::ST_JSHEAR_NOW != 0),
            "{name}: all cells slip on the plane"
        );
        assert!((0..n).all(|lz| st.zstate[lz] & 1 == 0), "{name}: the matrix stays elastic");
        // The plane dips toward +x (dip direction 90 degrees): the top slides in
        // x; in y it moves only by the elastic lateral expansion.
        let top: Vec<usize> = (0..sim.part.node_count()).filter(|&k| sim.part.pos[3 * k + 2] == 2.0).collect();
        let ux = top.iter().map(|&k| st.disp[3 * k].abs()).fold(0.0, f64::max);
        let uy = top.iter().map(|&k| st.disp[3 * k + 1].abs()).fold(0.0, f64::max);
        assert!(ux > 20.0 * uy, "{name}: top displacement x {ux}, y {uy}");
    }
}

/// A 1 m cube of normally consolidated modified Cam-clay (lambda 0.2,
/// kappa 0.05, M 1.2, v = 2.5 on the normal consolidation line at 1 kPa)
/// starting at an isotropic 100 kPa, with rollers on the faces x, y, z = 0,
/// and the given further stages.
fn cam_clay_cube(stages: &str) -> String {
    format!(
        r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [1.0, 1.0, 1.0]
cells = [2, 2, 2]
[[material]]
name = "clay"
model = "cam-clay"
lambda = 0.2
kappa = 0.05
critical_state_ratio = 1.2
preconsolidation_pressure = 1.0e5
reference_pressure = 1.0e3
reference_volume = 2.5
bulk_max = 1.0e8
poisson = 0.3
[[stage]]
name = "start"
assign = [{{ material = "clay" }}]
initial_stress = [{{ xx = -1.0e5, yy = -1.0e5, zz = -1.0e5 }}]
fix = [
  {{ region = {{ x = [0.0, 0.0] }}, dof = "x" }},
  {{ region = {{ y = [0.0, 0.0] }}, dof = "y" }},
  {{ region = {{ z = [0.0, 0.0] }}, dof = "z" }},
]
pressure = [
  {{ region = {{ x = [1.0, 1.0] }}, value = 1.0e5 }},
  {{ region = {{ y = [1.0, 1.0] }}, value = 1.0e5 }},
  {{ region = {{ z = [1.0, 1.0] }}, value = 1.0e5 }},
]
solve = {{ ratio = 1.0e-7 }}
{stages}"#
    )
}

/// Isotropic compression (or swelling) at the given rate of the three free
/// faces, in m per step.
fn cam_clay_isotropic(name: &str, rate: f64, steps: usize) -> String {
    format!(
        r#"[[stage]]
name = "{name}"
fix = [
  {{ region = {{ x = [1.0, 1.0] }}, dof = "x", velocity = [{v}, 0.0, 0.0] }},
  {{ region = {{ y = [1.0, 1.0] }}, dof = "y", velocity = [0.0, {v}, 0.0] }},
  {{ region = {{ z = [1.0, 1.0] }}, dof = "z", velocity = [0.0, 0.0, {v}] }},
]
solve = {{ steps = {steps} }}
"#,
        v = -rate
    )
}

/// Mean pressure, von Mises stress, preconsolidation pressure and
/// specific volume of each cell.
fn cam_clay_states(sim: &Simulation, st: &State) -> Vec<[f64; 4]> {
    (0..sim.part.cell_count())
        .map(|lz| {
            let s = cell_stress(sim, st, lz);
            let p = -(s[0] + s[1] + s[2]) / 3.0;
            let d = [s[0] + p, s[1] + p, s[2] + p];
            let q = (1.5 * (d.iter().map(|x| x * x).sum::<f64>() + 2.0 * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5])))
                .sqrt();
            let zv = &st.zvar[lz * vistrum::device::ZV_STRIDE..];
            [p, q, zv[2], zv[3]]
        })
        .collect()
}

#[test]
fn cam_clay_follows_the_consolidation_and_swelling_lines() {
    let (lambda, kappa, p1, v1) = (0.2, 0.05, 1.0e3, 2.5f64);
    // Loading: on the normal consolidation line, with pc = p.
    let load = cam_clay_isotropic("load", 2.0e-6, 30000);
    let (sim, st) = run(&cam_clay_cube(&load), DeviceChoice::Cpu, "cc_load");
    for [p, q, pc, v] in cam_clay_states(&sim, &st) {
        assert!(p > 3.0e5 && q < 1e-4 * p, "p {p}, q {q}");
        assert!((pc / p - 1.0).abs() < 0.005, "pc {pc} vs p {p}");
        let ncl = v1 - lambda * (p / p1).ln();
        assert!((v - ncl).abs() < 0.002, "v {v} vs {ncl} at p {p}");
    }
    // Unloading: on the swelling line through pc, which stays.
    let unload = format!("{load}{}", cam_clay_isotropic("unload", -2.0e-6, 6000));
    let (sim, st) = run(&cam_clay_cube(&unload), DeviceChoice::Cpu, "cc_unload");
    for [p, _, pc, v] in cam_clay_states(&sim, &st) {
        assert!(p < 0.7 * pc, "p {p}, pc {pc}");
        let url = v1 - lambda * (pc / p1).ln() + kappa * (pc / p).ln();
        assert!((v - url).abs() < 0.002, "v {v} vs {url} at p {p}, pc {pc}");
    }
}

/// Axial strain against deviatoric stress in a drained triaxial test on
/// normally consolidated modified Cam-clay at cell pressure p0, integrated
/// along the stress path p = p0 + q / 3 with pc on the yield surface and v
/// on the swelling line through it. Returns q at axial strain `target`.
#[allow(clippy::too_many_arguments)]
fn cam_clay_triaxial_reference(p0: f64, lambda: f64, kappa: f64, m: f64, p1: f64, v1: f64, nu: f64, target: f64) -> f64 {
    let state = |q: f64| {
        let p = p0 + q / 3.0;
        let pc = p + q * q / (m * m * p);
        (p, pc, v1 - lambda * (pc / p1).ln() + kappa * (pc / p).ln())
    };
    let (dq, mut q, mut ea) = (0.5, 0.0, 0.0);
    loop {
        let ((p, pc, v), (pn, pcn, vn)) = (state(q), state(q + dq));
        let (pm, qm, vm) = (0.5 * (p + pn), q + 0.5 * dq, 0.5 * (v + vn));
        let eta = qm / pm;
        let g = 1.5 * vm * pm / kappa * (1.0 - 2.0 * nu) / (1.0 + nu);
        let devp = (lambda - kappa) / vm * (pcn / pc).ln();
        let deq = dq / (3.0 * g) + 2.0 * eta / (m * m - eta * eta) * devp;
        let dea = deq - (vn - v) / vm / 3.0;
        if ea + dea >= target {
            return q + dq * (target - ea) / dea;
        }
        ea += dea;
        q += dq;
    }
}

#[test]
fn cam_clay_drained_triaxial_approaches_the_critical_state() {
    // Constant cell pressure p0 = 100 kPa, 40 % axial strain. The stress path
    // dq/dp = 3 meets the critical state line q = M p at q = M p0 / (1 - M / 3)
    // = 200 kPa, approached only asymptotically; on the way the state stays on
    // the yield surface and on the swelling line through pc.
    let (lambda, kappa, m, p1, v1) = (0.2, 0.05, 1.2, 1.0e3, 2.5f64);
    let shear = r#"[[stage]]
name = "shear"
fix = [{ region = { z = [1.0, 1.0] }, dof = "z", velocity = [0.0, 0.0, -4.0e-6] }]
solve = { steps = 100000 }
"#;
    let (sim, st) = run(&cam_clay_cube(shear), DeviceChoice::Cpu, "cc_triax");
    let expected = cam_clay_triaxial_reference(1.0e5, lambda, kappa, m, p1, v1, 0.3, 0.4);
    assert!(expected > 0.9 * 2.0e5 && expected < 2.0e5, "reference q {expected}");
    for [p, q, pc, v] in cam_clay_states(&sim, &st) {
        assert!((q / expected - 1.0).abs() < 0.005, "q {q} vs {expected}");
        assert!((p - 1.0e5 - q / 3.0).abs() < 1e-3 * p, "p {p}, q {q}");
        let f = q * q + m * m * p * (p - pc);
        assert!(f.abs() < 1e-3 * m * m * p * p, "yield function {f} at p {p}, q {q}, pc {pc}");
        let url = v1 - lambda * (pc / p1).ln() + kappa * (pc / p).ln();
        assert!((v - url).abs() < 0.002, "v {v} vs {url}");
    }
    assert!((0..sim.part.cell_count()).all(|lz| st.zstate[lz] & 1 != 0), "all cells yield");
}

#[test]
fn pore_water_adds_its_weight_and_acts_on_effective_stress() {
    // A 10 m column (dry density 1600, porosity 0.4, so 2000 saturated) with
    // a water table at z = 6.25: total stress from the dry weight above and
    // the saturated weight below, hydrostatic pore pressure, and effective
    // stresses with sxx' = szz' nu / (1 - nu).
    let (g, rd, n, rw, zw) = (9.81, 1600.0, 0.4, 1000.0, 6.25);
    let src = format!(
        r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [1.0, 1.0, 10.0]
cells = [1, 1, 20]
[settings]
gravity = [0.0, 0.0, -{g}]
[[material]]
name = "soil"
model = "elastic"
density = {rd}
porosity = {n}
young = 1.0e8
poisson = 0.25
[[stage]]
name = "gravity"
assign = [{{ material = "soil" }}]
water_table = {zw}
fix = [
  {{ region = {{ z = [0.0, 0.0] }}, dof = "xyz" }},
  {{ region = {{ x = [0.0, 0.0] }}, dof = "x" }},
  {{ region = {{ x = [1.0, 1.0] }}, dof = "x" }},
  {{ region = {{ y = [0.0, 0.0] }}, dof = "y" }},
  {{ region = {{ y = [1.0, 1.0] }}, dof = "y" }},
]
solve = {{ ratio = 1.0e-7 }}
"#
    );
    let (sim, st) = run(&src, DeviceChoice::Cpu, "water_column");
    let rs = rd + n * rw;
    let scale = rs * g * 10.0;
    for lz in 0..sim.part.cell_count() {
        let zc = sim.part.centroid(lz)[2];
        let total = if zc > zw { -rd * g * (10.0 - zc) } else { -g * (rd * (10.0 - zw) + rs * (zw - zc)) };
        let s = cell_stress(&sim, &st, lz);
        assert!((s[2] - total).abs() < 1e-3 * scale, "z {zc}: szz {} vs {total}", s[2]);
        if (zc - zw).abs() < 0.3 {
            continue; // the cell cut by the water table
        }
        let p = rw * g * (zw - zc).max(0.0);
        let pz = vistrum::solver::cell_pore_pressure(&sim.part, &st.pp, lz);
        assert!((pz - p).abs() < 1e-9 * scale, "z {zc}: pore pressure {pz} vs {p}");
        let e = vistrum::output::cell_effective_stress(&sim, &st, lz);
        assert!((e[2] - (total + p)).abs() < 1e-3 * scale, "z {zc}: szz' {} vs {}", e[2], total + p);
        assert!((e[0] - e[2] / 3.0).abs() < 1e-3 * scale, "z {zc}: sxx' {} vs {}", e[0], e[2] / 3.0);
    }
}

#[test]
fn mohr_coulomb_strength_follows_the_effective_stress() {
    // Uniform pore pressure u: failure at s1 = Nphi (s3 - u) + 2 c sqrt(Nphi) + u
    // (total stresses, compression positive).
    let (p, u, c) = (1.0e5, 4.0e4, 1.0e5);
    let src = triaxial_steps(p, 12000).replace(
        "name = \"confine\"\n",
        &format!("name = \"confine\"\npore_pressure = [{{ value = {u} }}]\n"),
    );
    let (sim, st) = run(&src, DeviceChoice::Cpu, "triax_water");
    let nphi = 3.0f64;
    let expected = -(nphi * (p - u) + 2.0 * c * nphi.sqrt() + u);
    let n = sim.part.cell_count();
    let avg: f64 = (0..n).map(|lz| cell_stress(&sim, &st, lz)[2]).sum::<f64>() / n as f64;
    assert!((avg / expected - 1.0).abs() < 0.01, "axial stress {avg} vs {expected}");
    assert!((0..n).all(|lz| st.zstate[lz] & 1 != 0), "all cells yield in shear");
}

#[test]
fn hydrostatic_face_pressure_has_the_resultant_of_the_water() {
    // Water 10 m deep against the face x = 0: the cell stresses carry
    // rho_w g H^2 / 2 per unit width.
    let (rw, g) = (1000.0, 9.81);
    let src = format!(
        r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [1.0, 1.0, 10.0]
cells = [1, 1, 20]
[[material]]
name = "block"
model = "elastic"
young = 1.0e8
poisson = 0.25
[[stage]]
name = "water"
assign = [{{ material = "block" }}]
fix = [
  {{ region = {{ x = [1.0, 1.0] }}, dof = "x" }},
  {{ region = {{ y = [0.0, 0.0] }}, dof = "y" }},
  {{ region = {{ y = [1.0, 1.0] }}, dof = "y" }},
  {{ region = {{ z = [0.0, 0.0] }}, dof = "z" }},
]
pressure = [{{ region = {{ x = [0.0, 0.0] }}, value = [{top}, {grad}], elevation = 0.0 }}]
solve = {{ ratio = 1.0e-8 }}
"#,
        top = rw * g * 10.0,
        grad = -rw * g,
    );
    let (sim, st) = run(&src, DeviceChoice::Cpu, "water_face");
    let force: f64 = (0..sim.part.cell_count()).map(|lz| cell_stress(&sim, &st, lz)[0] * 0.5).sum();
    let exact = -rw * g * 10.0 * 10.0 / 2.0;
    assert!((force / exact - 1.0).abs() < 1e-3, "resultant {force} vs {exact}");
}

/// The fluid flow of the last stage of a test run, from its run index.
fn flow_result(name: &str) -> vistrum::solver::Flow {
    let idx: vistrum::output::RunIndex =
        serde_json::from_slice(&std::fs::read(out_path(name).join("run.json")).unwrap()).unwrap();
    idx.stages.last().unwrap().flow.clone().expect("stage with flow")
}

#[test]
fn steady_flow_through_two_layers_loses_head_in_proportion_to_resistance() {
    // Upward flow from a head of 15 m at the base to 10 m at the top through
    // 5 m of K = 1e-6 m/s under 5 m of K = 4e-6 m/s: the lower layer takes
    // 4 m of the head loss; discharge K1 4 m / 5 m per square meter.
    let (rw, g) = (1000.0, 9.81);
    let src = format!(
        r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [1.0, 1.0, 10.0]
cells = [1, 1, 20]
[settings]
gravity = [0.0, 0.0, -{g}]
[[group]]
name = "lower"
region = {{ z = [0.0, 5.0] }}
[[group]]
name = "upper"
region = {{ z = [5.0, 10.0] }}
[[material]]
name = "silt"
model = "elastic"
young = 1.0e8
poisson = 0.25
hydraulic_conductivity = 1.0e-6
[[material]]
name = "sand"
model = "elastic"
young = 1.0e8
poisson = 0.25
hydraulic_conductivity = 4.0e-6
[[stage]]
name = "seepage"
assign = [
  {{ material = "silt", region = {{ group = "lower" }} }},
  {{ material = "sand", region = {{ group = "upper" }} }},
]
water_table = 10.0
pore_pressure = [
  {{ region = {{ z = [0.0, 0.0] }}, value = {pb}, fix = true }},
  {{ region = {{ z = [10.0, 10.0] }}, value = 0.0, fix = true }},
]
flow = {{ ratio = 1.0e-9 }}
solve = {{ steps = 0 }}
"#,
        pb = rw * g * 15.0,
    );
    let (sim, st) = run(&src, DeviceChoice::Cpu, "flow_layers");
    for n in 0..sim.part.node_count() {
        let z = sim.part.pos[3 * n + 2];
        let h = if z <= 5.0 { 15.0 - 0.8 * z } else { 11.0 - 0.2 * (z - 5.0) };
        let p = rw * g * (h - z);
        assert!((st.pp[n] - p).abs() < 1e-5 * rw * g * 15.0, "z {z}: p {} vs {p}", st.pp[n]);
    }
    let f = flow_result("flow_layers");
    let q = 1.0e-6 * 4.0 / 5.0;
    assert!(f.steady && f.converged, "{f:?}");
    assert!((f.inflow / q - 1.0).abs() < 1e-4 && (f.outflow / q - 1.0).abs() < 1e-4, "{f:?} vs {q}");
}

#[test]
fn transient_pore_pressure_diffusion_matches_the_series_solution() {
    // A 10 m column, initially at zero pore pressure, drained at the top at
    // p0 and closed at the base: consolidation coefficient c = k Kw / n of a
    // rigid skeleton, compared at c t / L^2 = 0.2.
    let (k, n, kw, l, p0) = (1.0e-10, 0.5, 2.0e9, 10.0, 1.0e5);
    let c = k * kw / n;
    let t = 0.2 * l * l / c;
    let src = format!(
        r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [1.0, 1.0, {l}]
cells = [1, 1, 40]
[water]
bulk = {kw}
[[material]]
name = "soil"
model = "elastic"
young = 1.0e8
poisson = 0.25
porosity = {n}
mobility = {k}
[[stage]]
name = "drain"
assign = [{{ material = "soil" }}]
pore_pressure = [
  {{ value = 0.0 }},
  {{ region = {{ z = [{l}, {l}] }}, value = {p0}, fix = true }},
]
flow = {{ time = {t} }}
solve = {{ steps = 0 }}
"#
    );
    let (sim, st) = run(&src, DeviceChoice::Cpu, "flow_diffusion");
    let f = flow_result("flow_diffusion");
    assert!((f.time / t - 1.0).abs() < 1e-12, "{f:?}");
    for i in 0..sim.part.node_count() {
        let y = l - sim.part.pos[3 * i + 2];
        let mut series = 0.0;
        for m in 0..200 {
            let a = (2 * m + 1) as f64 * std::f64::consts::PI / 2.0;
            series += 2.0 / a * (a * y / l).sin() * (-a * a * c * t / (l * l)).exp();
        }
        let exact = p0 * (1.0 - series);
        assert!((st.pp[i] - exact).abs() < 0.005 * p0, "y {y}: p {} vs {exact}", st.pp[i]);
    }
}

#[test]
fn unconfined_flow_through_a_dam_has_the_dupuit_discharge() {
    // A 10 m long, 10 m high rectangular dam with water 8 m deep upstream and
    // 2 m downstream, a seepage face above the tailwater: the discharge per
    // unit width is exactly K (h1^2 - h2^2) / (2 L).
    let (rw, g, kc) = (1000.0, 9.81, 1.0e-5);
    let src = format!(
        r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [10.0, 1.0, 10.0]
cells = [20, 1, 20]
[settings]
gravity = [0.0, 0.0, -{g}]
[[material]]
name = "fill"
model = "elastic"
young = 1.0e8
poisson = 0.25
porosity = 0.3
hydraulic_conductivity = {kc}
[[stage]]
name = "seepage"
assign = [{{ material = "fill" }}]
water_table = 8.0
pore_pressure = [
  {{ region = {{ x = [0.0, 0.0], z = [0.0, 8.0] }}, value = [{p1}, {grad}], fix = true }},
  {{ region = {{ x = [10.0, 10.0], z = [0.0, 2.0] }}, value = [{p2}, {grad}], fix = true }},
]
seepage = [{{ region = {{ x = [10.0, 10.0], z = [2.0, 10.0] }} }}]
flow = {{ ratio = 1.0e-7 }}
solve = {{ steps = 0 }}
"#,
        p1 = rw * g * 8.0,
        p2 = rw * g * 2.0,
        grad = -rw * g,
    );
    run(&src, DeviceChoice::Cpu, "flow_dam");
    let f = flow_result("flow_dam");
    let q = kc * (8.0 * 8.0 - 2.0 * 2.0) / (2.0 * 10.0);
    assert!(f.steady && f.converged, "{f:?}");
    assert!((f.inflow / f.outflow - 1.0).abs() < 1e-3, "{f:?}");
    assert!((f.outflow / q - 1.0).abs() < 0.03, "discharge {} vs {q}", f.outflow);
}

#[test]
fn undrained_loading_raises_the_pore_pressure_by_skempton_b() {
    // Isotropic total stress increase ds on saturated soil without
    // drainage: dp = B ds with B = M / (K + M), M = Kw / n.
    let (k, kw, n, ds) = (1.0e7, 2.0e7, 0.4, 1.0e5);
    let src = format!(
        r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [1.0, 1.0, 1.0]
cells = [2, 2, 2]
[water]
bulk = {kw}
[[material]]
name = "soil"
model = "elastic"
bulk = {k}
shear = 6.0e6
porosity = {n}
[[stage]]
name = "load"
assign = [{{ material = "soil" }}]
pore_pressure = [{{ value = 0.0 }}]
undrained = true
fix = [
  {{ region = {{ x = [0.0, 0.0] }}, dof = "x" }},
  {{ region = {{ y = [0.0, 0.0] }}, dof = "y" }},
  {{ region = {{ z = [0.0, 0.0] }}, dof = "z" }},
]
pressure = [
  {{ region = {{ x = [1.0, 1.0] }}, value = {ds} }},
  {{ region = {{ y = [1.0, 1.0] }}, value = {ds} }},
  {{ region = {{ z = [1.0, 1.0] }}, value = {ds} }},
]
solve = {{ ratio = 1.0e-9 }}
"#
    );
    let (sim, st) = run(&src, DeviceChoice::Cpu, "undrained_b");
    let m = kw / n;
    let dp = ds * m / (k + m);
    for (i, &p) in st.pp.iter().enumerate() {
        assert!((p / dp - 1.0).abs() < 1e-4, "node {i}: p {p} vs {dp}");
    }
    for lz in 0..sim.part.cell_count() {
        let e = vistrum::output::cell_effective_stress(&sim, &st, lz);
        let t = cell_stress(&sim, &st, lz);
        assert!((e[0] + ds - dp).abs() < 1e-4 * ds && (t[0] + ds).abs() < 1e-4 * ds, "{e:?} {t:?}");
    }
}

#[test]
fn consolidation_of_a_loaded_column_follows_terzaghi() {
    // 10 m of soil drained at the top, loaded by q there without drainage
    // (pore pressure u0 = q M / (M + Eoed)), then consolidating for a time
    // factor cv t / H^2 = 0.2, cv = k / (1 / M + 1 / Eoed).
    let (q, h, kw, n, k) = (1.0e5, 10.0, 6.0e7, 0.5, 1.0e-9);
    let (bulk, shear) = (1.0e7 / (3.0 * 0.5), 1.0e7 / 2.5);
    let eoed = bulk + 4.0 * shear / 3.0;
    let m = kw / n;
    let u0 = q * m / (m + eoed);
    let cv = k / (1.0 / m + 1.0 / eoed);
    let tv = 0.2;
    let t = tv * h * h / cv;
    let src = format!(
        r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [1.0, 1.0, {h}]
cells = [1, 1, 20]
[water]
bulk = {kw}
[[material]]
name = "clay"
model = "elastic"
bulk = {bulk}
shear = {shear}
porosity = {n}
mobility = {k}
[[stage]]
name = "load"
assign = [{{ material = "clay" }}]
pore_pressure = [
  {{ value = 0.0 }},
  {{ region = {{ z = [{h}, {h}] }}, value = 0.0, fix = true }},
]
fix = [
  {{ region = {{ z = [0.0, 0.0] }}, dof = "xyz" }},
  {{ region = {{ x = [0.0, 0.0] }}, dof = "x" }},
  {{ region = {{ x = [1.0, 1.0] }}, dof = "x" }},
  {{ region = {{ y = [0.0, 0.0] }}, dof = "y" }},
  {{ region = {{ y = [1.0, 1.0] }}, dof = "y" }},
]
pressure = [{{ region = {{ z = [{h}, {h}] }}, value = {q} }}]
undrained = true
solve = {{ ratio = 1.0e-8 }}
[[stage]]
name = "consolidate"
consolidation = {{ time = {t} }}
solve = {{ steps = 0 }}
"#
    );
    let (sim, st) = run(&src, DeviceChoice::Cpu, "terzaghi");
    let terms = |y: f64| -> (f64, f64) {
        let (mut p, mut u) = (0.0, 0.0);
        for j in 0..200 {
            let a = (2 * j + 1) as f64 * std::f64::consts::PI / 2.0;
            p += 2.0 / a * (a * y / h).sin() * (-a * a * tv).exp();
            u += 2.0 / (a * a) * (-a * a * tv).exp();
        }
        (u0 * p, 1.0 - u)
    };
    for i in 0..sim.part.node_count() {
        let y = h - sim.part.pos[3 * i + 2];
        let (exact, _) = terms(y);
        assert!((st.pp[i] - exact).abs() < 0.01 * u0, "depth {y}: p {} vs {exact}", st.pp[i]);
    }
    // Settlement since loading, from the effective stress q - p in 1D:
    // (q - u0 (1 - U)) H / Eoed with U the degree of consolidation.
    let (_, degree) = terms(0.0);
    let top = (0..sim.part.node_count()).find(|&i| sim.part.pos[3 * i + 2] == h).unwrap();
    let expected = -(q - u0 * (1.0 - degree)) * h / eoed;
    assert!((st.disp[3 * top + 2] / expected - 1.0).abs() < 0.01, "settlement {} vs {expected}", st.disp[3 * top + 2]);
}

/// A 10 m soil column (shear wave speed 100 m/s, density 2000) of the given
/// cells, moving in x only, with a base pulse of 0.01 m/s (Hann shape,
/// 0.05 s) and the given dynamic stage; histories at the top and the base.
fn shear_column(cells: usize, dynamic_stage: &str) -> String {
    let t = 0.05;
    let pts: Vec<String> = (0..=50)
        .map(|i| {
            let s = i as f64 * t / 50.0;
            format!("[{s}, {}]", 0.5 * (1.0 - (2.0 * std::f64::consts::PI * s / t).cos()))
        })
        .collect();
    format!(
        r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [1.0, 1.0, 10.0]
cells = [1, 1, {cells}]
[[material]]
name = "soil"
model = "elastic"
density = 2000.0
shear = 2.0e7
bulk = 3.3333333e7
[[motion]]
name = "pulse"
points = [{}]
[history]
interval = 5
points = [[0.0, 0.0, 10.0], [0.0, 0.0, 0.0]]
[[stage]]
name = "static"
assign = [{{ material = "soil" }}]
fix = [{{ dof = "yz" }}, {{ region = {{ z = [0.0, 0.0] }}, dof = "xyz" }}]
solve = {{ ratio = 1.0e-5 }}
{dynamic_stage}"#,
        pts.join(", ")
    )
}

/// Rows of the history of a test run's dynamic stage (stage 2), and the
/// column index of a header prefix.
fn history(name: &str) -> (Vec<String>, Vec<Vec<f64>>) {
    let text = std::fs::read_to_string(out_path(name).join("history.csv")).unwrap();
    let mut lines = text.lines();
    let header: Vec<String> = lines.next().unwrap().split(',').map(String::from).collect();
    let rows = lines
        .map(|l| l.split(',').map(|v| v.parse().unwrap()).collect::<Vec<f64>>())
        .filter(|r| r[1] == 2.0)
        .collect();
    (header, rows)
}

fn column(header: &[String], prefix: &str) -> usize {
    header.iter().position(|c| c.starts_with(prefix)).unwrap()
}

#[test]
fn shear_wave_doubles_at_the_free_surface_and_leaves_through_a_absorbing_base() {
    // Input through an absorbing base: an upgoing wave of the input velocity,
    // twice that at the free top after H / Cs (plus half the pulse), and
    // nothing left once the reflection has gone out through the base.
    let stage = r#"[[stage]]
name = "wave"
absorbing = [{ region = { z = [0.0, 0.0] }, velocity = [0.01, 0.0, 0.0], motion = "pulse" }]
dynamic = { time = 0.4 }
"#;
    run(&shear_column(40, stage), DeviceChoice::Cpu, "absorbing_wave");
    let (h, rows) = history("absorbing_wave");
    let (t, top, base) = (column(&h, "time"), column(&h, "p1_vx"), column(&h, "p2_vx"));
    let peak = rows.iter().max_by(|a, b| a[top].total_cmp(&b[top])).unwrap();
    assert!((peak[top] / 0.02 - 1.0).abs() < 0.01, "top peak {}", peak[top]);
    assert!((peak[t] - 0.125).abs() < 0.003, "arrival at {}", peak[t]);
    let late = rows.iter().filter(|r| r[t] > 0.32);
    let rest = late.fold(0.0f64, |m, r| m.max(r[top].abs()).max(r[base].abs()));
    assert!(rest < 0.01 * 0.02, "left after the wave: {rest}");
}

#[test]
fn free_vibration_has_the_column_period_and_rayleigh_decay() {
    // After a base pulse the column vibrates at f1 = Cs / (4 H) = 2.5 Hz,
    // with 5% Rayleigh damping there: logarithmic decrement
    // 2 pi xi / sqrt(1 - xi^2) per period of 0.4 / sqrt(1 - xi^2) s.
    let stage = r#"[[stage]]
name = "vibration"
fix = [{ region = { z = [0.0, 0.0] }, dof = "x", velocity = [0.01, 0.0, 0.0], motion = "pulse" }]
dynamic = { time = 3.2, rayleigh = { fraction = 0.05, frequency = 2.5 } }
"#;
    run(&shear_column(40, stage), DeviceChoice::Cpu, "vibration");
    let (h, rows) = history("vibration");
    let (t, top, base) = (column(&h, "time"), column(&h, "p1_ux"), column(&h, "p2_ux"));
    let u: Vec<(f64, f64)> = rows.iter().map(|r| (r[t], r[top] - r[base])).collect();
    let peaks: Vec<(f64, f64)> = (1..u.len() - 1)
        .filter(|&i| u[i].0 > 1.8 && u[i].1 > u[i - 1].1 && u[i].1 >= u[i + 1].1)
        .map(|i| u[i])
        .collect();
    assert!(peaks.len() >= 3, "{peaks:?}");
    let xi: f64 = 0.05;
    let cycles = (peaks.len() - 1) as f64;
    let (first, last) = (peaks[0], peaks[peaks.len() - 1]);
    let period = (last.0 - first.0) / cycles;
    let decrement = (first.1 / last.1).ln() / cycles;
    let (p, d) = (0.4 / (1.0 - xi * xi).sqrt(), 2.0 * std::f64::consts::PI * xi / (1.0 - xi * xi).sqrt());
    assert!((period / p - 1.0).abs() < 0.005, "period {period} vs {p}");
    assert!((decrement / d - 1.0).abs() < 0.01, "decrement {decrement} vs {d}");
}

#[test]
fn absorbing_base_keeps_a_column_at_rest_and_a_pressure_pulse_has_the_plane_wave_velocity() {
    // A 20 m column in equilibrium under gravity stays at rest when its base
    // becomes absorbing (it keeps the static reactions); then a pressure pulse
    // (Hann shape, 0.025 s) on the top sends a compression wave of particle
    // velocity p / (rho Cp) that passes the middle after 10 m / Cp plus half
    // the pulse.
    let (rho, g, k) = (2000.0f64, 2.0e7, 3.3333333e7);
    let d = 0.025;
    let pts: Vec<String> = (0..=50)
        .map(|i| {
            let s = i as f64 * d / 50.0;
            format!("[{s}, {}]", 0.5 * (1.0 - (2.0 * std::f64::consts::PI * s / d).cos()))
        })
        .collect();
    let pts = pts.join(", ");
    let src = format!(
        r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [1.0, 1.0, 20.0]
cells = [1, 1, 80]
[settings]
gravity = [0.0, 0.0, -9.81]
[[material]]
name = "soil"
model = "elastic"
density = {rho}
shear = {g}
bulk = {k}
[[motion]]
name = "pulse"
points = [{pts}]
[[motion]]
name = "sine"
sine = {{ frequency = 20.0, cycles = 0.5 }}
[history]
interval = 1
points = [[0.0, 0.0, 10.0], [0.0, 0.0, 20.0]]
[[stage]]
name = "gravity"
assign = [{{ material = "soil" }}]
fix = [
  {{ region = {{ x = [0.0, 0.0] }}, dof = "x" }},
  {{ region = {{ x = [1.0, 1.0] }}, dof = "x" }},
  {{ region = {{ y = [0.0, 0.0] }}, dof = "y" }},
  {{ region = {{ y = [1.0, 1.0] }}, dof = "y" }},
  {{ region = {{ z = [0.0, 0.0] }}, dof = "xyz" }},
]
solve = {{ ratio = 1.0e-9 }}
[[stage]]
name = "pulse"
absorbing = [{{ region = {{ z = [0.0, 0.0] }} }}]
pressure = [{{ region = {{ z = [20.0, 20.0] }}, value = 1.0e4, motion = "pulse" }}]
dynamic = {{ time = 0.15 }}
"#
    );
    let model = Model::parse(&src).unwrap();
    let sine = &model.motion[1];
    for (t, v) in [(-0.01, 0.0), (0.0125, 1.0), (0.02, (0.8 * std::f64::consts::PI).sin()), (0.03, 0.0)] {
        assert!((sine.at(t) - v).abs() < 1e-12, "sine at {t}: {}", sine.at(t));
    }
    run(&src, DeviceChoice::Cpu, "pressure_pulse");
    let (h, rows) = history("pressure_pulse");
    let (t, vz, uz) = (column(&h, "time"), column(&h, "p1_vz"), column(&h, "p2_uz"));
    let cp = ((k + 4.0 * g / 3.0) / rho).sqrt();
    // Before the pulse reaches the middle, it is at rest.
    let settlement = rho * 9.81 * 400.0 / (2.0 * (k + 4.0 * g / 3.0));
    for r in rows.iter().filter(|r| r[t] < 5.0 / cp) {
        assert!(r[vz].abs() < 1e-6, "middle moves before the wave: {}", r[vz]);
    }
    assert!((rows[0][uz] + settlement).abs() < 1e-3 * settlement, "settlement {} vs {settlement}", rows[0][uz]);
    let peak = rows.iter().min_by(|a, b| a[vz].total_cmp(&b[vz])).unwrap();
    let v = -1.0e4 / (rho * cp);
    assert!((peak[vz] / v - 1.0).abs() < 0.02, "peak {} vs {v}", peak[vz]);
    assert!((peak[t] - (10.0 / cp + 0.0125)).abs() < 0.006, "arrival {}", peak[t]);
}

/// Two blocks of 1 m x 1 m x 1 m, "base" below z = 1 and "top" above, with
/// an interface between them (stiffnesses 1e9 Pa/m, `props` added); the
/// force history "top" is the force on the top block's nodes.
fn joint_model(props: &str, stages: &str) -> String {
    format!(
        r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [1.0, 1.0, 2.0]
cells = [2, 2, 4]
[settings]
gravity = [0.0, 0.0, 0.0]
[[material]]
name = "rock"
model = "elastic"
young = 1.0e8
poisson = 0.25
[[group]]
name = "base"
region = {{ z = [0.0, 1.0] }}
[[group]]
name = "top"
region = {{ z = [1.0, 2.0] }}
[[interface]]
name = "joint"
between = ["base", "top"]
normal_stiffness = 1.0e9
shear_stiffness = 1.0e9
{props}
[history]
interval = 1
points = [[0.0, 0.0, 2.0]]
forces = [{{ name = "top", region = {{ group = "top" }} }}]
{stages}"#
    )
}

/// Rows of the history of a run (all stages).
fn history_rows(name: &str) -> (Vec<String>, Vec<Vec<f64>>) {
    let text = std::fs::read_to_string(out_path(name).join("history.csv")).unwrap();
    let mut lines = text.lines();
    let header: Vec<String> = lines.next().unwrap().split(',').map(String::from).collect();
    let rows = lines.map(|l| l.split(',').map(|v| v.parse().unwrap()).collect()).collect();
    (header, rows)
}

/// The last history value of `col` in stage `stage` (from 1).
fn last_in_stage(h: &(Vec<String>, Vec<Vec<f64>>), stage: usize, col: &str) -> f64 {
    let c = column(&h.0, col);
    h.1.iter().rev().find(|r| r[1] == stage as f64).unwrap()[c]
}

/// Per interface pair: normal stress, shear stress magnitude, slip, state
/// flags, and the relative displacement of the copies (second minus first).
fn joint_pairs(sim: &Simulation, st: &State) -> Vec<(f64, f64, f64, i32, [f64; 3])> {
    use vistrum::device::{IV_NORMAL, IV_SHEAR, IV_SLIP, IV_STATE, IV_STRIDE};
    sim.part
        .ipairs
        .iter()
        .enumerate()
        .map(|(k, p)| {
            let v = &st.ivar[k * IV_STRIDE..(k + 1) * IV_STRIDE];
            let t = &v[IV_SHEAR..IV_SHEAR + 3];
            let (a, b) = (p.nodes[0] as usize, p.nodes[1] as usize);
            let d = [0, 1, 2].map(|i| st.disp[3 * b + i] - st.disp[3 * a + i]);
            (v[IV_NORMAL], (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt(), v[IV_SLIP], v[IV_STATE] as i32, d)
        })
        .collect()
}

const JOINT_LOAD: &str = r#"
[[stage]]
name = "load"
assign = [{ material = "rock" }]
fix = [{ region = { z = [0.0, 0.0] }, dof = "xyz" }, { dof = "xy" }]
pressure = [{ region = { z = [2.0, 2.0] }, value = 1.0e5 }]
solve = { ratio = 1.0e-11 }
"#;

#[test]
fn interface_closes_by_its_stiffness_and_slips_at_the_coulomb_strength() {
    // Normal pressure 1e5 Pa: the interface closes by 1e5 / kn; then the
    // top block moves sideways by 1e-6 m per step over the fixed base:
    // shear stress ks times the displacement up to c + sigma tan(phi).
    let props = "friction = 30.0\ncohesion = 2.0e4";
    let shear = r#"
[[stage]]
name = "shear"
fix = [{ region = { group = "top" }, dof = "x", velocity = [1.0e-6, 0.0, 0.0] }]
solve = { steps = 40 }
[[stage]]
name = "slip"
solve = { steps = 160 }
"#;
    let src = joint_model(props, &format!("{JOINT_LOAD}{shear}"));
    let (sim, st) = run(&src, DeviceChoice::Cpu, "joint");
    assert_eq!(sim.part.ipairs.len(), 9);
    assert_eq!(sim.part.global_nodes, 45 + 9);
    let h = history_rows("joint");
    // The blocks in one-dimensional compression (constrained modulus 1.2e8)
    // and the interface closure.
    let uz = last_in_stage(&h, 1, "p1_uz");
    let exact = -(2.0 * 1.0e5 / 1.2e8 + 1.0e5 / 1.0e9);
    assert!((uz / exact - 1.0).abs() < 1e-8, "settlement {uz} vs {exact}");
    // The forces of a step come from the displacements of the steps before
    // it: 39 of the 40 increments.
    let fx = last_in_stage(&h, 2, "top_fx");
    assert!((fx / -3.9e4 - 1.0).abs() < 1e-9, "elastic shear force {fx}");
    let strength = 2.0e4 + 1.0e5 * 30f64.to_radians().tan();
    let fx = last_in_stage(&h, 3, "top_fx");
    assert!((fx / -strength - 1.0).abs() < 1e-9, "sliding force {fx} vs {strength}");
    for (sn, tau, slip, state, d) in joint_pairs(&sim, &st) {
        assert!((sn / 1.0e5 - 1.0).abs() < 1e-6, "normal stress {sn}");
        assert!((tau / strength - 1.0).abs() < 1e-9, "shear stress {tau}");
        assert!((d[2] / -1.0e-4 - 1.0).abs() < 1e-5, "closure {}", d[2]);
        // Slip: the shear displacement (199 increments) less the elastic part.
        assert!((slip - (1.99e-4 - strength / 1.0e9)).abs() < 1e-12, "slip {slip}");
        assert_eq!(state & 5, 5, "slipping now and in the past");
    }
    if gpu_available() {
        let opts = Options {
            device: DeviceChoice::Gpu,
            exact: true,
            output: out_dir("joint_gpu"),
            quiet: true,
            ..Default::default()
        };
        let (_, g) = run_with(&src, opts, "joint_gpu");
        assert_eq!(g.disp, st.disp, "GPU displacements");
        assert_eq!(g.ivar, st.ivar, "GPU interface state");
    }
    // Restart after the elastic shear and continue.
    let dir = out_path("joint");
    let opts = Options {
        device: DeviceChoice::Cpu,
        output: out_dir("joint_restart"),
        quiet: true,
        restart: Some(dir.join("checkpoints").join("02_shear")),
        ..Default::default()
    };
    let mut again = Simulation::new(Model::parse(&src).unwrap(), &Serial, opts).unwrap();
    again.run().unwrap();
    let r = again.state().unwrap();
    assert_eq!(r.disp, st.disp, "restart displacements");
    assert_eq!(r.ivar, st.ivar, "restart interface state");
}

#[test]
fn dilating_interface_lifts_the_block_by_tan_psi_times_the_slip() {
    let shear = r#"
[[stage]]
name = "shear"
fix = [{ region = { group = "top" }, dof = "x", velocity = [1.0e-6, 0.0, 0.0] }]
solve = { steps = 200 }
[[stage]]
name = "rest"
fix = [{ region = { group = "top" }, dof = "x" }]
solve = { ratio = 1.0e-11 }
"#;
    let stages = format!("{JOINT_LOAD}{shear}");
    let plain = joint_model("friction = 30.0", &stages);
    let (_, _) = run(&plain, DeviceChoice::Cpu, "joint_plain");
    let dilating = joint_model("friction = 30.0\ndilation = 10.0", &stages);
    let (sim, st) = run(&dilating, DeviceChoice::Cpu, "joint_dilating");
    let lift = last_in_stage(&history_rows("joint_dilating"), 3, "p1_uz")
        - last_in_stage(&history_rows("joint_plain"), 3, "p1_uz");
    let pairs = joint_pairs(&sim, &st);
    let slip = pairs.iter().map(|p| p.2).sum::<f64>() / pairs.len() as f64;
    let exact = 10f64.to_radians().tan() * slip;
    assert!(slip > 1.0e-4, "slip {slip}");
    assert!((lift / exact - 1.0).abs() < 1e-6, "lift {lift} vs {exact}");
    // Back at the applied normal stress once at rest.
    for p in &pairs {
        assert!((p.0 / 1.0e5 - 1.0).abs() < 1e-6, "normal stress {}", p.0);
    }
}

/// Rigid blocks: the base fixed, the top moved at `velocity` per step.
fn rigid_stage(name: &str, velocity: [f64; 3], steps: usize) -> String {
    format!(
        r#"
[[stage]]
name = "{name}"
assign = [{{ material = "rock" }}]
fix = [
  {{ region = {{ group = "base" }}, dof = "xyz" }},
  {{ region = {{ group = "top" }}, dof = "xyz", velocity = {velocity:?} }},
]
solve = {{ steps = {steps} }}
"#
    )
}

#[test]
fn bonded_interface_breaks_at_its_tensile_strength_and_then_only_closes() {
    let stages = [
        rigid_stage("pull", [0.0, 0.0, 1.0e-6], 30),
        rigid_stage("break", [0.0, 0.0, 1.0e-6], 40),
        rigid_stage("close", [0.0, 0.0, -1.0e-6], 100),
        rigid_stage("reopen", [0.0, 0.0, 1.0e-6], 32),
    ]
    .concat();
    let src = joint_model("friction = 30.0\ncohesion = 1.0e6\ntension = 5.0e4", &stages);
    let model = Model::parse(&src).unwrap();
    let opts = Options {
        device: DeviceChoice::Cpu,
        output: out_dir("joint_tension"),
        quiet: true,
        ..Default::default()
    };
    let mut sim = Simulation::new(model, &Serial, opts).unwrap();
    let res = sim.run().unwrap();
    let h = history_rows("joint_tension");
    let fz: Vec<f64> = (1..=4).map(|k| last_in_stage(&h, k, "top_fz")).collect();
    // (The forces of a step come from the displacements of the steps before
    // it.) Tension 2.9e4 Pa held; broken past 5e4; compression 2.9e4 after
    // closing by 2.9e-5 m past contact; no tension after the break.
    assert!((fz[0] / -2.9e4 - 1.0).abs() < 1e-9, "held tension {}", fz[0]);
    assert_eq!(fz[1], 0.0, "broken");
    assert!((fz[2] / 2.9e4 - 1.0).abs() < 1e-6, "closed {}", fz[2]);
    assert_eq!(fz[3], 0.0, "reopened");
    let status = |k: usize| res[k].interfaces[0].clone();
    assert_eq!((status(0).pairs, status(0).open), (9, 0));
    assert_eq!((status(1).open, status(2).open, status(3).open), (9, 0, 9));
}

#[test]
fn interface_strength_follows_the_effective_normal_stress() {
    let mut stages = rigid_stage("press", [0.0, 0.0, -1.0e-6], 100);
    stages.push_str("pore_pressure = [{ value = 3.0e4 }]\n");
    stages.push_str(&rigid_stage("shear", [1.0e-6, 0.0, 0.0], 100));
    let src = joint_model("friction = 30.0", &stages);
    run(&src, DeviceChoice::Cpu, "joint_water");
    let fx = last_in_stage(&history_rows("joint_water"), 2, "top_fx");
    let exact = (1.0e5 - 3.0e4) * 30f64.to_radians().tan();
    assert!((fx / -exact - 1.0).abs() < 1e-6, "sliding force {fx} vs {exact}");
}

#[test]
fn removing_one_side_frees_the_interface_face_for_loads() {
    // Before: the interface faces are inside the model, so a pressure on
    // them finds no boundary face. After the top block is removed they are
    // the free top of the base, which the new pressure compresses.
    let stages = r#"
[[stage]]
name = "load"
assign = [{ material = "rock" }]
fix = [{ region = { z = [0.0, 0.0] }, dof = "xyz" }, { dof = "xy" }]
pressure = [{ region = { z = [2.0, 2.0] }, value = 1.0e5 }, { region = { z = [1.0, 1.0] }, value = 5.0e5 }]
solve = { ratio = 1.0e-11 }
[[stage]]
name = "remove"
assign = [{ material = "none", region = { group = "top" } }]
pressure = [{ region = { z = [1.0, 1.0] }, value = 2.0e5 }]
solve = { ratio = 1.0e-11 }
"#;
    let src = joint_model("friction = 30.0", stages);
    let model = Model::parse(&src).unwrap();
    let opts = Options {
        device: DeviceChoice::Cpu,
        output: out_dir("joint_remove"),
        quiet: true,
        ..Default::default()
    };
    let mut sim = Simulation::new(model, &Serial, opts).unwrap();
    let res = sim.run().unwrap();
    assert!(res.iter().all(|r| r.converged), "{res:?}");
    let h = history_rows("joint_remove");
    let uz = last_in_stage(&h, 1, "p1_uz");
    let exact = -(2.0 * 1.0e5 / 1.2e8 + 1.0e5 / 1.0e9);
    assert!((uz / exact - 1.0).abs() < 1e-8, "settlement {uz} vs {exact}");
    assert_eq!(res[1].interfaces[0].pairs, 0, "no pairs without the top block");
    let st = sim.state().unwrap();
    for p in &sim.part.ipairs {
        let uz = st.disp[3 * p.nodes[0] as usize + 2];
        assert!((uz / (-2.0e5 / 1.2e8) - 1.0).abs() < 1e-8, "base top {uz}");
    }
}

#[test]
fn interfaces_do_not_depend_on_the_number_of_ranks() {
    let src = r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [6.0, 4.0, 4.0]
cells = [6, 4, 8]
[settings]
gravity = [0.0, 0.0, -9.81]
[[material]]
name = "rock"
model = "mohr-coulomb"
density = 2500.0
young = 1.0e9
poisson = 0.25
cohesion = 1.0e6
friction = 40.0
[[interface]]
name = "bedding"
region = { z = [2.0, 2.0] }
normal_stiffness = 1.0e10
shear_stiffness = 5.0e9
friction = 15.0
dilation = 5.0
[[interface]]
name = "fault"
region = { x = [3.0, 3.0], z = [0.0, 2.0] }
normal_stiffness = 1.0e10
shear_stiffness = 1.0e10
friction = 10.0
[[stage]]
name = "gravity"
assign = [{ material = "rock" }]
fix = [
  { region = { z = [0.0, 0.0] }, dof = "xyz" },
  { region = { x = [0.0, 0.0] }, dof = "x" },
  { region = { x = [6.0, 6.0] }, dof = "x" },
  { region = { y = [0.0, 0.0] }, dof = "y" },
  { region = { y = [4.0, 4.0] }, dof = "y" },
]
solve = { ratio = 1.0e-6 }
[[stage]]
name = "push"
fix = [{ region = { x = [0.0, 0.0], z = [2.0, 4.0] }, dof = "x", velocity = [1.0e-6, 0.0, 0.0] }]
solve = { steps = 300 }
"#;
    let one = run_ranks(src, 1, "joint_ranks1");
    assert_eq!(one.0.len(), 7 * 5 * 9 + 7 * 5 + 5 * 5, "nodes and copies");
    for n in [2, 3, 5] {
        let many = run_ranks(src, n, &format!("joint_ranks{n}"));
        assert!(one.0 == many.0, "{n} ranks: displacements differ");
        assert!(one.1 == many.1, "{n} ranks: stresses differ");
    }
}

#[test]
fn interfaces_work_on_every_cell_shape() {
    let shear = r#"
[[stage]]
name = "shear"
fix = [{ region = { group = "top" }, dof = "x", velocity = [1.0e-6, 0.0, 0.0] }]
solve = { steps = 200 }
"#;
    let model = joint_model("friction = 30.0", &format!("{JOINT_LOAD}{shear}"))
        .replace("between = [\"base\", \"top\"]", "region = { z = [1.0, 1.0] }");
    let body = model.split_once("[settings]").unwrap().1;
    for shape in [Shape::Hex, Shape::Tet, Shape::Wedge, Shape::Pyramid] {
        let name = format!("joint_{shape:?}");
        let (_, header) = gmsh_model(&name, &box_msh([1.0, 1.0, 2.0], [2, 2, 4], shape, 0.0));
        let (sim, _) = run(&format!("{header}[settings]{body}"), DeviceChoice::Cpu, &name);
        assert_eq!(sim.part.ipairs.len(), 9, "{shape:?}: pairs");
        let h = history_rows(&name);
        let uz = last_in_stage(&h, 1, "p1_uz");
        let exact = -(2.0 * 1.0e5 / 1.2e8 + 1.0e5 / 1.0e9);
        assert!((uz / exact - 1.0).abs() < 1e-7, "{shape:?}: settlement {uz} vs {exact}");
        let strength = 1.0e5 * 30f64.to_radians().tan();
        let fx = last_in_stage(&h, 2, "top_fx");
        assert!((fx / -strength - 1.0).abs() < 1e-7, "{shape:?}: sliding force {fx} vs {strength}");
    }
}

#[test]
fn factor_of_safety_of_a_block_sliding_on_an_interface() {
    // Gravity tilted by 20 degrees: a block on a frictional interface, as
    // on a slope of 20 degrees; F = tan(phi) / tan(beta).
    let beta = 20f64.to_radians();
    let src = format!(
        r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [2.0, 1.0, 2.0]
cells = [4, 2, 4]
[settings]
gravity = [{gx}, 0.0, {gz}]
[[material]]
name = "rock"
model = "mohr-coulomb"
density = 2500.0
young = 1.0e9
poisson = 0.25
cohesion = 1.0e9
friction = 40.0
[[group]]
name = "base"
region = {{ z = [0.0, 1.0] }}
[[interface]]
name = "plane"
region = {{ z = [1.0, 1.0] }}
normal_stiffness = 1.0e10
shear_stiffness = 1.0e10
friction = 30.0
[[stage]]
name = "gravity"
assign = [{{ material = "rock" }}]
fix = [{{ region = {{ group = "base" }}, dof = "xyz" }}, {{ dof = "y" }}]
solve = {{ ratio = 1.0e-7 }}
[[stage]]
name = "safety"
factor_of_safety = {{ tolerance = 0.002 }}
"#,
        gx = 9.81 * beta.sin(),
        gz = -9.81 * beta.cos()
    );
    let model = Model::parse(&src).unwrap();
    let opts = Options {
        device: DeviceChoice::Cpu,
        output: out_dir("joint_safety"),
        quiet: true,
        ..Default::default()
    };
    let mut sim = Simulation::new(model, &Serial, opts).unwrap();
    let res = sim.run().unwrap();
    let s = res[1].safety.clone().unwrap();
    let exact = 30f64.to_radians().tan() / beta.tan();
    let (lo, hi) = (s.factor.unwrap(), s.unstable.unwrap());
    assert!(lo <= exact * 1.0005 && hi >= exact * 0.9995, "factor {lo}..{hi} vs {exact}");
    assert!(hi / lo - 1.0 <= 0.0021, "bracket {lo}..{hi}");
}

/// Cell and point arrays of a structures result file (name -> values,
/// components per entry).
fn structure_results(name: &str, stage: &str) -> std::collections::HashMap<String, (usize, Vec<f64>)> {
    let path = out_path(name).join(format!("{stage}_structures.vtu"));
    let bytes = std::fs::read(&path).unwrap();
    let text = String::from_utf8_lossy(&bytes);
    let head_end = text.find("<AppendedData encoding=\"raw\">\n_").unwrap();
    let data = &bytes[head_end + "<AppendedData encoding=\"raw\">\n_".len()..];
    let mut out = std::collections::HashMap::new();
    for line in text[..head_end].lines() {
        let Some(i) = line.find("<DataArray type=\"") else { continue };
        let attr = |k: &str| -> Option<String> {
            let s = line[i..].find(&format!("{k}=\""))? + i + k.len() + 2;
            Some(line[s..s + line[s..].find('"')?].to_string())
        };
        let (Some(ty), Some(name), Some(nc), Some(off)) = (attr("type"), attr("Name"), attr("NumberOfComponents"), attr("offset")) else {
            continue;
        };
        let off: usize = off.parse().unwrap();
        let len = u64::from_le_bytes(data[off..off + 8].try_into().unwrap()) as usize;
        let raw = &data[off + 8..off + 8 + len];
        let vals: Vec<f64> = match ty.as_str() {
            "Float64" => raw.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect(),
            "Int32" => raw.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as f64).collect(),
            _ => continue,
        };
        out.insert(name, (nc.parse().unwrap(), vals));
    }
    out
}

const SMALL_BLOCK: &str = r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [1.0, 1.0, 1.0]
cells = [1, 1, 1]
[settings]
gravity = [0.0, 0.0, 0.0]
[[material]]
name = "rock"
model = "elastic"
young = 1.0e9
poisson = 0.25
"#;

#[test]
fn cantilever_beam_has_the_euler_bernoulli_deflection_and_moment() {
    // Clamped at x = 10, tip load P at x = 12 (outside the mesh: no links).
    let src = format!(
        r#"{SMALL_BLOCK}
[[structure]]
name = "beam"
type = "beam"
lines = [[[10.0, 0.0, 0.0], [12.0, 0.0, 0.0]]]
segments = 8
young = 2.0e11
area = 1.0e-2
inertia = [1.0e-5, 2.0e-5]
polar = 2.0e-5
[[stage]]
name = "load"
assign = [{{ material = "rock" }}]
fix = [{{ dof = "xyz" }}]
install = ["beam"]
structure_fix = [{{ structure = "beam", region = {{ x = [10.0, 10.0] }}, dof = "xyz", rotation = "xyz" }}]
structure_load = [{{ structure = "beam", region = {{ x = [12.0, 12.0] }}, force = [0.0, 0.0, -1.0e3] }}]
solve = {{ ratio = 1.0e-11 }}
"#
    );
    let (sim, _) = run(&src, DeviceChoice::Cpu, "cantilever");
    assert_eq!(sim.structs.nodes.len(), 9);
    let r = structure_results("cantilever", "01_load");
    // Deflection in z is along the beam's local y axis (default
    // orientation), bending about its z axis: P L^3 / (3 E Iz).
    let uz = r["displacement"].1.chunks(3).map(|d| d[2]).fold(0.0, f64::min);
    let exact = -1.0e3 * 8.0 / (3.0 * 2.0e11 * 2.0e-5);
    assert!((uz / exact - 1.0).abs() < 1e-8, "tip deflection {uz} vs {exact}");
    // Moment P (L - x) along it, shear P.
    let mz = &r["moment_z"].1;
    for e in 0..8 {
        let x = 0.25 * e as f64;
        assert!((mz[2 * e].abs() - 1.0e3 * (2.0 - x)).abs() < 1e-5, "moment at {x}: {}", mz[2 * e]);
    }
    for v in r["shear_force"].1.chunks(2) {
        assert!((v[0].abs() - 1.0e3).abs() < 1e-5, "shear {}", v[0]);
    }
}

/// A 10 m bar of stiff rock stretched by 1e-5 along x, with a fully grouted
/// cable from x = 0.5 to 9.5 at 0.1 m elements.
fn cable_model(extra: &str) -> String {
    format!(
        r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [10.0, 1.0, 1.0]
cells = [20, 2, 2]
[settings]
gravity = [0.0, 0.0, 0.0]
[[material]]
name = "rock"
model = "elastic"
young = 1.0e12
poisson = 0.25
[[structure]]
name = "bolt"
type = "cable"
lines = [[[0.5, 0.5, 0.5], [9.5, 0.5, 0.5]]]
segments = 90
young = 2.0e11
area = 1.0e-4
coupling = {{ shear_stiffness = 1.0e8 }}
{extra}
[[stage]]
name = "stretch"
assign = [{{ material = "rock" }}]
install = ["bolt"]
fix = [
  {{ region = {{ x = [0.0, 0.0] }}, dof = "x" }},
  {{ region = {{ x = [10.0, 10.0] }}, dof = "x", velocity = [1.0e-6, 0.0, 0.0] }},
  {{ region = {{ y = [0.0, 0.0] }}, dof = "y" }}, {{ region = {{ y = [1.0, 1.0] }}, dof = "y" }},
  {{ region = {{ z = [0.0, 0.0] }}, dof = "z" }}, {{ region = {{ z = [1.0, 1.0] }}, dof = "z" }},
]
solve = {{ steps = 100 }}
[[stage]]
name = "hold"
fix = [{{ region = {{ x = [10.0, 10.0] }}, dof = "x" }}]
solve = {{ ratio = 1.0e-10 }}
"#
    )
}

#[test]
fn grouted_cable_in_stretched_rock_follows_the_shear_lag_solution() {
    let src = cable_model("");
    let (sim, st) = run(&src, DeviceChoice::Cpu, "cable");
    let n = &structure_results("cable", "02_hold")["axial_force"].1;
    let (ea, ks, h, eps) = (2.0e7, 1.0e8, 0.1, 1.0e-5);
    // Exact solution of the discrete bar with springs at its nodes (lumped
    // over half an element at each end): tridiagonal system.
    let m = 91;
    let x: Vec<f64> = (0..m).map(|i| 0.5 + h * i as f64).collect();
    let (mut a, mut b, mut c, mut r) = (vec![0.0; m], vec![0.0; m], vec![0.0; m], vec![0.0; m]);
    for i in 0..m {
        let l = if i == 0 || i == m - 1 { h / 2.0 } else { h };
        b[i] = ks * l + ea / h * (if i == 0 || i == m - 1 { 1.0 } else { 2.0 });
        if i > 0 {
            a[i] = -ea / h;
        }
        if i < m - 1 {
            c[i] = -ea / h;
        }
        r[i] = ks * l * eps * x[i];
    }
    for i in 1..m {
        let w = a[i] / b[i - 1];
        b[i] -= w * c[i - 1];
        r[i] -= w * r[i - 1];
    }
    let mut u = vec![0.0; m];
    u[m - 1] = r[m - 1] / b[m - 1];
    for i in (0..m - 1).rev() {
        u[i] = (r[i] - c[i] * u[i + 1]) / b[i];
    }
    for e in 0..m - 1 {
        let exact = ea / h * (u[e + 1] - u[e]);
        assert!((n[e] - exact).abs() < 1e-5 * ea * eps, "element {e}: {} vs {exact}", n[e]);
    }
    // And the continuous solution EA eps (1 - cosh(lambda s) / cosh(lambda L / 2)) away from the ends.
    let lambda = (ks / ea as f64).sqrt();
    let mid = n[45];
    let exact = ea * eps * (1.0 - (lambda * 0.05).cosh() / (lambda * 4.5).cosh());
    assert!((mid / exact - 1.0).abs() < 1e-4, "middle {mid} vs {exact}");
    // The same on 3 ranks and on the GPU, bit for bit.
    let model = Model::parse(&src).unwrap();
    let out = out_dir("cable_ranks");
    let states = vistrum::comm::with_threads(3, |comm| {
        let opts = Options {
            device: DeviceChoice::Cpu,
            output: out.clone(),
            quiet: true,
            ..Default::default()
        };
        let mut sim = Simulation::new(model.clone(), comm, opts)?;
        sim.run()?;
        Ok(sim.state()?.sel)
    })
    .unwrap();
    for s in &states {
        assert!(*s == st.sel, "3 ranks: structures differ");
    }
    if gpu_available() {
        let opts = Options {
            device: DeviceChoice::Gpu,
            exact: true,
            output: out_dir("cable_gpu"),
            quiet: true,
            ..Default::default()
        };
        let (_, g) = run_with(&src, opts, "cable_gpu");
        assert!(g.sel == st.sel, "GPU: structures differ");
        assert_eq!(g.disp, st.disp, "GPU displacements");
    }
    assert_eq!(sim.structs.links.link_node.len(), 91);
}

#[test]
fn cable_pulls_out_at_its_bond_strength_or_yields() {
    // 3 m of the cable in a fixed block, pulled at its free end: the force
    // ends at the grout cohesion times the bonded length (3 m, and half of
    // the element past the face), or at the yield force if that is lower.
    let model = |yield_force: f64| {
        format!(
            r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [4.0, 1.0, 1.0]
cells = [8, 2, 2]
[settings]
gravity = [0.0, 0.0, 0.0]
[[material]]
name = "rock"
model = "elastic"
young = 1.0e10
poisson = 0.25
[[structure]]
name = "bolt"
type = "cable"
lines = [[[1.0, 0.5, 0.5], [5.0, 0.5, 0.5]]]
segments = 40
young = 2.0e11
area = 1.0e-4
yield_tension = {yield_force:e}
coupling = {{ shear_stiffness = 1.0e8, shear_cohesion = 2.0e4 }}
[[stage]]
name = "pull"
assign = [{{ material = "rock" }}]
fix = [{{ dof = "xyz" }}]
install = ["bolt"]
structure_fix = [{{ structure = "bolt", region = {{ x = [5.0, 5.0] }}, dof = "x", velocity = [1.0e-6, 0.0, 0.0] }}]
solve = {{ steps = 12000 }}
[[stage]]
name = "hold"
structure_fix = [{{ structure = "bolt", region = {{ x = [5.0, 5.0] }}, dof = "x" }}]
solve = {{ ratio = 1.0e-9 }}
"#
        )
    };
    let (sim, _) = run(&model(1.0e6), DeviceChoice::Cpu, "pullout");
    let r = structure_results("pullout", "02_hold");
    let top = r["axial_force"].1.last().copied().unwrap();
    assert!((top / (2.0e4 * 3.05) - 1.0).abs() < 1e-6, "pull-out force {top}");
    let slipping = r["coupling_state"].1.iter().filter(|&&f| f as i32 & 2 != 0).count();
    assert_eq!(slipping, 31, "all bonded nodes slipped");
    assert_eq!(sim.structs.links.link_node.len(), 31);
    // While pulled, the free part is at the yield force; held, it unloads a
    // little as the grout relaxes.
    run(&model(3.0e4), DeviceChoice::Cpu, "pullout_yield");
    let r = structure_results("pullout_yield", "01_pull");
    let top = r["axial_force"].1.last().copied().unwrap();
    assert_eq!(top, 3.0e4, "yield force");
    assert!(r["yield_state"].1.last().is_some_and(|&f| f as i32 & 1 != 0), "yielding");
    let r = structure_results("pullout_yield", "02_hold");
    let top = r["axial_force"].1.last().copied().unwrap();
    assert!(top <= 3.0e4 && top > 2.9e4, "held force {top}");
}

#[test]
fn strut_between_walls_carries_ea_times_the_closure() {
    // Rigid walls (all nodes prescribed) with an empty gap of 2 m; the
    // beam reaches 1 m into each wall. Closing the gap by 1e-4 m compresses
    // the free part: EA delta / L.
    let src = r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [6.0, 1.0, 1.0]
cells = [12, 2, 2]
[settings]
gravity = [0.0, 0.0, 0.0]
[[material]]
name = "rock"
model = "elastic"
young = 1.0e10
poisson = 0.25
[[group]]
name = "left"
region = { x = [0.0, 2.0] }
[[group]]
name = "gap"
region = { x = [2.0, 4.0] }
[[group]]
name = "right"
region = { x = [4.0, 6.0] }
[[structure]]
name = "strut"
type = "beam"
lines = [[[1.0, 0.5, 0.5], [2.0, 0.5, 0.5], [4.0, 0.5, 0.5], [5.0, 0.5, 0.5]]]
segments = 4
young = 2.0e11
area = 1.0e-2
inertia = [1.0e-5, 1.0e-5]
polar = 2.0e-5
[[stage]]
name = "squeeze"
assign = [{ material = "rock" }, { material = "none", region = { group = "gap" } }]
install = ["strut"]
fix = [{ region = { group = "left" }, dof = "xyz" }, { region = { group = "right" }, dof = "xyz", velocity = [-1.0e-6, 0.0, 0.0] }]
solve = { steps = 100 }
[[stage]]
name = "hold"
fix = [{ region = { group = "right" }, dof = "xyz" }]
solve = { ratio = 1.0e-11 }
"#;
    let (sim, st) = run(src, DeviceChoice::Cpu, "strut");
    // Linked: the nodes in the walls (5 each, the face nodes included).
    assert_eq!(sim.structs.links.link_node.len(), 10);
    let r = structure_results("strut", "02_hold");
    let n = &r["axial_force"].1;
    let exact = -2.0e11 * 1.0e-2 * 1.0e-4 / 2.0;
    for (e, &v) in n.iter().enumerate() {
        let inside = e < 4 || e >= 8;
        let want = if inside { 0.0 } else { exact };
        assert!((v - want).abs() < 1e-6 * exact.abs(), "element {e}: {v} vs {want}");
    }
    // Restart after the first stage and continue.
    let opts = Options {
        device: DeviceChoice::Cpu,
        output: out_dir("strut_restart"),
        quiet: true,
        restart: Some(out_path("strut").join("checkpoints").join("01_squeeze")),
        ..Default::default()
    };
    let mut again = Simulation::new(Model::parse(src).unwrap(), &Serial, opts).unwrap();
    again.run().unwrap();
    assert!(again.state().unwrap().sel == st.sel, "restart: structures differ");
}

#[test]
fn laterally_loaded_pile_converges_to_the_beam_on_elastic_foundation() {
    // A long pile (beta L = 11.9) in a fixed block, coupled by normal springs
    // k per unit length, head load H: head deflection 2 H beta / k and
    // largest moment (H / beta) exp(-pi / 4) sin(pi / 4) (Hetenyi), with
    // beta = (k / (4 E I))^(1/4). The error of the lumped springs falls by
    // four when the elements are halved.
    let pile = |segments: usize| {
        format!(
            r#"
[mesh]
type = "box"
origin = [-1.0, -1.0, -21.0]
size = [2.0, 2.0, 21.0]
cells = [2, 2, 21]
[settings]
gravity = [0.0, 0.0, 0.0]
[[material]]
name = "soil"
model = "elastic"
young = 1.0e8
poisson = 0.3
[[structure]]
name = "pile"
type = "pile"
lines = [[[0.0, 0.0, 0.0], [0.0, 0.0, -20.0]]]
segments = {segments}
young = 2.0e10
area = 0.2
inertia = [1.0e-3, 1.0e-3]
polar = 2.0e-3
coupling = {{ shear_stiffness = 1.0e7, normal_stiffness = 1.0e7 }}
[[stage]]
name = "load"
assign = [{{ material = "soil" }}]
fix = [{{ dof = "xyz" }}]
install = ["pile"]
structure_load = [{{ structure = "pile", region = {{ z = [0.0, 0.0] }}, force = [1.0e4, 0.0, 0.0] }}]
solve = {{ ratio = 1.0e-11 }}
"#
        )
    };
    let (h, k, ei) = (1.0e4, 1.0e7, 2.0e7);
    let beta = (k / (4.0 * ei) as f64).powf(0.25);
    let (y0, m0) = (2.0 * h * beta / k, h / beta * (-std::f64::consts::FRAC_PI_4).exp() * std::f64::consts::FRAC_PI_4.sin());
    let mut errors = Vec::new();
    for s in [80, 160] {
        let name = format!("pile{s}");
        run(&pile(s), DeviceChoice::Cpu, &name);
        let r = structure_results(&name, "01_load");
        let ux = r["displacement"].1.chunks(3).map(|d| d[0]).fold(f64::MIN, f64::max);
        let m = r["moment_z"].1.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        errors.push((ux / y0 - 1.0, m / m0 - 1.0));
    }
    // (The largest moment is read at element ends, which are not exactly at
    // its location, so its error falls somewhat slower.)
    assert!(errors[0].0.abs() < 0.01 && errors[0].1.abs() < 0.012, "{errors:?}");
    assert!((errors[0].0 / errors[1].0 - 4.0).abs() < 0.3, "second-order convergence: {errors:?}");
    assert!(errors[1].1.abs() < 0.4 * errors[0].1.abs(), "moment convergence: {errors:?}");
}

#[test]
fn suddenly_loaded_cantilever_swings_to_twice_its_deflection_at_its_period() {
    // Undamped: the tip load applied at rest gives up to twice the static
    // deflection, at the first mode's period 2 pi / (1.8751^2 sqrt(E I /
    // (rho A L^4))) (within the effect of lumped masses and higher modes).
    let src = format!(
        r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [1.0, 1.0, 1.0]
cells = [1, 1, 1]
[settings]
gravity = [0.0, 0.0, 0.0]
[[material]]
name = "rock"
model = "elastic"
density = 2000.0
young = 1.0e9
poisson = 0.25
[[structure]]
name = "beam"
type = "beam"
lines = [[[10.0, 0.0, 0.0], [12.0, 0.0, 0.0]]]
segments = 8
young = 2.0e11
area = 1.0e-2
density = 7850.0
inertia = [1.0e-5, 2.0e-5]
polar = 2.0e-5
[history]
interval = 1
structure_points = [[12.0, 0.0, 0.0]]
[[stage]]
name = "set"
assign = [{{ material = "rock" }}]
fix = [{{ dof = "xyz" }}]
install = ["beam"]
structure_fix = [{{ structure = "beam", region = {{ x = [10.0, 10.0] }}, dof = "xyz", rotation = "xyz" }}]
solve = {{ steps = 1 }}
[[stage]]
name = "shake"
structure_load = [{{ structure = "beam", region = {{ x = [12.0, 12.0] }}, force = [0.0, 0.0, -1.0e3] }}]
dynamic = {{ time = 0.1 }}
"#
    );
    run(&src, DeviceChoice::Cpu, "cantilever_dynamic");
    let (header, rows) = history("cantilever_dynamic");
    let (cz, ct) = (column(&header, "s1_uz"), column(&header, "time"));
    let us = -1.0e3 * 8.0 / (3.0 * 2.0e11 * 2.0e-5);
    let peak = rows.iter().map(|r| r[cz]).fold(0.0, f64::min);
    assert!((peak / (2.0 * us) - 1.0).abs() < 0.015, "peak {peak} vs {}", 2.0 * us);
    let mut cross = Vec::new();
    for w in rows.windows(2) {
        let (a, b) = (w[0][cz] - us, w[1][cz] - us);
        if a * b < 0.0 {
            cross.push(w[0][ct] + (w[1][ct] - w[0][ct]) * a / (a - b));
        }
    }
    let period = (cross[4] - cross[0]) / 2.0;
    let w1 = 1.875104f64.powi(2) * (2.0e11 * 2.0e-5 / (7850.0 * 1.0e-2 * 16.0) as f64).sqrt();
    let exact = 2.0 * std::f64::consts::PI / w1;
    assert!((period / exact - 1.0).abs() < 0.015, "period {period} vs {exact}");
}

/// Simple shear of an elastic layer to a shear strain of 1 in large strain:
/// with the Jaumann rate, sxy = G sin(g) and sxx = -syy = G (1 - cos g). A
/// cable at 45 degrees in the layer stretches with it.
fn simple_shear(large: bool) -> String {
    format!(
        r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [3.0, 1.0, 1.0]
cells = [3, 1, 1]
[[material]]
name = "soft"
model = "elastic"
young = 2.5e6
poisson = 0.25
[[structure]]
name = "bar"
type = "cable"
lines = [[[0.8, 0.2, 0.5], [1.4, 0.8, 0.5]]]
segments = 4
young = 2.0e11
area = 1.0e-4
[[stage]]
name = "shear"
large_strain = {large}
install = ["bar"]
assign = [{{ material = "soft" }}]
fix = [
  {{ region = {{ y = [0.0, 0.0] }}, dof = "xyz" }},
  {{ region = {{ y = [1.0, 1.0] }}, dof = "xyz", velocity = [1.0e-3, 0.0, 0.0] }},
]
solve = {{ steps = 1000 }}
"#
    )
}

#[test]
fn large_strain_simple_shear_turns_the_stress_with_the_jaumann_rate() {
    let g = 1.0e6;
    let (sim, st) = run(&simple_shear(true), DeviceChoice::Cpu, "shear_large");
    // The cells see the velocities of the steps before: 999 increments.
    let gamma = 0.999f64;
    let (sxy, sxx) = (g * gamma.sin(), g * (1.0 - gamma.cos()));
    for lz in 0..sim.part.cell_count() {
        let s = cell_stress(&sim, &st, lz);
        assert!((s[3] - sxy).abs() < 1e-3 * g, "sxy {} vs {sxy}", s[3]);
        assert!((s[0] - sxx).abs() < 1e-3 * g, "sxx {} vs {sxx}", s[0]);
        assert!((s[1] + sxx).abs() < 1e-3 * g, "syy {} vs {}", s[1], -sxx);
        assert!(s[2].abs() < 1e-6 * g && s[4].abs() < 1e-6 * g && s[5].abs() < 1e-6 * g);
    }
    // The grid followed: the top moved by 1 along x, and the results show
    // the moved grid.
    assert_eq!(st.pos, sim.part.pos);
    for n in 0..sim.part.node_count() {
        let (x, y, ux) = (st.pos[3 * n], st.pos[3 * n + 1], st.disp[3 * n]);
        assert!(((x - ux) - (x - ux).round()).abs() < 1e-12, "x {x} ux {ux}");
        assert!((ux - y).abs() < 1e-9, "ux {ux} at y {y}");
    }
    // The cable follows its material line, whose stretch from 45 degrees is
    // sqrt((1 + g)^2 + 1) / sqrt(2): its force is EA (stretch - 1).
    let ea = 2.0e7;
    let force = ea * (((1.0 + gamma).powi(2) + 1.0).sqrt() / 2.0f64.sqrt() - 1.0);
    let bar = &sim.structs.status(&st.sel)[0];
    assert!((bar.axial_min / force - 1.0).abs() < 2e-3 && (bar.axial_max / force - 1.0).abs() < 2e-3, "cable {bar:?} vs {force}");
    for n in 0..sim.structs.nodes.len() {
        let (p0, p) = (sim.structs.nodes[n].pos, sim.structs.position(n));
        assert!((p[0] - (p0[0] + p0[1])).abs() < 1e-9 && p[1] == p0[1], "cable node {p:?} from {p0:?}");
    }
    // Small strain: sxy = G g, no normal stresses; the cable stretches by
    // its fixed axis: EA g / 2.
    let (sim, st) = run(&simple_shear(false), DeviceChoice::Cpu, "shear_small");
    let s = cell_stress(&sim, &st, 0);
    assert!((s[3] - g * gamma).abs() < 1e-6 * g && s[0].abs() < 1e-6 * g, "small strain {s:?}");
    assert_eq!(st.pos, sim.part.pos);
    let bar = &sim.structs.status(&st.sel)[0];
    assert!((bar.axial_max / (ea * gamma / 2.0) - 1.0).abs() < 1e-6, "small-strain cable {bar:?}");
}

/// An elastic bar stretched to 1.25 times its length in large strain: the
/// stress is E ln(1.25) and the width shrinks to 1.25^-nu (logarithmic
/// strains), held in place after the stretch (regions refer to the mesh).
fn stretched_bar(extra: &str) -> String {
    format!(
        r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [4.0, 1.0, 1.0]
cells = [4, 1, 1]
[[material]]
name = "rubber"
model = "elastic"
young = 1.0e7
poisson = 0.3
[[stage]]
name = "stretch"
large_strain = true
assign = [{{ material = "rubber" }}]
fix = [
  {{ region = {{ x = [0.0, 0.0] }}, dof = "x" }},
  {{ region = {{ y = [0.0, 0.0] }}, dof = "y" }},
  {{ region = {{ z = [0.0, 0.0] }}, dof = "z" }},
  {{ region = {{ x = [4.0, 4.0] }}, dof = "x", velocity = [1.0e-4, 0.0, 0.0] }},
]
solve = {{ steps = 10000 }}
[[stage]]
name = "hold"
fix = [{{ region = {{ x = [4.0, 4.0] }}, dof = "x" }}]
solve = {{ ratio = 1.0e-8 }}
{extra}
"#
    )
}

#[test]
fn large_strain_stretched_bar_has_the_logarithmic_strain() {
    let (sim, st) = run(&stretched_bar(""), DeviceChoice::Cpu, "bar_large");
    let (e, nu, l) = (1.0e7, 0.3, 1.25f64);
    let sxx = e * l.ln();
    for lz in 0..sim.part.cell_count() {
        let s = cell_stress(&sim, &st, lz);
        assert!((s[0] - sxx).abs() < 1e-3 * sxx, "sxx {} vs {sxx}", s[0]);
        assert!(s[1].abs() < 1e-3 * sxx && s[2].abs() < 1e-3 * sxx, "lateral {s:?}");
    }
    let width = l.powf(-nu);
    assert_eq!(st.pos, sim.part.pos);
    for n in 0..sim.part.node_count() {
        let (p, u) = (&st.pos[3 * n..3 * n + 3], &st.disp[3 * n..3 * n + 3]);
        // The coordinates are the mesh's plus the displacements.
        let x0 = p[0] - u[0];
        assert!((x0 - x0.round()).abs() < 1e-9, "x {} ux {}", p[0], u[0]);
        assert!((p[0] - l * x0).abs() < 1e-4, "x {} vs {}", p[0], l * x0);
        for a in 1..3 {
            if p[a] > 0.5 {
                assert!((p[a] - width).abs() < 1e-4, "width {} vs {width}", p[a]);
            }
        }
    }
}

/// A soft footing on clay with a weak seam and a bolt, loaded in large
/// strain after a small-strain gravity stage.
const LARGE_FOOTING: &str = r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [6.0, 4.0, 4.0]
cells = [6, 4, 4]
[settings]
gravity = [0.0, 0.0, -9.81]
[[group]]
name = "base"
region = { z = [0.0, 2.0] }
[[group]]
name = "top"
region = { z = [2.0, 4.0] }
[[material]]
name = "clay"
model = "mohr-coulomb"
density = 1800.0
young = 5.0e6
poisson = 0.3
cohesion = 2.0e4
friction = 20.0
tension = 1.0e4
[[interface]]
name = "seam"
between = ["base", "top"]
normal_stiffness = 1.0e8
shear_stiffness = 1.0e8
friction = 15.0
cohesion = 1.0e4
[[structure]]
name = "bolt"
type = "cable"
lines = [[[2.5, 1.5, 3.5], [2.5, 1.5, 0.5]]]
segments = 6
young = 2.0e11
area = 5.0e-4
coupling = { shear_stiffness = 1.0e8, shear_cohesion = 5.0e4 }
[[stage]]
name = "gravity"
assign = [{ material = "clay" }]
install = ["bolt"]
fix = [
  { region = { z = [0.0, 0.0] }, dof = "xyz" },
  { region = { x = [0.0, 0.0] }, dof = "x" },
  { region = { x = [6.0, 6.0] }, dof = "x" },
  { region = { y = [0.0, 0.0] }, dof = "y" },
  { region = { y = [4.0, 4.0] }, dof = "y" },
]
solve = { ratio = 1.0e-5 }
[[stage]]
name = "load"
large_strain = true
pressure = [{ region = { x = [0.0, 2.0], z = [4.0, 4.0] }, value = 1.5e5 }]
solve = { steps = 600 }
[[stage]]
name = "more"
pressure = [{ region = { x = [0.0, 2.0], z = [3.0, 4.5] }, value = 2.5e5 }]
solve = { steps = 600 }
"#;

#[test]
fn large_strain_does_not_depend_on_ranks_or_device_and_restarts() {
    let (sim, full) = run(LARGE_FOOTING, DeviceChoice::Cpu, "lsfoot");
    // The grid moved, and the footing settled by several centimeters.
    let settle = (0..sim.part.node_count()).map(|n| full.disp[3 * n + 2]).fold(0.0, f64::min);
    assert!(settle < -0.05, "settlement {settle}");
    let one = run_ranks(LARGE_FOOTING, 1, "lsfoot1");
    for n in [2, 3] {
        let many = run_ranks(LARGE_FOOTING, n, &format!("lsfoot{n}"));
        assert!(one.0 == many.0, "{n} ranks: displacements differ");
        assert!(one.1 == many.1, "{n} ranks: stresses differ");
    }
    // Restart after the first large-strain stage.
    let dir = out_path("lsfoot");
    let opts = Options {
        device: DeviceChoice::Cpu,
        output: dir.clone(),
        quiet: true,
        restart: Some(dir.join("checkpoints").join("02_load")),
        ..Default::default()
    };
    let mut again = Simulation::new(Model::parse(LARGE_FOOTING).unwrap(), &Serial, opts).unwrap();
    assert_eq!(again.run().unwrap().len(), 1);
    let st = again.state().unwrap();
    assert!(st.pos == full.pos && st.disp == full.disp && st.zsig == full.zsig && st.sel == full.sel, "restart differs");
    if !gpu_available() {
        eprintln!("GPU part skipped: no GPU");
        return;
    }
    let opts = Options {
        device: DeviceChoice::Gpu,
        output: out_dir("lsfoot_gpu"),
        exact: true,
        quiet: true,
        ..Default::default()
    };
    let (_, gpu) = run_with(LARGE_FOOTING, opts, "lsfoot_gpu");
    assert!(gpu.pos == full.pos, "GPU coordinates differ");
    assert!(gpu.disp == full.disp && gpu.zsig == full.zsig && gpu.ivar == full.ivar && gpu.sel == full.sel, "GPU state differs");
}

/// Complementary error function (Abramowitz and Stegun 7.1.26, error below
/// 1.5e-7).
fn erfc(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.3275911 * x.abs());
    let p = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let e = p * (-x * x).exp();
    if x >= 0.0 { e } else { 2.0 - e }
}

/// A long bar at 0 degrees whose end is held at 100 from time 0: the
/// temperature is 100 erfc(x / (2 sqrt(kappa t))).
#[test]
fn transient_conduction_in_a_bar_follows_the_error_function() {
    let src = r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [10.0, 0.1, 0.1]
cells = [100, 1, 1]
[[material]]
name = "rock"
model = "elastic"
density = 2000.0
young = 1.0e9
poisson = 0.25
conductivity = 2.0
specific_heat = 1000.0
[[stage]]
name = "heat"
assign = [{ material = "rock" }]
temperature = [{ value = 0.0 }, { region = { x = [0.0, 0.0] }, value = 100.0, fix = true }]
thermal = { time = 1.0e6 }
solve = { steps = 0 }
"#;
    let (sim, st) = run(src, DeviceChoice::Cpu, "conduction");
    // kappa t = 1e-6 * 1e6 = 1.
    let mut worst = 0.0f64;
    for n in 0..sim.part.node_count() {
        let x = sim.part.pos[3 * n];
        worst = worst.max((st.temp[n] - 100.0 * erfc(x / 2.0)).abs());
    }
    assert!(worst < 0.03, "largest error {worst} degrees");
}

/// Steady conduction through two layers (conductivity 1 and 3) from a face
/// at 100 degrees to one cooled by convection (h = 2, ambient 10): the heat
/// flux is 90 / (1/1 + 1/3 + 1/2); then with the hot face replaced by a
/// flux of 40 into the slab.
#[test]
fn steady_conduction_through_layers_with_convection_and_flux() {
    let src = r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [2.0, 0.2, 0.2]
cells = [20, 1, 1]
[[group]]
name = "b"
region = { x = [1.0, 2.0] }
[[material]]
name = "a"
model = "elastic"
young = 1.0e9
poisson = 0.25
conductivity = 1.0
[[material]]
name = "b"
model = "elastic"
young = 1.0e9
poisson = 0.25
conductivity = 3.0
[[stage]]
name = "fixed"
assign = [{ material = "a" }, { material = "b", region = { group = "b" } }]
temperature = [{ region = { x = [0.0, 0.0] }, value = 100.0, fix = true }]
convection = [{ region = { x = [2.0, 2.0] }, coefficient = 2.0, temperature = 10.0 }]
thermal = { ratio = 1.0e-10 }
solve = { steps = 0 }
[[stage]]
name = "flux"
temperature = [{ region = { x = [0.0, 0.0] }, value = 100.0, fix = false }]
heat_flux = [{ region = { x = [0.0, 0.0] }, value = 40.0 }]
thermal = { ratio = 1.0e-10 }
solve = { steps = 0 }
"#;
    let model = Model::parse(src).unwrap();
    let dir = out_dir("layers");
    let mut sim = Simulation::new(model.clone(), &Serial, Options { device: DeviceChoice::Cpu, output: dir.clone(), quiet: true, ..Default::default() }).unwrap();
    let mut stop = model.clone();
    stop.stage.truncate(1);
    let mut first = Simulation::new(stop, &Serial, Options { device: DeviceChoice::Cpu, output: out_dir("layers1"), quiet: true, ..Default::default() }).unwrap();
    assert!(first.run().unwrap().iter().all(|r| r.converged));
    let st = first.state().unwrap();
    let q = 90.0 / (1.0 + 1.0 / 3.0 + 0.5);
    let exact = |x: f64| if x <= 1.0 { 100.0 - q * x } else { 100.0 - q - q * (x - 1.0) / 3.0 };
    for n in 0..first.part.node_count() {
        let x = first.part.pos[3 * n];
        assert!((st.temp[n] - exact(x)).abs() < 1e-6, "fixed: T {} vs {} at x {x}", st.temp[n], exact(x));
    }
    assert!(sim.run().unwrap().iter().all(|r| r.converged));
    let st = sim.state().unwrap();
    let t2 = 10.0 + 40.0 / 2.0;
    let exact = |x: f64| if x >= 1.0 { t2 + 40.0 * (2.0 - x) / 3.0 } else { t2 + 40.0 / 3.0 + 40.0 * (1.0 - x) };
    for n in 0..sim.part.node_count() {
        let x = sim.part.pos[3 * n];
        assert!((st.temp[n] - exact(x)).abs() < 1e-6, "flux: T {} vs {} at x {x}", st.temp[n], exact(x));
    }
}

/// A uniform heat source warms an insulated block by q t / (rho c) = 50
/// degrees. Held on all sides, the block's stress is -3 K alpha dT; free,
/// it expands by alpha dT without stress.
fn heated_block(fix: &str) -> String {
    format!(
        r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [2.0, 2.0, 2.0]
cells = [2, 2, 2]
[[material]]
name = "rock"
model = "elastic"
density = 2000.0
young = 1.0e9
poisson = 0.25
conductivity = 1.0
specific_heat = 1000.0
expansion = 1.0e-5
[[stage]]
name = "set"
assign = [{{ material = "rock" }}]
fix = [{fix}]
temperature = [{{ value = 20.0 }}]
solve = {{ steps = 10 }}
[[stage]]
name = "heat"
heat_source = [{{ power = 1.0e5 }}]
thermal = {{ time = 1000.0 }}
solve = {{ ratio = 1.0e-9 }}
"#
    )
}

#[test]
fn heat_source_warms_a_block_that_expands_or_carries_the_thermal_stress() {
    let held = r#"{ dof = "xyz" }"#;
    let (sim, st) = run(&heated_block(held), DeviceChoice::Cpu, "heated_held");
    for n in 0..sim.part.node_count() {
        assert!((st.temp[n] - 70.0).abs() < 1e-9, "T {}", st.temp[n]);
    }
    let k = 1.0e9 / 1.5;
    let exact = -3.0 * k * 1.0e-5 * 50.0;
    for lz in 0..sim.part.cell_count() {
        let s = cell_stress(&sim, &st, lz);
        for a in 0..3 {
            assert!((s[a] / exact - 1.0).abs() < 1e-9, "stress {s:?} vs {exact}");
        }
        assert!(s[3].abs() < 1e-6 && s[4].abs() < 1e-6 && s[5].abs() < 1e-6);
    }
    let free = r#"{ region = { x = [0.0, 0.0] }, dof = "x" }, { region = { y = [0.0, 0.0] }, dof = "y" }, { region = { z = [0.0, 0.0] }, dof = "z" }"#;
    let (sim, st) = run(&heated_block(free), DeviceChoice::Cpu, "heated_free");
    for n in 0..sim.part.node_count() {
        for a in 0..3 {
            let u = 1.0e-5 * 50.0 * sim.part.pos[3 * n + a];
            assert!((st.disp[3 * n + a] - u).abs() < 1e-9, "u {} vs {u}", st.disp[3 * n + a]);
        }
    }
    for lz in 0..sim.part.cell_count() {
        let s = cell_stress(&sim, &st, lz);
        assert!(s.iter().all(|v| v.abs() < 1.0), "free stress {s:?}");
    }
}

/// A heated region in a block of rock under gravity, with convection at
/// the surface, and the stresses it causes.
const HEATED_ROCK: &str = r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [6.0, 4.0, 4.0]
cells = [6, 4, 4]
[settings]
gravity = [0.0, 0.0, -9.81]
[[group]]
name = "canister"
region = { x = [2.0, 4.0], y = [1.0, 3.0], z = [1.0, 3.0] }
[[material]]
name = "rock"
model = "mohr-coulomb"
density = 2500.0
young = 1.0e9
poisson = 0.25
cohesion = 3.0e5
friction = 30.0
tension = 1.0e5
conductivity = 3.0
specific_heat = 900.0
expansion = 1.0e-5
[history]
interval = 20
points = [[3.0, 2.0, 2.0]]
[[stage]]
name = "gravity"
assign = [{ material = "rock" }]
fix = [
  { region = { z = [0.0, 0.0] }, dof = "xyz" },
  { region = { x = [0.0, 0.0] }, dof = "x" },
  { region = { x = [6.0, 6.0] }, dof = "x" },
  { region = { y = [0.0, 0.0] }, dof = "y" },
  { region = { y = [4.0, 4.0] }, dof = "y" },
]
temperature = [{ value = 15.0 }, { region = { z = [0.0, 0.0] }, value = 15.0, fix = true }]
solve = { ratio = 1.0e-5 }
[[stage]]
name = "heat"
heat_source = [{ region = { group = "canister" }, power = 2.0e3 }]
convection = [{ region = { z = [4.0, 4.0] }, coefficient = 5.0, temperature = 10.0 }]
thermal = { time = 2.0e6 }
solve = { ratio = 1.0e-5 }
[[stage]]
name = "more"
thermal = { time = 2.0e6 }
solve = { ratio = 1.0e-5 }
"#;

#[test]
fn thermal_results_do_not_depend_on_ranks_or_device_and_restart() {
    let (sim, full) = run(HEATED_ROCK, DeviceChoice::Cpu, "hot");
    let tmax = full.temp.iter().fold(0.0f64, |a, &t| a.max(t));
    assert!(tmax > 20.0, "largest temperature {tmax}");
    let _ = sim;
    let one = run_ranks(HEATED_ROCK, 1, "hot1");
    for n in [2, 3] {
        let many = run_ranks(HEATED_ROCK, n, &format!("hot{n}"));
        assert!(one.0 == many.0, "{n} ranks: displacements differ");
        assert!(one.1 == many.1, "{n} ranks: stresses differ");
    }
    let dir = out_path("hot");
    let opts = Options {
        device: DeviceChoice::Cpu,
        output: dir.clone(),
        quiet: true,
        restart: Some(dir.join("checkpoints").join("02_heat")),
        ..Default::default()
    };
    let mut again = Simulation::new(Model::parse(HEATED_ROCK).unwrap(), &Serial, opts).unwrap();
    assert_eq!(again.run().unwrap().len(), 1);
    let st = again.state().unwrap();
    assert!(st.temp == full.temp && st.disp == full.disp && st.zsig == full.zsig, "restart differs");
    if !gpu_available() {
        eprintln!("GPU part skipped: no GPU");
        return;
    }
    let opts = Options {
        device: DeviceChoice::Gpu,
        output: out_dir("hot_gpu"),
        exact: true,
        quiet: true,
        ..Default::default()
    };
    let (_, gpu) = run_with(HEATED_ROCK, opts, "hot_gpu");
    assert!(gpu.temp == full.temp && gpu.ztemp == full.ztemp, "GPU temperatures differ");
    assert!(gpu.disp == full.disp && gpu.zsig == full.zsig, "GPU state differs");
}

/// The last row of a run's history, by column name prefix.
fn history_last(dir: &std::path::Path) -> impl Fn(&str) -> f64 + use<> {
    let text = std::fs::read_to_string(dir.join("history.csv")).unwrap();
    let header: Vec<String> = text.lines().next().unwrap().split(',').map(String::from).collect();
    let last: Vec<f64> = text.lines().last().unwrap().split(',').map(|v| v.parse().unwrap()).collect();
    move |name: &str| last[header.iter().position(|h| h.starts_with(name)).unwrap()]
}

#[test]
fn script_queries_match_the_column_and_fill_history_columns() {
    let script = r#"[history]
interval = 50
[script]
history = ["base", "top", "szz", "check_count"]
source = '''
let checks = 0;
fn base() { force(#{ z: [0, 0] })[2] }
fn top() { displacement(0.5, 0.5, 10.0)[2] }
fn szz() { stress(#{ z: [0.0, 1.0] })[2] }
fn check_count() { checks }
fn on_check() { checks += 1; }
'''
[[material]]"#;
    let src = COLUMN.replace("[[material]]", script);
    let (sim, st) = run(&src, DeviceChoice::Cpu, "script_query");
    let col = history_last(&out_path("script_query"));
    let (rho, g, h) = (2000.0, 9.81, 10.0);
    let weight = rho * g * h;
    assert!((col("base") + weight).abs() < 1e-3 * weight, "base force {}", col("base"));
    // The two lowest cells: their mean stress is that at z = 0.5.
    let szz = -rho * g * (h - 0.5);
    assert!((col("szz") - szz).abs() < 1e-3 * rho * g * h, "szz {} vs {szz}", col("szz"));
    let m = 1.0e8 / 1.5 + 4.0 * (1.0e8 / 2.5) / 3.0;
    let exact = -rho * g * h * h / (2.0 * m);
    assert!((col("top") - exact).abs() < 1e-3 * exact.abs(), "settlement {} vs {exact}", col("top"));
    // A check every 50 steps; the history records before the check's call.
    assert_eq!(col("check_count"), (sim.step / 50 - 1) as f64);
    assert!(st.disp.iter().all(|v| v.is_finite()));
    // History functions must exist; regions must be valid.
    let bad = src.replace("\"check_count\"]", "\"check_count\", \"nope\"]");
    let e = Simulation::new(Model::parse(&bad).unwrap(), &Serial, Options { quiet: true, ..Default::default() });
    assert!(e.err().unwrap().to_string().contains("no history function nope()"));
    let bad = src.replace("z: [0.0, 1.0]", "q: [0.0, 1.0]");
    let model = Model::parse(&bad).unwrap();
    let opts = Options { device: DeviceChoice::Cpu, output: out_dir("script_bad"), quiet: true, ..Default::default() };
    let e = Simulation::new(model, &Serial, opts).unwrap().run().unwrap_err();
    assert!(format!("{e:#}").contains("unknown field `q`"), "{e:#}");
}

#[test]
fn script_changes_match_the_same_stage_keys() {
    // No gravity; pressure on the top of a laterally confined column.
    let keys = COLUMN.replace("gravity = [0.0, 0.0, -9.81]", "").replace(
        "solve = { ratio = 1.0e-7 }",
        "pressure = [{ region = { z = [10.0, 10.0] }, value = 1.0e5 }]\nsolve = { ratio = 1.0e-7 }",
    );
    let script = keys
        .replace("pressure = [{ region = { z = [10.0, 10.0] }, value = 1.0e5 }]\n", "")
        .replace("  { region = { z = [0.0, 0.0] }, dof = \"xyz\" },\n", "")
        .replace(
            "[[material]]",
            "[script]\nsource = '''\nfn on_stage(name) {\n  pressure(#{ z: [10, 10] }, 1.0e5);\n  fix(#{ z: [0, 0] }, \"xyz\");\n}\n'''\n[[material]]",
        );
    assert!(!script.contains("value = 1.0e5") && script.contains("on_stage"));
    let (_, a) = run(&keys, DeviceChoice::Cpu, "script_keys");
    let (_, b) = run(&script, DeviceChoice::Cpu, "script_same");
    assert!(a.disp == b.disp && a.zsig == b.zsig, "the script's changes differ from the stage keys");
}

/// A servo: the top of a confined column moves at a velocity the script
/// sets at each check so that the stress of the top cell reaches 100 kPa,
/// then the script ends the solve. The base fixity and a first load come
/// from the script too (stage "settle").
const SERVO: &str = r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [1.0, 1.0, 4.0]
cells = [1, 1, 4]
[history]
interval = 50
[script]
history = ["szz", "check_count"]
source = '''
let gain = 0.0;
let checks = 0;
fn szz() { stress(#{ z: [3, 4] })[2] }
fn check_count() { checks }
fn on_stage(name) {
  if name == "settle" {
    fix(#{ z: [0, 0] }, "xyz");
    pressure(#{ z: [4, 4] }, 2.0e4);
    gain = 0.5;
  }
  if name == "servo" { checks = 0; }
}
fn on_check() {
  if stage() != "servo" { return; }
  checks += 1;
  let e = -1.0e5 - szz();
  if abs(e) < 1.0 { stop(); return; }
  // Constrained modulus 1.2e8 Pa, height 4 m, 50 steps per check.
  fix(#{ z: [4, 4] }, "z", [0.0, 0.0, gain * e * 4.0 / (50.0 * 1.2e8)]);
}
'''
[[material]]
name = "soil"
model = "elastic"
density = 2000.0
young = 1.0e8
poisson = 0.25
[[stage]]
name = "settle"
assign = [{ material = "soil" }]
fix = [
  { region = { x = [0.0, 0.0] }, dof = "x" },
  { region = { x = [1.0, 1.0] }, dof = "x" },
  { region = { y = [0.0, 0.0] }, dof = "y" },
  { region = { y = [1.0, 1.0] }, dof = "y" },
]
solve = { ratio = 1.0e-7 }
[[stage]]
name = "servo"
fix = [{ region = { z = [4.0, 4.0] }, dof = "z" }]
solve = { steps = 20000 }
"#;

#[test]
fn script_servo_reaches_its_stress_and_stops_the_solve() {
    let (sim, st) = run(SERVO, DeviceChoice::Cpu, "servo");
    let col = history_last(&out_path("servo"));
    assert!((col("szz") + 1.0e5).abs() < 1.0, "szz {}", col("szz"));
    assert!(col("check_count") > 3.0 && col("check_count") < 100.0, "{} checks", col("check_count"));
    let top = (0..sim.part.node_count()).find(|&n| sim.part.pos[3 * n + 2] == 4.0).unwrap();
    let exact = -1.0e5 * 4.0 / 1.2e8;
    let uz = st.disp[3 * top + 2];
    assert!((uz - exact).abs() < 1e-4 * exact.abs(), "top {uz} vs {exact}");
    for lz in 0..sim.part.cell_count() {
        let s = cell_stress(&sim, &st, lz);
        assert!((s[2] + 1.0e5).abs() < 10.0 && (s[0] + 1.0e5 / 3.0).abs() < 10.0, "cell {lz}: {s:?}");
    }
}

#[test]
fn script_runs_do_not_depend_on_ranks_and_restart_exactly() {
    let one = run_ranks(SERVO, 1, "servo1");
    let many = run_ranks(SERVO, 3, "servo3");
    assert!(one.0 == many.0 && one.1 == many.1, "3 ranks differ");
    let dir = out_dir("servo_full");
    let opts = |output, restart| Options {
        device: DeviceChoice::Cpu,
        output,
        quiet: true,
        restart,
        checkpoint_every: Some(200),
        ..Default::default()
    };
    let model = Model::parse(SERVO).unwrap();
    let mut sim = Simulation::new(model.clone(), &Serial, opts(dir.clone(), None)).unwrap();
    sim.run().unwrap();
    let full = sim.state().unwrap();
    let ck = dir.join("checkpoints");
    let mid = std::fs::read_dir(&ck)
        .unwrap()
        .filter_map(|e| e.unwrap().file_name().into_string().ok())
        .find(|f| f.starts_with("02_servo_step"))
        .expect("a checkpoint during the servo stage");
    for (name, stem) in [("servo_r1", "01_settle".to_string()), ("servo_r2", mid.split(".r").next().unwrap().to_string())] {
        // The restart continues the history of the run.
        let out = out_dir(name);
        std::fs::create_dir_all(&out).unwrap();
        std::fs::copy(dir.join("history.csv"), out.join("history.csv")).unwrap();
        let mut again = Simulation::new(model.clone(), &Serial, opts(out, Some(ck.join(&stem)))).unwrap();
        let res = again.run().unwrap();
        assert!(res.last().unwrap().converged, "{stem}: {res:?}");
        let st = again.state().unwrap();
        assert!(st.disp == full.disp && st.zsig == full.zsig, "restart from {stem} differs");
        let (a, b) = (history_last(&out_path(name)), history_last(&dir));
        assert_eq!(a("check_count"), b("check_count"), "{stem}");
    }
    if !gpu_available() {
        eprintln!("GPU part skipped: no GPU");
        return;
    }
    let opts = Options {
        device: DeviceChoice::Gpu,
        output: out_dir("servo_gpu"),
        exact: true,
        quiet: true,
        ..Default::default()
    };
    let (_, gpu) = run_with(SERVO, opts, "servo_gpu");
    assert!(gpu.disp == full.disp && gpu.zsig == full.zsig, "GPU state differs");
}

#[test]
fn script_changes_reach_factor_of_safety_trials() {
    // A larger top pressure in the safety stage: from a stage key or from
    // the script's on_stage.
    let (c, p, q) = (1.0e5, 1.0e5, 4.0e5);
    let base = safety_model(c, p, q);
    let keys = base.replace(
        "factor_of_safety = {}",
        "pressure = [{ region = { z = [2.0, 2.0] }, value = 4.5e5 }]\nfactor_of_safety = {}",
    );
    let script = base.replace(
        "[[material]]\nname = \"elastic\"",
        "[script]\nsource = '''\nfn on_stage(name) { if name == \"safety\" { pressure(#{ z: [2, 2] }, 4.5e5); } }\n'''\n[[material]]\nname = \"elastic\"",
    );
    assert!(keys.contains("4.5e5") && script.contains("on_stage"));
    let factor = |src: &str, name: &str| {
        run(src, DeviceChoice::Cpu, name);
        let idx: serde_json::Value =
            serde_json::from_slice(&std::fs::read(out_path(name).join("run.json")).unwrap()).unwrap();
        idx["stages"][1]["safety"]["factor"].as_f64().unwrap()
    };
    let (a, b) = (factor(&keys, "fos_keys"), factor(&script, "fos_script"));
    assert_eq!(a, b, "the script's pressure does not reach the trials");
    let exact = exact_safety(c, p, 4.5e5);
    assert!((a / exact - 1.0).abs() < 0.01, "factor {a}, exact {exact}");
}

#[test]
fn script_fix_replaces_a_base_motion_in_a_dynamic_stage() {
    // The base follows a velocity pulse of 0.01 m/s (Hann, 0.05 s) until the
    // script fixes it at 0.02 s at a steady 0.002 m/s.
    let stage = r#"[[stage]]
name = "shake"
fix = [{ region = { z = [0.0, 0.0] }, dof = "x", velocity = [0.01, 0.0, 0.0], motion = "pulse" }]
dynamic = { time = 0.1 }
"#;
    let script = "[script]\nsource = '''\nfn on_check() { if time() >= 0.02 { fix(#{ z: [0, 0] }, \"x\", [0.002, 0.0, 0.0]); } }\n'''\n[[stage]]";
    let src = shear_column(40, stage).replacen("[[stage]]", script, 1);
    let (sim, st) = run(&src, DeviceChoice::Cpu, "script_shake");
    let (h, rows) = history("script_shake");
    let (t, base) = (column(&h, "time"), column(&h, "p2_ux"));
    let held = rows.iter().find(|r| r[t] >= 0.02).unwrap();
    let last = rows.last().unwrap();
    let moved = held[base] + 0.002 * (last[t] - held[t]);
    assert!(last[t] > 0.09 && (last[base] / moved - 1.0).abs() < 1e-6, "base {} then {}, not {moved}", held[base], last[base]);
    // The displacement of the pulse until then (the full pulse: 2.5e-4 m).
    let s = held[t];
    let exact = 0.01 * 0.5 * (s - 0.05 / (2.0 * std::f64::consts::PI) * (2.0 * std::f64::consts::PI * s / 0.05).sin());
    assert!((held[base] / exact - 1.0).abs() < 0.05, "base {} vs {exact} at {s} s", held[base]);
    for n in 0..sim.part.node_count() {
        if sim.part.pos[3 * n + 2] == 0.0 {
            assert_eq!(st.vel[3 * n], 0.002);
        }
    }
    if !gpu_available() {
        eprintln!("GPU part skipped: no GPU");
        return;
    }
    let opts = Options {
        device: DeviceChoice::Gpu,
        output: out_dir("script_shake_gpu"),
        exact: true,
        quiet: true,
        ..Default::default()
    };
    let (_, gpu) = run_with(&src, opts, "script_shake_gpu");
    assert!(gpu.disp == st.disp && gpu.vel == st.vel && gpu.zsig == st.zsig, "GPU state differs");
}

/// Axial stress of the triaxial sample (mean over its cells).
fn mean_axial_stress(sim: &Simulation, st: &State) -> f64 {
    let n = sim.part.cell_count();
    (0..n).map(|lz| cell_stress(sim, st, lz)[2]).sum::<f64>() / n as f64
}

#[test]
fn drucker_prager_cones_reach_their_triaxial_strength() {
    // Triaxial compression (axial a, lateral p, compression positive):
    // (a - p) / sqrt(3) - qphi (a + 2 p) / 3 = kphi. The compression cone
    // matches Mohr-Coulomb there: a = Nphi p + 2 c sqrt(Nphi).
    let (c, phi, p) = (1.0e5f64, 30f64.to_radians(), 1.0e5);
    let r3 = 3f64.sqrt();
    let strength = |q: f64, k: f64| (k + p * (1.0 / r3 + 2.0 * q / 3.0)) / (1.0 / r3 - q / 3.0);
    let ext = (6.0 * phi.sin() / (r3 * (3.0 + phi.sin())), 6.0 * c * phi.cos() / (r3 * (3.0 + phi.sin())));
    let cases = [
        ("dp_compression", "model = \"drucker-prager\"".to_string(), 3.0 * p + 2.0 * c * 3f64.sqrt()),
        ("dp_extension", "model = \"drucker-prager\"\nfit = \"extension\"".to_string(), strength(ext.0, ext.1)),
        (
            "dp_direct",
            "model = \"drucker-prager\"\nqphi = 0.3\nkphi = 2.0e5\nqpsi = 0.1".to_string(),
            strength(0.3, 2.0e5),
        ),
    ];
    for (name, model, expected) in cases {
        let mut src = triaxial(p).replace("model = \"mohr-coulomb\"", &model);
        if name == "dp_direct" {
            src = src.replace("cohesion = 1.0e5\nfriction = 30.0\n", "");
        }
        let (sim, st) = run(&src, DeviceChoice::Cpu, name);
        let avg = mean_axial_stress(&sim, &st);
        assert!((avg / -expected - 1.0).abs() < 1e-6, "{name}: axial stress {avg} vs {}", -expected);
        assert!((0..sim.part.cell_count()).all(|lz| st.zstate[lz] & 1 != 0), "{name}: all cells yield in shear");
    }
}

/// A cube of 2 x 2 x 2 cells on rollers (x = 0, y = 0, z = 0) loaded by
/// `top` (and `sides`, pressure on x = 1 and y = 1) in a first stage, then
/// the stages `rest`.
fn roller_cube(material: &str, top: f64, sides: f64, rest: &str) -> String {
    format!(
        r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [1.0, 1.0, 1.0]
cells = [2, 2, 2]
[history]
interval = 50
points = [[1.0, 1.0, 1.0]]
[[material]]
name = "m"
{material}
[[stage]]
name = "load"
assign = [{{ material = "m" }}]
fix = [
  {{ region = {{ x = [0.0, 0.0] }}, dof = "x" }},
  {{ region = {{ y = [0.0, 0.0] }}, dof = "y" }},
  {{ region = {{ z = [0.0, 0.0] }}, dof = "z" }},
]
pressure = [
  {{ region = {{ z = [1.0, 1.0] }}, value = {top} }},
  {{ region = {{ x = [1.0, 1.0] }}, value = {sides} }},
  {{ region = {{ y = [1.0, 1.0] }}, value = {sides} }},
]
solve = {{ ratio = 1.0e-8 }}
{rest}
"#
    )
}

#[test]
fn cap_hardens_by_its_table_under_isotropic_compression() {
    // Cap pressure 1 MPa rising by 2e8 Pa per unit plastic volumetric
    // strain; slow isotropic compression (the far faces move in, then
    // hold): the cells end on the cap, p = 1e6 + 2e8 ev_p, with total
    // volumetric strain p / K + ev_p.
    let mat = "model = \"mohr-coulomb-cap\"\nyoung = 1.0e9\npoisson = 0.25\ncohesion = 1.0e5\nfriction = 30.0\ncap_table = [[0.0, 1.0e6], [0.01, 3.0e6]]";
    let v = -2.5e-7;
    let rest = format!(
        "[[stage]]\nname = \"squeeze\"\nfix = [\n  {{ region = {{ x = [1.0, 1.0] }}, dof = \"x\", velocity = [{v:e}, 0.0, 0.0] }},\n  {{ region = {{ y = [1.0, 1.0] }}, dof = \"y\", velocity = [0.0, {v:e}, 0.0] }},\n  {{ region = {{ z = [1.0, 1.0] }}, dof = \"z\", velocity = [0.0, 0.0, {v:e}] }},\n]\nsolve = {{ steps = 10000 }}\n[[stage]]\nname = \"hold\"\nfix = [\n  {{ region = {{ x = [1.0, 1.0] }}, dof = \"x\" }},\n  {{ region = {{ y = [1.0, 1.0] }}, dof = \"y\" }},\n  {{ region = {{ z = [1.0, 1.0] }}, dof = \"z\" }},\n]\nsolve = {{ ratio = 1.0e-8 }}\n"
    );
    let (sim, st) = run(&roller_cube(mat, 0.0, 0.0, &rest), DeviceChoice::Cpu, "dy_iso");
    let k = 1.0e9 / (3.0 * (1.0 - 2.0 * 0.25));
    let ev = 3.0 * 2.5e-3;
    for lz in 0..sim.part.cell_count() {
        let z = &st.zvar[lz * vistrum::device::ZV_STRIDE..];
        let (pc, evp) = (z[2], z[3]);
        let s = cell_stress(&sim, &st, lz);
        let p = -(s[0] + s[1] + s[2]) / 3.0;
        assert!(((1.0e6 + 2.0e8 * evp) / pc - 1.0).abs() < 1e-9, "cap pressure {pc} at plastic strain {evp}");
        assert!((p / pc - 1.0).abs() < 2e-3, "cell {lz}: pressure {p} vs cap {pc}");
        assert!(((p / k + evp) / ev - 1.0).abs() < 2e-3, "volumetric strain {} vs {ev}", p / k + evp);
        assert!(evp > 4e-3, "compacted: {evp}");
        assert!(st.zstate[lz] & vistrum::device::ST_CAP_PAST != 0);
        assert!(st.zstate[lz] & 4 == 0, "no shear yield under isotropic stress");
    }
    // In shear, the mohr-coulomb-cap model is Mohr-Coulomb (below its cap).
    let src = triaxial(1.0e5).replace(
        "model = \"mohr-coulomb\"",
        "model = \"mohr-coulomb-cap\"\ncap_table = [[0.0, 1.0e8]]",
    );
    let (sim, st) = run(&src, DeviceChoice::Cpu, "dy_triax");
    let expected = -(3.0 * 1.0e5 + 2.0 * 1.0e5 * 3f64.sqrt());
    let avg = mean_axial_stress(&sim, &st);
    assert!((avg / expected - 1.0).abs() < 0.01, "axial stress {avg} vs {expected}");
}

/// Cyclic simple shear in the x-y plane of a column of three Byrne cells
/// (cohesionless, 35 degrees) under an isotropic effective stress of 100
/// kPa, in dynamic stages of 128 steps of 2^-14 s: the y = 1 face moves
/// along x by `gamma` (the shear strain), then by 2 gamma back and forth
/// for `cycles` cycles, then back to the start; a static stage holds it.
/// Undrained: the pores hold water and the top (z = 1) is free under its
/// pressure; else the top is fixed (constant volume).
fn byrne_shear(props: &str, undrained: bool, gamma: f64, cycles: usize) -> String {
    let (water, top, load) = if undrained {
        (
            "[water]\n",
            "",
            "pore_pressure = [{ value = 0.0 }]\npressure = [{ region = { z = [1.0, 1.0] }, value = 1.0e5 }]\n",
        )
    } else {
        ("", ", { region = { z = [1.0, 1.0] }, dof = \"z\" }", "")
    };
    let flag = if undrained { "undrained = true\n" } else { "" };
    let (dt, t) = (2f64.powi(-14), 2f64.powi(-7));
    let shear = |name: &str, sign: f64, k: f64| {
        format!(
            "[[stage]]\nname = \"{name}\"\n{flag}fix = [{{ region = {{ y = [1.0, 1.0] }}, dof = \"x\", velocity = [{:e}, 0.0, 0.0] }}]\ndynamic = {{ time = {:e}, time_step = {dt:e} }}\n",
            sign * gamma / t,
            k * t
        )
    };
    let mut stages = shear("out", 1.0, 1.0);
    for c in 0..cycles {
        stages += &shear(&format!("back{c}"), -1.0, 2.0);
        stages += &shear(&format!("forth{c}"), 1.0, 2.0);
    }
    stages += &shear("return", -1.0, 1.0);
    let hold = if undrained { "ratio = 1.0e-10" } else { "steps = 10" };
    stages += &format!("[[stage]]\nname = \"hold\"\n{flag}fix = [{{ region = {{ y = [1.0, 1.0] }}, dof = \"x\" }}]\nsolve = {{ {hold} }}\n");
    format!(
        r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [1.0, 1.0, 1.0]
cells = [1, 1, 3]
{water}[[material]]
name = "sand"
model = "byrne"
density = 2000.0
young = 1.0e8
poisson = 0.25
friction = 35.0
porosity = 0.4
{props}
[[stage]]
name = "start"
assign = [{{ material = "sand" }}]
initial_stress = [{{ xx = -1.0e5, yy = -1.0e5, zz = -1.0e5 }}]
{load}{flag}fix = [{{ dof = "xy" }}, {{ region = {{ z = [0.0, 0.0] }}, dof = "z" }}{top}]
solve = {{ steps = 0 }}
{stages}"#
    )
}

/// Byrne's compaction after the half cycles of `byrne_shear`: the first
/// changes the shear strain by gamma (0 to the peak), the 2 cycles after
/// it by 2 gamma each (the last, back to 0, has no reversal after it).
fn byrne_compaction(c1: f64, c2: f64, gamma: f64, cycles: usize) -> f64 {
    let mut evd = 0.0;
    for g in std::iter::once(gamma / 2.0).chain(std::iter::repeat_n(gamma, 2 * cycles)) {
        evd += 0.5 * c1 * g * (-c2 * evd / g).exp();
    }
    evd
}

#[test]
fn byrne_model_compacts_and_builds_pore_pressure_under_cyclic_shear() {
    let (gamma, cycles) = (1.0e-4, 10);
    let k = 1.0e8 / (3.0 * (1.0 - 2.0 * 0.25));
    let g = 1.0e8 / 2.5;
    // Constant volume: the mean effective stress falls by K evd.
    let evd = byrne_compaction(1.0, 0.4, gamma, cycles);
    let (sim, st) = run(&byrne_shear("c1 = 1.0", false, gamma, cycles), DeviceChoice::Cpu, "byrne_cv");
    for lz in 0..sim.part.cell_count() {
        let z = st.zvar[lz * vistrum::device::ZV_STRIDE + 2];
        assert!((z / evd - 1.0).abs() < 1e-9, "cell {lz}: compaction {z} vs {evd}");
        let s = cell_stress(&sim, &st, lz);
        let p = -(s[0] + s[1] + s[2]) / 3.0;
        assert!((p - (1.0e5 - k * evd)).abs() < 1e-6, "cell {lz}: mean stress {p}");
        assert_eq!(st.zstate[lz], 0, "cell {lz}: elastic below the strength");
    }
    assert!(k * evd > 0.25e5, "the mean stress falls by {}", k * evd);
    // Undrained under a constant vertical stress: the compaction goes into
    // the pore pressure, dp = (Kw/n) K evd / (M + Kw/n) with the
    // constrained modulus M. (C1 from the relative density; the settlement
    // adds a little to the deviatoric strain of the cycles, a little
    // differently in each cell.)
    let c1 = 7600.0 * 35f64.powf(-2.5);
    let evd = byrne_compaction(c1, 0.4 / c1, gamma, cycles);
    let src = byrne_shear("relative_density = 35.0", true, gamma, cycles);
    let (sim, st) = run(&src, DeviceChoice::Cpu, "byrne_u");
    let (mw, m) = (2.0e9 / 0.4, k + 4.0 * g / 3.0);
    for lz in 0..sim.part.cell_count() {
        let z = st.zvar[lz * vistrum::device::ZV_STRIDE + 2];
        assert!((z / evd - 1.0).abs() < 1e-3, "cell {lz}: compaction {z} vs {evd}");
        let dp = mw * k * z / (m + mw);
        let t = cell_stress(&sim, &st, lz);
        assert!((t[2] + 1.0e5).abs() < 1e-4, "cell {lz}: vertical total stress {}", t[2]);
        for &p in &st.pp {
            assert!((p / dp - 1.0).abs() < 1e-5, "pore pressure {p} vs {dp}");
        }
    }
    assert!(st.pp[0] > 0.25e5, "pore pressure ratio {}", st.pp[0] / 1.0e5);
    // The same on 3 ranks and on the GPU, bit for bit.
    let model = Model::parse(&src).unwrap();
    let out = out_dir("byrne_ranks");
    let ranks = vistrum::comm::with_threads(3, |comm| {
        let opts = Options { device: DeviceChoice::Cpu, output: out.clone(), quiet: true, ..Default::default() };
        let mut sim = Simulation::new(model.clone(), comm, opts)?;
        sim.run()?;
        Ok((sim.part.cell_gid.clone(), sim.part.node_gid.clone(), sim.state()?))
    })
    .unwrap();
    for (cells, nodes, r) in ranks {
        for (l, &gz) in cells.iter().enumerate() {
            let w = vistrum::device::ZV_STRIDE;
            let lz = sim.part.cell_gid.iter().position(|&x| x == gz).unwrap();
            assert_eq!(r.zvar[l * w..(l + 1) * w], st.zvar[lz * w..(lz + 1) * w], "3 ranks: cell {gz}");
        }
        for (l, &gn) in nodes.iter().enumerate() {
            let ln = sim.part.node_gid.iter().position(|&x| x == gn).unwrap();
            assert_eq!(r.pp[l], st.pp[ln], "3 ranks: node {gn}");
        }
    }
    if gpu_available() {
        let opts = Options { device: DeviceChoice::Gpu, exact: true, output: out_dir("byrne_gpu"), quiet: true, ..Default::default() };
        let mut gs = Simulation::new(model, &Serial, opts).unwrap();
        gs.run().unwrap();
        let gs = gs.state().unwrap();
        assert!(gs.zvar == st.zvar && gs.pp == st.pp && gs.disp == st.disp, "GPU: results differ");
    }
}

/// Top displacement (z) of the cube's corner over time, from the history.
fn corner_settlement(name: &str) -> Vec<(f64, f64)> {
    let (h, rows) = history(name);
    let (uz, t) = (column(&h, "p1_uz"), column(&h, "time"));
    rows.iter().map(|r| (r[t], r[uz])).collect()
}

#[test]
fn burgers_creep_under_constant_stress_follows_the_exact_curve() {
    // Uniaxial stress s: axial strain s/E + s t / (3 eta_M) + s (1 -
    // exp(-G_K t / eta_K)) / (3 G_K).
    let (e, gk, hk, hm, s) = (1.0e9, 2.0e8, 2.0e12, 4.0e14, 1.0e6);
    let mat = format!(
        "model = \"burgers\"\nyoung = {e:e}\npoisson = 0.25\nkelvin_shear = {gk:e}\nkelvin_viscosity = {hk:e}\nmaxwell_viscosity = {hm:e}"
    );
    let creep = "[[stage]]\nname = \"creep\"\ncreep = { time = 3.0e4, time_step = 3.0 }\n";
    run(&roller_cube(&mat, s, 0.0, creep), DeviceChoice::Cpu, "burgers");
    let exact = |t: f64| s / e + s * t / (3.0 * hm) + s * (1.0 - (-gk * t / hk).exp()) / (3.0 * gk);
    let h = corner_settlement("burgers");
    let (t_end, u_end) = *h.last().unwrap();
    assert_eq!(t_end, 3.0e4, "the stage ends at its time");
    for &(t, u) in h.iter().filter(|(t, _)| *t >= 3.0e3) {
        let x = exact(t);
        assert!((-u / x - 1.0).abs() < 1e-3, "t = {t}: strain {} vs {x}", -u);
    }
    assert!(-u_end > 2.5 * s / e, "creep more than doubles the elastic strain");
}

#[test]
fn power_law_creep_has_the_rate_a_q_to_the_n() {
    // Uniaxial stress s: axial strain s / E + A s^n t, with the creep time
    // step fixed and adapting to the ratio.
    let (e, a, n, s, time) = (1.0e9f64, 2.0e-25f64, 3.0f64, 1.0e6f64, 1.0e4f64);
    let mat = format!("model = \"power\"\nyoung = {e:e}\npoisson = 0.25\ncreep_constant = {a:e}\ncreep_exponent = {n}");
    let exact = |t: f64| s / e + a * s.powf(n) * t;
    for (name, creep) in [
        ("power_fixed", "{ time = 1.0e4, time_step = 1.0 }"),
        ("power_auto", "{ time = 1.0e4, time_step = 0.1, max_time_step = 20.0 }"),
    ] {
        let stage = format!("[[stage]]\nname = \"creep\"\ncreep = {creep}\n");
        run(&roller_cube(&mat, s, 0.0, &stage), DeviceChoice::Cpu, name);
        let idx: serde_json::Value =
            serde_json::from_slice(&std::fs::read(out_path(name).join("run.json")).unwrap()).unwrap();
        let steps = idx["stages"][1]["steps"].as_u64().unwrap();
        let h = corner_settlement(name);
        let (t, u) = *h.last().unwrap();
        assert_eq!(t, time);
        let x = exact(time);
        assert!((-u / x - 1.0).abs() < 2e-3, "{name}: strain {} vs {x} ({steps} steps)", -u);
        if name == "power_auto" {
            assert!(steps < 5000, "{name}: the time step grows ({steps} steps)");
        }
    }
}

#[test]
fn creep_with_mohr_coulomb_yield_reaches_the_strength() {
    // Without creep time, burgers-mohr and power-mohr are Mohr-Coulomb.
    let expected = -(3.0 * 1.0e5 + 2.0 * 1.0e5 * 3f64.sqrt());
    for (name, model) in [
        ("bm_triax", "model = \"burgers-mohr\"\nkelvin_shear = 1.0e7\nkelvin_viscosity = 1.0e12\nmaxwell_viscosity = 1.0e15"),
        ("pm_triax", "model = \"power-mohr\"\ncreep_constant = 1.0e-20\ncreep_exponent = 2.0"),
    ] {
        let src = triaxial(1.0e5).replace("model = \"mohr-coulomb\"", model);
        let (sim, st) = run(&src, DeviceChoice::Cpu, name);
        let avg = mean_axial_stress(&sim, &st);
        assert!((avg / expected - 1.0).abs() < 0.01, "{name}: axial stress {avg} vs {expected}");
    }
}

/// Layers of the new models under a load, then creep with an adapting step.
const LAYERS: &str = r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [2.0, 2.0, 4.0]
cells = [3, 3, 8]
[settings]
gravity = [0.0, 0.0, -9.81]
[history]
interval = 50
points = [[1.0, 1.0, 4.0]]
[[group]]
name = "dp"
region = { z = [0.0, 1.0] }
[[group]]
name = "dy"
region = { z = [1.0, 2.0] }
[[group]]
name = "bu"
region = { z = [2.0, 3.0] }
[[group]]
name = "pw"
region = { z = [3.0, 4.0] }
[[material]]
name = "dp"
model = "drucker-prager"
density = 2000.0
young = 1.0e8
poisson = 0.3
cohesion = 2.0e4
friction = 25.0
dilation = 5.0
tension = 1.0e4
[[material]]
name = "dy"
model = "mohr-coulomb-cap"
density = 2000.0
young = 1.0e8
poisson = 0.3
cohesion = 2.0e4
friction = 25.0
cap_table = [[0.0, 3.0e4], [0.05, 3.0e5]]
cohesion_table = [[0.0, 2.0e4], [0.02, 5.0e3]]
[[material]]
name = "bu"
model = "burgers-mohr"
density = 2000.0
young = 1.0e8
poisson = 0.3
cohesion = 1.0e4
friction = 20.0
kelvin_shear = 2.0e7
kelvin_viscosity = 2.0e10
maxwell_viscosity = 1.0e12
[[material]]
name = "pw"
model = "power-mohr"
density = 2000.0
young = 1.0e8
poisson = 0.3
cohesion = 1.0e4
friction = 20.0
creep_constant = 1.0e-15
creep_exponent = 2.0
[[stage]]
name = "settle"
assign = [
  { region = { group = "dp" }, material = "dp" },
  { region = { group = "dy" }, material = "dy" },
  { region = { group = "bu" }, material = "bu" },
  { region = { group = "pw" }, material = "pw" },
]
fix = [
  { region = { z = [0.0, 0.0] }, dof = "xyz" },
  { region = { x = [0.0, 0.0] }, dof = "x" },
  { region = { x = [2.0, 2.0] }, dof = "x" },
  { region = { y = [0.0, 0.0] }, dof = "y" },
  { region = { y = [2.0, 2.0] }, dof = "y" },
]
pressure = [{ region = { z = [4.0, 4.0], x = [0.0, 1.0] }, value = 1.2e5 }]
solve = { ratio = 1.0e-5 }
[[stage]]
name = "creep"
creep = { time = 2.0e3, time_step = 1.0, max_time_step = 10.0 }
"#;

#[test]
fn new_models_do_not_depend_on_ranks_device_or_restart() {
    let one = run_ranks(LAYERS, 1, "layers1");
    let many = run_ranks(LAYERS, 3, "layers3");
    assert!(one.0 == many.0 && one.1 == many.1, "3 ranks differ");
    let dir = out_dir("layers_full");
    let opts = |output, restart| Options {
        device: DeviceChoice::Cpu,
        output,
        quiet: true,
        restart,
        checkpoint_every: Some(300),
        ..Default::default()
    };
    let model = Model::parse(LAYERS).unwrap();
    let mut sim = Simulation::new(model.clone(), &Serial, opts(dir.clone(), None)).unwrap();
    let res = sim.run().unwrap();
    let full = sim.state().unwrap();
    assert!(res[1].creep.as_ref().is_some_and(|c| c.time == 2.0e3 && c.time_step > 1.0), "{:?}", res[1].creep);
    for (bit, what) in [(1, "shear"), (vistrum::device::ST_CAP_PAST, "cap")] {
        assert!(full.zstate.iter().any(|&s| s & bit != 0), "some cells yield ({what})");
    }
    let ck = dir.join("checkpoints");
    let mid = std::fs::read_dir(&ck)
        .unwrap()
        .filter_map(|e| e.unwrap().file_name().into_string().ok())
        .find(|f| f.starts_with("02_creep_step"))
        .expect("a checkpoint during the creep stage");
    let mut again = Simulation::new(model.clone(), &Serial, opts(out_dir("layers_restart"), Some(ck.join(mid.split(".r").next().unwrap())))).unwrap();
    let r2 = again.run().unwrap();
    let st = again.state().unwrap();
    assert!(st.disp == full.disp && st.zsig == full.zsig && st.zvar == full.zvar, "restart differs");
    assert_eq!(r2.last().unwrap().creep.as_ref().unwrap().time, 2.0e3);
    if !gpu_available() {
        eprintln!("GPU part skipped: no GPU");
        return;
    }
    let opts = Options {
        device: DeviceChoice::Gpu,
        output: out_dir("layers_gpu"),
        exact: true,
        quiet: true,
        ..Default::default()
    };
    let (_, gpu) = run_with(LAYERS, opts, "layers_gpu");
    assert!(gpu.disp == full.disp && gpu.zsig == full.zsig && gpu.zvar == full.zvar, "GPU state differs");
}

/// A 1 x 1 x 10 column without gravity, saturated at zero pore pressure
/// and held at 0 on the plane z = `held`, with the stage entries `entries`
/// and steady flow.
fn flow_column(held: f64, entries: &str) -> String {
    format!(
        r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [1.0, 1.0, 10.0]
cells = [1, 1, 20]
[[material]]
name = "sand"
model = "elastic"
young = 1.0e8
poisson = 0.25
mobility = 1.0e-9
[[stage]]
name = "flow"
assign = [{{ material = "sand" }}]
pore_pressure = [{{ value = 0.0 }}, {{ region = {{ z = [{held:?}, {held:?}] }}, value = 0.0, fix = true }}]
{entries}
flow = {{ ratio = 1.0e-10 }}
solve = {{ steps = 0 }}
"#
    )
}

#[test]
fn wells_and_recharge_drive_darcy_flow() {
    // Injection of Q at the base of a column drained at the top: steady flux
    // Q / A upward, p = Q / (k A) (10 - z); recharge R on the top face of a
    // column drained at the base: p = R z / k.
    let (k, q, r) = (1.0e-9, 2.0e-6, 3.0e-7);
    let cases = [
        ("well", 10.0, format!("well = [{{ region = {{ z = [0.0, 0.0] }}, rate = {q:e} }}]"), q),
        ("recharge", 0.0, format!("recharge = [{{ region = {{ z = [10.0, 10.0] }}, value = {r:e} }}]"), r),
    ];
    for (name, held, entries, rate) in cases {
        let (sim, st) = run(&flow_column(held, &entries), DeviceChoice::Cpu, name);
        for n in 0..sim.part.node_count() {
            let z = sim.part.pos[3 * n + 2];
            let p = rate / k * (z - held).abs();
            assert!((st.pp[n] - p).abs() < 1e-6 * rate * 10.0 / k, "{name}, z {z}: p {} vs {p}", st.pp[n]);
        }
        let f = flow_result(name);
        assert!((f.outflow / rate - 1.0).abs() < 1e-6, "{name}: the water leaves where held: {f:?}");
        // The same pore pressures on 3 ranks and on the GPU.
        let mut by_gid: std::collections::HashMap<u64, f64> = (0..sim.part.node_count()).map(|n| (sim.part.node_gid[n], st.pp[n])).collect();
        let model = Model::parse(&flow_column(held, &entries)).unwrap();
        let out = out_dir(&format!("{name}_r3"));
        let parts = vistrum::comm::with_threads(3, |comm| {
            let opts = Options { device: DeviceChoice::Cpu, output: out.clone(), quiet: true, ..Default::default() };
            let mut sim = Simulation::new(model.clone(), comm, opts)?;
            sim.run()?;
            Ok((sim.part.node_gid.clone(), sim.state()?.pp))
        })
        .unwrap();
        for (gids, pp) in parts {
            for (g, p) in gids.iter().zip(pp) {
                assert_eq!(by_gid[g], p, "{name}: 3 ranks differ at node {g}");
            }
        }
        if gpu_available() {
            let opts = Options { device: DeviceChoice::Gpu, output: out_dir(&format!("{name}_gpu")), exact: true, quiet: true, ..Default::default() };
            let (gsim, gst) = run_with(&flow_column(held, &entries), opts, name);
            for n in 0..gsim.part.node_count() {
                assert_eq!(by_gid.remove(&gsim.part.node_gid[n]).unwrap(), gst.pp[n], "{name}: the GPU differs");
            }
        }
    }
}

/// A 1 x 1 x 10 column (40 cells) of silt with a van Genuchten retention
/// curve and gravity, with the stage entries `entries`.
fn unsaturated_column(entries: &str) -> String {
    unsaturated_column_of(40, entries)
}

fn unsaturated_column_of(cells: usize, entries: &str) -> String {
    format!(
        r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [1.0, 1.0, 10.0]
cells = [1, 1, {cells}]
[settings]
gravity = [0.0, 0.0, -9.81]
[[material]]
name = "silt"
model = "elastic"
density = 1600.0
young = 1.0e8
poisson = 0.25
porosity = 0.4
hydraulic_conductivity = 1.0e-6
retention = {{ alpha = 1.0e-4, n = 1.8, residual = 0.1 }}
[[stage]]
name = "flow"
assign = [{{ material = "silt" }}]
fix = [
  {{ region = {{ z = [0.0, 0.0] }}, dof = "xyz" }},
  {{ region = {{ x = [0.0, 0.0] }}, dof = "x" }},
  {{ region = {{ x = [1.0, 1.0] }}, dof = "x" }},
  {{ region = {{ y = [0.0, 0.0] }}, dof = "y" }},
  {{ region = {{ y = [1.0, 1.0] }}, dof = "y" }},
]
{entries}
"#
    )
}

/// Saturation of the column's retention curve at pore pressure p.
fn silt_saturation(p: f64) -> f64 {
    if p >= 0.0 {
        return 1.0;
    }
    0.1 + 0.9 * (1.0 + (1.0e-4 * -p).powf(1.8)).powf(1.0 / 1.8 - 1.0)
}

#[test]
fn unsaturated_column_drains_to_hydrostatic_suction_and_carries_its_weight() {
    // From a water table at the top, held at 4 m at the base: the steady
    // state is p = rho_w g (4 - z) throughout, with the curve's saturation
    // above the table; the total vertical stress carries the weight of the
    // soil and its water (Bishop: suctions act times the saturation).
    let w = 1000.0 * 9.81;
    let src = unsaturated_column(&format!(
        "water_table = 10.0\npore_pressure = [{{ region = {{ z = [0.0, 0.0] }}, value = {}, fix = true }}]\nflow = {{ ratio = 1.0e-9, max_steps = 500000 }}\nsolve = {{ ratio = 1.0e-7 }}",
        4.0 * w
    ));
    let (sim, st) = run(&src, DeviceChoice::Cpu, "unsat_drain");
    for n in 0..sim.part.node_count() {
        let z = sim.part.pos[3 * n + 2];
        let p = w * (4.0 - z);
        assert!((st.pp[n] - p).abs() < 1e-6 * w * 10.0, "z {z}: p {} vs {p}", st.pp[n]);
        assert!((st.sat[n] - silt_saturation(p)).abs() < 1e-6, "z {z}: saturation {} vs {}", st.sat[n], silt_saturation(p));
    }
    assert!(st.sat.iter().any(|&s| s < 0.5), "the top dries: {:?}", st.sat);
    // Weight above each cell center: density + porosity x saturation x water.
    let unit = |z: f64| 9.81 * (1600.0 + 0.4 * 1000.0 * silt_saturation(w * (4.0 - z)));
    for l in 0..sim.part.cell_count() {
        let zc = sim.part.centroid(l)[2];
        let steps = 2000;
        let h = (10.0 - zc) / steps as f64;
        let weight: f64 = (0..steps).map(|i| unit(zc + (i as f64 + 0.5) * h) * h).sum();
        let szz = cell_stress(&sim, &st, l)[2];
        assert!((szz + weight).abs() < 2e-3 * weight.max(2000.0), "z {zc}: total stress {szz} vs {}", -weight);
    }
}

#[test]
fn steady_infiltration_matches_the_richards_equation() {
    // Recharge R onto a column with the water table at its base: steady
    // downward flux R, dp/dz = R / (k kr(p)) - rho_w g from p(0) = 0,
    // integrated with fine Runge-Kutta steps.
    let (w, r) = (1000.0 * 9.81, 2.0e-7);
    let k = 1.0e-6 / w;
    let entries = format!(
        "water_table = 0.0\npore_pressure = [{{ region = {{ z = [0.0, 0.0] }}, value = 0.0, fix = true }}]\nrecharge = [{{ region = {{ z = [10.0, 10.0] }}, value = {r:e} }}]\nflow = {{ ratio = 1.0e-10, max_steps = 500000 }}\nsolve = {{ steps = 0 }}"
    );
    let kr = |p: f64| {
        let se = (silt_saturation(p) - 0.1) / 0.9;
        let m = 1.0 - 1.0 / 1.8;
        se.sqrt() * (1.0 - (1.0 - se.powf(1.0 / m)).powf(m)).powi(2)
    };
    let f = |p: f64| r / (k * kr(p)) - w;
    let exact = |z: f64| {
        let (mut p, steps) = (0.0, 20000);
        let h = z / steps as f64;
        for _ in 0..steps {
            let (a, b) = (f(p), f(p + 0.5 * h * f(p)));
            let c = f(p + 0.5 * h * b);
            let d = f(p + h * c);
            p += h / 6.0 * (a + 2.0 * b + 2.0 * c + d);
        }
        p
    };
    let far = exact(10.0);
    assert!((kr(far) / (r / (k * w)) - 1.0).abs() < 0.05, "far above the table the flux is gravity-driven");
    // The error at whole meters, on 40 and 80 cells: upstream weighting of
    // the relative permeability is first order in the cell size.
    let mut errors = Vec::new();
    for (cells, name) in [(40, "unsat_infiltration"), (80, "unsat_infiltration_fine")] {
        let (sim, st) = run(&unsaturated_column_of(cells, &entries), DeviceChoice::Cpu, name);
        let mut e: f64 = 0.0;
        for n in 0..sim.part.node_count() {
            let z = sim.part.pos[3 * n + 2];
            if z.fract() == 0.0 {
                e = e.max((st.pp[n] - exact(z)).abs());
            }
        }
        errors.push(e / far.abs());
        let fl = flow_result(name);
        assert!((fl.outflow / r - 1.0).abs() < 1e-4, "{name}: {fl:?}");
    }
    assert!(errors[1] < 0.04 && errors[1] < 0.6 * errors[0], "errors {errors:?} of the far pressure {far}");
}

#[test]
fn transient_unsaturated_flow_does_not_depend_on_ranks_or_device() {
    // Drainage over time with recharge on part of the top, on a 2 x 2 x 20
    // grid: pore pressures, saturations and displacements alike on 1 and 3
    // ranks and on the GPU.
    let src = unsaturated_column("water_table = 8.0\npore_pressure = [{ region = { z = [0.0, 0.0] }, value = 0.0, fix = true }]\nrecharge = [{ region = { z = [10.0, 10.0], x = [0.0, 0.5] }, value = 1.0e-7 }]\nflow = { time = 2.0e4 }\nsolve = { ratio = 1.0e-6 }")
        .replace("size = [1.0, 1.0, 10.0]\ncells = [1, 1, 40]", "size = [1.0, 1.0, 10.0]\ncells = [2, 2, 20]")
        .replace("[[material]]", "[water]\nbulk = 2.0e7\n[[material]]");
    let model = Model::parse(&src).unwrap();
    let mut results = Vec::new();
    for ranks in [1, 3] {
        let out = out_dir(&format!("unsat_t{ranks}"));
        let parts = vistrum::comm::with_threads(ranks, |comm| {
            let opts = Options { device: DeviceChoice::Cpu, output: out.clone(), quiet: true, ..Default::default() };
            let mut sim = Simulation::new(model.clone(), comm, opts)?;
            sim.run()?;
            let st = sim.state()?;
            Ok((sim.part.node_gid.clone(), st.pp, st.sat, st.disp))
        })
        .unwrap();
        let mut m = std::collections::BTreeMap::new();
        for (gids, pp, sat, disp) in parts {
            for (i, g) in gids.iter().enumerate() {
                m.insert(*g, (pp[i], sat[i], [disp[3 * i], disp[3 * i + 1], disp[3 * i + 2]]));
            }
        }
        results.push(m);
    }
    assert!(results[0] == results[1], "3 ranks differ");
    assert!(results[0].values().any(|v| v.0 < -1000.0 && v.1 < 1.0), "suction develops");
    if gpu_available() {
        let opts = Options { device: DeviceChoice::Gpu, output: out_dir("unsat_gpu"), exact: true, quiet: true, ..Default::default() };
        let (sim, st) = run_with(&src, opts, "unsat_gpu");
        for n in 0..sim.part.node_count() {
            let v = results[0][&sim.part.node_gid[n]];
            assert_eq!((v.0, v.1), (st.pp[n], st.sat[n]), "the GPU differs");
            assert_eq!(v.2, [st.disp[3 * n], st.disp[3 * n + 1], st.disp[3 * n + 2]], "the GPU differs");
        }
    }
}

/// A saturated cube (2 x 2 x 2 cells) heated by 10 K by a heat source,
/// then solved undrained, with the fixities `fix`.
fn heated_cube(fix: &str, load: &str) -> String {
    format!(
        r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [1.0, 1.0, 1.0]
cells = [2, 2, 2]
[water]
expansion = 2.0e-4
[[material]]
name = "clay"
model = "elastic"
density = 2000.0
young = 1.0e8
poisson = 0.25
porosity = 0.4
conductivity = 2.0
specific_heat = 1000.0
expansion = 1.0e-5
[[stage]]
name = "heat"
assign = [{{ material = "clay" }}]
fix = [{fix}]
pore_pressure = [{{ value = 0.0 }}]
heat_source = [{{ power = 2.0e3 }}]
thermal = {{ time = 1.0e4 }}
undrained = true
{load}
solve = {{ ratio = 1.0e-9 }}
"#
    )
}

#[test]
fn heating_pressurizes_the_pore_water() {
    // dT = P t / (rho c) = 10 K. Confined: p = Kw (beta_w + 3 alpha (1 - n) /
    // n) dT. Free to expand (undrained, under a constant total stress): p =
    // Kw (beta_w - 3 alpha) dT / (1 + Kw / (n K)). (The free cube carries a
    // confining pressure so that its forces, and the ratio, are not zero.)
    let (kw, bw, a, n, dt) = (2.0e9, 2.0e-4, 1.0e-5, 0.4, 10.0);
    let k = 1.0e8 / (3.0 * (1.0 - 2.0 * 0.25));
    let all = "{ region = { x = [0.0, 0.0] }, dof = \"x\" }, { region = { x = [1.0, 1.0] }, dof = \"x\" }, { region = { y = [0.0, 0.0] }, dof = \"y\" }, { region = { y = [1.0, 1.0] }, dof = \"y\" }, { region = { z = [0.0, 0.0] }, dof = \"z\" }, { region = { z = [1.0, 1.0] }, dof = \"z\" }";
    let rollers = "{ region = { x = [0.0, 0.0] }, dof = \"x\" }, { region = { y = [0.0, 0.0] }, dof = \"y\" }, { region = { z = [0.0, 0.0] }, dof = \"z\" }";
    let confined = kw * (bw + 3.0 * a * (1.0 - n) / n) * dt;
    let free = kw * (bw - 3.0 * a) * dt / (1.0 + kw / (n * k));
    let load = "initial_stress = [{ xx = -1.0e5, yy = -1.0e5, zz = -1.0e5 }]\npressure = [{ region = { x = [1.0, 1.0] }, value = 1.0e5 }, { region = { y = [1.0, 1.0] }, value = 1.0e5 }, { region = { z = [1.0, 1.0] }, value = 1.0e5 }]";
    for (name, fix, load, p) in [("tp_confined", all, "", confined), ("tp_free", rollers, load, free)] {
        let (_, st) = run(&heated_cube(fix, load), DeviceChoice::Cpu, name);
        for (i, (&t, &pp)) in st.temp.iter().zip(&st.pp).enumerate() {
            assert!((t - dt).abs() < 1e-9 * dt, "{name}: temperature {t} at {i}");
            assert!((pp / p - 1.0).abs() < 1e-3, "{name}: pore pressure {pp} vs {p}");
        }
    }
    // Drained, the pore pressures stay as set.
    let (_, st) = run(&heated_cube(all, "").replace("undrained = true\n", ""), DeviceChoice::Cpu, "tp_drained");
    assert!(st.temp.iter().all(|&t| (t - dt).abs() < 1e-9 * dt) && st.pp.iter().all(|&p| p == 0.0));
}

#[test]
fn thermal_pressurization_does_not_depend_on_ranks_or_device() {
    // A 2 x 2 x 6 column heated in its lower third: temperatures, pore
    // pressures and displacements alike on 1 and 3 ranks and on the GPU.
    let rollers = "{ region = { x = [0.0, 0.0] }, dof = \"x\" }, { region = { y = [0.0, 0.0] }, dof = \"y\" }, { region = { z = [0.0, 0.0] }, dof = \"z\" }";
    let load = "initial_stress = [{ xx = -1.0e5, yy = -1.0e5, zz = -1.0e5 }]\npressure = [{ region = { x = [1.0, 1.0] }, value = 1.0e5 }, { region = { y = [1.0, 1.0] }, value = 1.0e5 }, { region = { z = [3.0, 3.0] }, value = 1.0e5 }]";
    let src = heated_cube(rollers, load)
        .replace("size = [1.0, 1.0, 1.0]\ncells = [2, 2, 2]", "size = [1.0, 1.0, 3.0]\ncells = [2, 2, 6]")
        .replace("heat_source = [{ power = 2.0e3 }]", "heat_source = [{ region = { z = [0.0, 1.0] }, power = 2.0e3 }]");
    let model = Model::parse(&src).unwrap();
    let mut results = Vec::new();
    for ranks in [1, 3] {
        let out = out_dir(&format!("tp_r{ranks}"));
        let parts = vistrum::comm::with_threads(ranks, |comm| {
            let opts = Options { device: DeviceChoice::Cpu, output: out.clone(), quiet: true, ..Default::default() };
            let mut sim = Simulation::new(model.clone(), comm, opts)?;
            sim.run()?;
            let st = sim.state()?;
            Ok((sim.part.node_gid.clone(), st.temp, st.pp, st.disp))
        })
        .unwrap();
        let mut m = std::collections::BTreeMap::new();
        for (gids, temp, pp, disp) in parts {
            for (i, g) in gids.iter().enumerate() {
                m.insert(*g, (temp[i], pp[i], [disp[3 * i], disp[3 * i + 1], disp[3 * i + 2]]));
            }
        }
        results.push(m);
    }
    assert!(results[0] == results[1], "3 ranks differ");
    let pp: Vec<f64> = results[0].values().map(|v| v.1).collect();
    let (lo, hi) = pp.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &p| (a.min(p), b.max(p)));
    assert!(hi > 1.0e4 && lo < 0.5 * hi, "the pore pressures vary with the heating: {lo} to {hi}");
    if gpu_available() {
        let opts = Options { device: DeviceChoice::Gpu, output: out_dir("tp_gpu"), exact: true, quiet: true, ..Default::default() };
        let (sim, st) = run_with(&src, opts, "tp_gpu");
        for n in 0..sim.part.node_count() {
            let v = results[0][&sim.part.node_gid[n]];
            assert_eq!((v.0, v.1), (st.temp[n], st.pp[n]), "the GPU differs");
            assert_eq!(v.2, [st.disp[3 * n], st.disp[3 * n + 1], st.disp[3 * n + 2]], "the GPU differs");
        }
    }
}

/// A saturated 20 m column (1 x 1 x 80 cells, porosity 0.4, water bulk
/// modulus 2e8 Pa) on an absorbing base that keeps its rollers, without
/// gravity, at a pore pressure and confining stress of 2e5 Pa (so that the
/// water stays in compression), with a Hann pulse of 1e4 Pa (0.025 s) on
/// its top in an undrained dynamic stage.
fn undrained_pulse_column() -> String {
    let d = 0.025;
    let mut pts: Vec<String> = (0..=50)
        .map(|i| {
            let s = i as f64 * d / 50.0;
            format!("[{s}, {}]", 20.0 + 0.5 * (1.0 - (2.0 * std::f64::consts::PI * s / d).cos()))
        })
        .collect();
    pts.push("[1.0, 20.0]".into());
    format!(
        r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [1.0, 1.0, 20.0]
cells = [1, 1, 80]
[settings]
gravity = [0.0, 0.0, 0.0]
[water]
bulk = 2.0e8
[[material]]
name = "soil"
model = "elastic"
density = 2000.0
shear = 2.0e7
bulk = 3.3333333e7
porosity = 0.4
[[motion]]
name = "pulse"
points = [{}]
[history]
interval = 1
points = [[0.0, 0.0, 10.0], [0.0, 0.0, 0.0]]
[[stage]]
name = "saturate"
assign = [{{ material = "soil" }}]
fix = [{{ dof = "xy" }}, {{ region = {{ z = [0.0, 0.0] }}, dof = "xyz" }}]
pore_pressure = [{{ value = 2.0e5 }}]
initial_stress = [{{ xx = -2.0e5, yy = -2.0e5, zz = -2.0e5 }}]
pressure = [{{ region = {{ z = [20.0, 20.0] }}, value = 2.0e5 }}]
solve = {{ ratio = 1.0e-9 }}
[[stage]]
name = "pulse"
absorbing = [{{ region = {{ z = [0.0, 0.0] }}, dof = "z" }}]
pressure = [{{ region = {{ z = [20.0, 20.0] }}, value = 1.0e4, motion = "pulse" }}]
undrained = true
dynamic = {{ time = 0.12 }}
"#,
        pts.join(", ")
    )
}

#[test]
fn undrained_dynamic_pore_pressures_follow_the_wave() {
    // The pulse travels at the undrained wave speed Cp = sqrt((K + 4G/3 +
    // Kw/n) / rho) (rho with the pore water), with particle velocity p /
    // (rho Cp) and pore pressure p (Kw/n) / (K + 4G/3 + Kw/n), and leaves
    // through the absorbing base (of undrained impedance) without reflection.
    let (rho, g, k, kwn) = (2000.0 + 0.4 * 1000.0f64, 2.0e7, 3.3333333e7, 2.0e8 / 0.4);
    let mu = k + 4.0 * g / 3.0 + kwn;
    let cp = (mu / rho).sqrt();
    let src = undrained_pulse_column();
    run(&src, DeviceChoice::Cpu, "undrained_pulse");
    let (h, rows) = history("undrained_pulse");
    let (t, vz, pp, vb) = (column(&h, "time"), column(&h, "p1_vz"), column(&h, "p1_pore_pressure"), column(&h, "p2_vz"));
    let peak = rows.iter().min_by(|a, b| a[vz].total_cmp(&b[vz])).unwrap();
    let v = -1.0e4 / (rho * cp);
    assert!((peak[vz] / v - 1.0).abs() < 1e-3, "peak {} vs {v}", peak[vz]);
    assert!((peak[t] - (10.0 / cp + 0.0125)).abs() < 1e-3, "arrival {} vs {}", peak[t], 10.0 / cp + 0.0125);
    let pmax = rows.iter().map(|r| r[pp]).fold(f64::NEG_INFINITY, f64::max) - 2.0e5;
    let p = 1.0e4 * kwn / mu;
    assert!((pmax / p - 1.0).abs() < 1e-3, "pore pressure {pmax} vs {p}");
    // Gone 2 pulse lengths after reaching the base: at rest, without pore
    // pressure.
    let late = rows.iter().filter(|r| r[t] > 20.0 / cp + 0.05);
    let rest = late.clone().fold(0.0f64, |m, r| m.max(r[vz].abs()).max(r[vb].abs()));
    assert!(rest < 2e-3 * v.abs(), "left after the wave: {rest}");
    let left = late.fold(0.0f64, |m, r| m.max((r[pp] - 2.0e5).abs()));
    assert!(left < 2e-3 * p, "pore pressure after the wave: {left}");
    // Alike on 1 and 3 ranks and on the GPU.
    let (one, _) = run_ranks(&src, 1, "undrained_pulse_r1");
    let (three, _) = run_ranks(&src, 3, "undrained_pulse_r3");
    assert!(one == three, "3 ranks differ");
    if gpu_available() {
        let opts = Options { device: DeviceChoice::Gpu, output: out_dir("undrained_pulse_gpu"), exact: true, quiet: true, ..Default::default() };
        let (sim, st) = run_with(&src, opts, "undrained_pulse_gpu");
        for n in 0..sim.part.node_count() {
            assert_eq!(one[&sim.part.node_gid[n]], st.disp[3 * n..3 * n + 3].to_vec(), "the GPU differs");
        }
    }
}

/// A 10 m deep site of two layers (stiff below 5 m, soft above) under
/// gravity, 0.25 m cells: a plane-strain slice `width` m wide (`cells_x`
/// cells, held in y), with `fix` in the gravity stage and `dynamic` (a Hann
/// pulse "pulse" of 0.05 s) in the second, recording the velocities at
/// `points`.
fn layered_site(width: f64, cells_x: usize, fix: &str, dynamic: &str, points: &str) -> String {
    let d = 0.05;
    let pts: Vec<String> = (0..=50)
        .map(|i| {
            let s = i as f64 * d / 50.0;
            format!("[{s}, {}]", 0.5 * (1.0 - (2.0 * std::f64::consts::PI * s / d).cos()))
        })
        .collect();
    format!(
        r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [{width}, 1.0, 10.0]
cells = [{cells_x}, 1, 40]
[settings]
gravity = [0.0, 0.0, -9.81]
[[material]]
name = "stiff"
model = "elastic"
density = 2000.0
shear = 4.0e7
bulk = 8.0e7
[[material]]
name = "soft"
model = "elastic"
density = 1800.0
shear = 1.0e7
bulk = 2.0e7
[[motion]]
name = "pulse"
points = [{}]
[history]
interval = 1
points = {points}
[[stage]]
name = "gravity"
assign = [{{ material = "stiff" }}, {{ region = {{ z = [5.0, 10.0] }}, material = "soft" }}]
fix = [{fix}]
solve = {{ ratio = 1.0e-9 }}
[[stage]]
name = "shake"
{dynamic}
dynamic = {{ time = 0.4 }}
"#,
        pts.join(", ")
    )
}

#[test]
fn free_field_sides_let_a_layered_site_respond_as_its_column() {
    // A shear and compression pulse through an absorbing base: with free-field
    // sides, every node of the slice moves as the one-dimensional
    // column of the same layers (shear: a column free in x only;
    // compression: one free in z only), at the middle and at the sides;
    // with rollers instead the sides cannot shear.
    let sides = "{ region = { x = [0.0, 0.0] }, dof = \"x\" }, { region = { x = [10.0, 10.0] }, dof = \"x\" }";
    let held = format!("{{ dof = \"y\" }}, {sides}, {{ region = {{ z = [0.0, 0.0] }}, dof = \"xyz\" }}");
    let base = "absorbing = [{ region = { z = [0.0, 0.0] }, velocity = [0.01, 0.0, 0.005], motion = \"pulse\", dof = \"xz\" }]";
    let ff = "free_field = [{ region = { x = [0.0, 0.0] }, dof = \"xz\" }, { region = { x = [10.0, 10.0] }, dof = \"xz\" }]";
    let points = "[[5.0, 0.0, 10.0], [0.0, 0.0, 10.0], [5.0, 0.0, 5.0], [10.0, 0.0, 2.5]]";
    let site = layered_site(10.0, 10, &held, &format!("{base}\n{ff}"), points);
    let rollers = layered_site(10.0, 10, &held, base, points);
    let col = "[[0.0, 0.0, 10.0], [0.0, 0.0, 10.0], [0.0, 0.0, 5.0], [0.0, 0.0, 2.5]]";
    let shear = layered_site(
        1.0,
        1,
        "{ dof = \"yz\" }, { region = { z = [0.0, 0.0] }, dof = \"xyz\" }",
        "absorbing = [{ region = { z = [0.0, 0.0] }, velocity = [0.01, 0.0, 0.0], motion = \"pulse\", dof = \"x\" }]",
        col,
    );
    let compression = layered_site(
        1.0,
        1,
        "{ dof = \"xy\" }, { region = { z = [0.0, 0.0] }, dof = \"xyz\" }",
        "absorbing = [{ region = { z = [0.0, 0.0] }, velocity = [0.0, 0.0, 0.005], motion = \"pulse\", dof = \"z\" }]",
        col,
    );
    for (src, name) in [(&site, "ff_site"), (&rollers, "ff_rollers"), (&shear, "ff_shear"), (&compression, "ff_compression")] {
        run(src, DeviceChoice::Cpu, name);
    }
    let (hs, rs) = history("ff_site");
    let (hr, rr) = history("ff_rollers");
    let (hx, rx) = history("ff_shear");
    let (hz, rz) = history("ff_compression");
    assert!(rs.len() == rx.len() && rs.len() == rz.len());
    for p in 1..=4 {
        for (h, r, c) in [(&hx, &rx, "vx"), (&hz, &rz, "vz")] {
            let (i, j) = (column(&hs, &format!("p{p}_{c}")), column(h, &format!("p{p}_{c}")));
            let peak = r.iter().fold(0.0f64, |m, v| m.max(v[j].abs()));
            let diff = rs.iter().zip(r.iter()).fold(0.0f64, |m, (a, b)| m.max((a[i] - b[j]).abs()));
            assert!(peak > 1.0e-3 && diff < 1.0e-5 * peak, "point {p} {c}: {diff} of {peak}");
        }
    }
    let (i, j) = (column(&hr, "p2_vx"), column(&hx, "p2_vx"));
    let peak = rx.iter().fold(0.0f64, |m, v| m.max(v[j].abs()));
    let diff = rr.iter().zip(rx.iter()).fold(0.0f64, |m, (a, b)| m.max((a[i] - b[j]).abs()));
    assert!(diff > 0.5 * peak, "rollers: {diff} of {peak}");
    // Alike on 1 and 3 ranks and on the GPU.
    let (one, _) = run_ranks(&site, 1, "ff_site_r1");
    let (three, _) = run_ranks(&site, 3, "ff_site_r3");
    assert!(one == three, "3 ranks differ");
    if gpu_available() {
        let opts = Options { device: DeviceChoice::Gpu, output: out_dir("ff_site_gpu"), exact: true, quiet: true, ..Default::default() };
        let (sim, st) = run_with(&site, opts, "ff_site_gpu");
        for n in 0..sim.part.node_count() {
            assert_eq!(one[&sim.part.node_gid[n]], st.disp[3 * n..3 * n + 3].to_vec(), "the GPU differs");
        }
    }
}

/// A 2 m beam (outside the mesh: no links) clamped at x = 10 and propped at
/// x = 12, with plastic moment 1 kN m and a load P at its middle.
fn propped_beam(p: f64, solve: &str) -> String {
    format!(
        r#"{SMALL_BLOCK}
[[structure]]
name = "beam"
type = "beam"
lines = [[[10.0, 0.0, 0.0], [12.0, 0.0, 0.0]]]
segments = 8
young = 2.0e11
area = 1.0e-2
inertia = [1.0e-5, 2.0e-5]
polar = 2.0e-5
plastic_moment = 1.0e3
[[stage]]
name = "load"
assign = [{{ material = "rock" }}]
fix = [{{ dof = "xyz" }}]
install = ["beam"]
structure_fix = [{{ structure = "beam", region = {{ x = [10.0, 10.0] }}, dof = "xyz", rotation = "xyz" }}, {{ structure = "beam", region = {{ x = [12.0, 12.0] }}, dof = "xyz" }}]
structure_load = [{{ structure = "beam", region = {{ x = [11.0, 11.0] }}, force = [0.0, 0.0, -{p}] }}]
solve = {solve}
"#
    )
}

#[test]
fn propped_beam_forms_plastic_hinges_and_collapses_at_six_mp_over_l() {
    // Elastic, the clamp carries 3 P L / 16, which reaches Mp at P = 16 Mp /
    // (3 L) = 2667 N; then a hinge holds Mp there, the middle carries P L /
    // 4 - Mp / 2, and the beam collapses at P = 6 Mp / L = 3000 N.
    let (mp, l) = (1.0e3, 2.0);
    let p = 2900.0;
    run(&propped_beam(p, "{ ratio = 1.0e-10 }"), DeviceChoice::Cpu, "hinge");
    let r = structure_results("hinge", "01_load");
    // (Damped steps overshoot a little: the hinge then unloads elastically
    // by a few 1e-5 of Mp, in equilibrium.)
    let mz = &r["moment_z"].1;
    assert!((mz[0].abs() / mp - 1.0).abs() < 1e-4, "clamp {}", mz[0]);
    let mid = p * l / 4.0 - mz[0].abs() / 2.0;
    for m in [mz[7], mz[8]] {
        assert!((m.abs() / mid - 1.0).abs() < 1e-6, "middle {m} vs {mid}");
    }
    let y = &r["yield_state"].1;
    assert!(y[0] as i32 & 2 != 0 && y[1..].iter().all(|&v| v == 0.0), "a hinge at the clamp only: {y:?}");
    // Beyond the collapse load: a mechanism, no equilibrium.
    let model = Model::parse(&propped_beam(3100.0, "{ ratio = 1.0e-6, max_steps = 20000 }")).unwrap();
    let opts = Options { device: DeviceChoice::Cpu, output: out_dir("hinge_collapse"), quiet: true, ..Default::default() };
    let mut sim = Simulation::new(model, &Serial, opts).unwrap();
    let res = sim.run().unwrap();
    assert!(!res[0].converged, "collapse: {res:?}");
    assert!(res[0].structures[0].yielding >= 2, "hinges at the clamp and the load: {:?}", res[0].structures);
}

#[test]
fn simply_supported_plate_has_the_navier_deflection_and_moment() {
    // A 2 m square shell, 0.02 m thick (outside the mesh: no links), on
    // simple supports, under 10 kPa as forces q h^2 at its nodes (the
    // supported ones carry theirs to the supports): the centre deflects by
    // the Navier series, and the moment of the triangle nearest it (from
    // its centroid) is the series' there, about 0.0479 q a^2.
    let n = 16;
    let (q, a, e, t, nu) = (1.0e4, 2.0, 2.0e11, 0.02, 0.3);
    let h = a / n as f64;
    let support = |r: &str| format!("{{ structure = \"plate\", region = {{ {r} }}, dof = \"xyz\" }}");
    let src = format!(
        r#"{SMALL_BLOCK}
[[structure]]
name = "plate"
type = "shell"
surfaces = [[[10.0, 0.0, 0.0], [12.0, 0.0, 0.0], [12.0, 2.0, 0.0], [10.0, 2.0, 0.0]]]
segments = {n}
young = {e:e}
poisson = {nu}
thickness = {t}
[[stage]]
name = "load"
assign = [{{ material = "rock" }}]
fix = [{{ dof = "xyz" }}]
install = ["plate"]
structure_fix = [{}, {}, {}, {}]
structure_load = [{{ structure = "plate", force = [0.0, 0.0, {:e}] }}]
solve = {{ ratio = 1.0e-10, max_steps = 200000 }}
"#,
        support("x = [10.0, 10.0]"),
        support("x = [12.0, 12.0]"),
        support("y = [0.0, 0.0]"),
        support("y = [2.0, 2.0]"),
        -q * h * h
    );
    let (sim, _) = run(&src, DeviceChoice::Cpu, "plate");
    assert_eq!((sim.structs.nodes.len(), sim.structs.tris.len()), ((n + 1) * (n + 1), 2 * n * n));
    let d = e * t * t * t / (12.0 * (1.0 - nu * nu));
    let mut sum = 0.0;
    for i in (1..400).step_by(2) {
        for j in (1..400).step_by(2) {
            // sin(i pi / 2) sin(j pi / 2)
            let s = if (i + j) % 4 == 2 { 1.0 } else { -1.0 };
            sum += s / (i as f64 * j as f64 * ((i * i + j * j) as f64 / (a * a)).powi(2));
        }
    }
    let exact = 16.0 * q / (std::f64::consts::PI.powi(6) * d) * sum;
    let r = structure_results("plate", "01_load");
    let w = r["displacement"].1.chunks(3).map(|u| u[2]).fold(0.0, f64::min);
    assert!((-w / exact - 1.0).abs() < 3e-3, "centre deflection {w} vs {exact}");
    let centroid = |k: usize| [0, 1].map(|c| sim.structs.tris[k].nodes.iter().map(|&p| sim.structs.nodes[p].pos[c]).sum::<f64>() / 3.0);
    let off = |k: usize| (centroid(k)[0] - 11.0).hypot(centroid(k)[1] - 1.0);
    let k = (0..sim.structs.tris.len()).min_by(|&i, &j| off(i).total_cmp(&off(j))).unwrap();
    let (x, y) = (centroid(k)[0] - 10.0, centroid(k)[1]);
    let pi = std::f64::consts::PI;
    let mut exact = 0.0;
    for i in (1..400).step_by(2) {
        for j in (1..400).step_by(2) {
            let (fi, fj) = (i as f64, j as f64);
            let c = 16.0 * q / (pi.powi(4) * fi * fj * ((fi * fi + fj * fj) / (a * a)).powi(2));
            exact += c * (fi * fi + nu * fj * fj) / (a * a) * (fi * pi * x / a).sin() * (fj * pi * y / a).sin();
        }
    }
    assert!((exact / (0.0479 * q * a * a) - 1.0).abs() < 1e-2);
    // Sagging: tension on the side away from the normal (+z), so negative.
    let m = r["bending_moment"].1[3 * k];
    assert!((-m / exact - 1.0).abs() < 5e-3, "moment {m} vs {exact}");
}

#[test]
fn cylinder_shell_pulled_along_its_axis_carries_the_force_over_its_circumference() {
    // A free cylinder (24 flat facets around, poisson 0), held at its base
    // ring and pulled at its top ring by equal forces at the nodes: the
    // membrane force along the axis (x of the surface axes) is the force
    // over the faceted circumference, and the top rises by N L / (E t).
    let (r, l, e, t, f, around) = (0.5, 2.0, 2.0e11, 0.01, 1.0e3, 24);
    let src = format!(
        r#"{SMALL_BLOCK}
[[structure]]
name = "tube"
type = "shell"
cylinders = [{{ a = [10.0, 0.0, 0.0], b = [10.0, 0.0, {l:?}], radius = {r:?}, around = {around} }}]
segments = 4
young = {e:e}
poisson = 0.0
thickness = {t:?}
[[stage]]
name = "pull"
assign = [{{ material = "rock" }}]
fix = [{{ dof = "xyz" }}]
install = ["tube"]
structure_fix = [{{ structure = "tube", region = {{ z = [0.0, 0.0] }}, dof = "xyz" }}]
structure_load = [{{ structure = "tube", region = {{ z = [{l:?}, {l:?}] }}, force = [0.0, 0.0, {f:e}] }}]
solve = {{ ratio = 1.0e-10, max_steps = 200000 }}
"#
    );
    let (sim, _) = run(&src, DeviceChoice::Cpu, "tube");
    assert_eq!((sim.structs.nodes.len(), sim.structs.tris.len()), (5 * around, 8 * around));
    for node in &sim.structs.nodes {
        let radial = [node.pos[0] - 10.0, node.pos[1]];
        let out = (node.tangent[0] * radial[0] + node.tangent[1] * radial[1]) / r;
        assert!(out > 0.99 && node.tangent[2].abs() < 1e-12, "outward normal {:?}", node.tangent);
    }
    let n = f * around as f64 / (around as f64 * 2.0 * r * (std::f64::consts::PI / around as f64).sin());
    let res = structure_results("tube", "01_pull");
    for m in res["membrane_force"].1.chunks(3) {
        assert!((m[0] / n - 1.0).abs() < 1e-6, "axial membrane force {m:?} vs {n}");
        assert!(m[1].abs() < 1e-6 * n && m[2].abs() < 1e-6 * n, "uniaxial {m:?}");
    }
    let top: Vec<f64> = res["displacement"].1.chunks(3).zip(&sim.structs.nodes).filter(|(_, p)| p.pos[2] == l).map(|(u, _)| u[2]).collect();
    assert_eq!(top.len(), around);
    for w in top {
        assert!((w / (n * l / (e * t)) - 1.0).abs() < 1e-6, "top {w}");
    }
}

/// A stiff liner (0.5 m of steel) on the top of a fixed block 1 m square,
/// with normal springs 1e9 Pa/m (tensile strength 20 kPa) and shear springs
/// 1e8 Pa/m (cohesion 10 kPa, friction 30 degrees), and the stages given.
fn liner_model(stages: &str) -> String {
    format!(
        r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [1.0, 1.0, 1.0]
cells = [2, 2, 2]
[settings]
gravity = [0.0, 0.0, 0.0]
[[material]]
name = "rock"
model = "elastic"
young = 1.0e12
poisson = 0.25
[[structure]]
name = "lining"
type = "liner"
surfaces = [[[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]]]
segments = 4
young = 2.0e11
thickness = 0.5
coupling = {{ normal_stiffness = 1.0e9, normal_cohesion = 2.0e4, shear_stiffness = 1.0e8, shear_cohesion = 1.0e4, shear_friction = 30.0 }}
[[stage]]
name = "install"
assign = [{{ material = "rock" }}]
fix = [{{ dof = "xyz" }}]
install = ["lining"]
solve = {{ steps = 0 }}
{stages}"#
    )
}

#[test]
fn liner_springs_carry_pressure_and_shear_up_to_their_strength() {
    // A uniform traction (nodal loads by the nodes' areas, 1/16, 1/32 and
    // 1/64 m2): the springs' mean displacement (weighted by those areas) is
    // the traction over the stiffness, by equilibrium. Pressed by 100 kPa
    // the shear strength is 10 kPa + 100 kPa tan 30 = 67.7 kPa: 50 kPa of
    // drag holds, 75 kPa slides; 9 kPa of pull holds (a sudden load
    // overshoots to nearly twice its value, still below the 20 kPa tensile
    // strength), 22.5 kPa pulls it off.
    let stage = |name: &str, t: [f64; 3]| {
        let load = |region: &str, a: f64| {
            format!("{{ structure = \"lining\", region = {{ {region} }}, force = [{:e}, {:e}, {:e}] }}", t[0] * a, t[1] * a, t[2] * a)
        };
        let mut l = vec![load("", 1.0 / 16.0)];
        for r in ["x = [0.0, 0.0]", "x = [1.0, 1.0]", "y = [0.0, 0.0]", "y = [1.0, 1.0]"] {
            l.push(load(r, 1.0 / 32.0));
        }
        for x in ["0.0", "1.0"] {
            for y in ["0.0", "1.0"] {
                l.push(load(&format!("x = [{x}, {x}], y = [{y}, {y}]"), 1.0 / 64.0));
            }
        }
        format!("[[stage]]\nname = \"{name}\"\nstructure_load = [{}]\nsolve = {{ ratio = 1.0e-10, max_steps = 100000 }}\n", l.join(", "))
    };
    let src = liner_model(&(stage("press", [0.0, 0.0, -1.0e5]) + stage("drag", [5.0e4, 0.0, -1.0e5]).as_str()));
    let (sim, st) = run(&src, DeviceChoice::Cpu, "liner");
    let model = Model::parse(&src).unwrap();
    let out = out_dir("liner_ranks");
    let states = vistrum::comm::with_threads(3, |comm| {
        let opts = Options { device: DeviceChoice::Cpu, output: out.clone(), quiet: true, ..Default::default() };
        let mut sim = Simulation::new(model.clone(), comm, opts)?;
        sim.run()?;
        Ok(sim.state()?.sel)
    })
    .unwrap();
    assert!(states.iter().all(|s| *s == st.sel), "3 ranks: structures differ");
    let area: Vec<f64> = sim.structs.nodes.iter().map(|n| n.length).collect();
    assert!((area.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    let mean = |name: &str, stage: &str, a: usize| {
        let r = structure_results(name, stage);
        r["displacement"].1.chunks(3).zip(&area).map(|(u, w)| u[a] * w).sum::<f64>()
    };
    let uz = mean("liner", "02_press", 2);
    assert!((uz / -1.0e-4 - 1.0).abs() < 1e-6, "settlement {uz}");
    let ux = mean("liner", "03_drag", 0);
    assert!((ux / 5.0e-4 - 1.0).abs() < 1e-6, "shear displacement {ux}");
    let last = |stages: String, name: &str| {
        let model = Model::parse(&liner_model(&stages)).unwrap();
        let opts = Options { device: DeviceChoice::Cpu, output: out_dir(name), quiet: true, ..Default::default() };
        let mut sim = Simulation::new(model, &Serial, opts).unwrap();
        let res = sim.run().unwrap();
        (res.last().unwrap().converged, res.last().unwrap().structures[0].slipping)
    };
    let (ok, slipping) = last(stage("press", [0.0, 0.0, -1.0e5]) + stage("slide", [7.5e4, 0.0, -1.0e5]).as_str(), "liner_slide");
    assert!(!ok && slipping == 25, "sliding: {ok} {slipping}");
    let (ok, slipping) = last(stage("pull", [0.0, 0.0, 9.0e3]), "liner_pull");
    assert!(ok && slipping == 0, "pull: {ok} {slipping}");
    let r = structure_results("liner_pull", "02_pull");
    assert!(r["coupling_state"].1.iter().all(|&f| f == 0.0), "the pull never exceeded the strength");
    let uz = mean("liner_pull", "02_pull", 2);
    assert!((uz / 9.0e-6 - 1.0).abs() < 1e-6, "pull {uz}");
    let (ok, slipping) = last(stage("pull", [0.0, 0.0, 2.25e4]), "liner_off");
    assert!(!ok && slipping == 25, "pulled off: {ok} {slipping}");
}

#[test]
fn geogrid_pulls_out_at_its_frictional_strength_and_does_not_depend_on_ranks_or_device() {
    // A geogrid 1 m wide from x = 1 to 5 at mid-height of a fixed block 4 m
    // long, under 100 kPa normal to it (300 kPa in its plane), pulled at
    // its free end: the force per unit width ends at (cohesion + 100 kPa
    // tan 30) times the bonded length (3 m, and half of the cell past the
    // face).
    let cells: Vec<String> = (0..16)
        .map(|i| {
            let (a, b) = (1.0 + 0.25 * i as f64, 1.25 + 0.25 * i as f64);
            format!("[[{a:?}, 0.0, 1.0], [{b:?}, 0.0, 1.0], [{b:?}, 1.0, 1.0], [{a:?}, 1.0, 1.0]]")
        })
        .collect();
    let src = format!(
        r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [4.0, 1.0, 2.0]
cells = [8, 1, 2]
[settings]
gravity = [0.0, 0.0, 0.0]
[[material]]
name = "soil"
model = "elastic"
young = 1.0e10
poisson = 0.25
[[structure]]
name = "grid"
type = "geogrid"
surfaces = [{}]
segments = 1
young = 1.0e11
poisson = 0.0
thickness = 0.01
coupling = {{ shear_stiffness = 1.0e8, shear_cohesion = 1.0e4, shear_friction = 30.0 }}
[[stage]]
name = "pull"
assign = [{{ material = "soil" }}]
initial_stress = [{{ xx = -3.0e5, yy = -3.0e5, zz = -1.0e5 }}]
fix = [{{ dof = "xyz" }}]
install = ["grid"]
structure_fix = [{{ structure = "grid", region = {{ x = [5.0, 5.0] }}, dof = "x", velocity = [1.0e-6, 0.0, 0.0] }}]
solve = {{ steps = 4000 }}
[[stage]]
name = "hold"
structure_fix = [{{ structure = "grid", region = {{ x = [5.0, 5.0] }}, dof = "x" }}]
solve = {{ ratio = 1.0e-9 }}
"#,
        cells.join(", ")
    );
    let (sim, st) = run(&src, DeviceChoice::Cpu, "geogrid");
    assert_eq!(sim.structs.links.link_node.len(), 26);
    let strength = 1.0e4 + 1.0e5 * 30f64.to_radians().tan();
    // While pulled, every bonded node slides at the strength.
    let r = structure_results("geogrid", "01_pull");
    let bonded: Vec<usize> = (0..sim.structs.nodes.len()).filter(|&k| sim.structs.links.node_link[k] >= 0).collect();
    for &k in &bonded {
        let tau = r["coupling_shear_force"].1[k];
        assert!((tau / strength - 1.0).abs() < 1e-9, "shear stress {tau} at node {k}");
        assert!(r["coupling_state"].1[k] as i32 & 2 != 0, "node {k} slipped");
    }
    // Held, the springs relax a little; the force in the free part (x > 4,
    // the mean of the two triangles at the pulled end) balances theirs (up
    // to their small components across the width: the magnitudes are
    // written).
    let r = structure_results("geogrid", "02_hold");
    let tau = &r["coupling_shear_force"].1;
    let springs: f64 = bonded.iter().map(|&k| tau[k] * sim.structs.nodes[k].length).sum();
    assert!(bonded.iter().all(|&k| tau[k] <= strength * (1.0 + 1e-12)));
    let end: Vec<usize> = (0..sim.structs.tris.len()).filter(|&t| sim.structs.tris[t].nodes.iter().all(|&k| sim.structs.nodes[k].pos[0] > 4.7)).collect();
    assert_eq!(end.len(), 2);
    let pull = end.iter().map(|&t| r["membrane_force"].1[3 * t]).sum::<f64>() / 2.0;
    assert!((pull / springs - 1.0).abs() < 1e-5, "pull-out force {pull} vs springs {springs}");
    assert!(pull <= strength * 3.125 && pull > 0.999 * strength * 3.125, "pull-out force {pull}");
    // The same on 3 ranks and on the GPU, bit for bit.
    let model = Model::parse(&src).unwrap();
    let out = out_dir("geogrid_ranks");
    let states = vistrum::comm::with_threads(3, |comm| {
        let opts = Options { device: DeviceChoice::Cpu, output: out.clone(), quiet: true, ..Default::default() };
        let mut sim = Simulation::new(model.clone(), comm, opts)?;
        sim.run()?;
        Ok(sim.state()?.sel)
    })
    .unwrap();
    for s in &states {
        assert!(*s == st.sel, "3 ranks: structures differ");
    }
    if gpu_available() {
        let opts = Options { device: DeviceChoice::Gpu, exact: true, output: out_dir("geogrid_gpu"), quiet: true, ..Default::default() };
        let (_, g) = run_with(&src, opts, "geogrid_gpu");
        assert!(g.sel == st.sel, "GPU: structures differ");
    }
}

/// A block 2 m long (cells of 1 m) on a fixed base 8 m long, pressed by
/// 100 kPa, with a large-sliding interface (friction 30 degrees) between
/// them; `push` stages follow. The
/// upper group holds the empty cells beside the block too, so that the
/// interface parts the grid along the whole base.
fn sliding_block(push: &str) -> String {
    format!(
        r#"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [8.0, 1.0, 2.0]
cells = [8, 1, 2]
[settings]
gravity = [0.0, 0.0, 0.0]
[[group]]
name = "base"
region = {{ z = [0.0, 1.0] }}
[[group]]
name = "block"
region = {{ z = [1.0, 2.0] }}
[[material]]
name = "rock"
model = "elastic"
young = 1.0e9
poisson = 0.25
[[interface]]
name = "slide"
between = ["block", "base"]
region = {{ z = [1.0, 1.0] }}
sliding = "large"
normal_stiffness = 1.0e10
shear_stiffness = 1.0e10
friction = 30.0
[[stage]]
name = "press"
assign = [{{ material = "rock" }}, {{ material = "none", region = {{ x = [2.0, 8.0], z = [1.0, 2.0] }} }}]
fix = [{{ region = {{ group = "base" }}, dof = "xyz" }}, {{ dof = "y" }}]
pressure = [{{ region = {{ x = [0.0, 2.0], z = [2.0, 2.0] }}, value = 1.0e5 }}]
solve = {{ ratio = 1.0e-8 }}
{push}"#
    )
}

/// Totals over the contact points of a state: area, normal force and the
/// shear force along x, and the mean displacement along x of the points.
fn contact_totals(sim: &Simulation, cvar: &[f64]) -> (f64, f64, f64) {
    use vistrum::contact::CV_STRIDE;
    use vistrum::device::{IV_NORMAL, IV_SHEAR};
    let (mut a, mut n, mut s) = (0.0, 0.0, 0.0);
    for p in &sim.contacts.points {
        let v = &cvar[CV_STRIDE * p.point as usize + 3..];
        a += p.area;
        n += p.area * v[IV_NORMAL];
        s += p.area * v[IV_SHEAR];
    }
    (a, n, s)
}

#[test]
fn block_slides_along_its_base_beyond_its_length_with_coulomb_friction() {
    let push = r#"[[stage]]
name = "push"
fix = [{ region = { group = "block", x = [0.0, 0.0], z = [1.0, 2.0] }, dof = "x", velocity = [2.5e-4, 0.0, 0.0] }]
solve = { steps = 10000 }
"#;
    // Pressed: the contact carries the pressure (areas of the deformed
    // faces).
    let (sim, st) = run(&sliding_block(""), DeviceChoice::Cpu, "pressed");
    assert_eq!(sim.contacts.points.len(), 6);
    let (a, n, _) = contact_totals(&sim, &st.cvar);
    assert!((a - 2.0).abs() < 1e-5, "contact area {a}");
    assert!((n / 2.0e5 - 1.0).abs() < 1e-6, "normal force {n}");
    // Pushed 2.5 m: every contact point slides at sigma_n tan 30 on the
    // base beyond the block's first footprint.
    let model = Model::parse(&sliding_block(push)).unwrap();
    let opts = Options { device: DeviceChoice::Cpu, output: out_dir("sliding"), quiet: true, ..Default::default() };
    let mut sim = Simulation::new(model, &Serial, opts).unwrap();
    let res = sim.run().unwrap();
    let st = sim.state().unwrap();
    let (_, n, s) = contact_totals(&sim, &st.cvar);
    let r = &res[1].interfaces[0];
    assert_eq!((r.pairs, r.slipping, r.open), (6, 6, 0), "{r:?}");
    let x: Vec<f64> = sim.contacts.points.iter().map(|p| st.cvar[vistrum::contact::CV_STRIDE * p.point as usize]).collect();
    let lo = x.iter().copied().fold(f64::INFINITY, f64::min);
    assert!((lo - 2.5).abs() < 1e-3, "rear contact points at x = {lo}");
    // On the block, against its motion.
    assert!((-s / (n * 30f64.to_radians().tan()) - 1.0).abs() < 1e-9, "shear {s} vs normal {n}");
    assert!((n / 2.0e5 - 1.0).abs() < 1e-3, "normal force while sliding {n}");
    // The same on 3 ranks, on the GPU and after a restart, bit for bit.
    let model = Model::parse(&sliding_block(push)).unwrap();
    let out = out_dir("sliding_ranks");
    let states = vistrum::comm::with_threads(3, |comm| {
        let opts = Options { device: DeviceChoice::Cpu, output: out.clone(), quiet: true, ..Default::default() };
        let mut sim = Simulation::new(model.clone(), comm, opts)?;
        sim.run()?;
        Ok(sim.state()?.cvar)
    })
    .unwrap();
    assert!(states.iter().all(|c| *c == st.cvar), "3 ranks: contacts differ");
    if gpu_available() {
        let opts = Options { device: DeviceChoice::Gpu, exact: true, output: out_dir("sliding_gpu"), quiet: true, ..Default::default() };
        let mut g = Simulation::new(model.clone(), &Serial, opts).unwrap();
        g.run().unwrap();
        let g = g.state().unwrap();
        assert!(g.cvar == st.cvar && g.disp == st.disp, "GPU: contacts differ");
    }
    let opts = Options {
        device: DeviceChoice::Cpu,
        output: out_dir("sliding_restart"),
        quiet: true,
        restart: Some(out_path("sliding").join("checkpoints").join("01_press")),
        ..Default::default()
    };
    let mut again = Simulation::new(model, &Serial, opts).unwrap();
    again.run().unwrap();
    let again = again.state().unwrap();
    assert!(again.cvar == st.cvar && again.disp == st.disp, "restart: contacts differ");
}

/// A Gmsh mesh of two separate grids: a base 4 m long (cells of 1 m) and,
/// 1 mm above it and half a cell along, a block of one cell.
fn separate_grids_msh() -> String {
    let mut nodes = Vec::new();
    let mut elems = Vec::new();
    let mut hexes = |o: [f64; 3], n: usize, phys: u32, nodes: &mut Vec<[f64; 3]>| {
        let first = nodes.len();
        for k in 0..2 {
            for j in 0..2 {
                for i in 0..=n {
                    nodes.push([o[0] + i as f64, o[1] + j as f64, o[2] + k as f64]);
                }
            }
        }
        let id = |i: usize, j: usize, k: usize| first + 1 + i + (n + 1) * (j + 2 * k);
        for i in 0..n {
            let c = |b: usize| id(i + (b & 1), b >> 1 & 1, b >> 2 & 1);
            elems.push((phys, [c(0), c(1), c(3), c(2), c(4), c(5), c(7), c(6)]));
        }
    };
    hexes([0.0, 0.0, 0.0], 4, 1, &mut nodes);
    hexes([1.5, 0.0, 1.001], 1, 2, &mut nodes);
    let mut s = String::from("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n2\n3 1 \"base\"\n3 2 \"block\"\n$EndPhysicalNames\n");
    s += &format!("$Nodes\n{}\n", nodes.len());
    for (i, p) in nodes.iter().enumerate() {
        s += &format!("{} {:?} {:?} {:?}\n", i + 1, p[0], p[1], p[2]);
    }
    s += &format!("$EndNodes\n$Elements\n{}\n", elems.len());
    for (i, (phys, e)) in elems.iter().enumerate() {
        let ids: Vec<String> = e.iter().map(|v| v.to_string()).collect();
        s += &format!("{} 5 2 {phys} {phys} {}\n", i + 1, ids.join(" "));
    }
    s + "$EndElements\n"
}

#[test]
fn block_of_a_separate_grid_lands_on_the_base_and_rests_on_it() {
    // Under gravity the block falls by the gap and rests on the base: its
    // corners (in the middle of the base's faces) carry its weight, each
    // pressed by sigma_n / kn.
    let (_, header) = gmsh_model("separate", &separate_grids_msh());
    let src = format!(
        r#"{header}
[settings]
gravity = [0.0, 0.0, -10.0]
[[material]]
name = "rock"
model = "elastic"
density = 2000.0
young = 1.0e9
poisson = 0.25
[[interface]]
name = "contact"
between = ["block", "base"]
region = {{ z = [0.99, 1.01] }}
sliding = "large"
normal_stiffness = 1.0e10
shear_stiffness = 1.0e10
friction = 30.0
tension = 1.0e6
[[stage]]
name = "land"
assign = [{{ material = "rock" }}]
fix = [{{ region = {{ group = "base" }}, dof = "xyz" }}, {{ dof = "y" }}]
solve = {{ ratio = 1.0e-9, max_steps = 200000 }}
"#
    );
    let (sim, st) = run(&src, DeviceChoice::Cpu, "separate");
    use vistrum::contact::CV_STRIDE;
    assert_eq!(sim.contacts.points.len(), 4);
    let (a, n, _) = contact_totals(&sim, &st.cvar);
    assert!((a - 1.0).abs() < 1e-5, "contact area {a}");
    assert!((n / 2.0e4 - 1.0).abs() < 1e-6, "normal force {n}");
    for p in &sim.contacts.points {
        let v = &st.cvar[CV_STRIDE * p.point as usize..];
        let (gap, sn) = (v[3], v[3 + vistrum::device::IV_NORMAL]);
        assert!((gap + sn / 1.0e10).abs() < 1e-15, "gap {gap} and normal stress {sn}");
        // Not bonded: the block did not touch the base at the start.
        assert!(v[3 + vistrum::device::IV_STATE] as i32 & 8 != 0);
    }
    // The same on 3 ranks and on the GPU, bit for bit.
    let model = Model::parse(&src).unwrap();
    let out = out_dir("separate_ranks");
    let states = vistrum::comm::with_threads(3, |comm| {
        let opts = Options { device: DeviceChoice::Cpu, output: out.clone(), quiet: true, ..Default::default() };
        let mut sim = Simulation::new(model.clone(), comm, opts)?;
        sim.run()?;
        Ok(sim.state()?.cvar)
    })
    .unwrap();
    assert!(states.iter().all(|s| *s == st.cvar), "3 ranks: contacts differ");
    if gpu_available() {
        let opts = Options { device: DeviceChoice::Gpu, exact: true, output: out_dir("separate_gpu"), quiet: true, ..Default::default() };
        let (_, g) = run_with(&src, opts, "separate_gpu");
        assert!(g.cvar == st.cvar, "GPU: contacts differ");
        assert_eq!(g.disp, st.disp, "GPU displacements");
    }
}

/// A quarter of a thick-walled cylinder (radii 1 and 10, plane strain)
/// drawn as an extrusion: two blocks of `n` x `n` cells from the bore to
/// r = 9 (growing by 1.1 outwards) and a ring of one cell to r = 10 (group
/// "outer"), with circular sides.
fn thick_cylinder(n: usize) -> String {
    let c = std::f64::consts::FRAC_1_SQRT_2;
    let pts: Vec<String> = [1.0, 9.0, 10.0]
        .iter()
        .flat_map(|&r| [[r, 0.0], [r * c, r * c], [0.0, r]])
        .map(|p| format!("[{:?}, {:?}]", p[0], p[1]))
        .collect();
    format!(
        r#"
[mesh]
type = "extrusion"
points = [{}]
blocks = [
  {{ corners = [0, 3, 4, 1], cells = [{n}, {n}], ratio = [1.1, 1.0], group = "rock" }},
  {{ corners = [1, 4, 5, 2], cells = [{n}, {n}], ratio = [1.1, 1.0], group = "rock" }},
  {{ corners = [3, 6, 7, 4], cells = [1, {n}], group = "outer" }},
  {{ corners = [4, 7, 8, 5], cells = [1, {n}], group = "outer" }},
]
arcs = [
  {{ points = [0, 1], center = [0.0, 0.0] }}, {{ points = [1, 2], center = [0.0, 0.0] }},
  {{ points = [3, 4], center = [0.0, 0.0] }}, {{ points = [4, 5], center = [0.0, 0.0] }},
  {{ points = [6, 7], center = [0.0, 0.0] }}, {{ points = [7, 8], center = [0.0, 0.0] }},
]
extrude = {{ y = [0.0, 1.0], cells = 1 }}
[settings]
gravity = [0.0, 0.0, 0.0]
[[material]]
name = "rock"
model = "elastic"
young = 1.0e9
poisson = 0.25
[[stage]]
name = "load"
assign = [{{ material = "rock" }}]
fix = [{{ region = {{ x = [0.0, 0.0] }}, dof = "x" }}, {{ region = {{ z = [0.0, 0.0] }}, dof = "z" }}, {{ dof = "y" }}]
pressure = [{{ region = {{ group = "outer" }}, value = 1.0e6 }}]
solve = {{ ratio = 1.0e-9, max_steps = 400000 }}
"#,
        pts.join(", ")
    )
}

#[test]
fn drawn_thick_cylinder_closes_by_the_lame_solution() {
    // Bore displacement 2 (1 + nu) (1 - nu) p a b^2 / (E (b^2 - a^2)).
    let (a, b, p, e, nu) = (1.0, 10.0, 1.0e6, 1.0e9, 0.25);
    let exact = 2.0 * (1.0 + nu) * (1.0 - nu) * p * a * b * b / (e * (b * b - a * a));
    let mut errors = Vec::new();
    for n in [8, 16] {
        let (sim, st) = run(&thick_cylinder(n), DeviceChoice::Cpu, &format!("lame_{n}"));
        assert_eq!(sim.part.global_cells as usize, 2 * n * n + 2 * n);
        // The node of the bore on the x axis.
        let k = (0..sim.part.node_count()).find(|&k| sim.part.point(k) == [1.0, 0.0, 0.0]).unwrap();
        let u = -st.disp[3 * k];
        errors.push((u / exact - 1.0).abs());
    }
    // 3.3% and 0.48%: at least second order (the faceted bore).
    assert!(errors[1] < 1e-2 && errors[1] < 0.25 * errors[0], "errors {errors:?}");
}

