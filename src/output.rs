//! Results output: VTK XML unstructured grids (one piece per rank, combined
//! by a .pvtu file on parallel runs) and a JSON index of the run.

use crate::device::{self, MAX_TETS, State};
use crate::mesh::ZoneType;
use crate::solver::{Simulation, StageResult};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::Path;

/// Index of a run, written as `run.json` in the output directory.
#[derive(Serialize, Deserialize, Debug, Clone, Default)]
pub struct RunIndex {
    pub title: String,
    pub ranks: usize,
    pub zones: u64,
    pub gridpoints: u64,
    pub groups: Vec<String>,
    /// Material names by index (0 = null).
    pub materials: Vec<String>,
    /// Structure names by index (the `structure` array of structure files).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub structures: Vec<String>,
    pub stages: Vec<StageEntry>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct StageEntry {
    pub index: usize,
    pub name: String,
    pub steps: usize,
    pub total_steps: usize,
    pub ratio: f64,
    pub converged: bool,
    pub seconds: f64,
    /// Result file relative to the output directory (.vtu or .pvtu).
    pub file: String,
    /// Piece files (.vtu) relative to the output directory.
    pub pieces: Vec<String>,
    /// Factor-of-safety stages: the factor and the trials. The result file
    /// shows the failure state of the smallest factor without equilibrium.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub safety: Option<crate::solver::Safety>,
    /// Stages with fluid flow: its steps, time and the water through the
    /// held grid points.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flow: Option<crate::solver::Flow>,
    /// Stages with heat conduction: its steps and time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thermal: Option<crate::solver::Thermal>,
    /// Dynamic stages: the time and time step.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dynamic: Option<crate::solver::Dynamic>,
    /// Creep stages: the creep time and the last creep time step.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub creep: Option<crate::solver::Creep>,
    /// Models with interfaces: their state at the end of the stage.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub interfaces: Vec<crate::solver::InterfaceStatus>,
    /// Installed structures: their state, and the file of their elements.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub structures: Vec<crate::structure::StructureStatus>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structures_file: Option<String>,
    /// Models with interfaces: the file of their faces (.vtu or .pvtu).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interfaces_file: Option<String>,
    /// The grid has moved in large strain: the result's points are its
    /// coordinates (already deformed).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub large_strain: bool,
}

/// Total stress of a zone: the effective stress less the zone's pore
/// pressure.
pub fn zone_stress(sim: &Simulation, state: &State, lz: usize) -> [f64; 6] {
    let mut s = zone_effective_stress(sim, state, lz);
    let p = crate::solver::zone_water_pressure(&sim.part, &state.pp, &state.sat, lz);
    for v in &mut s[..3] {
        *v -= p;
    }
    s
}

/// Volume-weighted effective stress of a zone from the tetrahedron
/// stresses.
pub fn zone_effective_stress(sim: &Simulation, state: &State, lz: usize) -> [f64; 6] {
    let sub = &sim.part;
    let t = sub.ztype[lz];
    let (nov, nt) = unsafe {
        (
            device::ffi::vt_overlays(t),
            device::ffi::vt_tets_per_overlay(t),
        )
    };
    let mut acc = [0.0; 6];
    let mut vsum = 0.0;
    for ov in 0..nov {
        for i in 0..nt {
            let mut p = [0.0; 12];
            for k in 0..4usize {
                let c = unsafe { device::ffi::vt_tet_node(t, ov, i, k as i32) } as usize;
                let n = sub.znodes[8 * lz + c] as usize;
                p[3 * k..3 * k + 3].copy_from_slice(&sub.pos[3 * n..3 * n + 3]);
            }
            let mut g = [0.0; 12];
            let v = unsafe { device::ffi::vt_tet_gradients(p.as_ptr(), g.as_mut_ptr()) };
            let s = &state.zsig[(lz * MAX_TETS + (ov * nt + i) as usize) * 6..][..6];
            for c in 0..6 {
                acc[c] += v * s[c];
            }
            vsum += v;
        }
    }
    acc.map(|a| a / vsum)
}

struct Appended {
    xml: String,
    data: Vec<u8>,
}

impl Appended {
    fn array(&mut self, ty: &str, name: &str, comps: usize, bytes: &[u8]) {
        let name_attr = if name.is_empty() {
            String::new()
        } else {
            format!(" Name=\"{name}\"")
        };
        self.xml.push_str(&format!(
            "        <DataArray type=\"{ty}\"{name_attr} NumberOfComponents=\"{comps}\" format=\"appended\" offset=\"{}\"/>\n",
            self.data.len()
        ));
        self.data
            .extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        self.data.extend_from_slice(bytes);
    }
}

fn f64_bytes(v: &[f64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn i32_bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn i64_bytes(v: &[i64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

const POINT_ARRAYS: [(&str, &str, usize); 3] = [
    ("Float64", "displacement", 3),
    ("Float64", "velocity", 3),
    ("Int64", "gridpoint_id", 1),
];
const CELL_ARRAYS: [(&str, &str, usize); 8] = [
    ("Float64", "stress", 6),
    ("Float64", "principal_stress", 3),
    ("Float64", "plastic_shear_strain", 1),
    ("Float64", "plastic_tensile_strain", 1),
    ("Int32", "group", 1),
    ("Int32", "material", 1),
    ("Int32", "state", 1),
    ("Int64", "zone_id", 1),
];
/// Arrays written for models with pore water.
const WATER_POINT_ARRAYS: [(&str, &str, usize); 2] =
    [("Float64", "pore_pressure", 1), ("Float64", "saturation", 1)];
const WATER_CELL_ARRAYS: [(&str, &str, usize); 1] = [("Float64", "effective_stress", 6)];
/// Point arrays written for models with heat.
const THERMAL_ARRAYS: [(&str, &str, usize); 1] = [("Float64", "temperature", 1)];
/// Point arrays written for models with interfaces (at the copies of the
/// grid points on them; 0 elsewhere).
const INTERFACE_ARRAYS: [(&str, &str, usize); 4] = [
    ("Float64", "interface_normal_stress", 1),
    ("Float64", "interface_shear_stress", 1),
    ("Float64", "interface_slip", 1),
    ("Int32", "interface_state", 1),
];
/// Cell arrays written for models with Cam-clay materials.
const CAM_CLAY_ARRAYS: [(&str, &str, usize); 2] = [
    ("Float64", "preconsolidation_pressure", 1),
    ("Float64", "specific_volume", 1),
];
/// Cell arrays written for models with double-yield materials.
const CAP_ARRAYS: [(&str, &str, usize); 2] = [
    ("Float64", "cap_pressure", 1),
    ("Float64", "plastic_volumetric_strain", 1),
];
/// Cell arrays written for models with Finn materials.
const FINN_ARRAYS: [(&str, &str, usize); 1] = [("Float64", "cyclic_compaction", 1)];

/// Normal and shear stress, slip and state of the interfaces at the copies
/// of their grid points (0 at other grid points).
fn interface_values(sim: &Simulation, state: &State) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<i32>) {
    let sub = &sim.part;
    let nn = sub.node_count();
    let (mut sn, mut ss, mut slip, mut ist) = (vec![0.0; nn], vec![0.0; nn], vec![0.0; nn], vec![0i32; nn]);
    for (k, p) in sub.ipairs.iter().enumerate() {
        let v = &state.ivar[k * device::IV_STRIDE..(k + 1) * device::IV_STRIDE];
        let t = &v[device::IV_SHEAR..device::IV_SHEAR + 3];
        for &n in &p.nodes {
            let n = n as usize;
            sn[n] = v[device::IV_NORMAL];
            ss[n] = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
            slip[n] = v[device::IV_SLIP];
            ist[n] = v[device::IV_STATE] as i32;
        }
    }
    sim.contacts.values(&state.cvar, &mut sn, &mut ss, &mut slip, &mut ist);
    (sn, ss, slip, ist)
}

/// Write the faces of the interfaces (each once: on the rank of its first
/// zone, by that zone's corners; with large sliding the faces of both
/// sides, on the rank of their zone), with the interface's index, the side
/// (1, 2 with large sliding; 0 otherwise) and the stresses, slip, state and
/// displacement of their grid points.
fn write_interfaces(sim: &Simulation, state: &State, path: &Path) -> Result<()> {
    let sub = &sim.part;
    let (sn, ss, slip, ist) = interface_values(sim, state);
    let mut index = vec![-1i64; sub.node_count()];
    let mut used: Vec<usize> = Vec::new();
    let (mut conn, mut offs, mut types, mut which, mut side) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let large = |i: u32| sim.model.interface.get(i as usize).is_some_and(|s| s.large());
    for f in &sub.iface {
        if f.zones[0] < 0 || large(f.iface) {
            continue;
        }
        let nodes = sub.zone_nodes(f.zones[0] as usize);
        for &c in &f.corners {
            let n = nodes[c as usize] as usize;
            if index[n] < 0 {
                index[n] = used.len() as i64;
                used.push(n);
            }
            conn.push(index[n]);
        }
        offs.push(conn.len() as i64);
        types.push(if f.corners.len() == 3 { 5u8 } else { 9 });
        which.push(f.iface as i32);
        side.push(0);
    }
    for f in &sim.contacts.faces {
        if sub.zone_gid.binary_search(&f.zone_gid).is_err() {
            continue;
        }
        for &c in &f.corners {
            let n = sim.contacts.local[c as usize] as usize;
            if index[n] < 0 {
                index[n] = used.len() as i64;
                used.push(n);
            }
            conn.push(index[n]);
        }
        offs.push(conn.len() as i64);
        types.push(if f.corners.len() == 3 { 5u8 } else { 9 });
        which.push(f.iface as i32);
        side.push(f.side as i32);
    }
    let pick = |v: &[f64], comps: usize| -> Vec<f64> { used.iter().flat_map(|&n| v[comps * n..comps * (n + 1)].iter().copied()).collect() };
    let mut a = Appended {
        xml: String::new(),
        data: Vec::new(),
    };
    a.xml.push_str(&format!(
        "    <Piece NumberOfPoints=\"{}\" NumberOfCells=\"{}\">\n      <PointData Vectors=\"displacement\">\n",
        used.len(),
        types.len()
    ));
    a.array("Float64", "displacement", 3, &f64_bytes(&pick(&state.disp, 3)));
    a.array("Float64", "interface_normal_stress", 1, &f64_bytes(&pick(&sn, 1)));
    a.array("Float64", "interface_shear_stress", 1, &f64_bytes(&pick(&ss, 1)));
    a.array("Float64", "interface_slip", 1, &f64_bytes(&pick(&slip, 1)));
    a.array("Int32", "interface_state", 1, &i32_bytes(&used.iter().map(|&n| ist[n]).collect::<Vec<_>>()));
    a.xml.push_str("      </PointData>\n      <CellData>\n");
    a.array("Int32", "interface", 1, &i32_bytes(&which));
    a.array("Int32", "side", 1, &i32_bytes(&side));
    a.xml.push_str("      </CellData>\n      <Points>\n");
    a.array("Float64", "", 3, &f64_bytes(&pick(&sub.pos, 3)));
    a.xml.push_str("      </Points>\n      <Cells>\n");
    a.array("Int64", "connectivity", 1, &i64_bytes(&conn));
    a.array("Int64", "offsets", 1, &i64_bytes(&offs));
    a.array("UInt8", "types", 1, &types);
    a.xml.push_str("      </Cells>\n    </Piece>\n");
    let mut f = std::io::BufWriter::new(
        std::fs::File::create(path).with_context(|| format!("creating {}", path.display()))?,
    );
    write!(
        f,
        "<?xml version=\"1.0\"?>\n<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">\n  <UnstructuredGrid>\n{}  </UnstructuredGrid>\n  <AppendedData encoding=\"raw\">\n_",
        a.xml
    )?;
    f.write_all(&a.data)?;
    write!(f, "\n  </AppendedData>\n</VTKFile>\n")?;
    f.flush()?;
    Ok(())
}

/// The .pvtu file of the interface pieces.
fn write_interfaces_pvtu(path: &Path, pieces: &[String]) -> Result<()> {
    let mut s = String::from(
        "<?xml version=\"1.0\"?>\n<VTKFile type=\"PUnstructuredGrid\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">\n  <PUnstructuredGrid GhostLevel=\"0\">\n    <PPointData Vectors=\"displacement\">\n",
    );
    for &(ty, name, n) in [("Float64", "displacement", 3)].iter().chain(&INTERFACE_ARRAYS) {
        s.push_str(&format!("      <PDataArray type=\"{ty}\" Name=\"{name}\" NumberOfComponents=\"{n}\"/>\n"));
    }
    s.push_str("    </PPointData>\n    <PCellData>\n      <PDataArray type=\"Int32\" Name=\"interface\" NumberOfComponents=\"1\"/>\n      <PDataArray type=\"Int32\" Name=\"side\" NumberOfComponents=\"1\"/>\n    </PCellData>\n");
    s.push_str("    <PPoints>\n      <PDataArray type=\"Float64\" NumberOfComponents=\"3\"/>\n    </PPoints>\n");
    for p in pieces {
        s.push_str(&format!("    <Piece Source=\"{p}\"/>\n"));
    }
    s.push_str("  </PUnstructuredGrid>\n</VTKFile>\n");
    std::fs::write(path, s).with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}

fn has_model(sim: &Simulation, model: &str) -> bool {
    sim.model.material.iter().any(|m| m.model == model)
}

/// The model name of local zone `l`'s material.
fn zone_model<'a>(sim: &'a Simulation, l: usize) -> &'a str {
    let m = sim.zmat[l];
    if m > 0 { &sim.model.material[m as usize - 1].model } else { "null" }
}

fn write_piece(sim: &Simulation, state: &State, path: &Path) -> Result<()> {
    let sub = &sim.part;
    let cells: Vec<usize> = (0..sub.zone_count())
        .filter(|&l| sim.zmat[l] != 0)
        .collect();
    let mut conn: Vec<i64> = Vec::new();
    let mut offs: Vec<i64> = Vec::new();
    let mut types: Vec<u8> = Vec::new();
    let (mut stress, mut princ) = (Vec::new(), Vec::new());
    let (mut eps, mut ept) = (Vec::new(), Vec::new());
    let (mut pc, mut sv, mut cap, mut evp) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut evd = Vec::new();
    let water = sim.model.has_water();
    let mut eff = Vec::new();
    let (mut group, mut mat, mut st, mut zid) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for &l in &cells {
        let zt = sub.zone_type(l);
        let local = sub.zone_nodes(l);
        match zt {
            ZoneType::Wedge => {
                for c in [0, 2, 1, 3, 5, 4] {
                    conn.push(local[c] as i64);
                }
            }
            _ => conn.extend(local.iter().map(|&n| n as i64)),
        }
        offs.push(conn.len() as i64);
        types.push(zt.vtk_code());
        let s = zone_stress(sim, state, l);
        stress.extend_from_slice(&s);
        if water {
            eff.extend_from_slice(&zone_effective_stress(sim, state, l));
        }
        princ.extend_from_slice(&device::principal(&s));
        eps.push(state.zvar[l * device::ZV_STRIDE]);
        ept.push(state.zvar[l * device::ZV_STRIDE + 1]);
        // (Each pair of arrays shows the values of its own model's zones.)
        let (cc, dy, fi) = match zone_model(sim, l) {
            "cam-clay" => (1.0, 0.0, 0.0),
            "double-yield" => (0.0, 1.0, 0.0),
            "finn" => (0.0, 0.0, 1.0),
            _ => (0.0, 0.0, 0.0),
        };
        pc.push(cc * state.zvar[l * device::ZV_STRIDE + 2]);
        sv.push(cc * state.zvar[l * device::ZV_STRIDE + 3]);
        cap.push(dy * state.zvar[l * device::ZV_STRIDE + 2]);
        evp.push(dy * state.zvar[l * device::ZV_STRIDE + 3]);
        evd.push(fi * state.zvar[l * device::ZV_STRIDE + 2]);
        group.push(sub.zone_group[l] as i32);
        mat.push(sim.zmat[l]);
        st.push(state.zstate[l]);
        zid.push(sub.zone_gid[l] as i64 + 1);
    }
    let ids: Vec<i64> = sub.node_gid.iter().map(|&g| g as i64 + 1).collect();
    let mut a = Appended {
        xml: String::new(),
        data: Vec::new(),
    };
    a.xml.push_str(&format!(
        "    <Piece NumberOfPoints=\"{}\" NumberOfCells=\"{}\">\n      <PointData Vectors=\"displacement\">\n",
        sub.node_count(),
        cells.len()
    ));
    a.array("Float64", "displacement", 3, &f64_bytes(&state.disp));
    a.array("Float64", "velocity", 3, &f64_bytes(&state.vel));
    a.array("Int64", "gridpoint_id", 1, &i64_bytes(&ids));
    if water {
        a.array("Float64", "pore_pressure", 1, &f64_bytes(&state.pp));
        a.array("Float64", "saturation", 1, &f64_bytes(&state.sat));
    }
    if sim.model.has_thermal() {
        a.array("Float64", "temperature", 1, &f64_bytes(&state.temp));
    }
    if !sim.model.interface.is_empty() {
        let (sn, ss, slip, ist) = interface_values(sim, state);
        a.array("Float64", "interface_normal_stress", 1, &f64_bytes(&sn));
        a.array("Float64", "interface_shear_stress", 1, &f64_bytes(&ss));
        a.array("Float64", "interface_slip", 1, &f64_bytes(&slip));
        a.array("Int32", "interface_state", 1, &i32_bytes(&ist));
    }
    a.xml
        .push_str("      </PointData>\n      <CellData Tensors=\"stress\">\n");
    a.array("Float64", "stress", 6, &f64_bytes(&stress));
    if water {
        a.array("Float64", "effective_stress", 6, &f64_bytes(&eff));
    }
    a.array("Float64", "principal_stress", 3, &f64_bytes(&princ));
    a.array("Float64", "plastic_shear_strain", 1, &f64_bytes(&eps));
    a.array("Float64", "plastic_tensile_strain", 1, &f64_bytes(&ept));
    if has_model(sim, "cam-clay") {
        a.array("Float64", "preconsolidation_pressure", 1, &f64_bytes(&pc));
        a.array("Float64", "specific_volume", 1, &f64_bytes(&sv));
    }
    if has_model(sim, "double-yield") {
        a.array("Float64", "cap_pressure", 1, &f64_bytes(&cap));
        a.array("Float64", "plastic_volumetric_strain", 1, &f64_bytes(&evp));
    }
    if has_model(sim, "finn") {
        a.array("Float64", "cyclic_compaction", 1, &f64_bytes(&evd));
    }
    a.array("Int32", "group", 1, &i32_bytes(&group));
    a.array("Int32", "material", 1, &i32_bytes(&mat));
    a.array("Int32", "state", 1, &i32_bytes(&st));
    a.array("Int64", "zone_id", 1, &i64_bytes(&zid));
    a.xml.push_str("      </CellData>\n      <Points>\n");
    a.array("Float64", "", 3, &f64_bytes(&sub.pos));
    a.xml.push_str("      </Points>\n      <Cells>\n");
    a.array("Int64", "connectivity", 1, &i64_bytes(&conn));
    a.array("Int64", "offsets", 1, &i64_bytes(&offs));
    a.array("UInt8", "types", 1, &types);
    a.xml.push_str("      </Cells>\n    </Piece>\n");

    let mut f = std::io::BufWriter::new(
        std::fs::File::create(path).with_context(|| format!("creating {}", path.display()))?,
    );
    write!(
        f,
        "<?xml version=\"1.0\"?>\n<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">\n  <UnstructuredGrid>\n{}  </UnstructuredGrid>\n  <AppendedData encoding=\"raw\">\n_",
        a.xml
    )?;
    f.write_all(&a.data)?;
    write!(f, "\n  </AppendedData>\n</VTKFile>\n")?;
    f.flush()?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_pvtu(
    path: &Path,
    pieces: &[String],
    water: bool,
    thermal: bool,
    cam_clay: bool,
    cap: bool,
    finn: bool,
    interfaces: bool,
) -> Result<()> {
    let mut s = String::from(
        "<?xml version=\"1.0\"?>\n<VTKFile type=\"PUnstructuredGrid\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">\n  <PUnstructuredGrid GhostLevel=\"0\">\n    <PPointData Vectors=\"displacement\">\n",
    );
    let wp: &[_] = if water { &WATER_POINT_ARRAYS } else { &[] };
    let tp: &[_] = if thermal { &THERMAL_ARRAYS } else { &[] };
    let ip: &[_] = if interfaces { &INTERFACE_ARRAYS } else { &[] };
    for &(ty, name, n) in POINT_ARRAYS.iter().chain(wp).chain(tp).chain(ip) {
        s.push_str(&format!(
            "      <PDataArray type=\"{ty}\" Name=\"{name}\" NumberOfComponents=\"{n}\"/>\n"
        ));
    }
    s.push_str("    </PPointData>\n    <PCellData Tensors=\"stress\">\n");
    let wc: &[_] = if water { &WATER_CELL_ARRAYS } else { &[] };
    let cc: &[_] = if cam_clay { &CAM_CLAY_ARRAYS } else { &[] };
    let dy: &[_] = if cap { &CAP_ARRAYS } else { &[] };
    let fi: &[_] = if finn { &FINN_ARRAYS } else { &[] };
    // In the order of the pieces.
    let (c, a) = (&CELL_ARRAYS[..4], &CELL_ARRAYS[4..]);
    for &(ty, name, n) in c[..1].iter().chain(wc).chain(&c[1..]).chain(cc).chain(dy).chain(fi).chain(a) {
        s.push_str(&format!(
            "      <PDataArray type=\"{ty}\" Name=\"{name}\" NumberOfComponents=\"{n}\"/>\n"
        ));
    }
    s.push_str("    </PCellData>\n    <PPoints>\n      <PDataArray type=\"Float64\" NumberOfComponents=\"3\"/>\n    </PPoints>\n");
    for p in pieces {
        s.push_str(&format!("    <Piece Source=\"{p}\"/>\n"));
    }
    s.push_str("  </PUnstructuredGrid>\n</VTKFile>\n");
    std::fs::write(path, s).with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}

/// Write the installed structural elements (lines and triangles) with their
/// forces and the motion and coupling forces of their nodes.
fn write_structures(sim: &Simulation, state: &State, path: &Path) -> Result<()> {
    use crate::structure::*;
    let st = &sim.structs;
    let sel = if state.sel.len() == st.state.len() { &state.sel } else { &st.state };
    let nn = st.nodes.len();
    let mut index = vec![-1i64; nn];
    let (mut pos, mut disp, mut rot, mut fs, mut fnm, mut slip) = (vec![], vec![], vec![], vec![], vec![], vec![]);
    for (n, node) in st.nodes.iter().enumerate() {
        if !st.installed[node.structure] {
            continue;
        }
        index[n] = (pos.len() / 3) as i64;
        let v = &sel[SN_STRIDE * n..SN_STRIDE * (n + 1)];
        let p = sel.len() - 3 * (nn - n);
        pos.extend_from_slice(&sel[p..p + 3]);
        disp.extend_from_slice(&v[SN_U..SN_U + 3]);
        rot.extend_from_slice(&v[SN_U + 3..SN_U + 6]);
        let (shear, normal) = st.coupling(n, v);
        fs.push(shear);
        fnm.push(normal);
        slip.push(v[SN_FLAGS] as i32);
    }
    let o = SN_STRIDE * nn;
    let (mut conn, mut offs, mut types) = (vec![], vec![], vec![]);
    let (mut which, mut axial, mut shear, mut torsion, mut my, mut mz, mut yield_) =
        (vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
    for (e, el) in st.elems.iter().enumerate() {
        if !st.installed[el.structure] {
            continue;
        }
        let f = &sel[o + SE_STRIDE * e..o + SE_STRIDE * (e + 1)];
        conn.extend([index[el.nodes[0]], index[el.nodes[1]]]);
        offs.push(conn.len() as i64);
        types.push(3u8);
        which.push(el.structure as i32);
        axial.push(f[6]);
        shear.extend([f[7], f[8]]);
        torsion.push(f[9]);
        my.extend([-f[4], f[10]]);
        mz.extend([-f[5], f[11]]);
        yield_.push(f[SE_FLAGS] as i32);
    }
    // Triangles: membrane forces and bending moments per unit width (xx,
    // yy, xy in the surface axes), zero line forces; lines the reverse.
    let (mut membrane, mut bending) = (vec![0.0; 3 * types.len()], vec![0.0; 3 * types.len()]);
    let ot = st.tri_offset();
    for (t, tri) in st.tris.iter().enumerate() {
        if !st.installed[tri.structure] {
            continue;
        }
        let f = &sel[ot + ST_STRIDE * t + ST_RESULTANTS..ot + ST_STRIDE * (t + 1)];
        conn.extend(tri.nodes.map(|n| index[n]));
        offs.push(conn.len() as i64);
        types.push(5u8);
        which.push(tri.structure as i32);
        axial.push(0.0);
        shear.extend([0.0; 2]);
        torsion.push(0.0);
        my.extend([0.0; 2]);
        mz.extend([0.0; 2]);
        yield_.push(0);
        let m = st.surface_resultants(t, &f[..6]);
        membrane.extend_from_slice(&m[..3]);
        bending.extend_from_slice(&m[3..]);
    }
    let mut a = Appended {
        xml: String::new(),
        data: Vec::new(),
    };
    a.xml.push_str(&format!(
        "    <Piece NumberOfPoints=\"{}\" NumberOfCells=\"{}\">\n      <PointData Vectors=\"displacement\">\n",
        pos.len() / 3,
        types.len()
    ));
    a.array("Float64", "displacement", 3, &f64_bytes(&disp));
    a.array("Float64", "rotation", 3, &f64_bytes(&rot));
    a.array("Float64", "coupling_shear_force", 1, &f64_bytes(&fs));
    a.array("Float64", "coupling_normal_force", 1, &f64_bytes(&fnm));
    a.array("Int32", "coupling_state", 1, &i32_bytes(&slip));
    a.xml.push_str("      </PointData>\n      <CellData>\n");
    a.array("Int32", "structure", 1, &i32_bytes(&which));
    a.array("Float64", "axial_force", 1, &f64_bytes(&axial));
    a.array("Float64", "shear_force", 2, &f64_bytes(&shear));
    a.array("Float64", "torsion", 1, &f64_bytes(&torsion));
    a.array("Float64", "moment_y", 2, &f64_bytes(&my));
    a.array("Float64", "moment_z", 2, &f64_bytes(&mz));
    a.array("Int32", "yield_state", 1, &i32_bytes(&yield_));
    if !st.tris.is_empty() {
        a.array("Float64", "membrane_force", 3, &f64_bytes(&membrane));
        a.array("Float64", "bending_moment", 3, &f64_bytes(&bending));
    }
    a.xml.push_str("      </CellData>\n      <Points>\n");
    a.array("Float64", "", 3, &f64_bytes(&pos));
    a.xml.push_str("      </Points>\n      <Cells>\n");
    a.array("Int64", "connectivity", 1, &i64_bytes(&conn));
    a.array("Int64", "offsets", 1, &i64_bytes(&offs));
    a.array("UInt8", "types", 1, &types);
    a.xml.push_str("      </Cells>\n    </Piece>\n");
    let mut f = std::io::BufWriter::new(
        std::fs::File::create(path).with_context(|| format!("creating {}", path.display()))?,
    );
    write!(
        f,
        "<?xml version=\"1.0\"?>\n<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">\n  <UnstructuredGrid>\n{}  </UnstructuredGrid>\n  <AppendedData encoding=\"raw\">\n_",
        a.xml
    )?;
    f.write_all(&a.data)?;
    write!(f, "\n  </AppendedData>\n</VTKFile>\n")?;
    f.flush()?;
    Ok(())
}

/// Write the model before solving (see `Simulation::preview`), all zones
/// including null ones: groups, materials (0 = null) and stresses of the
/// zones, fixities (bits 1 x, 2 y, 4 z) and face pressures at the grid
/// points, pore pressures and temperatures if the model has them, and the
/// zones and grid points of a range (`selected`, 1 = in the range).
pub fn write_preview(sim: &Simulation, state: &State, selected: Option<&(Vec<bool>, Vec<bool>)>, path: &Path) -> Result<()> {
    let sub = &sim.part;
    let nz = sub.zone_count();
    let (mut conn, mut offs, mut types) = (Vec::new(), Vec::new(), Vec::new());
    let (mut group, mut stress, mut zid) = (Vec::new(), Vec::new(), Vec::new());
    for l in 0..nz {
        let zt = sub.zone_type(l);
        let local = sub.zone_nodes(l);
        match zt {
            ZoneType::Wedge => conn.extend([0, 2, 1, 3, 5, 4].map(|c| local[c] as i64)),
            _ => conn.extend(local.iter().map(|&n| n as i64)),
        }
        offs.push(conn.len() as i64);
        types.push(zt.vtk_code());
        group.push(sub.zone_group[l] as i32);
        stress.extend_from_slice(&zone_stress(sim, state, l));
        zid.push(sub.zone_gid[l] as i64 + 1);
    }
    let ids: Vec<i64> = sub.node_gid.iter().map(|&g| g as i64 + 1).collect();
    let flag = |m: &[bool]| -> Vec<i32> { m.iter().map(|&b| b as i32).collect() };
    let mut a = Appended {
        xml: String::new(),
        data: Vec::new(),
    };
    a.xml.push_str(&format!(
        "    <Piece NumberOfPoints=\"{}\" NumberOfCells=\"{nz}\">\n      <PointData>\n",
        sub.node_count()
    ));
    a.array("Int64", "gridpoint_id", 1, &i64_bytes(&ids));
    a.array("Int32", "fixity", 1, &i32_bytes(sim.fixities()));
    a.array("Float64", "pressure", 1, &f64_bytes(&sim.point_pressures()));
    if sim.model.has_water() {
        a.array("Float64", "pore_pressure", 1, &f64_bytes(&state.pp));
    }
    if sim.model.has_thermal() {
        a.array("Float64", "temperature", 1, &f64_bytes(&state.temp));
    }
    if let Some((_, nodes)) = selected {
        a.array("Int32", "selected", 1, &i32_bytes(&flag(nodes)));
    }
    a.xml.push_str("      </PointData>\n      <CellData Tensors=\"stress\">\n");
    a.array("Float64", "stress", 6, &f64_bytes(&stress));
    a.array("Int32", "group", 1, &i32_bytes(&group));
    a.array("Int32", "material", 1, &i32_bytes(sim.zone_materials()));
    a.array("Int64", "zone_id", 1, &i64_bytes(&zid));
    if let Some((zones, _)) = selected {
        a.array("Int32", "selected", 1, &i32_bytes(&flag(zones)));
    }
    a.xml.push_str("      </CellData>\n      <Points>\n");
    a.array("Float64", "", 3, &f64_bytes(&sub.pos));
    a.xml.push_str("      </Points>\n      <Cells>\n");
    a.array("Int64", "connectivity", 1, &i64_bytes(&conn));
    a.array("Int64", "offsets", 1, &i64_bytes(&offs));
    a.array("UInt8", "types", 1, &types);
    a.xml.push_str("      </Cells>\n    </Piece>\n");
    let mut f = std::io::BufWriter::new(
        std::fs::File::create(path).with_context(|| format!("creating {}", path.display()))?,
    );
    write!(
        f,
        "<?xml version=\"1.0\"?>\n<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">\n  <UnstructuredGrid>\n{}  </UnstructuredGrid>\n  <AppendedData encoding=\"raw\">\n_",
        a.xml
    )?;
    f.write_all(&a.data)?;
    write!(f, "\n  </AppendedData>\n</VTKFile>\n")?;
    f.flush()?;
    Ok(())
}

/// Write the results of a finished stage and update `run.json`.
pub fn write_stage(
    sim: &Simulation,
    state: &State,
    k: usize,
    stem: &str,
    r: &StageResult,
    out: &Path,
) -> Result<()> {
    let size = sim.comm.size();
    let rank = sim.comm.rank();
    let (file, pieces) = if size == 1 {
        let f = format!("{stem}.vtu");
        write_piece(sim, state, &out.join(&f))?;
        (f.clone(), vec![f])
    } else {
        if rank == 0 {
            std::fs::create_dir_all(out.join(stem))?;
        }
        sim.comm.barrier();
        let pieces: Vec<String> = (0..size)
            .map(|r| format!("{stem}/part_{r:04}.vtu"))
            .collect();
        write_piece(sim, state, &out.join(&pieces[rank]))?;
        let f = format!("{stem}.pvtu");
        if rank == 0 {
            // .pvtu piece paths are relative to the .pvtu file.
            let interfaces = !sim.model.interface.is_empty();
            let thermal = sim.model.has_thermal();
            let (cc, dy, fi) = (has_model(sim, "cam-clay"), has_model(sim, "double-yield"), has_model(sim, "finn"));
            write_pvtu(&out.join(&f), &pieces, sim.model.has_water(), thermal, cc, dy, fi, interfaces)?;
        }
        (f, pieces)
    };
    // Structures: every rank holds them; rank 0 writes them.
    let structures_file = (rank == 0 && sim.structs.active()).then(|| format!("{stem}_structures.vtu"));
    if let Some(f) = &structures_file {
        write_structures(sim, state, &out.join(f))?;
    }
    // Interfaces: each rank its faces.
    let interfaces_file = if sim.model.interface.is_empty() {
        None
    } else if size == 1 {
        let f = format!("{stem}_interfaces.vtu");
        write_interfaces(sim, state, &out.join(&f))?;
        Some(f)
    } else {
        let dir = format!("{stem}_interfaces");
        if rank == 0 {
            std::fs::create_dir_all(out.join(&dir))?;
        }
        sim.comm.barrier();
        let pieces: Vec<String> = (0..size).map(|r| format!("{dir}/part_{r:04}.vtu")).collect();
        write_interfaces(sim, state, &out.join(&pieces[rank]))?;
        let f = format!("{stem}_interfaces.pvtu");
        if rank == 0 {
            write_interfaces_pvtu(&out.join(&f), &pieces)?;
        }
        Some(f)
    };
    sim.comm.barrier();
    if rank == 0 {
        let path = out.join("run.json");
        let mut idx: RunIndex = std::fs::read(&path)
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .filter(|i: &RunIndex| i.title == sim.model.title && i.zones == sim.part.global_zones)
            .unwrap_or_default();
        idx.title = sim.model.title.clone();
        idx.ranks = size;
        idx.zones = sim.part.global_zones;
        idx.gridpoints = sim.part.global_nodes;
        idx.groups = sim.part.group_names.clone();
        idx.materials = std::iter::once("null".to_string())
            .chain(sim.model.material.iter().map(|m| m.name.clone()))
            .collect();
        idx.structures = sim.model.structure.iter().map(|s| s.name.clone()).collect();
        idx.stages.retain(|s| s.index < k);
        idx.stages.push(StageEntry {
            index: k,
            name: r.name.clone(),
            steps: r.steps,
            total_steps: sim.step,
            ratio: r.ratio,
            converged: r.converged,
            seconds: r.seconds,
            file,
            pieces,
            safety: r.safety.clone(),
            flow: r.flow.clone(),
            thermal: r.thermal.clone(),
            dynamic: r.dynamic.clone(),
            creep: r.creep.clone(),
            interfaces: r.interfaces.clone(),
            structures: r.structures.clone(),
            structures_file,
            interfaces_file,
            large_strain: sim.grid_moved(),
        });
        std::fs::write(&path, serde_json::to_vec_pretty(&idx)?)?;
    }
    Ok(())
}
