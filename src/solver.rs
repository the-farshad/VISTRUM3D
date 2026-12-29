//! Simulation driver: stage setup, the explicit step loop, convergence,
//! histories, output and checkpoints.

use crate::comm::Comm;
use crate::device::{
    self, CpuDevice, Device, DynamicData, FlowData, IP_STRIDE, InterfaceData, MAT_STRIDE,
    MAX_TETS, StageData, State, ThermalData, ZF_STRIDE, ZV_STRIDE,
};
use crate::model::{InterfaceSpec, Model, Selector, StageSpec, dof_mask};
use crate::partition::Part;
use anyhow::{Context, Result, bail};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

/// Mass scaling for the static solution with a unit time step. Grid-point
/// masses (one per direction) are this factor times (1 + damping) times a
/// bound on the stiffness row sums. Central differences need masses of at
/// least a quarter of the row sums; local damping can raise the effective
/// force by (1 + damping); the rest is margin.
pub const MASS_FACTOR: f64 = 0.3;
/// Step limit for ratio solves when the stage gives none.
pub const DEFAULT_MAX_STEPS: usize = 200_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum DeviceChoice {
    /// GPU when available, otherwise CPU.
    Auto,
    Cpu,
    Gpu,
}

#[derive(Clone, Debug)]
pub struct Options {
    pub device: DeviceChoice,
    /// GPU index; default is the rank's index on its node modulo the GPU count.
    pub gpu: Option<usize>,
    pub output: PathBuf,
    /// Write a checkpoint every this many steps (and always after each stage).
    pub checkpoint_every: Option<usize>,
    /// Checkpoint to continue from (stem or one of its rank files).
    pub restart: Option<PathBuf>,
    /// GPU arithmetic without fused multiply-add, matching the CPU bit for bit.
    pub exact: bool,
    pub quiet: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            device: DeviceChoice::Auto,
            gpu: None,
            output: PathBuf::from("out"),
            checkpoint_every: None,
            restart: None,
            exact: false,
            quiet: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Progress {
    pub stage: usize,
    pub stage_name: String,
    pub step: usize,
    pub stage_step: usize,
    pub ratio: f64,
    pub steps_per_second: f64,
    /// Strength reduction factor of the current factor-of-safety trial.
    pub factor: Option<f64>,
    /// The steps are fluid flow steps.
    pub flow: bool,
}

#[derive(Clone, Debug)]
pub struct StageResult {
    pub name: String,
    pub steps: usize,
    pub ratio: f64,
    pub converged: bool,
    pub stopped: bool,
    pub seconds: f64,
    /// Outcome of a factor-of-safety stage.
    pub safety: Option<Safety>,
    /// Fluid flow before the mechanical steps.
    pub flow: Option<Flow>,
    /// Heat conduction before the mechanical steps.
    pub thermal: Option<Thermal>,
    /// Dynamic stages: time and time step.
    pub dynamic: Option<Dynamic>,
    /// Creep stages: creep time and the last creep time step.
    pub creep: Option<Creep>,
    /// State of the interfaces at the end of the stage.
    pub interfaces: Vec<InterfaceStatus>,
    /// State of the installed structures at the end of the stage.
    pub structures: Vec<crate::structure::StructureStatus>,
}

/// State of an interface at the end of a stage.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct InterfaceStatus {
    pub name: String,
    /// Active pairs of grid-point copies, those slipping and those open.
    pub pairs: u64,
    pub slipping: u64,
    pub open: u64,
}

/// Outcome of a dynamic stage.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Dynamic {
    pub time: f64,
    pub time_step: f64,
    /// The largest stable time step.
    pub stable_time_step: f64,
}

/// Outcome of a creep stage.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Creep {
    pub time: f64,
    pub time_step: f64,
}

/// Heat conduction of a stage.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Thermal {
    pub steady: bool,
    pub steps: usize,
    /// Heat ratio: net over gross heat flow at the grid points.
    pub ratio: f64,
    /// Transient: the time conducted and the time step.
    pub time: f64,
    pub time_step: f64,
    pub converged: bool,
    pub stopped: bool,
}

/// Fluid flow of a stage.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Flow {
    /// Steady state (or transient for `time`).
    pub steady: bool,
    pub steps: usize,
    /// Flow ratio (net over gross inflow at the grid points) at the end.
    pub ratio: f64,
    /// Flow time in seconds (transient), and the time step.
    pub time: f64,
    pub time_step: f64,
    pub converged: bool,
    /// Water entering and leaving the model at fixed pore pressures and
    /// seepage faces at the end (volume per second).
    pub inflow: f64,
    pub outflow: f64,
    /// Consolidation: flow with the skeleton deforming, and the mechanical
    /// steps taken after the flow steps.
    #[serde(default)]
    pub consolidation: bool,
    #[serde(default)]
    pub mechanical_steps: usize,
    #[serde(default)]
    pub stopped: bool,
}

/// Result of a factor-of-safety stage.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Safety {
    /// The factor of safety: the largest factor tried at which the model
    /// reached equilibrium (none: not even at the smallest factor tried).
    pub factor: Option<f64>,
    /// The smallest factor tried at which it did not (none: not found up
    /// to the largest factor tried).
    pub unstable: Option<f64>,
    /// Steps of one block of a trial.
    pub response_steps: usize,
    pub trials: Vec<Trial>,
}

/// One trial of a factor-of-safety stage.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Trial {
    pub factor: f64,
    pub equilibrium: bool,
    pub steps: usize,
    pub ratio: f64,
}

/// Steps between updates of what depends on the grid's coordinates in large
/// strain (masses, pressures, interfaces; see `sync_geometry`). The zones'
/// strains and forces follow the moving grid at every step.
const LARGE_STRAIN_SYNC: usize = 50;

/// A change of fixities or pressures by the script; the range is that
/// given to the script function.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub enum ScriptAction {
    Fix { range: serde_json::Value, dof: String, velocity: [f64; 3] },
    Free { range: serde_json::Value, dof: String },
    Pressure { range: serde_json::Value, value: f64 },
}

/// The script's part of a checkpoint: its changes so far (and their
/// stages) and its variables.
#[derive(serde::Serialize, serde::Deserialize)]
struct ScriptRecord {
    actions: Vec<(usize, ScriptAction)>,
    variables: serde_json::Map<String, serde_json::Value>,
}

/// The running part of a stage with mechanical steps, for updates of its
/// loads (large strain, scripts): the stage data on the device (kept only
/// for those), the saturation of the weights, whether the masses carry the
/// pore water's stiffness, and in dynamic stages (whose masses and time
/// step stay) the static reactions taken from the loads and the dynamic
/// data.
struct StageCtx {
    data: Option<StageData>,
    sat: Vec<f64>,
    undrained: bool,
    reaction: Option<Vec<f64>>,
    dynamic: Option<DynamicData>,
    /// Consolidation: the stage's flow time step.
    flow_dt: Option<f64>,
}

/// The exchange of ghost-zone corner coordinates: the local zones each
/// neighbor holds as ghosts and this rank's ghosts from each neighbor (by
/// global index), with offsets in values (24 per zone).
struct GhostPlan {
    send: Vec<usize>,
    send_off: Vec<usize>,
    recv: Vec<usize>,
    recv_off: Vec<usize>,
}

/// Factors of safety are searched between 1 / MAX_FACTOR and MAX_FACTOR.
const MAX_FACTOR: f64 = 64.0;
/// Most blocks of response steps in one trial.
const MAX_BLOCKS: usize = 10;

/// When a solve ends.
#[derive(Clone, Copy)]
struct Until {
    limit: usize,
    target: Option<f64>,
    /// For factor-of-safety trials: steps per block. The trial also ends,
    /// out of equilibrium, when the mean logarithm of the ratio over a
    /// block is not below that of the block before.
    block: Option<usize>,
    /// Trial factor, for progress reports.
    factor: Option<f64>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FlowMode {
    Steady,
    /// Transient flow (also in consolidation, where mechanical steps follow
    /// each flow step).
    Transient,
}

struct Solved {
    steps: usize,
    ratio: f64,
    stopped: bool,
    /// The ratio reached the target.
    reached: bool,
}

/// Condition of one component at the base of a free-field column.
#[derive(Clone, Copy, Debug)]
enum ColumnBase {
    Free,
    /// Prescribed velocity, scaled by the motion value at that index (-1:
    /// none).
    Fixed(f64, i32),
    /// Quiet (impedance per unit area) with an input velocity scaled by the
    /// motion value at that index (-1: none).
    Quiet(f64, f64, i32),
}

/// A one-dimensional free-field column (per unit area, linear elastic,
/// starting at rest: it carries the changes of a dynamic stage), stepped on
/// every rank alike along with the grid. Its zones lie between the levels
/// `z`; each has density, bulk and shear modulus and the stiffness of its
/// pore water (Kw / n undrained, else 0).
struct FreeColumn {
    z: Vec<f64>,
    props: Vec<[f64; 4]>,
    mass: Vec<f64>,
    vel: Vec<[f64; 3]>,
    /// Per zone: shear stresses xz and yz, effective vertical and lateral
    /// stress, pore pressure.
    stress: Vec<[f64; 5]>,
    base: [ColumnBase; 3],
    ra: f64,
    beta: f64,
    alpha: f64,
    /// FF_STRIDE values per level for the grid (see `node_dynamic`).
    out: Vec<f64>,
}

const FF_STRIDE: usize = 7;

impl FreeColumn {
    fn new(z: Vec<f64>, props: Vec<[f64; 4]>, base: [ColumnBase; 3], ra: f64, beta: f64, alpha: f64) -> FreeColumn {
        let l = z.len();
        let mut mass = vec![0.0; l];
        for j in 0..l - 1 {
            let m = 0.5 * props[j][0] * (z[j + 1] - z[j]);
            mass[j] += m;
            mass[j + 1] += m;
        }
        FreeColumn {
            z,
            props,
            mass,
            vel: vec![[0.0; 3]; l],
            stress: vec![[0.0; 5]; l - 1],
            base,
            ra,
            beta,
            alpha,
            out: vec![0.0; FF_STRIDE * l],
        }
    }

    /// One step of dt with the motion values `mval`: the zones' stresses
    /// from the velocities, then the velocities, as the grid steps.
    fn step(&mut self, mval: &[f64], dt: f64) {
        let l = self.z.len();
        let motion = |m: i32| if m >= 0 { mval[m as usize] } else { 1.0 };
        // Stresses acting on the levels: lateral and vertical total stress,
        // shear xz and yz, with stiffness-proportional damping.
        let mut fs = vec![[0.0; 4]; l - 1];
        let b = if self.beta > 0.0 { self.beta / dt } else { 0.0 };
        for (j, f) in fs.iter_mut().enumerate() {
            let h = self.z[j + 1] - self.z[j];
            let [_, k, g, wn] = self.props[j];
            let d: [f64; 3] = std::array::from_fn(|a| (self.vel[j + 1][a] - self.vel[j][a]) * dt / h);
            let s = &mut self.stress[j];
            let (mv, ml) = (k + 4.0 * g / 3.0, k - 2.0 * g / 3.0);
            s[0] += g * d[0];
            s[1] += g * d[1];
            s[2] += mv * d[2];
            s[3] += ml * d[2];
            s[4] -= wn * d[2];
            *f = [s[3] - s[4] + b * ml * d[2], s[2] - s[4] + b * mv * d[2], s[0] + b * g * d[0], s[1] + b * g * d[1]];
        }
        for j in 0..l {
            let mut force = [0.0; 3];
            if j + 1 < l {
                force = [fs[j][2], fs[j][3], fs[j][1]];
            }
            if j > 0 {
                force = [force[0] - fs[j - 1][2], force[1] - fs[j - 1][3], force[2] - fs[j - 1][1]];
            }
            let m = self.mass[j];
            let old = self.vel[j];
            for a in 0..3 {
                let f = force[a] - self.ra * m * old[a];
                let v = old[a];
                self.vel[j][a] = match (j, self.base[a]) {
                    (0, ColumnBase::Fixed(v, mo)) => v * motion(mo),
                    (0, ColumnBase::Quiet(c, vin, mo)) => {
                        let md = m / dt;
                        let input = if mo >= 0 { 2.0 * c * vin * mval[mo as usize] } else { 0.0 };
                        ((md - 0.5 * c) * v + f + input) / (md + 0.5 * c)
                    }
                    _ => {
                        let sgn = if v > 0.0 { 1.0 } else if v < 0.0 { -1.0 } else { 0.0 };
                        v + (f - self.alpha * f.abs() * sgn) * dt / m
                    }
                };
            }
            // The levels' stresses: the zones' weighted by their heights.
            let (mut w, mut st) = (0.0, [0.0; 4]);
            for zj in [j.wrapping_sub(1), j] {
                if zj < l - 1 {
                    let h = self.z[zj + 1] - self.z[zj];
                    w += h;
                    for c in 0..4 {
                        st[c] += h * fs[zj][c];
                    }
                }
            }
            let o = &mut self.out[FF_STRIDE * j..FF_STRIDE * (j + 1)];
            for c in 0..4 {
                o[c] = st[c] / w;
            }
            for a in 0..3 {
                o[4 + a] = 0.5 * (old[a] + self.vel[j][a]);
            }
        }
    }
}

pub struct Simulation<'c> {
    pub model: Model,
    /// This rank's zones and grid points.
    pub part: Part,
    pub comm: &'c dyn Comm,
    dev: Box<dyn Device>,
    sel: Selector,
    opts: Options,
    /// Local zone -> material row (0 = null).
    pub zmat: Vec<i32>,
    /// Material rows of the ghost zones (kept like those of local zones).
    ghost_zmat: Vec<i32>,
    fix: Vec<i32>,
    vfix: Vec<f64>,
    /// Pore pressure condition of each grid point (device::PF_*).
    pfix: Vec<i32>,
    /// Mechanical steps change the pore pressures (undrained).
    undrained: bool,
    /// Time of transient flow, consolidation, dynamics and creep so far, in
    /// seconds, the time at the start of the running stage, and the creep
    /// time step of a creep stage.
    pub time: f64,
    stage_time: f64,
    creep_dt: f64,
    /// Pressure by face (sorted global grid-point indices).
    face_pressure: HashMap<Vec<u64>, (f64, Option<usize>)>,
    /// The free-field column of the current dynamic stage.
    free_column: Option<FreeColumn>,
    /// Motion of each grid point's prescribed velocity (-1: none).
    vmot: Vec<i32>,
    /// Heat: fixed temperatures of grid points, heat fluxes and convection
    /// (coefficient, ambient temperature) by face, and heat sources of the
    /// local zones (power per unit volume).
    tfix: Vec<i32>,
    face_flux: HashMap<Vec<u64>, f64>,
    /// Groundwater: well inflow at each grid point, recharge by face.
    well_rate: Vec<f64>,
    face_recharge: HashMap<Vec<u64>, f64>,
    face_conv: HashMap<Vec<u64>, (f64, f64)>,
    zsource: Vec<f64>,
    /// Current properties of the interfaces.
    iprops: Vec<InterfaceSpec>,
    /// Contacts of the interfaces with large sliding.
    pub contacts: crate::contact::Contacts,
    /// Structural elements, and the time step and damping of the steps.
    pub structs: crate::structure::Structures,
    step_dt: f64,
    step_damping: f64,
    /// Large strain is on (from the stage that set it).
    large: bool,
    /// The mesh's coordinates, once the grid has moved (the weights keep the
    /// volumes of the mesh: mass is conserved; stage changes and structural
    /// links refer to the mesh), and those of the ghost zones (centroids,
    /// corners).
    ref_pos: Option<Vec<f64>>,
    ref_ghost: (Vec<[f64; 3]>, Vec<[[f64; 3]; 8]>),
    /// The running large-strain stage, the ghost-coordinate exchange, and
    /// the boundary faces carrying pressure (until the stage changes them).
    ls: Option<StageCtx>,
    ghost_plan: Option<GhostPlan>,
    pressure_faces: Option<Vec<crate::partition::Face>>,
    /// Per-corner volumes of the zones in the mesh, for the weights once the
    /// grid has moved (until the stage changes the materials).
    mesh_volumes: Option<Vec<f64>>,
    /// The model's script, whether it ends the running solve (and ended
    /// one of the running stage), the stage running and the last ratio of
    /// its solve, and the grid points of the script's point queries.
    script: Option<crate::script::Script>,
    halt: bool,
    script_ended: bool,
    cur_stage: usize,
    last_ratio: f64,
    script_points: HashMap<[u64; 3], Option<usize>>,
    /// The script's changes of fixities and pressures and their stages (a
    /// restart replays them).
    script_log: Vec<(usize, ScriptAction)>,
    pub mats: Vec<f64>,
    /// Strain-softening property tables.
    tab: Vec<f64>,
    pub step: usize,
    /// Recorded grid points: local index on the rank that owns each one.
    hist_nodes: Vec<Option<usize>>,
    /// Coordinates of the recorded grid points.
    hist_points: Vec<[f64; 3]>,
    /// Force histories: name and owned local grid points.
    hist_forces: Vec<(String, Vec<u32>)>,
    pub stop: Arc<AtomicBool>,
    stop_file_checked: Instant,
    final_state: Option<State>,
    pub on_progress: Option<Box<dyn FnMut(&Progress) + 'c>>,
    /// Called on rank 0 after each stage's results are written.
    pub on_stage: Option<Box<dyn FnMut(usize, &StageResult) + 'c>>,
    xranks: Vec<usize>,
    /// Totals at shared grid points, and the exchange buffers for them.
    asm: crate::partition::Assembly,
    send_off: Vec<usize>,
    recv_off: Vec<usize>,
    sendbuf: Vec<f64>,
    recvbuf: Vec<f64>,
}

fn make_device(opts: &Options, comm: &dyn Comm, sub: &Part) -> Result<Box<dyn Device>> {
    match opts.device {
        DeviceChoice::Cpu => Ok(Box::new(CpuDevice::new(sub))),
        DeviceChoice::Gpu => gpu_device(opts, comm, sub),
        DeviceChoice::Auto => match gpu_device(opts, comm, sub) {
            Ok(d) => Ok(d),
            Err(e) => {
                if comm.rank() == 0 && !opts.quiet {
                    eprintln!("note: GPU not used ({e:#}); running on the CPU");
                }
                Ok(Box::new(CpuDevice::new(sub)))
            }
        },
    }
}

#[cfg(feature = "cuda")]
fn gpu_device(opts: &Options, comm: &dyn Comm, sub: &Part) -> Result<Box<dyn Device>> {
    let count = crate::cuda::device_count()?;
    anyhow::ensure!(count > 0, "no CUDA device found");
    let ordinal = opts.gpu.unwrap_or(comm.local_rank() % count);
    Ok(Box::new(crate::cuda::CudaDevice::new(
        sub, ordinal, opts.exact,
    )?))
}

#[cfg(not(feature = "cuda"))]
fn gpu_device(_: &Options, _: &dyn Comm, _: &Part) -> Result<Box<dyn Device>> {
    bail!("this build has no GPU support (rebuild with the \"cuda\" feature)")
}

/// The material table (one row per material, row 0 for null) and the
/// property tables of the strain-softening materials.
pub fn material_table(model: &Model) -> Result<(Vec<f64>, Vec<f64>)> {
    let mut mats = vec![0.0; MAT_STRIDE];
    let mut tab = Vec::new();
    for m in &model.material {
        let (k, g) = m.elastic_moduli()?;
        let code = match m.model.as_str() {
            "elastic" => device::MODEL_ELASTIC,
            "mohr-coulomb" => device::MODEL_MOHR,
            "strain-softening" => device::MODEL_SOFTENING,
            "hoek-brown" => device::MODEL_HOEK,
            "ubiquitous-joint" => device::MODEL_UBIQUITOUS,
            "cam-clay" => device::MODEL_CAMCLAY,
            "drucker-prager" => device::MODEL_DRUCKER,
            "double-yield" => device::MODEL_DOUBLE,
            "finn" => device::MODEL_FINN,
            "burgers" | "burgers-mohr" => device::MODEL_BURGERS,
            "power" | "power-mohr" => device::MODEL_POWER,
            _ => device::MODEL_NULL,
        };
        let mut row = device::material_row(
            code,
            k,
            g,
            m.cohesion,
            m.friction.to_radians(),
            m.dilation.to_radians(),
            m.tension,
            m.density,
        );
        if code == device::MODEL_HOEK {
            let hb = m.hoek_brown()?;
            row[device::MAT_HOEK..device::MAT_HOEK + 4].copy_from_slice(&hb);
            // The tensile strength of the envelope, capped by `tension` if given.
            let t = hb[2] * hb[0] / hb[1];
            row[11] = if m.tension > 0.0 { t.min(m.tension) } else { t };
        }
        if code == device::MODEL_UBIQUITOUS {
            let dip = m.joint_dip.unwrap_or(0.0).to_radians();
            let dd = m.joint_dip_direction.unwrap_or(0.0).to_radians();
            let tf = m.joint_friction.to_radians().tan();
            let t = if tf > 0.0 {
                m.joint_tension.min(m.joint_cohesion / tf)
            } else {
                m.joint_tension
            };
            row[device::MAT_JOINT..device::MAT_JOINT + 7].copy_from_slice(&[
                dip.sin() * dd.sin(),
                dip.sin() * dd.cos(),
                dip.cos(),
                m.joint_cohesion,
                tf,
                m.joint_dilation.to_radians().tan(),
                t,
            ]);
        }
        if code == device::MODEL_DRUCKER {
            let dp = m.drucker_prager()?;
            row[device::MAT_DRUCKER..device::MAT_DRUCKER + 3].copy_from_slice(&dp);
            // The tension cutoff, at most the cone's apex.
            row[device::MAT_TMAX] = if dp[0] > 0.0 { m.tension.min(dp[1] / dp[0]) } else { m.tension };
        }
        if code == device::MODEL_BURGERS || code == device::MODEL_POWER {
            row[device::MAT_CREEP..device::MAT_CREEP + 3].copy_from_slice(&m.creep()?);
            row[device::MAT_CREEP_PLASTIC] = m.has_mohr_coulomb() as i32 as f64;
        }
        if code == device::MODEL_FINN {
            row[device::MAT_FINN..device::MAT_FINN + 2].copy_from_slice(&m.finn()?);
        }
        if code == device::MODEL_DOUBLE {
            row[device::MAT_CAP_TABLE] = tab.len() as f64;
            tab.push(m.cap_table.len() as f64);
            for p in &m.cap_table {
                tab.extend_from_slice(p);
            }
        }
        row[device::MAT_POROSITY] = m.porosity.unwrap_or(0.5);
        row[device::MAT_MOBILITY] = model.mobility(m);
        if let Some(r) = m.retention {
            row[device::MAT_RETENTION..device::MAT_RETENTION + 3].copy_from_slice(&[r.alpha, r.n, r.residual]);
        }
        row[device::MAT_CONDUCTIVITY] = m.conductivity;
        row[device::MAT_HEAT_CAPACITY] = m.density * m.specific_heat;
        row[device::MAT_EXPANSION] = m.expansion;
        if code == device::MODEL_CAMCLAY {
            let [lambda, kappa, ratio, pc, p1, v1, _, nu] = m.cam_clay()?;
            row[device::MAT_CAMCLAY..device::MAT_CAMCLAY + 7]
                .copy_from_slice(&[lambda, kappa, ratio, pc, p1, v1, nu]);
        }
        // Angles in radians, as the rest of the row.
        let scale = [1.0, 1f64.to_radians(), 1f64.to_radians(), 1.0];
        for (i, (_, t)) in m.tables().into_iter().enumerate() {
            if !t.is_empty() {
                row[device::MAT_TABLES + i] = tab.len() as f64;
                tab.push(t.len() as f64);
                for p in t {
                    tab.extend_from_slice(&[p[0], p[1] * scale[i]]);
                }
            }
        }
        mats.extend_from_slice(&row);
    }
    Ok((mats, tab))
}

/// The material table with the strength of the marked materials divided by
/// `factor`, or (no factor) with those materials elastic.
fn reduced_table(model: &Model, mats: &[f64], reduce: &[bool], factor: Option<f64>) -> Vec<f64> {
    let mut out = mats.to_vec();
    for (i, m) in model.material.iter().enumerate() {
        if !reduce[i] {
            continue;
        }
        let row = &mut out[(i + 1) * MAT_STRIDE..(i + 2) * MAT_STRIDE];
        let (k, g) = (row[1], row[2]);
        match factor {
            None => row[0] = device::MODEL_ELASTIC,
            Some(f) => {
                let friction = (m.friction.to_radians().tan() / f).atan();
                let dilation = m.dilation.to_radians().min(friction);
                let (porosity, mobility) = (row[device::MAT_POROSITY], row[device::MAT_MOBILITY]);
                row.copy_from_slice(&device::material_row(
                    device::MODEL_MOHR,
                    k,
                    g,
                    m.cohesion / f,
                    friction,
                    dilation,
                    m.tension / f,
                    m.density,
                ));
                row[device::MAT_POROSITY] = porosity;
                row[device::MAT_MOBILITY] = mobility;
            }
        }
    }
    out
}

/// The smallest effective saturation of a retention curve for the time step
/// of transient flow: down to it the water stored per unit pore volume and
/// pressure, dS/dp + S/Kw, is at least half that of saturated pores (1/Kw).
pub fn retention_floor(r: &crate::model::Retention, kw: f64) -> f64 {
    let m = 1.0 - 1.0 / r.n;
    let stores = |se: f64| {
        let psi = (se.powf(-1.0 / m) - 1.0).powf(1.0 / r.n) / r.alpha;
        let x = (r.alpha * psi).powf(r.n);
        let dse = m * r.n * x / psi * se / (1.0 + x);
        (1.0 - r.residual) * dse + (r.residual + (1.0 - r.residual) * se) / kw >= 0.5 / kw
    };
    let mut se = 0.5;
    while se > 1e-9 && stores(se * 0.8) {
        se *= 0.8;
    }
    se
}

/// Saturation and its derivative of pore pressure p on a retention curve
/// (as `ret_saturation` in the kernels, with the library's functions).
pub fn retention_saturation(r: &crate::model::Retention, floor: f64, p: f64) -> (f64, f64) {
    if p >= 0.0 {
        return (1.0, p);
    }
    let se = (1.0 + (-r.alpha * p).powf(r.n)).powf(1.0 / r.n - 1.0);
    if se < floor {
        let m = 1.0 - 1.0 / r.n;
        let psi = (floor.powf(-1.0 / m) - 1.0).powf(1.0 / r.n) / r.alpha;
        return (r.residual + (1.0 - r.residual) * floor, -psi);
    }
    (r.residual + (1.0 - r.residual) * se, p)
}

/// Pore pressure of local zone `l`: the mean of its grid points' values (as
/// in the kernels).
pub fn zone_pore_pressure(part: &Part, pp: &[f64], l: usize) -> f64 {
    let nodes = part.zone_nodes(l);
    nodes.iter().map(|&n| pp[n as usize]).sum::<f64>() / nodes.len() as f64
}

/// Pore pressure of local zone `l` acting on its skeleton: suctions count
/// times the saturation (as `zone_water_pressure` in the kernels).
pub fn zone_water_pressure(part: &Part, pp: &[f64], sat: &[f64], l: usize) -> f64 {
    let nodes = part.zone_nodes(l);
    let p = |n: usize| if pp[n] < 0.0 { sat[n] * pp[n] } else { pp[n] };
    nodes.iter().map(|&n| p(n as usize)).sum::<f64>() / nodes.len() as f64
}

/// Add `f` times the row sums of absolute stiffness entries of the
/// interface springs (per direction, at both copies) to `rows`.
fn interface_rows(d: &InterfaceData, f: f64, rows: &mut [f64]) {
    for k in 0..d.pair_count() {
        let g = &d.geom[4 * k..4 * k + 4];
        if g[3] <= 0.0 {
            continue;
        }
        let (kn, ks) = (d.prop[IP_STRIDE * k], d.prop[IP_STRIDE * k + 1]);
        for a in 0..3 {
            let mut rs = 0.0;
            for b in 0..3 {
                let nn = g[a] * g[b];
                let delta = if a == b { 1.0 } else { 0.0 };
                rs += (g[3] * (kn * nn + ks * (delta - nn))).abs();
            }
            // The spring's entries couple the copy to itself and to the
            // other copy alike.
            for side in 0..2 {
                rows[3 * d.pairs[2 * k + side] as usize + a] += f * 2.0 * rs;
            }
        }
    }
}

fn stage_file_stem(k: usize, name: &str) -> String {
    let clean: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    format!("{:02}_{}", k + 1, clean)
}

impl<'c> Simulation<'c> {
    pub fn new(model: Model, comm: &'c dyn Comm, opts: Options) -> Result<Simulation<'c>> {
        let mut part = crate::partition::build(&model, comm.rank(), comm.size())?;
        let sel = Selector::from_bounds(part.bounds);
        if !model.interface.is_empty() {
            let mut added = [part.separate(&model.interface, &sel)? as f64];
            comm.sum(&mut added);
            part.global_nodes += added[0] as u64;
        }
        let dev = make_device(&opts, comm, &part)?;
        let contacts = crate::contact::Contacts::new(&model.interface, &part, &sel, comm)?;
        let (mats, tab) = material_table(&model)?;
        let nn = part.node_count();
        let mut hist_nodes = Vec::new();
        let mut hist_points = Vec::new();
        if let Some(h) = &model.history {
            // The nearest grid point over all ranks (lowest index on ties).
            for p in &h.points {
                let mut best = (f64::INFINITY, u64::MAX, usize::MAX);
                for n in 0..nn {
                    if part.owned[n] == 0 {
                        continue;
                    }
                    let q = part.point(n);
                    let d = (0..3).map(|k| (q[k] - p[k]).powi(2)).sum::<f64>();
                    if (d, part.node_gid[n]) < (best.0, best.1) {
                        best = (d, part.node_gid[n], n);
                    }
                }
                let mut d = [best.0];
                comm.min(&mut d);
                let mine = best.0 == d[0];
                let mut g = [if mine { best.1 as f64 } else { f64::INFINITY }];
                comm.min(&mut g);
                anyhow::ensure!(g[0].is_finite(), "history point on an empty mesh");
                let local = (mine && best.1 as f64 == g[0]).then_some(best.2);
                let mut c = local.map(|n| part.point(n)).unwrap_or([0.0; 3]);
                comm.sum(&mut c);
                hist_nodes.push(local);
                hist_points.push(c);
            }
        }
        let mut hist_forces = Vec::new();
        if let Some(h) = &model.history {
            for fh in &h.forces {
                let mask = part.node_mask(&sel, &fh.range)?;
                let local: Vec<u32> = (0..nn as u32)
                    .filter(|&l| part.owned[l as usize] != 0 && mask[l as usize])
                    .collect();
                hist_forces.push((fh.name.clone(), local));
            }
        }
        let xranks: Vec<usize> = part.neighbors.iter().map(|n| n.rank).collect();
        let asm = part.assembly();
        // The entries each neighbor sends must be the ones expected here.
        let counts: Vec<f64> = asm.send_off.windows(2).map(|w| (w[1] - w[0]) as f64).collect();
        let mut theirs = vec![0.0; counts.len()];
        let one: Vec<usize> = (0..=counts.len()).collect();
        comm.exchange(&xranks, &one, &counts, &one, &mut theirs);
        for (i, nb) in part.neighbors.iter().enumerate() {
            anyhow::ensure!(
                theirs[i] as usize == asm.recv_off[i + 1] - asm.recv_off[i],
                "rank {} and rank {} disagree on their shared grid points",
                part.rank,
                nb.rank
            );
        }
        let send_off: Vec<usize> = asm.send_off.iter().map(|&o| 4 * o).collect();
        let recv_off: Vec<usize> = asm.recv_off.iter().map(|&o| 4 * o).collect();
        let echo = comm.rank() == 0 && !opts.quiet;
        let script = model.script.as_ref().map(|sc| crate::script::Script::new(sc, &model.base_dir, echo)).transpose()?;
        Ok(Simulation {
            zmat: vec![0; part.zone_count()],
            ghost_zmat: vec![0; part.ghost_type.len()],
            fix: vec![0; nn],
            vfix: vec![0.0; 3 * nn],
            pfix: vec![device::PF_FREE; nn],
            undrained: false,
            time: 0.0,
            face_pressure: HashMap::new(),
            free_column: None,
            vmot: vec![-1; nn],
            tfix: vec![0; nn],
            face_flux: HashMap::new(),
            well_rate: vec![0.0; part.node_count()],
            face_recharge: HashMap::new(),
            face_conv: HashMap::new(),
            zsource: vec![0.0; part.zone_count()],
            iprops: model.interface.clone(),
            contacts,
            structs: crate::structure::Structures::new(&model.structure),
            step_dt: 1.0,
            step_damping: 0.0,
            large: false,
            ref_pos: None,
            ref_ghost: Default::default(),
            ls: None,
            ghost_plan: None,
            pressure_faces: None,
            mesh_volumes: None,
            script,
            halt: false,
            script_ended: false,
            stage_time: 0.0,
            creep_dt: 0.0,
            cur_stage: 0,
            last_ratio: 0.0,
            script_points: HashMap::new(),
            script_log: Vec::new(),
            model,
            part,
            comm,
            dev,
            sel,
            opts,
            mats,
            tab,
            step: 0,
            hist_nodes,
            hist_points,
            hist_forces,
            stop: Arc::new(AtomicBool::new(false)),
            stop_file_checked: Instant::now(),
            final_state: None,
            on_progress: None,
            on_stage: None,
            xranks,
            sendbuf: vec![0.0; *send_off.last().unwrap()],
            recvbuf: vec![0.0; *recv_off.last().unwrap()],
            send_off,
            recv_off,
            asm,
        })
    }

    /// The grid has moved in large strain (its coordinates are no longer the
    /// mesh's).
    pub fn grid_moved(&self) -> bool {
        self.ref_pos.is_some()
    }

    /// The model after the changes of its first `stages` stages, without
    /// steps (for previews; the script does not run).
    pub fn preview(&mut self, stages: usize) -> Result<State> {
        anyhow::ensure!(stages <= self.model.stage.len(), "the model has {} stages", self.model.stage.len());
        let mut state = State::zeros(&self.part);
        for k in 0..stages {
            self.cur_stage = k;
            self.apply_stage_changes(k, &mut state)?;
        }
        Ok(state)
    }

    /// Materials of the zones: 0 null, i the model's material i − 1.
    pub fn zone_materials(&self) -> &[i32] {
        &self.zmat
    }

    /// Fixed components of the grid points (bits 1 x, 2 y, 4 z).
    pub fn fixities(&self) -> &[i32] {
        &self.fix
    }

    /// The mean pressure of the loaded boundary faces at each grid point (0
    /// at others).
    pub fn point_pressures(&self) -> Vec<f64> {
        let nn = self.part.node_count();
        let (mut sum, mut count) = (vec![0.0; nn], vec![0u32; nn]);
        for f in self.boundary_faces() {
            if let Some(&(p, _)) = self.face_pressure.get(&f.key) {
                for &n in &f.nodes {
                    sum[n as usize] += p;
                    count[n as usize] += 1;
                }
            }
        }
        sum.iter().zip(&count).map(|(s, &c)| if c > 0 { s / c as f64 } else { 0.0 }).collect()
    }

    /// The local zones (by centroid) and grid points in a range, in the
    /// mesh's coordinates.
    pub fn range_masks(&mut self, r: &crate::model::Range) -> Result<(Vec<bool>, Vec<bool>)> {
        self.swap_mesh_coordinates();
        let zones = self.part.zone_masks(&self.sel, r);
        self.swap_mesh_coordinates();
        let nodes = self.mesh_node_mask(r)?;
        Ok((zones?.0, nodes))
    }

    pub fn device_name(&self) -> String {
        self.dev.describe()
    }

    /// Current mechanical state of this rank's subdomain (after `run`, the
    /// final state).
    pub fn state(&mut self) -> Result<State> {
        match &self.final_state {
            Some(s) => Ok(s.clone()),
            None => {
                let mut s = self.dev.get_state()?;
                s.sel = self.structs.state.clone();
                s.cvar = self.contacts.state.clone();
                Ok(s)
            }
        }
    }

    /// The device's state with the structures' state.
    fn dev_get_state(&mut self) -> Result<State> {
        let mut s = self.dev.get_state()?;
        s.sel = self.structs.state.clone();
        s.cvar = self.contacts.state.clone();
        Ok(s)
    }

    fn dev_take_state(&mut self) -> Result<State> {
        let mut s = self.dev.take_state()?;
        s.sel = self.structs.state.clone();
        s.cvar = self.contacts.state.clone();
        Ok(s)
    }

    /// Give the device a state (and the structures and contacts theirs, if
    /// it has them).
    fn dev_set_state(&mut self, s: State) -> Result<()> {
        self.structs.load(&s.sel);
        self.structs.stale = true;
        self.contacts.load(&s.cvar);
        self.contacts.stale = true;
        self.dev.set_state(s)
    }

    fn dev_set_stage(&mut self, d: &StageData) -> Result<()> {
        self.step_dt = d.dt;
        self.step_damping = d.damping;
        if let Some(ls) = &mut self.ls
            && (self.large || self.script.is_some())
        {
            ls.data = Some(d.clone());
        }
        self.dev.set_stage(d)
    }

    /// Start a stage's part with mechanical steps (see `StageCtx`), before
    /// its stage data go to the device.
    fn begin_mechanical(&mut self, sat: &[f64], undrained: bool) {
        self.ls = Some(StageCtx {
            data: None,
            sat: sat.to_vec(),
            undrained,
            reaction: None,
            dynamic: None,
            flow_dt: None,
        });
    }

    /// Its end: in large strain the grid takes the coordinates of the state.
    fn end_mechanical(&mut self, state: &State) -> Result<()> {
        if self.ls.take().is_some() && self.large {
            self.set_grid(state.pos.clone())?;
        }
        Ok(())
    }

    /// Update the stage data on the device after changes of the loads (and
    /// in large strain of the grid's geometry): masses of static steps,
    /// external loads and interfaces. Nothing to do before the stage data
    /// go to the device.
    fn reload(&mut self) -> Result<()> {
        let Some(mut ls) = self.ls.take() else {
            return Ok(());
        };
        let Some(mut data) = ls.data.take() else {
            self.ls = Some(ls);
            return Ok(());
        };
        let zs = if self.large { Some(self.dev.stress_norms()?) } else { None };
        let (mass, mut fext, iface) = self.loads(&ls.sat, ls.undrained, zs.as_deref());
        match &ls.reaction {
            Some(r) => {
                for (f, r) in fext.iter_mut().zip(r) {
                    *f -= r;
                }
            }
            None => data.mass = mass,
        }
        data.fext = fext;
        data.iface = iface;
        self.dev.set_stage(&data)?;
        ls.data = Some(data);
        self.ls = Some(ls);
        Ok(())
    }

    /// Velocities of the contacts' grid points from the ranks owning them
    /// (`advance`: after a step, which moves the points).
    fn gather_contacts(&mut self, advance: bool) -> Result<()> {
        let g = self.dev.contact_gather()?;
        let dt = advance.then_some(self.step_dt);
        self.contacts.set_host(&g, self.comm, dt);
        Ok(())
    }

    /// Motion of the structures' links from the ranks owning their zones.
    fn gather_links(&mut self) -> Result<()> {
        let mut g = self.dev.link_gather()?;
        self.comm.sum(&mut g);
        self.structs.set_host(&g);
        Ok(())
    }

    fn material_index(&self, name: &str) -> i32 {
        if name == "null" {
            return 0;
        }
        self.model
            .material
            .iter()
            .position(|m| m.name == name)
            .map(|i| i as i32 + 1)
            .unwrap_or(0)
    }

    /// `count` summed over all ranks.
    fn global_count(&self, count: usize) -> f64 {
        let mut v = [count as f64];
        self.comm.sum(&mut v);
        v[0]
    }

    /// Apply the assignments and boundary conditions of stage `k` to the
    /// bookkeeping of this rank and to `state`.
    /// The changes select and evaluate by the mesh's coordinates, so they act
    /// on the same zones, grid points and faces however the grid has moved
    /// (and a restart repeats them alike).
    fn apply_stage_changes(&mut self, k: usize, state: &mut State) -> Result<()> {
        self.swap_mesh_coordinates();
        let r = self.stage_changes(k, state);
        self.swap_mesh_coordinates();
        r
    }

    fn stage_changes(&mut self, k: usize, state: &mut State) -> Result<()> {
        let spec: StageSpec = self.model.stage[k].clone();
        let root = self.comm.rank() == 0;
        self.large = spec.large_strain.unwrap_or(self.large);
        self.structs.large = self.large;
        self.pressure_faces = None;
        self.mesh_volumes = None;
        for a in &spec.assign {
            let mi = self.material_index(&a.material);
            let (local, ghost) = self.part.zone_masks(&self.sel, &a.range)?;
            for (l, on) in local.into_iter().enumerate() {
                if on {
                    if mi == 0 {
                        state.zsig[l * MAX_TETS * 6..(l + 1) * MAX_TETS * 6].fill(0.0);
                        state.zstate[l] = 0;
                    }
                    if self.zmat[l] != mi {
                        // A new material starts without plastic strain.
                        state.zvar[l * ZV_STRIDE..(l + 1) * ZV_STRIDE].fill(0.0);
                    }
                    self.zmat[l] = mi;
                }
            }
            for (g, on) in ghost.into_iter().enumerate() {
                if on {
                    self.ghost_zmat[g] = mi;
                }
            }
        }
        let retention = if spec.water_table.is_some() || !spec.pore_pressure.is_empty() {
            self.node_retention()
        } else {
            Vec::new()
        };
        if let Some(wt) = &spec.water_table {
            // Hydrostatic below the table, which is the surface of the water;
            // above it dry, or with a retention curve at the hydrostatic
            // suction.
            let w = self.model.water_density() * -self.model.settings.gravity[2];
            for n in 0..self.part.node_count() {
                let q = self.part.point(n);
                let depth = wt.elevation(q[0]) - q[2];
                (state.sat[n], state.pp[n]) = match &retention[n] {
                    Some((r, floor)) if depth < 0.0 => retention_saturation(r, *floor, w * depth),
                    _ if depth >= 0.0 => (1.0, w * depth),
                    _ => (0.0, 0.0),
                };
            }
        }
        for pp in &spec.pore_pressure {
            let mask = self.part.node_mask(&self.sel, &pp.range)?;
            let mut hits = 0;
            for (n, &on) in mask.iter().enumerate() {
                if on {
                    let p = pp.value.at(self.part.point(n)[2] - pp.elevation);
                    (state.sat[n], state.pp[n]) = match &retention[n] {
                        Some((r, floor)) => retention_saturation(r, *floor, p),
                        None => (1.0, p),
                    };
                    if let Some(f) = pp.fix {
                        self.pfix[n] = if f { device::PF_FIXED } else { device::PF_FREE };
                    }
                    hits += 1;
                }
            }
            if self.global_count(hits) == 0.0 && root {
                eprintln!(
                    "warning: stage \"{}\": a pore_pressure range selects no grid points",
                    spec.name
                );
            }
        }
        for sp in &spec.seepage {
            let mask = self.part.node_mask(&self.sel, &sp.range)?;
            for (n, &on) in mask.iter().enumerate() {
                if on {
                    self.pfix[n] = device::PF_SEEPAGE;
                }
            }
            if self.global_count(mask.iter().filter(|&&b| b).count()) == 0.0 && root {
                eprintln!("warning: stage \"{}\": a seepage range selects no grid points", spec.name);
            }
        }
        for st in &spec.initial_stress {
            let (local, _) = self.part.zone_masks(&self.sel, &st.range)?;
            let mut hits = 0;
            for (l, on) in local.into_iter().enumerate() {
                if !on || self.zmat[l] == 0 {
                    continue;
                }
                hits += 1;
                let dz = self.part.centroid(l)[2] - st.elevation;
                // Total stresses given; zones keep effective stresses, and
                // k0 relates effective stresses.
                let p = zone_water_pressure(&self.part, &state.pp, &state.sat, l);
                let mut sig = [st.xx, st.yy, st.zz, st.xy, st.yz, st.zx].map(|c| c.map(|c| c.at(dz)));
                for v in sig[..3].iter_mut().flatten() {
                    *v += p;
                }
                if let (Some(k0), Some(zz)) = (st.k0, sig[2]) {
                    for c in &mut sig[..2] {
                        c.get_or_insert(k0 * zz);
                    }
                }
                for t in 0..MAX_TETS {
                    let zs = &mut state.zsig[(l * MAX_TETS + t) * 6..(l * MAX_TETS + t + 1) * 6];
                    for (c, v) in sig.iter().enumerate() {
                        if let Some(v) = v {
                            zs[c] = *v;
                        }
                    }
                }
            }
            if self.global_count(hits) == 0.0 && root {
                eprintln!(
                    "warning: stage \"{}\": an initial_stress range selects no zones with a material",
                    spec.name
                );
            }
        }
        for f in &spec.fix {
            let m = dof_mask(&f.dof)?;
            let mask = self.part.node_mask(&self.sel, &f.range)?;
            let hits = mask.iter().filter(|&&b| b).count();
            if self.global_count(hits) == 0.0 && root {
                eprintln!(
                    "warning: stage \"{}\": a fix range selects no grid points",
                    spec.name
                );
            }
            let motion = f.motion.as_ref().and_then(|m| self.model.motion_index(m)).map_or(-1, |i| i as i32);
            for (n, &on) in mask.iter().enumerate() {
                if on {
                    self.fix[n] |= m;
                    self.vmot[n] = motion;
                    for d in 0..3 {
                        if m & (1 << d) != 0 {
                            self.vfix[3 * n + d] = f.velocity[d];
                        }
                    }
                }
            }
        }
        for f in &spec.free {
            let m = dof_mask(&f.dof)?;
            let mask = self.part.node_mask(&self.sel, &f.range)?;
            for (n, &on) in mask.iter().enumerate() {
                if on {
                    self.fix[n] &= !m;
                    for d in 0..3 {
                        if m & (1 << d) != 0 {
                            self.vfix[3 * n + d] = 0.0;
                        }
                    }
                }
            }
        }
        if !spec.pressure.is_empty() {
            let faces = self.boundary_faces();
            for p in &spec.pressure {
                let mask = self.part.node_mask(&self.sel, &p.range)?;
                let mut hits = 0;
                for f in &faces {
                    if f.nodes.iter().all(|&n| mask[n as usize]) {
                        let z = f.nodes.iter().map(|&n| self.part.point(n as usize)[2]).sum::<f64>()
                            / f.nodes.len() as f64;
                        let motion = p.motion.as_ref().and_then(|m| self.model.motion_index(m));
                        self.face_pressure.insert(f.key.clone(), (p.value.at(z - p.elevation), motion));
                        hits += 1;
                    }
                }
                if self.global_count(hits) == 0.0 && root {
                    eprintln!(
                        "warning: stage \"{}\": a pressure range selects no boundary faces",
                        spec.name
                    );
                }
            }
        }
        for w in &spec.well {
            let mask = self.part.node_mask(&self.sel, &w.range)?;
            // Shared equally among the grid points (each counted once).
            let owned = (0..mask.len()).filter(|&n| mask[n] && self.part.owned[n] != 0).count();
            let count = self.global_count(owned);
            if count == 0.0 {
                if root {
                    eprintln!("warning: stage \"{}\": a well range selects no grid points", spec.name);
                }
                continue;
            }
            for (n, &on) in mask.iter().enumerate() {
                if on {
                    self.well_rate[n] = w.rate / count;
                }
            }
        }
        if !spec.recharge.is_empty() {
            let faces = self.boundary_faces();
            for r in &spec.recharge {
                let mask = self.part.node_mask(&self.sel, &r.range)?;
                let sel: Vec<_> = faces.iter().filter(|f| f.nodes.iter().all(|&n| mask[n as usize])).collect();
                if self.global_count(sel.len()) == 0.0 && root {
                    eprintln!("warning: stage \"{}\": a recharge range selects no boundary faces", spec.name);
                }
                for f in sel {
                    if r.value == 0.0 {
                        self.face_recharge.remove(&f.key);
                    } else {
                        self.face_recharge.insert(f.key.clone(), r.value);
                    }
                }
            }
        }
        if !spec.heat_flux.is_empty() || !spec.convection.is_empty() {
            let faces = self.boundary_faces();
            let on = |range: &crate::model::Range| -> Result<Vec<&crate::partition::Face>> {
                let mask = self.part.node_mask(&self.sel, range)?;
                Ok(faces.iter().filter(|f| f.nodes.iter().all(|&n| mask[n as usize])).collect())
            };
            let mut hits = Vec::new();
            for h in &spec.heat_flux {
                let sel = on(&h.range)?;
                hits.push(("heat_flux", sel.len()));
                for f in sel {
                    if h.value == 0.0 {
                        self.face_flux.remove(&f.key);
                    } else {
                        self.face_flux.insert(f.key.clone(), h.value);
                    }
                }
            }
            for c in &spec.convection {
                let sel = on(&c.range)?;
                hits.push(("convection", sel.len()));
                for f in sel {
                    if c.coefficient == 0.0 {
                        self.face_conv.remove(&f.key);
                    } else {
                        self.face_conv.insert(f.key.clone(), (c.coefficient, c.temperature));
                    }
                }
            }
            for (what, n) in hits {
                if self.global_count(n) == 0.0 && root {
                    eprintln!("warning: stage \"{}\": a {what} range selects no boundary faces", spec.name);
                }
            }
        }
        for t in &spec.temperature {
            let mask = self.part.node_mask(&self.sel, &t.range)?;
            let mut hits = 0;
            for (n, &on) in mask.iter().enumerate() {
                if on {
                    state.temp[n] = t.value.at(self.part.point(n)[2] - t.elevation);
                    if let Some(f) = t.fix {
                        self.tfix[n] = f as i32;
                    }
                    hits += 1;
                }
            }
            if self.global_count(hits) == 0.0 && root {
                eprintln!("warning: stage \"{}\": a temperature range selects no grid points", spec.name);
            }
        }
        if !spec.temperature.is_empty() {
            // Set temperatures strain nothing: the zones take them.
            for l in 0..self.part.zone_count() {
                state.ztemp[l] = zone_pore_pressure(&self.part, &state.temp, l);
            }
        }
        for h in &spec.heat_source {
            let (local, _) = self.part.zone_masks(&self.sel, &h.range)?;
            let mut hits = 0;
            for (l, on) in local.into_iter().enumerate() {
                if on {
                    self.zsource[l] = h.power;
                    hits += 1;
                }
            }
            if self.global_count(hits) == 0.0 && root {
                eprintln!("warning: stage \"{}\": a heat_source range selects no zones", spec.name);
            }
        }
        for c in &spec.interface {
            if let Some(i) = self.iprops.iter().position(|f| f.name == c.name) {
                self.iprops[i] = c.apply(&self.iprops[i]);
            }
        }
        // The structures' state is that of `state` (which may be one from
        // before a factor-of-safety stage).
        self.structs.load(&state.sel);
        for name in &spec.uninstall {
            self.structs.set_installed(name, false);
        }
        for name in &spec.install {
            self.structs.set_installed(name, true);
        }
        state.sel = self.structs.state.clone();
        // The contacts' faces of the stage (and their state of `state`).
        self.contacts.load(&state.cvar);
        let water = self.model.has_water();
        self.contacts.set_stage(&self.iprops, &self.part, &self.zmat, &self.ghost_zmat, water, self.comm)?;
        state.cvar = self.contacts.state.clone();
        if root {
            for &i in &self.contacts.large {
                let sides = [1, 2].map(|side| self.contacts.faces.iter().filter(|f| f.iface as usize == i && f.side == side).count());
                if sides.contains(&0) {
                    eprintln!(
                        "warning: stage \"{}\": interface \"{}\" (large sliding) has no faces of its {} group",
                        spec.name,
                        self.iprops[i].name,
                        if sides[0] == 0 { "first" } else { "second" }
                    );
                }
            }
        }
        let mask = |d: &str| if d.is_empty() { Ok(0) } else { dof_mask(d).map(|m| m as u8) };
        for f in &spec.structure_fix {
            let (t, r) = (mask(&f.dof)?, mask(&f.rotation)?);
            let sel = &self.sel;
            if self.structs.set_fix(&f.structure, |p| sel.geometric(&f.range, p), t, r, f.velocity) == 0 && root {
                eprintln!("warning: stage \"{}\": a structure_fix range selects no nodes of \"{}\"", spec.name, f.structure);
            }
        }
        for f in &spec.structure_load {
            let l = [f.force[0], f.force[1], f.force[2], f.moment[0], f.moment[1], f.moment[2]];
            let sel = &self.sel;
            if self.structs.set_load(&f.structure, |p| sel.geometric(&f.range, p), l) == 0 && root {
                eprintln!("warning: stage \"{}\": a structure_load range selects no nodes of \"{}\"", spec.name, f.structure);
            }
        }
        if spec.reset_displacement {
            state.disp.fill(0.0);
        }
        Ok(())
    }

    /// Counts of active, slipping and open pairs of each interface (over all
    /// ranks: each pair counts on the rank owning its grid point).
    fn interface_status(&self, d: &InterfaceData, state: &State) -> Vec<InterfaceStatus> {
        let ni = self.iprops.len();
        let mut c = vec![0.0; 3 * ni];
        for (k, p) in self.part.ipairs.iter().enumerate() {
            if d.geom[4 * k + 3] <= 0.0 || self.part.owned[p.nodes[0] as usize] == 0 {
                continue;
            }
            let st = state.ivar[k * device::IV_STRIDE + device::IV_STATE] as i32;
            let i = 3 * p.iface as usize;
            c[i] += 1.0;
            c[i + 1] += (st & device::ST_SHEAR_NOW != 0) as i32 as f64;
            c[i + 2] += (st & device::ST_TENSION_NOW != 0) as i32 as f64;
        }
        self.comm.sum(&mut c);
        // Large sliding: the contact points (the same on every rank).
        for (i, s) in self.contacts.status(ni).iter().enumerate() {
            if self.iprops[i].large() {
                for k in 0..3 {
                    c[3 * i + k] = s[k] as f64;
                }
            }
        }
        self.iprops
            .iter()
            .enumerate()
            .map(|(i, f)| InterfaceStatus {
                name: f.name.clone(),
                pairs: c[3 * i] as u64,
                slipping: c[3 * i + 1] as u64,
                open: c[3 * i + 2] as u64,
            })
            .collect()
    }

    /// Interface springs of the current stage: each pair gets the area of
    /// its faces whose zones on both sides are not null (no area: inactive).
    fn interface_data(&self) -> InterfaceData {
        let part = &self.part;
        let np = part.ipairs.len();
        let mut d = InterfaceData::default();
        if np == 0 {
            return d;
        }
        let active = |z: i64| {
            if z >= 0 {
                self.zmat[z as usize] != 0
            } else {
                self.ghost_zmat[(-z - 1) as usize] != 0
            }
        };
        // Area vectors from the first zone of each face, in face order (as
        // on every rank holding the grid points).
        let mut area = vec![[0.0f64; 3]; np];
        for f in &part.iface {
            if !(active(f.zones[0]) && active(f.zones[1])) || f.pair.iter().all(|&p| p < 0) {
                continue;
            }
            let z = f.zones[0];
            let (pts, centroid): (Vec<[f64; 3]>, [f64; 3]) = if z >= 0 {
                let l = z as usize;
                let pts = f.corners.iter().map(|&c| part.point(part.znodes[8 * l + c as usize] as usize));
                (pts.collect(), part.centroid(l))
            } else {
                let g = (-z - 1) as usize;
                (f.corners.iter().map(|&c| part.ghost_pos[g][c as usize]).collect(), part.ghost_centroid[g])
            };
            let shares = crate::mesh::face_node_areas(&pts, centroid);
            for (i, &p) in f.pair.iter().enumerate() {
                if p >= 0 {
                    let sg = if f.first[i] { 1.0 } else { -1.0 };
                    for a in 0..3 {
                        area[p as usize][a] += sg * shares[i][a];
                    }
                }
            }
        }
        let mut ents: std::collections::BTreeMap<i32, Vec<i32>> = Default::default();
        for (k, p) in part.ipairs.iter().enumerate() {
            d.pairs.extend([p.nodes[0] as i32, p.nodes[1] as i32]);
            let a = area[k];
            let len = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
            // Large sliding: contacts instead of springs.
            if len > 0.0 && !self.iprops[p.iface as usize].large() {
                d.geom.extend([a[0] / len, a[1] / len, a[2] / len, len]);
                ents.entry(p.nodes[0] as i32).or_default().push(2 * k as i32);
                ents.entry(p.nodes[1] as i32).or_default().push(2 * k as i32 + 1);
            } else {
                d.geom.extend([0.0; 4]);
            }
            d.prop.extend(self.iprops[p.iface as usize].properties());
        }
        d.off.push(0);
        for (n, e) in ents {
            d.nodes.push(n);
            d.ent.extend(e);
            d.off.push(d.ent.len() as i32);
        }
        d
    }

    /// Boundary faces of the non-null zones (local zones only).
    fn boundary_faces(&self) -> Vec<crate::partition::Face> {
        let active: Vec<bool> = self.zmat.iter().map(|&m| m != 0).collect();
        let ghost: Vec<bool> = self.ghost_zmat.iter().map(|&m| m != 0).collect();
        self.part.boundary_faces(&active, &ghost)
    }

    /// Masses, external forces and fixities of the current stage (local),
    /// with the weight of the pore water at the saturation of `state`, and
    /// masses for the stiffness of the pore water too when `undrained` (and
    /// in large strain for that of the stresses of `state`).
    fn stage_data(&mut self, state: &State, undrained: bool) -> Result<StageData> {
        // Structures: links to the zones, at the mesh's coordinates (points
        // of the zones), and new nodes placed where those points are now.
        self.swap_mesh_coordinates();
        self.structs.find_links(&self.part, &self.zmat, &self.ghost_zmat, self.comm);
        self.swap_mesh_coordinates();
        if self.ref_pos.is_some() {
            self.structs.place(&self.part, self.comm);
        }
        self.structs.linked();
        let water = self.model.has_water().then_some(&state.pp[..]);
        let zs = self.large.then(|| device::stress_norms(&self.part, &state.zsig, water));
        let (mass, fext, iface) = self.loads(&state.sat, undrained, zs.as_deref());
        // Prescribed velocities with a motion run in dynamic stages only.
        let mut vfix = self.vfix.clone();
        for (n, &m) in self.vmot.iter().enumerate() {
            if m >= 0 {
                vfix[3 * n..3 * n + 3].fill(0.0);
            }
        }
        Ok(StageData {
            zmat: self.zmat.clone(),
            mat: self.mats.clone(),
            tab: self.tab.clone(),
            mass,
            fext,
            fix: self.fix.clone(),
            vfix,
            dt: 1.0,
            damping: self.model.settings.damping,
            water: self.model.has_water(),
            iface,
            links: self.structs.links.data.clone(),
            contact: device::ContactData::new(self.contacts.device_nodes()),
            large_strain: self.large,
            thermal_strain: self.model.material.iter().any(|m| m.expansion != 0.0),
        })
    }

    /// Masses (for static steps), external loads and interface springs at
    /// the grid's coordinates: see `stage_data` (zs: the zones' stress
    /// bounds in large strain). The weights keep the volumes of the mesh
    /// (mass is conserved when the grid moves).
    fn loads(&mut self, sat: &[f64], undrained: bool, zs: Option<&[f64]>) -> (Vec<f64>, Vec<f64>, InterfaceData) {
        let kw = if undrained { self.model.water_bulk() } else { 0.0 };
        let factor = MASS_FACTOR * (1.0 + self.model.settings.damping);
        let sub = &self.part;
        let nz = sub.zone_count();
        let zmat = &self.zmat;
        let zm = device::zone_mass(sub, &sub.pos, zmat, &self.mats, factor, kw, zs);
        if let (Some(p), None) = (&self.ref_pos, &self.mesh_volumes) {
            self.mesh_volumes = Some(device::zone_mass(sub, p, zmat, &self.mats, 1.0, 0.0, None));
        }
        let vols = self.mesh_volumes.as_ref().unwrap_or(&zm);
        // Per-corner external loads: gravity, then the pressure of the
        // zone's faces (in face order), so every rank forms them alike.
        let g = self.model.settings.gravity;
        let water = self.model.has_water();
        let rho_w = self.model.water_density();
        let mut zext = vec![0.0; ZF_STRIDE * nz];
        for z in 0..nz {
            let row = &self.mats[zmat[z] as usize * MAT_STRIDE..][..MAT_STRIDE];
            let corners = sub.zone_nodes(z);
            for (c, &n) in corners.iter().enumerate() {
                let mut rho = row[device::MAT_DENSITY];
                if water && zmat[z] != 0 {
                    rho += row[device::MAT_POROSITY] * sat[n as usize] * rho_w;
                }
                let vol = vols[ZF_STRIDE * z + 4 * c + 3];
                for a in 0..3 {
                    zext[ZF_STRIDE * z + 4 * c + a] = rho * vol * g[a];
                }
            }
        }
        if !self.face_pressure.is_empty() {
            for f in self.pressure_faces() {
                // Pressures with a motion act in dynamic stages only.
                if let Some(&(p, None)) = self.face_pressure.get(&f.key) {
                    let corners = self.part.zone_nodes(f.zone);
                    for (&n, na) in f.nodes.iter().zip(&f.node_area) {
                        let c = corners.iter().position(|&m| m as u32 == n).unwrap();
                        for a in 0..3 {
                            zext[ZF_STRIDE * f.zone + 4 * c + a] -= p * na[a];
                        }
                    }
                }
            }
        }
        let mut mass = self.totals(&zm);
        let fext = self.totals(&zext);
        let iface = self.interface_data();
        interface_rows(&iface, factor, &mut mass);
        self.contacts.update_areas();
        self.contacts.rows(factor, &mut mass);
        // The masses of the structures' nodes and of the grid points that
        // carry them.
        let per_link = self.structs.static_masses(factor);
        self.structs.add_at_grid(&per_link, &mut mass);
        (mass, fext, iface)
    }

    /// The boundary faces that carry a pressure, at the grid's coordinates
    /// (the faces are found again after the stage changes).
    fn pressure_faces(&mut self) -> Vec<crate::partition::Face> {
        match &mut self.pressure_faces {
            Some(faces) => {
                for f in faces.iter_mut() {
                    let pts: Vec<[f64; 3]> = f.nodes.iter().map(|&n| self.part.point(n as usize)).collect();
                    f.node_area = crate::mesh::face_node_areas(&pts, self.part.centroid(f.zone));
                }
                faces.clone()
            }
            None => {
                let faces: Vec<_> =
                    self.boundary_faces().into_iter().filter(|f| self.face_pressure.contains_key(&f.key)).collect();
                self.pressure_faces = Some(faces.clone());
                faces
            }
        }
    }

    /// Large strain: take the grid's coordinates from the device and update
    /// what depends on them: the ghost zones' corners, the masses of static
    /// steps, the pressures, the interfaces' normals and areas, and the flow
    /// data of undrained steps and consolidation. (Structural links stay:
    /// they are points of the zones.)
    fn sync_geometry(&mut self) -> Result<()> {
        let pos = self.dev.get_positions()?;
        self.set_grid(pos)?;
        self.reload()?;
        if self.undrained {
            let (mut f, dt0) = self.flow_data(FlowMode::Transient, &State::default())?;
            if let Some(dt) = self.ls.as_ref().and_then(|ls| ls.flow_dt) {
                let scale = dt / dt0;
                f.fa.iter_mut().chain(f.fb.iter_mut()).for_each(|v| *v *= scale);
            }
            self.dev.set_flow(&f)?;
        }
        Ok(())
    }

    /// Call a function of the script (none: nothing to call).
    fn call_script(&mut self, name: &str, args: impl rhai::FuncArgs) -> Result<Option<rhai::Dynamic>> {
        let Some(mut sc) = self.script.take() else {
            return Ok(None);
        };
        let r = sc.call(self, name, args);
        self.script = Some(sc);
        r.map(Some)
    }

    /// The script's `on_stage` before the mechanical steps of stage k.
    fn script_on_stage(&mut self, k: usize) -> Result<()> {
        self.halt = false;
        if self.script.as_ref().is_some_and(|s| s.has_on_stage()) {
            let name = self.model.stage[k].name.clone();
            self.call_script("on_stage", (name,))?;
        }
        Ok(())
    }

    /// The script's `on_check` after a convergence check; true when the
    /// script ended the solve.
    fn script_on_check(&mut self, ratio: f64) -> Result<bool> {
        self.last_ratio = ratio;
        if self.script.as_ref().is_some_and(|s| s.has_on_check()) {
            self.call_script("on_check", ())?;
        }
        let halted = std::mem::take(&mut self.halt);
        self.script_ended |= halted;
        Ok(halted)
    }

    /// Values of the script's history functions.
    fn script_history(&mut self) -> Result<Vec<f64>> {
        let names = self.script.as_ref().map_or(Vec::new(), |s| s.history.clone());
        let mut out = Vec::new();
        for n in names {
            let v = self.call_script(&n, ())?.unwrap();
            let x = v.as_float().or_else(|_| v.as_int().map(|i| i as f64));
            out.push(x.map_err(|t| anyhow::anyhow!("script function {n}() returned {t}, not a number"))?);
        }
        Ok(out)
    }

    pub(crate) fn script_stage(&self) -> String {
        self.model.stage[self.cur_stage].name.clone()
    }

    pub(crate) fn script_ratio(&self) -> f64 {
        self.last_ratio
    }

    pub(crate) fn script_halt(&mut self) {
        self.halt = true;
    }

    /// A value at the grid point nearest to p in the mesh (over all ranks:
    /// the lowest index on ties): displacement, velocity, position (3),
    /// temperature or pore pressure (1).
    pub(crate) fn script_point(&mut self, what: &str, p: [f64; 3]) -> Result<Vec<f64>> {
        let key = p.map(f64::to_bits);
        let node = match self.script_points.get(&key) {
            Some(&n) => n,
            None => {
                self.swap_mesh_coordinates();
                let part = &self.part;
                let mut best = (f64::INFINITY, u64::MAX, usize::MAX);
                for n in 0..part.node_count() {
                    if part.owned[n] != 0 {
                        let q = part.point(n);
                        let d = (0..3).map(|k| (q[k] - p[k]).powi(2)).sum::<f64>();
                        if (d, part.node_gid[n]) < (best.0, best.1) {
                            best = (d, part.node_gid[n], n);
                        }
                    }
                }
                self.swap_mesh_coordinates();
                let mut d = [best.0];
                self.comm.min(&mut d);
                let mut g = [if best.0 == d[0] { best.1 as f64 } else { f64::INFINITY }];
                self.comm.min(&mut g);
                anyhow::ensure!(g[0].is_finite(), "no grid point near {p:?}");
                let n = (best.0 == d[0] && best.1 as f64 == g[0]).then_some(best.2);
                self.script_points.insert(key, n);
                n
            }
        };
        let width = if matches!(what, "temperature" | "pore_pressure") { 1 } else { 3 };
        let all = match what {
            "displacement" => self.dev.get_displacement()?,
            "velocity" => self.dev.get_velocity()?,
            "position" => self.dev.get_positions()?,
            "temperature" => self.dev.get_temperature()?,
            _ => self.dev.get_pore_pressure()?,
        };
        let mut v = node.map_or(vec![0.0; width], |n| all[width * n..width * (n + 1)].to_vec());
        self.comm.sum(&mut v);
        Ok(v)
    }

    /// Local grid points in a range (of the mesh's coordinates).
    fn mesh_node_mask(&mut self, r: &crate::model::Range) -> Result<Vec<bool>> {
        self.swap_mesh_coordinates();
        let m = self.part.node_mask(&self.sel, r);
        self.swap_mesh_coordinates();
        m
    }

    /// The sum of the grid-point forces of the last step in a range (at
    /// held grid points the reactions).
    pub(crate) fn script_force(&mut self, r: &crate::model::Range) -> Result<[f64; 3]> {
        let mask = self.mesh_node_mask(r)?;
        let f = self.dev.get_forces()?;
        let mut sum = [0.0; 3];
        for (n, &on) in mask.iter().enumerate() {
            if on && self.part.owned[n] != 0 {
                for a in 0..3 {
                    sum[a] += f[4 * n + a];
                }
            }
        }
        self.comm.sum(&mut sum);
        Ok(sum)
    }

    /// The mean stress of the non-null zones in a range.
    pub(crate) fn script_stress(&mut self, r: &crate::model::Range) -> Result<[f64; 6]> {
        self.swap_mesh_coordinates();
        let masks = self.part.zone_masks(&self.sel, r);
        self.swap_mesh_coordinates();
        let (local, _) = masks?;
        let state = self.dev_get_state()?;
        let mut v = [0.0; 7];
        for (l, on) in local.into_iter().enumerate() {
            if on && self.zmat[l] != 0 {
                let s = crate::output::zone_stress(self, &state, l);
                for c in 0..6 {
                    v[c] += s[c];
                }
                v[6] += 1.0;
            }
        }
        self.comm.sum(&mut v);
        anyhow::ensure!(v[6] > 0.0, "the range holds no zones");
        Ok([0, 1, 2, 3, 4, 5].map(|c| v[c] / v[6]))
    }

    /// Make a change of the script (logged for restarts).
    pub(crate) fn script_action(&mut self, a: ScriptAction) -> Result<()> {
        self.apply_script_action(&a)?;
        self.script_log.push((self.cur_stage, a));
        Ok(())
    }

    fn apply_script_action(&mut self, a: &ScriptAction) -> Result<()> {
        let (ScriptAction::Fix { range, .. } | ScriptAction::Free { range, .. } | ScriptAction::Pressure { range, .. }) = a;
        let r: crate::model::Range = serde_json::from_value(range.clone()).context("range")?;
        let mask = self.mesh_node_mask(&r)?;
        match a {
            ScriptAction::Fix { dof, velocity: v, .. } => self.script_fix(&mask, dof_mask(dof)?, *v),
            ScriptAction::Free { dof, .. } => self.script_free(&mask, dof_mask(dof)?),
            ScriptAction::Pressure { value, .. } => self.script_pressure(&mask, *value),
        }
    }

    /// Fix components of the grid points of a mask at a velocity (from now
    /// on, as a stage's `fix`).
    fn script_fix(&mut self, mask: &[bool], bits: i32, v: [f64; 3]) -> Result<()> {
        let mut data = self.ls.as_mut().and_then(|ls| ls.data.as_mut());
        for (n, &on) in mask.iter().enumerate() {
            if !on {
                continue;
            }
            self.fix[n] |= bits;
            self.vmot[n] = -1;
            for (a, &va) in v.iter().enumerate() {
                if bits & (1 << a) != 0 {
                    self.vfix[3 * n + a] = va;
                    if let Some(d) = data.as_mut() {
                        d.vfix[3 * n + a] = va;
                    }
                }
            }
            if let Some(d) = data.as_mut() {
                d.fix[n] |= bits;
            }
        }
        if let Some(d) = self.ls.as_ref().and_then(|ls| ls.data.as_ref()) {
            self.dev.set_stage(d)?;
        }
        // In dynamic stages the velocities no longer follow motions.
        if let Some(dd) = self.ls.as_mut().and_then(|ls| ls.dynamic.as_mut()) {
            for (n, &on) in mask.iter().enumerate() {
                if on {
                    dd.vmot[n] = -1;
                }
            }
            self.dev.set_dynamic(Some(dd))?;
        }
        Ok(())
    }

    /// Release components of the grid points of a mask.
    fn script_free(&mut self, mask: &[bool], bits: i32) -> Result<()> {
        let mut data = self.ls.as_mut().and_then(|ls| ls.data.as_mut());
        for (n, &on) in mask.iter().enumerate() {
            if on {
                self.fix[n] &= !bits;
                if let Some(d) = data.as_mut() {
                    d.fix[n] &= !bits;
                }
            }
        }
        if let Some(d) = self.ls.as_ref().and_then(|ls| ls.data.as_ref()) {
            self.dev.set_stage(d)?;
        }
        Ok(())
    }

    /// Set the pressure on the boundary faces of a mask's grid points (as a
    /// stage's `pressure`).
    fn script_pressure(&mut self, mask: &[bool], value: f64) -> Result<()> {
        for f in self.boundary_faces() {
            if f.nodes.iter().all(|&n| mask[n as usize]) {
                self.face_pressure.insert(f.key, (value, None));
            }
        }
        self.pressure_faces = None;
        self.reload()
    }

    /// The script's part of a checkpoint (empty without a script).
    fn script_record(&self) -> Result<String> {
        let Some(sc) = &self.script else {
            return Ok(String::new());
        };
        let rec = ScriptRecord { actions: self.script_log.clone(), variables: sc.variables() };
        Ok(serde_json::to_string(&rec)?)
    }

    /// Restore the script's variables and changes from a checkpoint's part
    /// (the changes are made again by `replay_script`).
    fn restore_script(&mut self, text: &str) -> Result<()> {
        let Some(sc) = &mut self.script else {
            return Ok(());
        };
        if text.is_empty() {
            return Ok(());
        }
        let rec: ScriptRecord = serde_json::from_str(text).context("the script's part of the checkpoint")?;
        sc.set_variables(&rec.variables);
        self.script_log = rec.actions;
        Ok(())
    }

    /// Make the script's changes of stage k again (restart).
    fn replay_script(&mut self, k: usize) -> Result<()> {
        let log = std::mem::take(&mut self.script_log);
        for (_, a) in log.iter().filter(|(s, _)| *s == k) {
            self.apply_script_action(a)?;
        }
        self.script_log = log;
        Ok(())
    }

    /// Swap the grid's coordinates with the mesh's (nothing to do while the
    /// grid has not moved).
    fn swap_mesh_coordinates(&mut self) {
        if let Some(r) = &mut self.ref_pos {
            std::mem::swap(&mut self.part.pos, r);
            std::mem::swap(&mut self.part.ghost_centroid, &mut self.ref_ghost.0);
            std::mem::swap(&mut self.part.ghost_pos, &mut self.ref_ghost.1);
        }
    }

    /// Set the grid's coordinates (on every rank at once: the ghost zones'
    /// corners come from their ranks).
    fn set_grid(&mut self, pos: Vec<f64>) -> Result<()> {
        if self.ref_pos.is_none() {
            self.ref_pos = Some(self.part.pos.clone());
            self.ref_ghost = (self.part.ghost_centroid.clone(), self.part.ghost_pos.clone());
        }
        self.part.pos = pos;
        if self.xranks.is_empty() {
            return Ok(());
        }
        if self.ghost_plan.is_none() {
            self.ghost_plan = Some(self.make_ghost_plan()?);
        }
        let plan = self.ghost_plan.as_ref().unwrap();
        let part = &mut self.part;
        let mut send = Vec::with_capacity(*plan.send_off.last().unwrap());
        for &z in &plan.send {
            for &n in &part.znodes[8 * z..8 * z + 8] {
                send.extend_from_slice(&part.pos[3 * n as usize..3 * n as usize + 3]);
            }
        }
        let mut recv = vec![0.0; *plan.recv_off.last().unwrap()];
        self.comm.exchange(&self.xranks, &plan.send_off, &send, &plan.recv_off, &mut recv);
        for (i, &g) in plan.recv.iter().enumerate() {
            let nc = part.ghost_type[g].node_count();
            let mut c = [0.0; 3];
            for k in 0..8 {
                let p = [recv[24 * i + 3 * k], recv[24 * i + 3 * k + 1], recv[24 * i + 3 * k + 2]];
                part.ghost_pos[g][k] = p;
                if k < nc {
                    for a in 0..3 {
                        c[a] += p[a];
                    }
                }
            }
            part.ghost_centroid[g] = c.map(|v| v / nc as f64);
        }
        Ok(())
    }

    /// The ghost-coordinate exchange: a neighbor holds as ghosts the local
    /// zones at the grid points shared with it. Checked against the
    /// neighbors' ghost zones.
    fn make_ghost_plan(&mut self) -> Result<GhostPlan> {
        let part = &self.part;
        let mut mark = vec![usize::MAX; part.node_count()];
        let mut plan = GhostPlan {
            send: Vec::new(),
            send_off: vec![0],
            recv: Vec::new(),
            recv_off: vec![0],
        };
        let (mut sgid, mut soff, mut roff) = (Vec::new(), vec![0], vec![0]);
        for (i, nb) in part.neighbors.iter().enumerate() {
            for &n in &nb.nodes {
                mark[n as usize] = i;
            }
            for z in 0..part.zone_count() {
                if part.zone_nodes(z).iter().any(|&n| mark[n as usize] == i) {
                    plan.send.push(z);
                    sgid.push(part.zone_gid[z] as f64);
                }
            }
            plan.send_off.push(24 * plan.send.len());
            soff.push(plan.send.len());
            plan.recv.extend((0..part.ghost_gid.len()).filter(|&g| part.ghost_rank[g] as usize == nb.rank));
            plan.recv_off.push(24 * plan.recv.len());
            roff.push(plan.recv.len());
        }
        anyhow::ensure!(
            plan.recv.len() == part.ghost_gid.len(),
            "rank {}: ghost zones of ranks that share no grid point",
            part.rank
        );
        let counts: Vec<f64> = soff.windows(2).map(|w| (w[1] - w[0]) as f64).collect();
        let mut theirs = vec![0.0; counts.len()];
        let one: Vec<usize> = (0..=counts.len()).collect();
        self.comm.exchange(&self.xranks, &one, &counts, &one, &mut theirs);
        let same = theirs.iter().zip(roff.windows(2)).all(|(&t, w)| t as usize == w[1] - w[0]);
        let mut bad = [if same { 0.0 } else { 1.0 }];
        self.comm.sum(&mut bad);
        anyhow::ensure!(bad[0] == 0.0, "the ranks disagree on their ghost zones");
        let mut gids = vec![0.0; plan.recv.len()];
        self.comm.exchange(&self.xranks, &soff, &sgid, &roff, &mut gids);
        bad[0] = plan.recv.iter().zip(&gids).any(|(&g, &id)| part.ghost_gid[g] as f64 != id) as u8 as f64;
        self.comm.sum(&mut bad);
        anyhow::ensure!(bad[0] == 0.0, "the ranks disagree on their ghost zones");
        Ok(plan)
    }

    /// Totals at grid points of per-corner values (3 per corner in the
    /// zone-force layout), in global zone order (see `Assembly`).
    fn totals(&mut self, corner: &[f64]) -> Vec<f64> {
        if !self.xranks.is_empty() {
            self.asm.pack(corner, &mut self.sendbuf);
            self.comm.exchange(
                &self.xranks,
                &self.send_off,
                &self.sendbuf,
                &self.recv_off,
                &mut self.recvbuf,
            );
        }
        self.asm.assemble(&self.part, corner, 3, &self.recvbuf)
    }

    /// Flow data: local time steps for the steady state, or the largest
    /// stable time step of the whole model for transient flow.
    fn flow_data(&mut self, mode: FlowMode, state: &State) -> Result<(FlowData, f64)> {
        let steady = mode == FlowMode::Steady;
        let sub = &self.part;
        let (nz, nn) = (sub.zone_count(), sub.node_count());
        let w = self.model.settings.gravity.map(|g| self.model.water_density() * g);
        let mut zq = vec![0.0; ZF_STRIDE * nz];
        if nz > 0 {
            unsafe {
                device::ffi::vt_zone_fluid(
                    0,
                    nz as i32,
                    sub.ztype.as_ptr(),
                    sub.znodes.as_ptr(),
                    self.zmat.as_ptr(),
                    self.mats.as_ptr(),
                    sub.pos.as_ptr(),
                    w[0],
                    w[1],
                    w[2],
                    zq.as_mut_ptr(),
                );
            }
        }
        let tot = self.totals(&zq);
        let (fa, fb, dt) = if steady {
            // Local pseudo time steps: the pore pressure of a saturated grid
            // point moves by its net inflow over its conductance (Jacobi),
            // and the saturation of an unsaturated one by its net inflow over
            // its pore volume times a modulus scale. That scale is twice the
            // pressure the weight of the water drives across the grid
            // point's zones (or, without gravity, the largest pore pressure):
            // the most that keeps drainage of a grid point stable.
            let pmax = state.pp.iter().fold(1.0f64, |a, p| a.max(p.abs()));
            let mut v = [-pmax];
            self.comm.min(&mut v);
            let pscale = -v[0];
            let (mut fa, mut fb) = (vec![0.0; nn], vec![0.0; nn]);
            for n in 0..nn {
                let (r, pv, gw) = (tot[3 * n], tot[3 * n + 1], tot[3 * n + 2]);
                if r > 0.0 && pv > 0.0 {
                    let modulus = if gw > 0.0 { 2.0 * gw / r } else { pscale };
                    fa[n] = 1.0 / r;
                    fb[n] = 1.0 / (r * modulus);
                }
            }
            (fa, fb, 1.0)
        } else {
            // Transient: the storage of the pores at the water's bulk
            // modulus, and the largest stable time step of the model. (In
            // consolidation the skeleton's storage adds to it for smooth
            // pore pressures, but not for pore pressures alternating between
            // neighboring grid points, which leave the zones' mean pore
            // pressures unchanged; only the flow damps those.)
            let modulus = self.model.water_bulk();
            let mut dt = f64::INFINITY;
            for n in 0..nn {
                let (r, pv) = (tot[3 * n], tot[3 * n + 1]);
                if r > 0.0 && pv > 0.0 && self.pfix[n] != device::PF_FIXED {
                    dt = dt.min(pv / modulus / r);
                }
            }
            let mut v = [dt];
            self.comm.min(&mut v);
            let dt = v[0];
            let (mut fa, mut fb) = (vec![0.0; nn], vec![0.0; nn]);
            for n in 0..nn {
                let (r, pv) = (tot[3 * n], tot[3 * n + 1]);
                if r > 0.0 && pv > 0.0 {
                    fa[n] = dt * modulus / pv;
                    fb[n] = dt / pv;
                }
            }
            (fa, fb, dt)
        };
        // Undrained: the pore pressure rises by the expelled volume over the
        // storage of the pores.
        let kw = self.model.water_bulk();
        let (ua, ub) = (0..nn)
            .map(|n| {
                let pv = tot[3 * n + 1];
                if pv > 0.0 { (kw / pv, 1.0 / pv) } else { (0.0, 0.0) }
            })
            .unzip();
        // Wells and recharge (the faces' shares by area, summed over ranks).
        let mut qsrc = Vec::new();
        // (Decided on all ranks alike: the totals exchange.)
        let local = self.well_rate.iter().any(|&q| q != 0.0) || !self.face_recharge.is_empty();
        if self.global_count(local as usize) > 0.0 {
            let mut zr = vec![0.0; ZF_STRIDE * nz];
            for f in self.boundary_faces() {
                let Some(&r) = self.face_recharge.get(&f.key) else { continue };
                let corners = self.part.zone_nodes(f.zone);
                for (&n, na) in f.nodes.iter().zip(&f.node_area) {
                    let c = corners.iter().position(|&m| m as u32 == n).unwrap();
                    zr[ZF_STRIDE * f.zone + 4 * c] += r * (na[0] * na[0] + na[1] * na[1] + na[2] * na[2]).sqrt();
                }
            }
            let tr = self.totals(&zr);
            qsrc = (0..nn).map(|n| tr[3 * n] + self.well_rate[n]).collect();
        }
        let local: f64 = (0..nn).filter(|&n| self.part.owned[n] != 0).map(|n| tot[3 * n + 2]).sum();
        let mut v = [local];
        self.comm.sum(&mut v);
        let scale = v[0];
        let mut ret = Vec::new();
        let curves = self.node_retention();
        if curves.iter().any(|c| c.is_some()) {
            ret = vec![0.0; 4 * nn];
            for (n, c) in curves.iter().enumerate() {
                if let Some((r, floor)) = c {
                    ret[4 * n..4 * n + 4].copy_from_slice(&[r.alpha, r.n, r.residual, *floor]);
                }
            }
        }
        let data = FlowData {
            pfix: self.pfix.clone(),
            fa,
            fb,
            ua,
            ub,
            w,
            qsrc,
            ret,
            steady,
            scale,
        };
        Ok((data, dt))
    }

    /// The retention curve of each local grid point and its smallest
    /// effective saturation: that of the first material (in the model's
    /// order) with one among the zones around it, local or ghost, so that
    /// every rank holding the grid point gives it the same.
    fn node_retention(&self) -> Vec<Option<(crate::model::Retention, f64)>> {
        let sub = &self.part;
        let nn = sub.node_count();
        let has = |m: i32| m > 0 && self.model.material[m as usize - 1].retention.is_some();
        let mut first = vec![i32::MAX; nn];
        for l in 0..sub.zone_count() {
            if has(self.zmat[l]) {
                for &n in sub.zone_nodes(l) {
                    first[n as usize] = first[n as usize].min(self.zmat[l]);
                }
            }
        }
        for (g, nodes) in sub.ghost_nodes.iter().enumerate() {
            if has(self.ghost_zmat[g]) {
                for gid in &nodes[..sub.ghost_type[g].node_count()] {
                    if let Ok(n) = sub.node_gid.binary_search(gid) {
                        first[n] = first[n].min(self.ghost_zmat[g]);
                    }
                }
            }
        }
        let kw = self.model.water_bulk();
        let curves: Vec<Option<(crate::model::Retention, f64)>> =
            self.model.material.iter().map(|m| m.retention.map(|r| (r, retention_floor(&r, kw)))).collect();
        first.into_iter().map(|m| if m == i32::MAX { None } else { curves[m as usize - 1] }).collect()
    }

    /// Heat conduction data: local pseudo time steps for the steady state,
    /// or the largest stable time step of the whole model for transient
    /// conduction (returned; 1 in steady state), with the pore water's
    /// thermal pressurization when `undrained`.
    fn thermal_data(&mut self, steady: bool, undrained: bool) -> Result<(ThermalData, f64)> {
        let sub = &self.part;
        let (nz, nn) = (sub.zone_count(), sub.node_count());
        let zh = device::zone_heat_capacity(sub, &sub.pos, &self.zmat, &self.mats);
        // Applied heat per corner: sources (power per unit volume times the
        // corner's volume) and fluxes, then convection coefficient times
        // area and that times the ambient temperature.
        let mut zq = vec![0.0; ZF_STRIDE * nz];
        for z in 0..nz {
            if self.zsource[z] != 0.0 && self.zmat[z] != 0 {
                for c in 0..8 {
                    zq[ZF_STRIDE * z + 4 * c] = self.zsource[z] * zh[ZF_STRIDE * z + 4 * c + 2];
                }
            }
        }
        if !self.face_flux.is_empty() || !self.face_conv.is_empty() {
            for f in self.boundary_faces() {
                let (flux, conv) = (self.face_flux.get(&f.key), self.face_conv.get(&f.key));
                if flux.is_none() && conv.is_none() {
                    continue;
                }
                let corners = self.part.zone_nodes(f.zone);
                for (&n, na) in f.nodes.iter().zip(&f.node_area) {
                    let c = corners.iter().position(|&m| m as u32 == n).unwrap();
                    let a = (na[0] * na[0] + na[1] * na[1] + na[2] * na[2]).sqrt();
                    let o = ZF_STRIDE * f.zone + 4 * c;
                    if let Some(q) = flux {
                        zq[o] += q * a;
                    }
                    if let Some(&(h, t)) = conv {
                        zq[o + 1] += h * a;
                        zq[o + 2] += h * a * t;
                    }
                }
            }
        }
        let th = self.totals(&zh);
        let tq = self.totals(&zq);
        let row = |n: usize| th[3 * n] + tq[3 * n + 1];
        let dt = if steady {
            1.0
        } else {
            let mut dt = f64::INFINITY;
            for n in 0..nn {
                if self.tfix[n] == 0 && th[3 * n + 1] > 0.0 && row(n) > 0.0 {
                    dt = dt.min(th[3 * n + 1] / row(n));
                }
            }
            let mut v = [dt];
            self.comm.min(&mut v);
            v[0]
        };
        let ta = (0..nn)
            .map(|n| match (steady, row(n) > 0.0, th[3 * n + 1] > 0.0) {
                (true, true, _) => 1.0 / row(n),
                (false, true, true) => dt / th[3 * n + 1],
                _ => 0.0,
            })
            .collect();
        let hconv: Vec<f64> = (0..nn).map(|n| tq[3 * n + 1]).collect();
        let tinf = (0..nn).map(|n| if hconv[n] > 0.0 { tq[3 * n + 2] / hconv[n] } else { 0.0 }).collect();
        // Thermal pressurization: per unit temperature change, the water
        // expands by its coefficient and the grains by three times their
        // linear one, n beta_w + (1 - n) 3 alpha_s per unit volume.
        let mut tw = Vec::new();
        if undrained && self.thermal_pressurization() {
            let bw = self.model.water.as_ref().map_or(0.0, |w| w.expansion);
            let mut zw = vec![0.0; ZF_STRIDE * nz];
            for z in 0..nz {
                if self.zmat[z] == 0 {
                    continue;
                }
                let row = &self.mats[self.zmat[z] as usize * MAT_STRIDE..][..MAT_STRIDE];
                let (n, a) = (row[device::MAT_POROSITY], row[device::MAT_EXPANSION]);
                for c in 0..8 {
                    zw[ZF_STRIDE * z + 4 * c] = (n * bw + (1.0 - n) * 3.0 * a) * zh[ZF_STRIDE * z + 4 * c + 2];
                }
            }
            let t = self.totals(&zw);
            tw = (0..nn).map(|n| t[3 * n]).collect();
        }
        let data = ThermalData {
            ta,
            qext: (0..nn).map(|n| tq[3 * n]).collect(),
            hconv,
            tinf,
            tfix: self.tfix.clone(),
            tw,
        };
        Ok((data, dt))
    }

    /// Heat conduction changes the pore pressures: a model with pore water
    /// and thermal expansion of the water or of a material.
    fn thermal_pressurization(&self) -> bool {
        self.model.has_water()
            && (self.model.water.as_ref().is_some_and(|w| w.expansion != 0.0)
                || self.model.material.iter().any(|m| m.expansion != 0.0))
    }

    fn heat_step(&mut self) -> Result<()> {
        self.dev.compute_heat()?;
        if !self.xranks.is_empty() {
            self.dev.pack(&mut self.sendbuf)?;
            self.comm.exchange(&self.xranks, &self.send_off, &self.sendbuf, &self.recv_off, &mut self.recvbuf);
            self.dev.combine(&self.recvbuf)?;
        }
        self.dev.update_temperatures()
    }

    /// Heat conduction of stage k (the device holds the stage's state),
    /// continuing after `done` steps: to a steady state, or transient for
    /// the given time at the stable time step.
    fn solve_thermal(
        &mut self,
        k: usize,
        t: &crate::model::ThermalSpec,
        done: usize,
        hist_interval: usize,
        hist: &mut Option<std::fs::File>,
    ) -> Result<Thermal> {
        let name = self.model.stage[k].name.clone();
        let steady = t.time.is_none();
        let (mut data, mut dt) = self.thermal_data(steady, self.model.stage[k].undrained)?;
        if !data.tw.is_empty() {
            // The undrained response of the pores (the state is unused for
            // transient flow data).
            let (f, _) = self.flow_data(FlowMode::Transient, &State::default())?;
            self.dev.set_flow(&f)?;
        }
        let conducting = data.ta.iter().filter(|&&a| a > 0.0).count();
        if !dt.is_finite() || dt <= 0.0 || self.global_count(conducting) == 0.0 {
            bail!("stage \"{name}\": no grid point conducts heat");
        }
        let limit = match t.time {
            Some(time) => {
                // Whole steps that end at the time.
                let n = (time / dt).ceil().max(1.0);
                let scale = time / n / dt;
                data.ta.iter_mut().for_each(|v| *v *= scale);
                dt = time / n;
                n as usize
            }
            None => t.max_steps,
        };
        self.dev.set_thermal(&data)?;
        let check = self.model.settings.check_interval;
        let root = self.comm.rank() == 0;
        let t0 = Instant::now();
        let mut last_print = Instant::now();
        let (mut steps, mut ratio, mut stopped) = (done, f64::INFINITY, false);
        let mut last_hist = steps;
        while steps < limit {
            let n = check.min(limit - steps);
            for _ in 0..n {
                self.heat_step()?;
            }
            steps += n;
            if !steady {
                self.time += dt * n as f64;
            }
            ratio = self.sums_ratio(false)?;
            if !ratio.is_finite() {
                bail!("stage \"{name}\": the heat conduction became unstable");
            }
            if !steady && hist_interval > 0 && (steps - last_hist >= hist_interval || steps == limit) {
                last_hist = steps;
                self.write_history(k, ratio, hist)?;
            }
            let p = Progress {
                stage: k,
                stage_name: name.clone(),
                step: self.step,
                stage_step: steps,
                ratio,
                steps_per_second: (steps - done) as f64 / t0.elapsed().as_secs_f64().max(1e-9),
                factor: None,
                flow: true,
            };
            if let Some(cb) = self.on_progress.as_mut() {
                cb(&p);
            }
            if root && !self.opts.quiet && last_print.elapsed().as_secs_f64() > 5.0 {
                last_print = Instant::now();
                println!("  stage {} thermal step {} ratio {:.3e} ({:.0} steps/s)", k + 1, steps, ratio, p.steps_per_second);
            }
            if steady && ratio <= t.ratio {
                break;
            }
            if self.stop_requested() {
                stopped = true;
                break;
            }
        }
        Ok(Thermal {
            steady,
            steps,
            ratio,
            time: if steady { 0.0 } else { dt * steps as f64 },
            time_step: if steady { 0.0 } else { dt },
            converged: !stopped && (!steady || ratio <= t.ratio),
            stopped,
        })
    }

    fn flow_step(&mut self) -> Result<()> {
        self.dev.compute_flow()?;
        if !self.xranks.is_empty() {
            self.dev.pack(&mut self.sendbuf)?;
            self.comm.exchange(
                &self.xranks,
                &self.send_off,
                &self.sendbuf,
                &self.recv_off,
                &mut self.recvbuf,
            );
            self.dev.combine(&self.recvbuf)?;
        }
        self.dev.update_pressures(false)?;
        Ok(())
    }

    /// Dynamic data of stage k on top of the static stage data `data`
    /// (whose state the device holds, at rest): real masses, the time step,
    /// quiet boundaries holding the static reactions of the grid points they
    /// free, and the loads that follow motions. Returns the stable time step
    /// and those reactions (3 per grid point).
    fn dynamic_data(
        &mut self,
        k: usize,
        d: &crate::model::DynamicSpec,
        data: &mut StageData,
        sat: &[f64],
    ) -> Result<(DynamicData, f64, Vec<f64>)> {
        let spec = self.model.stage[k].clone();
        let sub = &self.part;
        let (nz, nn) = (sub.zone_count(), sub.node_count());
        let water = self.model.has_water();
        let rho_w = self.model.water_density();
        // Undrained: the pore water stiffens the zones by Kw / n.
        let kw = if spec.undrained && water { self.model.water_bulk() } else { 0.0 };
        // Density at each zone corner (as for the weights).
        let mut crho = vec![0.0; 8 * nz];
        for z in 0..nz {
            let row = &self.mats[data.zmat[z] as usize * MAT_STRIDE..][..MAT_STRIDE];
            for (c, &n) in sub.zone_nodes(z).iter().enumerate() {
                let mut rho = row[device::MAT_DENSITY];
                if water && data.zmat[z] != 0 {
                    rho += row[device::MAT_POROSITY] * sat[n as usize] * rho_w;
                }
                crho[8 * z + c] = rho;
            }
        }
        // Stiffness row sums, and lumped masses of the same density as the
        // weights (and of the mesh's volumes).
        let zs = if self.large { Some(self.dev.stress_norms()?) } else { None };
        let sub = &self.part;
        let zr = device::zone_mass(sub, &sub.pos, &data.zmat, &self.mats, 1.0, kw, zs.as_deref());
        let zv = self.ref_pos.as_ref().map(|p| device::zone_mass(sub, p, &data.zmat, &self.mats, 1.0, 0.0, None));
        let vols = zv.as_ref().unwrap_or(&zr);
        let mut zm = vec![0.0; ZF_STRIDE * nz];
        for z in 0..nz {
            for c in 0..sub.zone_nodes(z).len() {
                let m = crho[8 * z + c] * vols[ZF_STRIDE * z + 4 * c + 3];
                zm[ZF_STRIDE * z + 4 * c..ZF_STRIDE * z + 4 * c + 3].fill(m);
            }
        }
        let mut rows = self.totals(&zr);
        interface_rows(&data.iface, 1.0, &mut rows);
        self.contacts.rows(1.0, &mut rows);
        let mut mass = self.totals(&zm);
        // Structures: real masses; those linked rigidly move with the grid.
        let (lm, lr, sw2) = self.structs.dynamic_masses();
        self.structs.add_at_grid(&lm, &mut mass);
        self.structs.add_at_grid(&lr, &mut rows);
        let mut w2 = sw2;
        for i in 0..3 * nn {
            if mass[i] > 0.0 {
                w2 = w2.max(rows[i] / mass[i]);
            }
        }
        let mut v = [-w2];
        self.comm.min(&mut v);
        let wmax = (-v[0]).sqrt();
        let (ra, beta) = d.rayleigh.map_or((0.0, 0.0), |r| {
            let w = 2.0 * std::f64::consts::PI * r.frequency;
            (r.fraction * w, r.fraction / w)
        });
        // Central differences with stiffness-proportional damping.
        let xi = beta * wmax / 2.0;
        let stable = 2.0 / wmax * ((1.0 + xi * xi).sqrt() - xi);
        let dt = match d.time_step {
            Some(t) => {
                anyhow::ensure!(
                    t <= stable,
                    "stage \"{}\": time_step {t:e} s exceeds the stable time step {stable:e} s",
                    spec.name
                );
                t
            }
            None => 0.9 * stable,
        };
        // Free field: the sides' faces (all grid points in a range), and the
        // levels of the column: the elevations of their grid points over all
        // ranks, at least the thickness apart that is stable at this time
        // step. Grid points at the lowest level also belong to the base, and
        // keep its fixities.
        let any_boundary = !spec.quiet.is_empty() || !spec.free_field.is_empty();
        let faces = if any_boundary { self.boundary_faces() } else { Vec::new() };
        let mut ff_masks = Vec::new();
        for f in &spec.free_field {
            self.swap_mesh_coordinates();
            let mask = self.part.node_mask(&self.sel, &f.range);
            self.swap_mesh_coordinates();
            ff_masks.push(mask?);
        }
        let ff_face: Vec<bool> =
            faces.iter().map(|f| ff_masks.iter().any(|m| f.nodes.iter().all(|&n| m[n as usize]))).collect();
        let tol = {
            let (lo, hi) = self.part.bounds;
            1e-9 * (0..3).map(|a| hi[a] - lo[a]).fold(1.0, f64::max)
        };
        let mut levels = Vec::new();
        if !spec.free_field.is_empty() {
            let mut zs: Vec<f64> = faces
                .iter()
                .zip(&ff_face)
                .filter(|p| *p.1)
                .flat_map(|(f, _)| f.nodes.iter().map(|&n| self.part.pos[3 * n as usize + 2]))
                .collect();
            zs.sort_by(f64::total_cmp);
            let (mut i, mut last) = (0, f64::NEG_INFINITY);
            loop {
                while i < zs.len() && zs[i] <= last + tol {
                    i += 1;
                }
                let mut v = [zs.get(i).copied().unwrap_or(f64::INFINITY)];
                self.comm.min(&mut v);
                if !v[0].is_finite() {
                    break;
                }
                levels.push(v[0]);
                last = v[0];
            }
            // The fastest compression wave of the sides' zones, and the
            // thinnest column zone stable at the time step (with
            // stiffness-proportional damping).
            let mut cmax = 0.0f64;
            for (f, _) in faces.iter().zip(&ff_face).filter(|p| *p.1) {
                let row = &self.mats[data.zmat[f.zone] as usize * MAT_STRIDE..][..MAT_STRIDE];
                let wn = if kw > 0.0 && water { kw / row[device::MAT_POROSITY] } else { 0.0 };
                let m = row[device::MAT_BULK] + 4.0 * row[device::MAT_SHEAR] / 3.0 + wn;
                cmax = cmax.max((m / row[device::MAT_DENSITY]).sqrt());
            }
            let mut v = [-cmax];
            self.comm.min(&mut v);
            let gmin = 1.01 * -v[0] * (dt * dt + 2.0 * beta * dt).sqrt();
            let top = levels.last().copied();
            let mut kept: Vec<f64> = Vec::new();
            for &z in &levels {
                if kept.last().is_none_or(|&l| z - l >= gmin) {
                    kept.push(z);
                }
            }
            if let (Some(t), Some(&l)) = (top, kept.last()) {
                if l != t {
                    if kept.len() > 1 {
                        kept.pop();
                    }
                    kept.push(t);
                }
            }
            anyhow::ensure!(
                kept.len() >= 2 && kept[1] - kept[0] >= gmin,
                "stage \"{}\": the free-field sides need a height of at least {gmin:e} m",
                spec.name
            );
            levels = kept;
        }
        let z0 = levels.first().copied().unwrap_or(f64::NEG_INFINITY);
        // Quiet boundaries (and the dashpots of the free field): the
        // dashpot matrices of the grid points, each face's share a with
        // normal n adding normal impedance a n n^T and shear impedance
        // a (I - n n^T), apart for the quiet faces and the free field's.
        let ff = !spec.free_field.is_empty();
        let mut qd = vec![0.0; 6 * nn];
        let mut qin = vec![0.0; 3 * nn];
        let mut qmot = vec![-1; nn];
        let mut quiet_node = vec![false; nn];
        // (The input velocities, for the free-field column's base.)
        let mut qvel = Vec::new();
        let (mut ffa, mut ffd) = if ff { (vec![0.0; 3 * nn], vec![0.0; 6 * nn]) } else { (vec![0.0; 3], vec![0.0; 6]) };
        let mut on_quiet = vec![false; nn];
        // The components each grid point's quiet boundaries free.
        let mut qfree = vec![0i32; nn];
        if any_boundary {
            // Per zone corner: diagonal and off-diagonal dashpot entries of
            // the quiet faces, and of the free field's with its area vectors.
            let zero = || vec![0.0; ZF_STRIDE * nz];
            let (mut q1, mut q2, mut f1, mut f2, mut fa) = (zero(), zero(), zero(), zero(), zero());
            let mut masks = Vec::new();
            for q in &spec.quiet {
                self.swap_mesh_coordinates();
                let mask = self.part.node_mask(&self.sel, &q.range);
                self.swap_mesh_coordinates();
                let mask = mask?;
                let motion = q.motion.as_ref().and_then(|m| self.model.motion_index(m)).map_or(-1, |i| i as i32);
                let free = crate::model::dof_mask(&q.dof)?;
                for (n, &on) in mask.iter().enumerate() {
                    if on {
                        qfree[n] |= free;
                    }
                    if let (true, Some(v)) = (on, q.velocity) {
                        qin[3 * n..3 * n + 3].copy_from_slice(&v);
                        qmot[n] = motion;
                    }
                }
                masks.push((mask, false));
            }
            for (m, f) in ff_masks.iter().zip(&spec.free_field) {
                let free = crate::model::dof_mask(&f.dof)?;
                for (n, &on) in m.iter().enumerate() {
                    if on && self.part.pos[3 * n + 2] > z0 + tol {
                        qfree[n] |= free;
                    }
                }
                masks.push((m.clone(), true));
            }
            for (mask, is_ff) in &masks {
                let (d1, d2) = if *is_ff { (&mut f1, &mut f2) } else { (&mut q1, &mut q2) };
                for f in &faces {
                    if !f.nodes.iter().all(|&n| mask[n as usize]) {
                        continue;
                    }
                    let row = &self.mats[data.zmat[f.zone] as usize * MAT_STRIDE..][..MAT_STRIDE];
                    let (kb, g) = (row[device::MAT_BULK], row[device::MAT_SHEAR]);
                    let corners = self.part.zone_nodes(f.zone);
                    for (&n, na) in f.nodes.iter().zip(&f.node_area) {
                        let c = corners.iter().position(|&m| m as u32 == n).unwrap();
                        let a = (na[0] * na[0] + na[1] * na[1] + na[2] * na[2]).sqrt();
                        if a == 0.0 {
                            continue;
                        }
                        let rho = crho[8 * f.zone + c];
                        // Saturated pores carry the undrained bulk modulus.
                        let kb = if kw > 0.0 && water && data.zmat[f.zone] != 0 && sat[n as usize] >= 1.0 {
                            kb + kw / row[device::MAT_POROSITY]
                        } else {
                            kb
                        };
                        let (zp, zs) = ((rho * (kb + 4.0 * g / 3.0)).sqrt(), (rho * g).sqrt());
                        let k = (zp - zs) / a;
                        let o = ZF_STRIDE * f.zone + 4 * c;
                        for x in 0..3 {
                            d1[o + x] += zs * a + k * na[x] * na[x];
                            d2[o + x] += k * na[x] * na[(x + 1) % 3];
                        }
                        if *is_ff {
                            for x in 0..3 {
                                fa[o + x] += na[x];
                            }
                        }
                    }
                }
            }
            let (t1, t2) = (self.totals(&q1), self.totals(&q2));
            let mut dq = vec![0.0; 6 * nn];
            for n in 0..nn {
                dq[6 * n..6 * n + 3].copy_from_slice(&t1[3 * n..3 * n + 3]);
                dq[6 * n + 3..6 * n + 6].copy_from_slice(&t2[3 * n..3 * n + 3]);
            }
            if ff {
                ffa = self.totals(&fa);
                let (t1, t2) = (self.totals(&f1), self.totals(&f2));
                for n in 0..nn {
                    ffd[6 * n..6 * n + 3].copy_from_slice(&t1[3 * n..3 * n + 3]);
                    ffd[6 * n + 3..6 * n + 6].copy_from_slice(&t2[3 * n..3 * n + 3]);
                }
            }
            if ff {
                qvel = qin.clone();
            }
            for n in 0..nn {
                let d = &dq[6 * n..6 * n + 6];
                on_quiet[n] = d[0] + d[1] + d[2] > 0.0;
                // The input enters as twice the quiet dashpots times its
                // velocity.
                let mut f = [0.0; 3];
                device::sym_mul(d, &qin[3 * n..3 * n + 3], &mut f);
                for x in 0..3 {
                    qin[3 * n + x] = 2.0 * f[x];
                }
                for c in 0..6 {
                    qd[6 * n + c] = d[c] + if ff { ffd[6 * n + c] } else { 0.0 };
                }
                quiet_node[n] = qd[6 * n] + qd[6 * n + 1] + qd[6 * n + 2] > 0.0;
            }
        }
        // Pressures that follow a motion, and the motion of each grid point
        // (from the count, sum and sum of squares of motion + 1 over the
        // faces at it, so every rank agrees and different motions show).
        let mut fdyn = vec![0.0; 3 * nn];
        let mut fmot = vec![-1; nn];
        // (Decided over all ranks: the totals exchange with neighbors.)
        let moving = self.face_pressure.values().filter(|p| p.1.is_some()).count();
        if self.global_count(moving) > 0.0 {
            let (mut zf, mut zc) = (vec![0.0; ZF_STRIDE * nz], vec![0.0; ZF_STRIDE * nz]);
            for f in self.boundary_faces() {
                if let Some(&(p, Some(m))) = self.face_pressure.get(&f.key) {
                    let corners = self.part.zone_nodes(f.zone);
                    for (&n, na) in f.nodes.iter().zip(&f.node_area) {
                        let c = corners.iter().position(|&x| x as u32 == n).unwrap();
                        let o = ZF_STRIDE * f.zone + 4 * c;
                        for x in 0..3 {
                            zf[o + x] -= p * na[x];
                        }
                        let id = (m + 1) as f64;
                        zc[o] += 1.0;
                        zc[o + 1] += id;
                        zc[o + 2] += id * id;
                    }
                }
            }
            fdyn = self.totals(&zf);
            let tc = self.totals(&zc);
            for n in 0..nn {
                let (c, sum, sq) = (tc[3 * n], tc[3 * n + 1], tc[3 * n + 2]);
                if c > 0.0 {
                    let id = sum / c;
                    anyhow::ensure!(
                        (sq - c * id * id).abs() < 1e-9 * sq,
                        "stage \"{}\": pressures with different motions meet at a grid point",
                        spec.name
                    );
                    fmot[n] = id.round() as i32 - 1;
                }
            }
        }
        // The static reactions of the grid points the quiet boundaries free
        // (on all ranks: the force sums exchange with neighbors).
        let mut reaction = vec![0.0; 3 * nn];
        if self.global_count(quiet_node.iter().filter(|&&q| q).count()) > 0.0 {
            self.dev_set_stage(data)?;
            self.dev.compute_forces()?;
            if !self.xranks.is_empty() {
                self.dev.pack(&mut self.sendbuf)?;
                self.comm.exchange(&self.xranks, &self.send_off, &self.sendbuf, &self.recv_off, &mut self.recvbuf);
                self.dev.combine(&self.recvbuf)?;
            }
            self.dev.interface_forces()?;
            let f = self.dev.get_forces()?;
            for n in 0..nn {
                if quiet_node[n] {
                    for a in 0..3 {
                        if data.fix[n] & qfree[n] & (1 << a) != 0 {
                            data.fext[3 * n + a] -= f[4 * n + a];
                            reaction[3 * n + a] = f[4 * n + a];
                        }
                    }
                    data.fix[n] &= !qfree[n];
                }
            }
        }
        // Motion values: those at the step's time for loads, then those half
        // a step later for prescribed velocities (and then the free-field
        // column's values).
        let nm = self.model.motion.len() as i32;
        let vmot: Vec<i32> = self.vmot.iter().map(|&m| if m >= 0 { m + nm } else { -1 }).collect();
        let (mut ffl, mut ffw) = (vec![-1i32; nn], vec![0.0; nn]);
        self.free_column = None;
        if !spec.free_field.is_empty() {
            let l = levels.len();
            let mid: Vec<f64> = (0..l - 1).map(|j| 0.5 * (levels[j] + levels[j + 1])).collect();
            // Each column zone takes the properties of the sides' zone nearest
            // its middle (the smallest global index among equals).
            let mut zones: Vec<usize> = faces.iter().zip(&ff_face).filter(|p| *p.1).map(|(f, _)| f.zone).collect();
            zones.sort_unstable();
            zones.dedup();
            let sub = &self.part;
            let zc = |z: usize| {
                let c = sub.zone_nodes(z);
                c.iter().map(|&n| sub.pos[3 * n as usize + 2]).sum::<f64>() / c.len() as f64
            };
            let mut best = vec![f64::INFINITY; l - 1];
            for &z in &zones {
                let c = zc(z);
                for j in 0..l - 1 {
                    best[j] = best[j].min((c - mid[j]).abs());
                }
            }
            self.comm.min(&mut best);
            let mut gid = vec![f64::INFINITY; l - 1];
            for &z in &zones {
                let c = zc(z);
                for j in 0..l - 1 {
                    if (c - mid[j]).abs() == best[j] {
                        gid[j] = gid[j].min(sub.zone_gid[z] as f64);
                    }
                }
            }
            self.comm.min(&mut gid);
            let mut pv = vec![0.0; 4 * (l - 1)];
            for &z in &zones {
                for j in 0..l - 1 {
                    if sub.zone_gid[z] as f64 == gid[j] {
                        let row = &self.mats[data.zmat[z] as usize * MAT_STRIDE..][..MAT_STRIDE];
                        let corners = sub.zone_nodes(z);
                        let s: Vec<f64> = corners.iter().map(|&n| sat[n as usize]).collect();
                        let n = row[device::MAT_POROSITY];
                        let mut rho = row[device::MAT_DENSITY];
                        let mut wn = 0.0;
                        if water {
                            rho += n * rho_w * s.iter().sum::<f64>() / s.len() as f64;
                            if kw > 0.0 && s.iter().all(|&v| v >= 1.0) {
                                wn = kw / n;
                            }
                        }
                        pv[4 * j..4 * j + 4].copy_from_slice(&[rho, row[device::MAT_BULK], row[device::MAT_SHEAR], wn]);
                    }
                }
            }
            self.comm.sum(&mut pv);
            let props: Vec<[f64; 4]> = pv.chunks(4).map(|c| [c[0], c[1], c[2], c[3]]).collect();
            // The column's base follows the base of the grid: the condition
            // of its grid point at the lowest level with the smallest global
            // index (taken from the lowest rank holding it on a side).
            let base_nodes: Vec<usize> = faces
                .iter()
                .zip(&ff_face)
                .filter(|p| *p.1)
                .flat_map(|(f, _)| f.nodes.iter().map(|&n| n as usize))
                .filter(|&n| sub.pos[3 * n + 2] <= z0 + tol)
                .collect();
            let mut g = [base_nodes.iter().map(|&n| sub.node_gid[n] as f64).fold(f64::INFINITY, f64::min)];
            self.comm.min(&mut g);
            let me = base_nodes.iter().copied().find(|&n| sub.node_gid[n] as f64 == g[0]);
            let mut r = [if me.is_some() { self.comm.rank() as f64 } else { f64::INFINITY }];
            self.comm.min(&mut r);
            let mut bv = vec![0.0; 9];
            if let (Some(n), true) = (me, r[0] == self.comm.rank() as f64) {
                for a in 0..3 {
                    let (kind, v, m) = if data.fix[n] & (1 << a) != 0 {
                        (1.0, self.vfix[3 * n + a], vmot[n])
                    } else if on_quiet[n] {
                        (2.0, qvel[3 * n + a], qmot[n])
                    } else {
                        (0.0, 0.0, -1)
                    };
                    bv[3 * a..3 * a + 3].copy_from_slice(&[kind, v, m as f64]);
                }
            }
            self.comm.sum(&mut bv);
            let [rho0, k0, g0, wn0] = props[0];
            let zp = (rho0 * (k0 + 4.0 * g0 / 3.0 + wn0)).sqrt();
            let zs = (rho0 * g0).sqrt();
            let base: [ColumnBase; 3] = std::array::from_fn(|a| {
                let (v, m) = (bv[3 * a + 1], bv[3 * a + 2] as i32);
                match bv[3 * a] as i32 {
                    1 => ColumnBase::Fixed(v, m),
                    2 => ColumnBase::Quiet(if a == 2 { zp } else { zs }, v, m),
                    _ => ColumnBase::Free,
                }
            });
            // Each side grid point between two levels.
            for n in 0..nn {
                if ffd[6 * n] + ffd[6 * n + 1] + ffd[6 * n + 2] == 0.0 {
                    continue;
                }
                let z = sub.pos[3 * n + 2];
                let mut j = levels.partition_point(|&v| v <= z + tol).saturating_sub(1);
                let mut w = 0.0;
                if j + 1 < l {
                    if levels[j + 1] - z <= tol {
                        j += 1;
                    } else if z - levels[j] > tol {
                        w = (z - levels[j]) / (levels[j + 1] - levels[j]);
                    }
                }
                ffl[n] = j as i32;
                ffw[n] = w;
            }
            self.free_column = Some(FreeColumn::new(levels, props, base, ra, beta, d.local_damping));
        }
        data.mass = mass;
        data.dt = dt;
        data.damping = d.local_damping;
        data.vfix = self.vfix.clone();
        let ffo = 2 * nm;
        Ok((DynamicData { ra, beta, qd, qin, qmot, fdyn, fmot, vmot, ffl, ffw, ffa, ffd, ffo }, stable, reaction))
    }

    /// Motion values at time t and t + dt / 2 (see `dynamic_data`).
    fn motion_values(&self, t: f64, dt: f64) -> Vec<f64> {
        let m = &self.model.motion;
        m.iter().map(|m| m.at(t)).chain(m.iter().map(|m| m.at(t + 0.5 * dt))).collect()
    }

    /// Dynamic stage k for `time` seconds (the device holds the stage's data
    /// and state).
    #[allow(clippy::too_many_arguments)]
    fn solve_dynamic(
        &mut self,
        k: usize,
        d: &crate::model::DynamicSpec,
        data: &mut StageData,
        stable: f64,
        hist_interval: usize,
        hist: &mut Option<std::fs::File>,
    ) -> Result<StageResult> {
        let name = self.model.stage[k].name.clone();
        // Whole steps that end at the time.
        let n = (d.time / data.dt).ceil().max(1.0) as usize;
        let dt = d.time / n as f64;
        data.dt = dt;
        self.dev_set_stage(data)?;
        let check = self.model.settings.check_interval;
        let root = self.comm.rank() == 0;
        let t0 = Instant::now();
        let mut last_print = Instant::now();
        let start = self.time;
        let (mut steps, mut ratio, mut stopped) = (0, 0.0, false);
        let mut last_hist = 0;
        let chunk = if hist_interval > 0 { check.min(hist_interval) } else { check };
        while steps < n {
            let m = chunk.min(n - steps);
            for i in 0..m {
                // Motions count time from the start of the stage.
                let t = (steps + i) as f64 * dt;
                let mut values = self.motion_values(t, dt);
                if let Some(c) = self.free_column.as_mut() {
                    c.step(&values, dt);
                    values.extend_from_slice(&c.out);
                }
                self.dev.set_motion(&values)?;
                self.one_step()?;
            }
            steps += m;
            self.time = start + steps as f64 * dt;
            ratio = self.ratio()?;
            if !ratio.is_finite() {
                bail!("stage \"{name}\": the solution became unstable at step {}", self.step);
            }
            if hist_interval > 0 && (steps - last_hist >= hist_interval || steps == n) {
                last_hist = steps;
                self.write_history(k, ratio, hist)?;
            }
            if self.script_on_check(ratio)? {
                break;
            }
            let p = Progress {
                stage: k,
                stage_name: name.clone(),
                step: self.step,
                stage_step: steps,
                ratio,
                steps_per_second: steps as f64 / t0.elapsed().as_secs_f64().max(1e-9),
                factor: None,
                flow: false,
            };
            if let Some(cb) = self.on_progress.as_mut() {
                cb(&p);
            }
            if root && !self.opts.quiet && last_print.elapsed().as_secs_f64() > 5.0 {
                last_print = Instant::now();
                println!(
                    "  stage {} dynamic step {steps} of {n}, time {:.4e} s ({:.0} steps/s)",
                    k + 1,
                    self.time,
                    p.steps_per_second
                );
            }
            if self.stop_requested() {
                stopped = true;
                break;
            }
        }
        Ok(StageResult {
            name,
            steps,
            ratio,
            converged: !stopped,
            stopped,
            seconds: t0.elapsed().as_secs_f64(),
            safety: None,
            flow: None,
            thermal: None,
            dynamic: Some(Dynamic {
                time: dt * steps as f64,
                time_step: dt,
                stable_time_step: stable,
            }),
            creep: None,
            interfaces: Vec::new(),
            structures: Vec::new(),
        })
    }

    /// Creep for the stage's creep time (continuing after `done` steps from
    /// a checkpoint): every mechanical step advances the time by the creep
    /// time step, which adapts to the ratio when the stage gives a
    /// largest step.
    fn solve_creep(
        &mut self,
        k: usize,
        c: &crate::model::CreepSpec,
        done: usize,
        hist_interval: usize,
        hist: &mut Option<std::fs::File>,
    ) -> Result<StageResult> {
        let name = self.model.stage[k].name.clone();
        if done == 0 {
            self.stage_time = self.time;
            self.creep_dt = c.time_step;
        }
        let end = self.stage_time + c.time;
        let check = self.model.settings.check_interval;
        let chunk = if hist_interval > 0 { check.min(hist_interval) } else { check };
        let root = self.comm.rank() == 0;
        let t0 = Instant::now();
        let mut last_print = Instant::now();
        let (mut steps, mut ratio, mut stopped) = (done, 0.0, false);
        let (mut last_hist, mut since_ckpt) = (done, 0usize);
        while self.time < end {
            for _ in 0..chunk {
                // The last step ends at the time.
                let last = end - self.time <= self.creep_dt;
                let dt = if last { end - self.time } else { self.creep_dt };
                self.dev.set_creep_step(dt)?;
                self.one_step()?;
                self.time = if last { end } else { self.time + dt };
                steps += 1;
                since_ckpt += 1;
                if last {
                    break;
                }
            }
            ratio = self.ratio()?;
            if !ratio.is_finite() {
                bail!("stage \"{name}\": the solution became unstable at step {}", self.step);
            }
            if hist_interval > 0 && (steps - last_hist >= hist_interval || self.time >= end) {
                last_hist = steps;
                self.write_history(k, ratio, hist)?;
            }
            if let Some(max) = c.max_time_step {
                if ratio < 0.1 * c.ratio {
                    self.creep_dt = (1.1 * self.creep_dt).min(max);
                } else if ratio > c.ratio {
                    self.creep_dt = (0.5 * self.creep_dt).max(c.time_step);
                }
            }
            if self.script_on_check(ratio)? {
                break;
            }
            let p = Progress {
                stage: k,
                stage_name: name.clone(),
                step: self.step,
                stage_step: steps,
                ratio,
                steps_per_second: (steps - done) as f64 / t0.elapsed().as_secs_f64().max(1e-9),
                factor: None,
                flow: false,
            };
            if let Some(cb) = self.on_progress.as_mut() {
                cb(&p);
            }
            if root && !self.opts.quiet && last_print.elapsed().as_secs_f64() > 5.0 {
                last_print = Instant::now();
                println!(
                    "  stage {} creep step {steps}, time {:.4e} of {:.4e} s, time step {:.3e} s, ratio {:.3e}",
                    k + 1,
                    self.time - self.stage_time,
                    c.time,
                    self.creep_dt,
                    ratio
                );
            }
            if self.time >= end {
                break;
            }
            if let Some(every) = self.opts.checkpoint_every
                && since_ckpt >= every
            {
                since_ckpt = 0;
                let state = self.dev_get_state()?;
                let stem = format!("{}_step{}", stage_file_stem(k, &name), self.step);
                let path = self.opts.output.join("checkpoints").join(stem);
                crate::checkpoint::save(
                    &path,
                    &self.part,
                    self.comm.size(),
                    k,
                    steps,
                    false,
                    self.step,
                    [self.time, self.stage_time, self.creep_dt],
                    false,
                    &state,
                    &self.script_record()?,
                )?;
            }
            if self.stop_requested() {
                stopped = true;
                break;
            }
        }
        self.dev.set_creep_step(0.0)?;
        Ok(StageResult {
            name,
            steps,
            ratio,
            converged: !stopped,
            stopped,
            seconds: t0.elapsed().as_secs_f64(),
            safety: None,
            flow: None,
            thermal: None,
            dynamic: None,
            creep: Some(Creep {
                time: self.time - self.stage_time,
                time_step: self.creep_dt,
            }),
            interfaces: Vec::new(),
            structures: Vec::new(),
        })
    }

    /// Water entering and leaving the model at the held grid points (fixed
    /// pore pressures, and seepage faces where water leaves) at the current
    /// pore pressures.
    fn held_flows(&mut self) -> Result<[f64; 2]> {
        self.dev.compute_flow()?;
        if !self.xranks.is_empty() {
            self.dev.pack(&mut self.sendbuf)?;
            self.comm.exchange(&self.xranks, &self.send_off, &self.sendbuf, &self.recv_off, &mut self.recvbuf);
            self.dev.combine(&self.recvbuf)?;
        }
        let q = self.dev.get_forces()?;
        let st = self.dev_get_state()?;
        let mut io = [0.0, 0.0];
        for n in 0..self.part.node_count() {
            let flow = q[4 * n];
            let held = self.pfix[n] == device::PF_FIXED
                || (self.pfix[n] == device::PF_SEEPAGE && st.sat[n] >= 1.0 && flow >= 0.0);
            if self.part.owned[n] != 0 && held {
                io[0] += (-flow).max(0.0);
                io[1] += flow.max(0.0);
            }
        }
        self.comm.sum(&mut io);
        Ok(io)
    }

    fn write_history(&mut self, k: usize, ratio: f64, hist: &mut Option<std::fs::File>) -> Result<()> {
        let row = self.history_row(k, ratio)?;
        if let Some(f) = hist.as_mut() {
            use std::io::Write;
            let line: Vec<String> = row.iter().map(|v| format!("{v:.9e}")).collect();
            writeln!(f, "{}", line.join(","))?;
        }
        Ok(())
    }

    /// Fluid flow of stage k on the device (whose state is the stage's),
    /// continuing after `done` steps.
    fn solve_flow(
        &mut self,
        k: usize,
        f: &crate::model::FlowSpec,
        done: usize,
        hist_interval: usize,
        hist: &mut Option<std::fs::File>,
    ) -> Result<Flow> {
        let name = self.model.stage[k].name.clone();
        let steady = f.time.is_none();
        let state = self.dev_get_state()?;
        let mode = if steady { FlowMode::Steady } else { FlowMode::Transient };
        let (mut data, mut dt) = self.flow_data(mode, &state)?;
        drop(state);
        if !dt.is_finite() || dt <= 0.0 {
            bail!("stage \"{name}\": no grid point takes part in the flow");
        }
        let limit = match f.time {
            Some(t) => {
                // Whole steps that end at the time.
                let n = (t / dt).ceil().max(1.0);
                let scale = t / n / dt;
                data.fa.iter_mut().chain(data.fb.iter_mut()).for_each(|v| *v *= scale);
                dt = t / n;
                n as usize
            }
            None => f.max_steps,
        };
        self.dev.set_flow(&data)?;
        let check = self.model.settings.check_interval;
        let root = self.comm.rank() == 0;
        let t0 = Instant::now();
        let mut last_print = Instant::now();
        let (mut steps, mut ratio, mut stopped) = (done, f64::INFINITY, false);
        let mut last_hist = steps;
        while steps < limit {
            let n = check.min(limit - steps);
            for _ in 0..n {
                self.flow_step()?;
            }
            steps += n;
            if !steady {
                self.time += dt * n as f64;
            }
            ratio = self.flow_ratio(data.scale)?;
            if !ratio.is_finite() {
                bail!("stage \"{name}\": the flow became unstable");
            }
            if !steady && hist_interval > 0 && (steps - last_hist >= hist_interval || steps == limit) {
                last_hist = steps;
                self.write_history(k, ratio, hist)?;
            }
            let p = Progress {
                stage: k,
                stage_name: name.clone(),
                step: self.step,
                stage_step: steps,
                ratio,
                steps_per_second: (steps - done) as f64 / t0.elapsed().as_secs_f64().max(1e-9),
                factor: None,
                flow: true,
            };
            if let Some(cb) = self.on_progress.as_mut() {
                cb(&p);
            }
            if root && !self.opts.quiet && last_print.elapsed().as_secs_f64() > 5.0 {
                last_print = Instant::now();
                println!(
                    "  stage {} flow step {} ratio {:.3e} ({:.0} steps/s)",
                    k + 1,
                    steps,
                    ratio,
                    p.steps_per_second
                );
            }
            if steady && ratio <= f.ratio {
                break;
            }
            if self.stop_requested() {
                stopped = true;
                break;
            }
        }
        let [inflow, outflow] = self.held_flows()?;
        Ok(Flow {
            steady,
            steps,
            ratio,
            time: if steady { 0.0 } else { dt * steps as f64 },
            time_step: if steady { 0.0 } else { dt },
            converged: !stopped && (!steady || ratio <= f.ratio),
            inflow,
            outflow,
            consolidation: false,
            mechanical_steps: 0,
            stopped,
        })
    }

    /// Consolidation of stage k (the device holds the stage's state),
    /// continuing after `done` flow steps: steps of fluid flow at the stable
    /// time step, each followed by mechanical steps with undrained pore
    /// pressures until the ratio falls to the target.
    fn solve_consolidation(
        &mut self,
        k: usize,
        c: &crate::model::ConsolidationSpec,
        done: usize,
        hist_interval: usize,
        hist: &mut Option<std::fs::File>,
    ) -> Result<Flow> {
        let name = self.model.stage[k].name.clone();
        let state = self.dev_get_state()?;
        let (mut data, dt0) = self.flow_data(FlowMode::Transient, &state)?;
        drop(state);
        if !dt0.is_finite() || dt0 <= 0.0 {
            bail!("stage \"{name}\": no grid point takes part in the flow");
        }
        let n = (c.time / dt0).ceil().max(1.0);
        let dt = c.time / n;
        let scale = dt / dt0;
        data.fa.iter_mut().chain(data.fb.iter_mut()).for_each(|v| *v *= scale);
        if let Some(ls) = &mut self.ls {
            ls.flow_dt = Some(dt);
        }
        let limit = n as usize;
        self.dev.set_flow(&data)?;
        let check = self.model.settings.check_interval;
        let root = self.comm.rank() == 0;
        let t0 = Instant::now();
        let mut last_print = Instant::now();
        let (mut steps, mut mech, mut ratio, mut stopped, mut converged) = (done, 0, 0.0, false, true);
        let mut last_hist = self.step;
        while steps < limit {
            self.flow_step()?;
            self.time += dt;
            steps += 1;
            self.undrained = true;
            // Equilibrium after a flow step takes few steps: check often.
            let mut sub = 0;
            loop {
                let m = check.min(10).min(c.max_steps - sub);
                for _ in 0..m {
                    self.one_step()?;
                }
                sub += m;
                ratio = self.ratio()?;
                if !ratio.is_finite() {
                    self.undrained = false;
                    bail!("stage \"{name}\": the solution became unstable at step {}", self.step);
                }
                if ratio <= c.ratio || sub >= c.max_steps {
                    break;
                }
            }
            self.undrained = false;
            converged &= ratio <= c.ratio;
            mech += sub;
            if hist_interval > 0 && (self.step - last_hist >= hist_interval || steps == limit) {
                last_hist = self.step;
                self.write_history(k, ratio, hist)?;
            }
            let p = Progress {
                stage: k,
                stage_name: name.clone(),
                step: self.step,
                stage_step: steps,
                ratio,
                steps_per_second: (steps - done) as f64 / t0.elapsed().as_secs_f64().max(1e-9),
                factor: None,
                flow: true,
            };
            if let Some(cb) = self.on_progress.as_mut() {
                cb(&p);
            }
            if root && !self.opts.quiet && last_print.elapsed().as_secs_f64() > 5.0 {
                last_print = Instant::now();
                println!(
                    "  stage {} consolidation step {} of {limit}, time {:.4e} s, ratio {:.3e}",
                    k + 1,
                    steps,
                    self.time,
                    ratio
                );
            }
            if self.stop_requested() {
                stopped = true;
                break;
            }
        }
        let [inflow, outflow] = self.held_flows()?;
        Ok(Flow {
            steady: false,
            steps,
            ratio,
            time: dt * steps as f64,
            time_step: dt,
            converged: converged && !stopped,
            inflow,
            outflow,
            consolidation: true,
            mechanical_steps: mech,
            stopped,
        })
    }

    fn one_step(&mut self) -> Result<()> {
        if self.undrained {
            // The pore pressures follow the volume change of this step.
            self.dev.compute_volume_change()?;
            if !self.xranks.is_empty() {
                self.dev.pack(&mut self.sendbuf)?;
                self.comm.exchange(
                    &self.xranks,
                    &self.send_off,
                    &self.sendbuf,
                    &self.recv_off,
                    &mut self.recvbuf,
                );
                self.dev.combine(&self.recvbuf)?;
            }
            self.dev.update_pressures(true)?;
        }
        self.dev.compute_forces()?;
        if !self.xranks.is_empty() {
            self.dev.pack(&mut self.sendbuf)?;
            self.comm.exchange(
                &self.xranks,
                &self.send_off,
                &self.sendbuf,
                &self.recv_off,
                &mut self.recvbuf,
            );
            self.dev.combine(&self.recvbuf)?;
        }
        self.dev.interface_forces()?;
        let con = self.contacts.active();
        if con {
            if self.contacts.stale {
                self.gather_contacts(false)?;
            }
            let f = self.contacts.forces(self.step_dt);
            self.dev.contact_forces(&f)?;
        }
        let sel = self.structs.active();
        if sel {
            if self.structs.stale {
                self.gather_links()?;
            }
            let f = self.structs.forces(self.step_dt, self.model.settings.gravity);
            self.dev.link_forces(&f)?;
        }
        self.dev.update_nodes()?;
        if con {
            self.gather_contacts(true)?;
        }
        if sel {
            self.gather_links()?;
            self.structs.update(self.step_dt, self.step_damping);
        }
        self.step += 1;
        if self.large && self.ls.is_some() && self.step.is_multiple_of(LARGE_STRAIN_SYNC) {
            self.sync_geometry()?;
        }
        Ok(())
    }

    fn ratio(&mut self) -> Result<f64> {
        self.sums_ratio(true)
    }

    /// The ratio of the device's sums (of forces, or after a flow or heat
    /// step of flows), with the structures' sums of a mechanical step.
    /// The flow ratio: net flow over gross flow plus `scale` at the grid
    /// points.
    fn flow_ratio(&mut self, scale: f64) -> Result<f64> {
        let (u, a) = self.dev.ratio_sums()?;
        let mut v = [u, a];
        self.comm.sum(&mut v);
        let d = v[1] + scale;
        Ok(if d > 0.0 || v[0].is_nan() || v[1].is_nan() { v[0] / d } else { 0.0 })
    }

    fn sums_ratio(&mut self, mechanical: bool) -> Result<f64> {
        let (mut u, mut a) = self.dev.ratio_sums()?;
        // The structures count once (every rank holds them).
        if mechanical && self.structs.active() && self.comm.rank() == 0 {
            u += self.structs.sums.0;
            a += self.structs.sums.1;
        }
        let mut v = [u, a];
        self.comm.sum(&mut v);
        // (A blown-up solution gives NaN, which the solves report.)
        Ok(if v[1] > 0.0 || v[0].is_nan() || v[1].is_nan() { v[0] / v[1] } else { 0.0 })
    }

    /// True on all ranks when any rank got a stop signal, or when the file
    /// STOP exists in the output directory (looked for by rank 0 at most once
    /// per second, and removed when found).
    fn stop_requested(&mut self) -> bool {
        let mut flag = self.stop.load(Ordering::Relaxed);
        if self.comm.rank() == 0 && self.stop_file_checked.elapsed().as_secs_f64() >= 1.0 {
            self.stop_file_checked = Instant::now();
            let f = self.opts.output.join("STOP");
            if f.exists() {
                let _ = std::fs::remove_file(&f);
                flag = true;
            }
        }
        let mut v = [flag as i32 as f64];
        self.comm.sum(&mut v);
        v[0] > 0.0
    }

    fn history_row(&mut self, stage: usize, ratio: f64) -> Result<Vec<f64>> {
        let disp = if self.hist_nodes.is_empty() {
            Vec::new()
        } else {
            self.dev.get_displacement()?
        };
        let mut vals = vec![0.0; 3 * self.hist_nodes.len()];
        for (i, &n) in self.hist_nodes.iter().enumerate() {
            if let Some(n) = n {
                vals[3 * i..3 * i + 3].copy_from_slice(&disp[3 * n..3 * n + 3]);
            }
        }
        if !self.hist_forces.is_empty() {
            let f = self.dev.get_forces()?;
            for (_, nodes) in &self.hist_forces {
                let mut sum = [0.0; 3];
                for &n in nodes {
                    for a in 0..3 {
                        sum[a] += f[4 * n as usize + a];
                    }
                }
                vals.extend_from_slice(&sum);
            }
        }
        let (water, dynamic) = (self.model.has_water(), self.model.has_dynamic());
        if dynamic && !self.hist_nodes.is_empty() {
            let v = self.dev.get_velocity()?;
            for &n in &self.hist_nodes {
                vals.extend_from_slice(&n.map_or([0.0; 3], |n| [v[3 * n], v[3 * n + 1], v[3 * n + 2]]));
            }
        }
        if water && !self.hist_nodes.is_empty() {
            let pp = self.dev.get_pore_pressure()?;
            vals.extend(self.hist_nodes.iter().map(|n| n.map_or(0.0, |n| pp[n])));
        }
        let thermal = self.model.has_thermal();
        if thermal && !self.hist_nodes.is_empty() {
            let t = self.dev.get_temperature()?;
            vals.extend(self.hist_nodes.iter().map(|n| n.map_or(0.0, |n| t[n])));
        }
        self.comm.sum(&mut vals);
        // Structure nodes: every rank holds them.
        if let Some(h) = &self.model.history {
            for p in &h.structure_points {
                let u = self.structs.nearest(*p).map_or([0.0; 3], |n| {
                    let v = self.structs.node_values(n);
                    [v[0], v[1], v[2]]
                });
                vals.extend_from_slice(&u);
            }
        }
        vals.extend(self.script_history()?);
        let mut row = vec![self.step as f64, (stage + 1) as f64, ratio];
        row.extend(vals);
        if water || dynamic || thermal || self.model.has_creep() {
            row.push(self.time);
        }
        Ok(row)
    }

    fn history_header(&self) -> String {
        let mut h = String::from("step,stage,ratio");
        for (i, p) in self.hist_points.iter().enumerate() {
            for c in ["ux", "uy", "uz"] {
                h.push_str(&format!(
                    ",p{}_{c}@({:.4};{:.4};{:.4})",
                    i + 1,
                    p[0],
                    p[1],
                    p[2]
                ));
            }
        }
        for (name, _) in &self.hist_forces {
            for c in ["fx", "fy", "fz"] {
                h.push_str(&format!(",{name}_{c}"));
            }
        }
        let (water, dynamic) = (self.model.has_water(), self.model.has_dynamic());
        if dynamic {
            for i in 0..self.hist_points.len() {
                for c in ["vx", "vy", "vz"] {
                    h.push_str(&format!(",p{}_{c}", i + 1));
                }
            }
        }
        if water {
            for i in 0..self.hist_points.len() {
                h.push_str(&format!(",p{}_pore_pressure", i + 1));
            }
        }
        let thermal = self.model.has_thermal();
        if thermal {
            for i in 0..self.hist_points.len() {
                h.push_str(&format!(",p{}_temperature", i + 1));
            }
        }
        if let Some(hs) = &self.model.history {
            for (i, p) in hs.structure_points.iter().enumerate() {
                let q = self.structs.nearest(*p).map_or(*p, |n| self.structs.nodes[n].pos);
                for c in ["ux", "uy", "uz"] {
                    h.push_str(&format!(",s{}_{c}@({:.4};{:.4};{:.4})", i + 1, q[0], q[1], q[2]));
                }
            }
        }
        for name in self.script.iter().flat_map(|s| &s.history) {
            h.push_str(&format!(",{name}"));
        }
        if water || dynamic || thermal || self.model.has_creep() {
            h.push_str(",time");
        }
        h
    }

    /// Run all stages (or continue from a checkpoint).
    pub fn run(&mut self) -> Result<Vec<StageResult>> {
        let root = self.comm.rank() == 0;
        if root {
            std::fs::create_dir_all(self.opts.output.join("checkpoints"))
                .with_context(|| format!("creating {}", self.opts.output.display()))?;
        }
        self.comm.barrier();
        let mut state = State::zeros(&self.part);
        let mut first = 0;
        let mut resume_steps = 0;
        let mut resume_in_flow = false;
        if let Some(stem) = self.opts.restart.clone() {
            let ck = crate::checkpoint::load(&stem, &self.part, self.comm.size())?;
            // A grid moved by large strain (the stage changes are made on it).
            if self.global_count((ck.state.pos != self.part.pos) as usize) > 0.0 {
                self.set_grid(ck.state.pos.clone())?;
            }
            self.restore_script(&ck.script)?;
            for k in 0..=ck.stage {
                self.apply_stage_changes(k, &mut state)?;
                self.replay_script(k)?;
            }
            state = ck.state;
            self.structs.load(&state.sel);
            self.contacts.load(&state.cvar);
            self.step = ck.step;
            self.time = ck.time;
            self.stage_time = ck.stage_time;
            self.creep_dt = ck.creep_step;
            resume_in_flow = ck.in_flow && !ck.complete;
            first = if ck.complete { ck.stage + 1 } else { ck.stage };
            resume_steps = if ck.complete { 0 } else { ck.stage_steps };
            if root && !self.opts.quiet {
                println!(
                    "restart: {} (step {}), continuing at stage {}",
                    stem.display(),
                    ck.step,
                    first + 1
                );
            }
        }
        let hist_path = self.opts.output.join("history.csv");
        let hist_interval = self
            .model
            .history
            .as_ref()
            .map(|h| h.interval.max(1))
            .unwrap_or(0);
        let mut hist = if root && hist_interval > 0 {
            use std::io::Write;
            let append = first > 0 || resume_steps > 0;
            let mut f = std::fs::OpenOptions::new()
                .create(true)
                .append(append)
                .write(true)
                .truncate(!append)
                .open(&hist_path)?;
            if !append {
                writeln!(f, "{}", self.history_header())?;
            }
            Some(f)
        } else {
            None
        };

        let mut results = Vec::new();
        for k in first..self.model.stage.len() {
            self.cur_stage = k;
            self.script_ended = false;
            if k > first || resume_steps == 0 {
                self.apply_stage_changes(k, &mut state)?;
            }
            let spec = self.model.stage[k].clone();
            // Fluid flow or consolidation first (the pore pressures and
            // saturation it leaves give the effective stresses and weights
            // of the mechanical steps).
            let mut flow = None;
            let resume_flow = resume_steps > 0 && resume_in_flow;
            // Resumed during its mechanical steps: the script began them.
            let resume_mechanical = resume_steps > 0 && !resume_in_flow;
            if (resume_steps == 0 || resume_flow)
                && (spec.flow.is_some() || spec.consolidation.is_some())
            {
                let done = if resume_flow { resume_steps } else { 0 };
                let data = self.stage_data(&state, spec.consolidation.is_some())?;
                self.begin_mechanical(&state.sat, spec.consolidation.is_some());
                self.dev_set_stage(&data)?;
                self.dev_set_state(std::mem::take(&mut state))?;
                let r = match (&spec.flow, &spec.consolidation) {
                    (Some(f), _) => self.solve_flow(k, f, done, hist_interval, &mut hist)?,
                    (_, Some(c)) => self.solve_consolidation(k, c, done, hist_interval, &mut hist)?,
                    _ => unreachable!(),
                };
                if root && !self.opts.quiet {
                    let what = if r.consolidation {
                        format!("consolidation: {} flow steps, {} mechanical steps", r.steps, r.mechanical_steps)
                    } else {
                        format!("flow: {} steps, ratio {:.3e}", r.steps, r.ratio)
                    };
                    println!(
                        "stage {} \"{}\" {what}{}, inflow {:.4e}, outflow {:.4e} m3/s{}",
                        k + 1,
                        spec.name,
                        if r.steady { String::new() } else { format!(", {:.4e} s", r.time) },
                        r.inflow,
                        r.outflow,
                        if r.stopped { " (stopped)" } else if r.converged { "" } else { " (NOT converged)" },
                    );
                }
                state = self.dev_take_state()?;
                self.end_mechanical(&state)?;
                flow = Some(r);
                resume_steps = 0;
            }
            // Heat conduction first likewise (its temperatures strain the
            // zones in the mechanical steps).
            let mut thermal = None;
            if (resume_steps == 0 || resume_flow)
                && let Some(t) = &spec.thermal
            {
                let done = if resume_flow { resume_steps } else { 0 };
                let data = self.stage_data(&state, false)?;
                self.dev_set_stage(&data)?;
                self.dev_set_state(std::mem::take(&mut state))?;
                let r = self.solve_thermal(k, t, done, hist_interval, &mut hist)?;
                if root && !self.opts.quiet {
                    println!(
                        "stage {} \"{}\" thermal: {} steps, ratio {:.3e}{}{}",
                        k + 1,
                        spec.name,
                        r.steps,
                        r.ratio,
                        if r.steady { String::new() } else { format!(", {:.4e} s", r.time) },
                        if r.stopped { " (stopped)" } else if r.converged { "" } else { " (NOT converged)" },
                    );
                }
                state = self.dev_take_state()?;
                thermal = Some(r);
                resume_steps = 0;
            }
            let flow_stopped = flow.as_ref().is_some_and(|f| f.stopped) || thermal.as_ref().is_some_and(|t| t.stopped);
            // Undrained steps change the pore pressures by the volume change.
            if spec.undrained {
                let (f, _) = self.flow_data(FlowMode::Transient, &state)?;
                self.dev.set_flow(&f)?;
            }
            let mut data = self.stage_data(&state, spec.undrained)?;
            let sat = if spec.dynamic.is_some() { state.sat.clone() } else { Vec::new() };
            if spec.dynamic.is_some() != (k > 0 && self.model.stage[k - 1].dynamic.is_some()) {
                // Velocities of static steps are per step, not per second:
                // a dynamic analysis after a static stage starts at rest,
                // and so does a static stage after a dynamic one (one
                // dynamic stage after another continues its motion).
                state.vel.fill(0.0);
            }
            self.begin_mechanical(&state.sat, spec.undrained);
            self.dev_set_stage(&data)?;
            self.dev_set_state(std::mem::take(&mut state))?;
            if !flow_stopped && !resume_mechanical {
                self.script_on_stage(k)?;
                // With the script's changes of loads and fixities.
                if let Some(d) = self.ls.as_ref().and_then(|ls| ls.data.clone()) {
                    data = d;
                }
            }
            // A factor-of-safety stage leaves its failure state on the
            // device; later stages continue from the state before it.
            let (r, before) = if flow_stopped {
                let r = StageResult {
                    name: spec.name.clone(),
                    steps: 0,
                    ratio: 0.0,
                    converged: false,
                    stopped: true,
                    seconds: 0.0,
                    safety: None,
                    flow: None,
                    thermal: None,
                    dynamic: None,
                    creep: None,
                    interfaces: Vec::new(),
            structures: Vec::new(),
                };
                (r, None)
            } else if spec.factor_of_safety.is_some() {
                let (r, s) = self.factor_of_safety(k, &data, hist_interval, &mut hist)?;
                (r, Some(s))
            } else if let Some(d) = &spec.dynamic {
                let (dynd, stable, reaction) = self.dynamic_data(k, d, &mut data, &sat)?;
                self.dev.set_dynamic(Some(&dynd))?;
                if let Some(ls) = &mut self.ls {
                    ls.reaction = Some(reaction);
                    ls.dynamic = Some(dynd);
                }
                self.undrained = spec.undrained;
                let r = self.solve_dynamic(k, d, &mut data, stable, hist_interval, &mut hist);
                self.undrained = false;
                self.free_column = None;
                self.dev.set_dynamic(None)?;
                (r?, None)
            } else if let Some(c) = &spec.creep {
                self.solve_creep(k, c, resume_steps, hist_interval, &mut hist).map(|r| (r, None))?
            } else {
                self.undrained = spec.undrained;
                let r = self.solve_stage(k, resume_steps, hist_interval, &mut hist);
                self.undrained = false;
                (r?, None)
            };
            resume_steps = 0;
            let flow_steps = flow.as_ref().map(|f| f.steps).or(thermal.as_ref().map(|t| t.steps)).unwrap_or(0);
            state = self.dev_take_state()?;
            self.end_mechanical(&state)?;
            let r = StageResult {
                converged: r.converged
                    && flow.as_ref().is_none_or(|f| f.converged)
                    && thermal.as_ref().is_none_or(|t| t.converged),
                flow,
                thermal,
                interfaces: self.interface_status(&data.iface, &state),
                structures: self.structs.status(&state.sel),
                ..r
            };
            if root && !self.opts.quiet {
                let dynamic = r.dynamic.as_ref().map_or(String::new(), |d| {
                    format!(" ({:.4e} s at time steps of {:.4e} s)", d.time, d.time_step)
                }) + r.creep.as_ref().map_or(String::new(), |c| {
                    format!(" (creep {:.4e} s, last time step {:.4e} s)", c.time, c.time_step)
                }).as_str();
                println!(
                    "stage {} \"{}\": {} steps{dynamic}, ratio {:.3e}{}, {:.2} s",
                    k + 1,
                    r.name,
                    r.steps,
                    r.ratio,
                    if r.converged {
                        if self.script_ended { " (ended by the script)" } else { "" }
                    } else if r.stopped {
                        " (stopped)"
                    } else {
                        " (NOT converged)"
                    },
                    r.seconds
                );
                for i in &r.interfaces {
                    let large = self.model.interface.iter().any(|s| s.name == i.name && s.large());
                    println!(
                        "  interface \"{}\": {} {}, {} slipping, {} open",
                        i.name,
                        i.pairs,
                        if large { "contact points" } else { "grid-point pairs" },
                        i.slipping,
                        i.open
                    );
                }
                for t in &r.structures {
                    let surface = self.model.structure.iter().any(|s| s.name == t.name && s.on_surfaces());
                    let what = if surface { "membrane force (per unit width)" } else { "axial force" };
                    println!(
                        "  structure \"{}\": {what} {:.4e} to {:.4e}, moment up to {:.4e}, {} of {} nodes linked, {} slipping, {} elements yielding",
                        t.name, t.axial_min, t.axial_max, t.moment_max, t.linked, t.nodes, t.slipping, t.yielding
                    );
                }
            }
            let stem = stage_file_stem(k, &r.name);
            let out = self.opts.output.clone();
            crate::output::write_stage(self, &state, k, &stem, &r, &out)?;
            if let Some(s) = before {
                state = s;
            }
            let ckpt = self.opts.output.join("checkpoints").join(&stem);
            crate::checkpoint::save(
                &ckpt,
                &self.part,
                self.comm.size(),
                k,
                if flow_stopped { flow_steps } else { r.steps },
                !r.stopped,
                self.step,
                [self.time, self.stage_time, self.creep_dt],
                flow_stopped,
                &state,
                &self.script_record()?,
            )?;
            if root {
                if let Some(cb) = self.on_stage.as_mut() {
                    cb(k, &r);
                }
            }
            let stopped = r.stopped;
            results.push(r);
            if stopped {
                break;
            }
        }
        self.final_state = Some(state);
        Ok(results)
    }

    fn solve_stage(
        &mut self,
        k: usize,
        done: usize,
        hist_interval: usize,
        hist: &mut Option<std::fs::File>,
    ) -> Result<StageResult> {
        let spec = self.model.stage[k].clone();
        let until = match spec.solve.steps {
            Some(n) => Until {
                limit: n,
                target: None,
                block: None,
                factor: None,
            },
            None => Until {
                limit: spec.solve.max_steps.unwrap_or(DEFAULT_MAX_STEPS),
                target: spec.solve.ratio,
                block: None,
                factor: None,
            },
        };
        let t0 = Instant::now();
        let s = self.solve(k, done, until, hist_interval, hist)?;
        Ok(StageResult {
            name: spec.name,
            steps: s.steps,
            ratio: s.ratio,
            converged: if until.target.is_some() { s.reached } else { !s.stopped },
            stopped: s.stopped,
            seconds: t0.elapsed().as_secs_f64(),
            safety: None,
            flow: None,
            thermal: None,
            dynamic: None,
            creep: None,
            interfaces: Vec::new(),
            structures: Vec::new(),
        })
    }

    /// Step until the target ratio, the step limit, a stop request or (for
    /// factor-of-safety trials) a ratio that no longer decreases.
    fn solve(
        &mut self,
        k: usize,
        done: usize,
        until: Until,
        hist_interval: usize,
        hist: &mut Option<std::fs::File>,
    ) -> Result<Solved> {
        let name = self.model.stage[k].name.clone();
        let check = self.model.settings.check_interval;
        let chunk = if hist_interval > 0 {
            check.min(hist_interval)
        } else {
            check
        };
        let t0 = Instant::now();
        let mut last_print = Instant::now();
        let mut stage_steps = done;
        let mut last_hist = done;
        // No steps (for example a stage of fluid flow only): nothing to balance.
        let mut ratio = if until.limit <= done { 0.0 } else { f64::INFINITY };
        let mut stopped = false;
        let mut since_ckpt = 0usize;
        let root = self.comm.rank() == 0;
        let (mut block_sum, mut block_checks, mut previous) = (0.0, 0usize, f64::INFINITY);
        let mut block_end = until.block.map_or(usize::MAX, |b| done + b);
        let mut flat = false;
        let mut halted_any = false;
        while stage_steps < until.limit {
            let n = chunk.min(until.limit - stage_steps);
            for _ in 0..n {
                self.one_step()?;
            }
            stage_steps += n;
            since_ckpt += n;
            ratio = self.ratio()?;
            if !ratio.is_finite() {
                if until.block.is_some() {
                    // A trial far from equilibrium: it failed.
                    break;
                }
                bail!(
                    "stage \"{name}\": the solution became unstable at step {}",
                    self.step
                );
            }
            if hist_interval > 0 && stage_steps - last_hist >= hist_interval {
                last_hist = stage_steps;
                let row = self.history_row(k, ratio)?;
                if let Some(f) = hist.as_mut() {
                    use std::io::Write;
                    let line: Vec<String> = row.iter().map(|v| format!("{v:.9e}")).collect();
                    writeln!(f, "{}", line.join(","))?;
                }
            }
            if let Some(b) = until.block {
                block_sum += ratio.max(f64::MIN_POSITIVE).ln();
                block_checks += 1;
                if stage_steps >= block_end {
                    let mean = block_sum / block_checks as f64;
                    flat = mean >= previous;
                    previous = mean;
                    (block_sum, block_checks) = (0.0, 0);
                    block_end += b;
                }
            }
            // The script may end the solve (not in factor-of-safety trials).
            let halted = until.block.is_none() && self.script_on_check(ratio)?;
            halted_any |= halted;
            let reached = until.target.is_some_and(|t| ratio <= t) || halted;
            let finished = reached || flat || stage_steps >= until.limit;
            let p = Progress {
                stage: k,
                stage_name: name.clone(),
                step: self.step,
                stage_step: stage_steps,
                ratio,
                steps_per_second: (stage_steps - done) as f64
                    / t0.elapsed().as_secs_f64().max(1e-9),
                factor: until.factor,
                flow: false,
            };
            if let Some(cb) = self.on_progress.as_mut() {
                cb(&p);
            }
            if root && !self.opts.quiet && last_print.elapsed().as_secs_f64() > 5.0 {
                last_print = Instant::now();
                println!(
                    "  stage {} step {} ratio {:.3e} ({:.0} steps/s)",
                    k + 1,
                    stage_steps,
                    ratio,
                    p.steps_per_second
                );
            }
            if finished {
                break;
            }
            // Trials restart from the stage's state, so they write no
            // checkpoints of their own.
            if let (Some(every), None) = (self.opts.checkpoint_every, until.block)
                && since_ckpt >= every
            {
                since_ckpt = 0;
                let state = self.dev_get_state()?;
                let stem = format!("{}_step{}", stage_file_stem(k, &name), self.step);
                let path = self.opts.output.join("checkpoints").join(stem);
                crate::checkpoint::save(
                    &path,
                    &self.part,
                    self.comm.size(),
                    k,
                    stage_steps,
                    false,
                    self.step,
                    [self.time, self.stage_time, self.creep_dt],
                    false,
                    &state,
                    &self.script_record()?,
                )?;
            }
            if self.stop_requested() {
                stopped = true;
                break;
            }
        }
        Ok(Solved {
            steps: stage_steps,
            ratio,
            stopped,
            reached: until.target.is_some_and(|t| ratio <= t) || halted_any,
        })
    }

    /// One factor-of-safety trial from the state at the start of the stage,
    /// with displacements and velocities set to zero; with no factor, the
    /// reduced materials are elastic and the stresses start from zero.
    #[allow(clippy::too_many_arguments)]
    fn trial(
        &mut self,
        k: usize,
        data: &StageData,
        initial: &State,
        reduce: &[bool],
        factor: Option<f64>,
        until: Until,
        hist_interval: usize,
        hist: &mut Option<std::fs::File>,
    ) -> Result<Solved> {
        let mut d = data.clone();
        d.mat = reduced_table(&self.model, &self.mats, reduce, factor);
        // The strength of the interfaces likewise (none: elastic).
        let only = self.model.stage[k].factor_of_safety.as_ref().and_then(|f| f.interfaces.clone());
        let only = only.as_ref();
        for (p, pair) in self.part.ipairs.iter().enumerate() {
            if only.is_some_and(|l| !l.contains(&self.iprops[pair.iface as usize].name)) {
                continue;
            }
            let row = &mut d.iface.prop[p * IP_STRIDE..(p + 1) * IP_STRIDE];
            match factor {
                None => {
                    row[2] = 0.0;
                    row[3] = f64::INFINITY;
                    row[5] = f64::INFINITY;
                }
                Some(f) => {
                    row[2] /= f;
                    row[3] /= f;
                    row[4] = row[4].min(row[2]);
                    row[5] /= f;
                }
            }
        }
        self.dev_set_stage(&d)?;
        // The contacts' strengths likewise (their positions start again with
        // the state at the start of the stage).
        for (i, spec) in self.iprops.iter().enumerate() {
            if !spec.large() || only.is_some_and(|l| !l.contains(&spec.name)) {
                continue;
            }
            let base = spec.properties();
            let row = &mut self.contacts.props[i];
            *row = base;
            match factor {
                None => {
                    row[2] = 0.0;
                    row[3] = f64::INFINITY;
                    row[5] = f64::INFINITY;
                }
                Some(f) => {
                    row[2] /= f;
                    row[3] /= f;
                    row[4] = row[4].min(row[2]);
                    row[5] /= f;
                }
            }
        }
        let mut st = initial.clone();
        st.disp.fill(0.0);
        st.vel.fill(0.0);
        st.zstate.fill(0);
        if factor.is_none() {
            st.zsig.fill(0.0);
            st.ivar.fill(0.0);
        }
        crate::structure::reset(&mut st.sel, self.structs.nodes.len(), factor.is_none());
        crate::contact::reset(&mut st.cvar, factor.is_none());
        self.dev_set_state(st)?;
        self.solve(k, 0, until, hist_interval, hist)
    }

    /// Factor of safety by strength reduction (see `SafetySpec`). Returns
    /// the stage result and the state at the start of the stage; the state
    /// of the smallest factor without equilibrium (the failure mechanism) is
    /// left on the device.
    fn factor_of_safety(
        &mut self,
        k: usize,
        data: &StageData,
        hist_interval: usize,
        hist: &mut Option<std::fs::File>,
    ) -> Result<(StageResult, State)> {
        let spec = self.model.stage[k].clone();
        let fos = spec.factor_of_safety.clone().unwrap();
        let root = self.comm.rank() == 0;
        let say = root && !self.opts.quiet;
        let t0 = Instant::now();
        let moving = self.vfix.iter().filter(|&&v| v != 0.0).count();
        anyhow::ensure!(
            self.global_count(moving) == 0.0,
            "stage \"{}\": the factor of safety needs a model without prescribed velocities",
            spec.name
        );
        let reduce: Vec<bool> = self
            .model
            .material
            .iter()
            .map(|m| {
                m.model == "mohr-coulomb" && (fos.materials.is_empty() || fos.materials.contains(&m.name))
            })
            .collect();
        let initial = self.dev_get_state()?;
        let check = self.model.settings.check_interval;
        let mut steps = 0;
        let result = |r: &Solved, safety: Safety, stopped: bool, steps: usize| StageResult {
            name: spec.name.clone(),
            steps,
            ratio: r.ratio,
            converged: !stopped && safety.factor.is_some() && safety.unstable.is_some(),
            stopped,
            seconds: t0.elapsed().as_secs_f64(),
            safety: Some(safety),
            flow: None,
            thermal: None,
            dynamic: None,
            creep: None,
            interfaces: Vec::new(),
            structures: Vec::new(),
        };
        // Response steps: an elastic solution from zero stress.
        let response = match fos.response_steps {
            Some(n) => n.max(check),
            None => {
                let until = Until {
                    limit: DEFAULT_MAX_STEPS,
                    target: Some(fos.ratio),
                    block: None,
                    factor: None,
                };
                let r = self.trial(k, data, &initial, &reduce, None, until, hist_interval, hist)?;
                steps += r.steps;
                if r.stopped {
                    let safety = Safety {
                        factor: None,
                        unstable: None,
                        response_steps: 0,
                        trials: Vec::new(),
                    };
                    return Ok((result(&r, safety, true, steps), initial));
                }
                anyhow::ensure!(
                    r.reached,
                    "stage \"{}\": the elastic model did not reach equilibrium in {} steps",
                    spec.name,
                    r.steps
                );
                r.steps.max(10 * check)
            }
        };
        if say {
            println!("  factor of safety: {response} steps per block");
        }
        let until = |f: f64| Until {
            limit: MAX_BLOCKS * response,
            target: Some(fos.ratio),
            block: Some(response),
            factor: Some(f),
        };
        let (mut stable, mut unstable): (Option<f64>, Option<f64>) = (None, None);
        let mut trials = Vec::new();
        let mut mechanism: Option<State> = None;
        let mut f = 1.0;
        loop {
            let r = self.trial(k, data, &initial, &reduce, Some(f), until(f), hist_interval, hist)?;
            steps += r.steps;
            if r.stopped {
                let safety = Safety {
                    factor: stable,
                    unstable,
                    response_steps: response,
                    trials,
                };
                if let Some(m) = mechanism {
                    self.dev_set_state(m)?;
                }
                return Ok((result(&r, safety, true, steps), initial));
            }
            if say {
                println!(
                    "  factor {f:.4}: {} ({} steps, ratio {:.2e})",
                    if r.reached { "equilibrium" } else { "no equilibrium" },
                    r.steps,
                    r.ratio
                );
            }
            trials.push(Trial {
                factor: f,
                equilibrium: r.reached,
                steps: r.steps,
                ratio: r.ratio,
            });
            if r.reached {
                stable = Some(stable.map_or(f, |s| s.max(f)));
            } else if unstable.is_none_or(|u| f < u) {
                unstable = Some(f);
                mechanism = Some(self.dev_get_state()?);
            }
            let next = match (stable, unstable) {
                (Some(a), Some(b)) => ((b - a) / a > fos.tolerance).then_some(0.5 * (a + b)),
                (Some(a), None) => (a < MAX_FACTOR).then_some(2.0 * a),
                (None, Some(b)) => (b > 1.0 / MAX_FACTOR).then_some(0.5 * b),
                (None, None) => unreachable!(),
            };
            let Some(n) = next else {
                let safety = Safety {
                    factor: stable,
                    unstable,
                    response_steps: response,
                    trials,
                };
                if let Some(m) = mechanism {
                    self.dev_set_state(m)?;
                }
                if say {
                    match (stable, unstable) {
                        (Some(a), Some(b)) => println!("  factor of safety {a:.4} (no equilibrium at {b:.4})"),
                        (Some(a), None) => println!("  factor of safety above {a:.4}"),
                        (None, _) => println!("  factor of safety below {:.4}", 1.0 / MAX_FACTOR),
                    }
                }
                return Ok((result(&r, safety, false, steps), initial));
            };
            f = n;
        }
    }
}
