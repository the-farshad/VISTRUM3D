//! Compute devices. Both run the physics in `kernels/physics.h`: the CPU
//! device through the compiled C++ library, the GPU device through CUDA.

use crate::partition::Part;
use anyhow::Result;
use rayon::prelude::*;

pub const MAT_STRIDE: usize = 40;
/// Material row entries of the van Genuchten retention curve: alpha, n, Sr.
pub const MAT_RETENTION: usize = 36;
/// Zone history variables per zone: accumulated plastic shear strain,
/// accumulated plastic tensile strain, for Cam-clay the preconsolidation
/// pressure and specific volume (0 until set) and for the double-yield
/// model the cap pressure and plastic volumetric strain, for Burgers
/// creep the strain of the Kelvin body (6), and for the Finn model the
/// accumulated compaction, the largest distance of the strain from the
/// last reversal and the deviatoric strain since that reversal (6).
pub const ZV_STRIDE: usize = 10;
pub const ZV_KELVIN: usize = 4;
/// Material row entries holding the offsets of the strain-softening tables.
pub const MAT_TABLES: usize = 16;
pub const MAX_TETS: usize = 10;
pub const ZF_STRIDE: usize = 32;
pub const ST_SHEAR_NOW: i32 = 1;
pub const ST_TENSION_NOW: i32 = 2;
pub const ST_SHEAR_PAST: i32 = 4;
pub const ST_TENSION_PAST: i32 = 8;
pub const ST_JSHEAR_NOW: i32 = 16;
pub const ST_JTENSION_NOW: i32 = 32;
pub const ST_JSHEAR_PAST: i32 = 64;
pub const ST_JTENSION_PAST: i32 = 128;
pub const ST_CAP_NOW: i32 = 256;
pub const ST_CAP_PAST: i32 = 512;
pub const MODEL_NULL: f64 = 0.0;
pub const MODEL_ELASTIC: f64 = 1.0;
pub const MODEL_MOHR: f64 = 2.0;
pub const MODEL_SOFTENING: f64 = 3.0;
pub const MODEL_HOEK: f64 = 4.0;
pub const MODEL_UBIQUITOUS: f64 = 5.0;
pub const MODEL_CAMCLAY: f64 = 6.0;
pub const MODEL_DRUCKER: f64 = 7.0;
pub const MODEL_BURGERS: f64 = 8.0;
pub const MODEL_POWER: f64 = 9.0;
pub const MODEL_DOUBLE: f64 = 10.0;
pub const MODEL_FINN: f64 = 11.0;
/// Material row entries of the Drucker-Prager constants qphi, kphi, qpsi.
pub const MAT_DRUCKER: usize = 20;
/// Material row entries of the creep constants: Burgers Kelvin shear
/// modulus, Kelvin viscosity, Maxwell viscosity; power law A and n; and
/// (entry 23) Mohr-Coulomb yield after the creep step (1) or none (0).
pub const MAT_CREEP: usize = 20;
pub const MAT_CREEP_PLASTIC: usize = 23;
/// Material row entry of the double-yield cap table's offset.
pub const MAT_CAP_TABLE: usize = 20;
/// Material row entries of the Finn model's constants C1 and C2.
pub const MAT_FINN: usize = 20;
/// Material row entry of the tensile strength (after its caps).
pub const MAT_TMAX: usize = 11;
/// Material row entries of the weak plane: normal (3), cohesion, tan
/// friction, tan dilation, tensile strength.
pub const MAT_JOINT: usize = 24;
pub const MAT_BULK: usize = 1;
pub const MAT_SHEAR: usize = 2;
pub const MAT_DENSITY: usize = 7;
pub const MAT_POROSITY: usize = 14;
pub const MAT_MOBILITY: usize = 15;
/// Material row entries for heat: conductivity, heat capacity per unit
/// volume, linear thermal expansion coefficient.
pub const MAT_CONDUCTIVITY: usize = 32;
pub const MAT_HEAT_CAPACITY: usize = 33;
pub const MAT_EXPANSION: usize = 34;
/// Material row entries of the Hoek-Brown constants: ucs, mb, s, a.
pub const MAT_HOEK: usize = 20;
/// Material row entries of the Cam-clay constants: lambda, kappa, M,
/// initial preconsolidation pressure, reference pressure, reference
/// specific volume, Poisson's ratio.
pub const MAT_CAMCLAY: usize = 20;
/// Interface properties per pair (see `interface_pair` in the kernels).
pub const IP_STRIDE: usize = 6;
/// Interface state per pair: opening, dilation opening, shear stress (3),
/// normal stress (compression positive), accumulated slip, ST_* flags.
pub const IV_STRIDE: usize = 8;
pub const IV_SHEAR: usize = 2;
pub const IV_NORMAL: usize = 5;
pub const IV_SLIP: usize = 6;
pub const IV_STATE: usize = 7;

pub mod ffi {
    unsafe extern "C" {
        pub fn vt_zone_update(
            z0: i32,
            z1: i32,
            ztype: *const i32,
            znodes: *const i32,
            zmat: *const i32,
            mat: *const f64,
            tab: *const f64,
            pos: *const f64,
            vel: *const f64,
            pp: *const f64,
            beta: f64,
            zsig: *mut f64,
            zstate: *mut i32,
            zvar: *mut f64,
            zf: *mut f64,
            dt: f64,
            large: i32,
            dynamic: i32,
            temp: *const f64,
            ztemp: *mut f64,
            cdt: f64,
            sat: *const f64,
        );
        pub fn vt_zone_heat(
            z0: i32,
            z1: i32,
            ztype: *const i32,
            znodes: *const i32,
            zmat: *const i32,
            mat: *const f64,
            pos: *const f64,
            temp: *const f64,
            zf: *mut f64,
        );
        pub fn vt_zone_heat_capacity(
            z0: i32,
            z1: i32,
            ztype: *const i32,
            znodes: *const i32,
            zmat: *const i32,
            mat: *const f64,
            pos: *const f64,
            out: *mut f64,
        );
        pub fn vt_node_heat(
            n0: i32,
            n1: i32,
            temp: *mut f64,
            fsum: *mut f64,
            ta: *const f64,
            qext: *const f64,
            hconv: *const f64,
            tinf: *const f64,
            tfix: *const i32,
            unb: *mut f64,
            tw: *const f64,
            pp: *mut f64,
            sat: *mut f64,
            ua: *const f64,
            ub: *const f64,
            pfix: *const i32,
            ret: *const f64,
        );
        pub fn vt_zone_flow(
            z0: i32,
            z1: i32,
            ztype: *const i32,
            znodes: *const i32,
            zmat: *const i32,
            mat: *const f64,
            pos: *const f64,
            pp: *const f64,
            sat: *const f64,
            wx: f64,
            wy: f64,
            wz: f64,
            zf: *mut f64,
        );
        pub fn vt_zone_fluid(
            z0: i32,
            z1: i32,
            ztype: *const i32,
            znodes: *const i32,
            zmat: *const i32,
            mat: *const f64,
            pos: *const f64,
            wx: f64,
            wy: f64,
            wz: f64,
            out: *mut f64,
        );
        pub fn vt_node_flow(
            n0: i32,
            n1: i32,
            pp: *mut f64,
            sat: *mut f64,
            fsum: *const f64,
            fa: *const f64,
            fb: *const f64,
            pfix: *const i32,
            unb: *mut f64,
            qsrc: *const f64,
            ret: *const f64,
            steady: i32,
        );
        pub fn vt_zone_mass(
            z0: i32,
            z1: i32,
            ztype: *const i32,
            znodes: *const i32,
            zmat: *const i32,
            mat: *const f64,
            pos: *const f64,
            mass_factor: f64,
            kw: f64,
            zs: *const f64,
            out: *mut f64,
        );
        pub fn vt_zone_stress_norm(
            z0: i32,
            z1: i32,
            ztype: *const i32,
            znodes: *const i32,
            zsig: *const f64,
            pp: *const f64,
            out: *mut f64,
        );
        pub fn vt_zone_volume(
            z0: i32,
            z1: i32,
            ztype: *const i32,
            znodes: *const i32,
            zmat: *const i32,
            mat: *const f64,
            pos: *const f64,
            vel: *const f64,
            dt: f64,
            zf: *mut f64,
        );
        pub fn vt_node_gather(
            n0: i32,
            n1: i32,
            off: *const i64,
            adj: *const i64,
            zf: *const f64,
            fext: *const f64,
            fsum: *mut f64,
        );
        pub fn vt_node_update(
            n0: i32,
            n1: i32,
            vel: *mut f64,
            disp: *mut f64,
            fsum: *const f64,
            mass: *const f64,
            fix: *const i32,
            vfix: *const f64,
            vmot: *const i32,
            mval: *const f64,
            qd: *const f64,
            dt: f64,
            alpha: f64,
            unb: *mut f64,
            pos: *mut f64,
        );
        pub fn vt_node_dynamic(
            n0: i32,
            n1: i32,
            fsum: *mut f64,
            vel: *const f64,
            mass: *const f64,
            ra: f64,
            qin: *const f64,
            qmot: *const i32,
            fdyn: *const f64,
            fmot: *const i32,
            mval: *const f64,
            ffl: *const i32,
            ffw: *const f64,
            ffa: *const f64,
            ffd: *const f64,
            ffo: i32,
        );
        pub fn vt_node_combine(
            i0: i32,
            i1: i32,
            nodes: *const i32,
            off: *const i32,
            src: *const i64,
            fext: *const f64,
            zf: *const f64,
            buf: *const f64,
            fsum: *mut f64,
        );
        pub fn vt_interface_pair(
            k0: i32,
            k1: i32,
            pairs: *const i32,
            geom: *const f64,
            prop: *const f64,
            vel: *const f64,
            pp: *const f64,
            dt: f64,
            ivar: *mut f64,
            iforce: *mut f64,
        );
        pub fn vt_interface_node(
            m0: i32,
            m1: i32,
            nodes: *const i32,
            off: *const i32,
            ent: *const i32,
            iforce: *const f64,
            fsum: *mut f64,
        );
        pub fn vt_link_gather(
            k0: i32,
            k1: i32,
            lzone: *const i32,
            lw: *const f64,
            lt: *const f64,
            ztype: *const i32,
            znodes: *const i32,
            vel: *const f64,
            zsig: *const f64,
            out: *mut f64,
        );
        pub fn vt_link_node(
            m0: i32,
            m1: i32,
            nodes: *const i32,
            off: *const i32,
            ent: *const i32,
            ew: *const f64,
            lforce: *const f64,
            fsum: *mut f64,
        );
        pub fn vt_eig3(s: *const f64, d: *mut f64, v: *mut f64);
        pub fn vt_mohr_coulomb(s: *mut f64, de: *const f64, m: *const f64) -> i32;
        pub fn vt_sin(x: f64) -> f64;
        pub fn vt_log(x: f64) -> f64;
        pub fn vt_exp(x: f64) -> f64;
        pub fn vt_tet_gradients(p: *const f64, g: *mut f64) -> f64;
        pub fn vt_tet_node(t: i32, ov: i32, tet: i32, k: i32) -> i32;
        pub fn vt_overlays(t: i32) -> i32;
        pub fn vt_tets_per_overlay(t: i32) -> i32;
    }
}

/// One row of the material table, including the derived Mohr-Coulomb
/// constants that the kernels use (angles in radians).
#[allow(clippy::too_many_arguments)]
pub fn material_row(
    model: f64,
    bulk: f64,
    shear: f64,
    cohesion: f64,
    friction: f64,
    dilation: f64,
    tension: f64,
    density: f64,
) -> [f64; MAT_STRIDE] {
    let nphi = (1.0 + friction.sin()) / (1.0 - friction.sin());
    let npsi = (1.0 + dilation.sin()) / (1.0 - dilation.sin());
    let tmax = if friction > 0.0 {
        tension.min(cohesion / friction.tan())
    } else {
        tension
    };
    let mut r = [0.0; MAT_STRIDE];
    r[MAT_TABLES..MAT_TABLES + 4].fill(-1.0);
    r[..14].copy_from_slice(&[
        model,
        bulk,
        shear,
        cohesion,
        friction,
        dilation,
        tension,
        density,
        nphi,
        nphi.sqrt(),
        npsi,
        tmax,
        (1.0 + nphi * nphi).sqrt() + nphi,
        tmax * nphi - 2.0 * cohesion * nphi.sqrt(),
    ]);
    r
}

/// The product of the symmetric matrix d (xx, yy, zz, xy, yz, zx) with v.
pub fn sym_mul(d: &[f64], v: &[f64], out: &mut [f64; 3]) {
    out[0] = d[0] * v[0] + d[3] * v[1] + d[5] * v[2];
    out[1] = d[3] * v[0] + d[1] * v[1] + d[4] * v[2];
    out[2] = d[5] * v[0] + d[4] * v[1] + d[2] * v[2];
}

/// Per-corner masses (at `mass_factor`, with the stiffness of pore water
/// `kw` and, in large strain, of the zone stresses bounded by `zs`) and
/// volumes of the zones at coordinates `pos` (see `zone_mass` in the
/// kernels), computed in parallel.
#[allow(clippy::too_many_arguments)]
pub fn zone_mass(
    sub: &Part,
    pos: &[f64],
    zmat: &[i32],
    mat: &[f64],
    mass_factor: f64,
    kw: f64,
    zs: Option<&[f64]>,
) -> Vec<f64> {
    let nz = sub.zone_count();
    let mut out = vec![0.0; ZF_STRIDE * nz];
    let o = Ptr(out.as_mut_ptr());
    let zs = Ptr(zs.map_or(std::ptr::null(), |z| z.as_ptr()) as *mut f64);
    // Each chunk writes only the entries of its own zones.
    for_chunks(nz, ZONE_CHUNK, |a, b| unsafe {
        ffi::vt_zone_mass(
            a,
            b,
            sub.ztype.as_ptr(),
            sub.znodes.as_ptr(),
            zmat.as_ptr(),
            mat.as_ptr(),
            pos.as_ptr(),
            mass_factor,
            kw,
            zs.get(),
            o.get(),
        )
    });
    out
}

/// Per-corner heat conductance, heat capacity and volume of the zones (see
/// `zone_heat_capacity` in the kernels), computed in parallel.
pub fn zone_heat_capacity(sub: &Part, pos: &[f64], zmat: &[i32], mat: &[f64]) -> Vec<f64> {
    let nz = sub.zone_count();
    let mut out = vec![0.0; ZF_STRIDE * nz];
    let o = Ptr(out.as_mut_ptr());
    for_chunks(nz, ZONE_CHUNK, |a, b| unsafe {
        ffi::vt_zone_heat_capacity(a, b, sub.ztype.as_ptr(), sub.znodes.as_ptr(), zmat.as_ptr(), mat.as_ptr(), pos.as_ptr(), o.get())
    });
    out
}

/// Bounds on the zones' stress magnitudes (see `zone_stress_norm` in the
/// kernels), from tetrahedron stresses and grid-point pore pressures (none:
/// a dry model).
pub fn stress_norms(sub: &Part, zsig: &[f64], pp: Option<&[f64]>) -> Vec<f64> {
    let nz = sub.zone_count();
    let mut out = vec![0.0; nz];
    let o = Ptr(out.as_mut_ptr());
    let pp = Ptr(pp.map_or(std::ptr::null(), |p| p.as_ptr()) as *mut f64);
    for_chunks(nz, ZONE_CHUNK, |a, b| unsafe {
        ffi::vt_zone_stress_norm(a, b, sub.ztype.as_ptr(), sub.znodes.as_ptr(), zsig.as_ptr(), pp.get(), o.get())
    });
    out
}

/// Principal stresses (ascending, tension positive) of a symmetric tensor.
pub fn principal(s: &[f64; 6]) -> [f64; 3] {
    let mut d = [0.0; 3];
    let mut v = [0.0; 9];
    unsafe { ffi::vt_eig3(s.as_ptr(), d.as_mut_ptr(), v.as_mut_ptr()) };
    d
}

/// Per-stage data: materials, masses, external forces and fixities.
#[derive(Clone, Debug, Default)]
pub struct StageData {
    pub zmat: Vec<i32>,
    pub mat: Vec<f64>,
    /// Grid-point masses, one per direction.
    pub mass: Vec<f64>,
    pub fext: Vec<f64>,
    pub fix: Vec<i32>,
    pub vfix: Vec<f64>,
    pub dt: f64,
    pub damping: f64,
    /// Property tables of the strain-softening materials (see the kernels).
    pub tab: Vec<f64>,
    /// The model has pore water: zone forces use the total stress.
    pub water: bool,
    pub iface: InterfaceData,
    pub links: LinkData,
    pub contact: ContactData,
    /// Large strain: the grid points carry the coordinates along, and the
    /// zones turn their stresses with their spin.
    pub large_strain: bool,
    /// Temperature changes strain the zones (a model with thermal
    /// expansion).
    pub thermal_strain: bool,
}

/// Data of a heat conduction calculation (see `node_heat` in the kernels),
/// per grid point.
#[derive(Clone, Debug, Default)]
pub struct ThermalData {
    /// Temperature change per unit heat (time step / heat capacity, or a
    /// local pseudo step in steady state; 0: not conducting).
    pub ta: Vec<f64>,
    /// Applied heat (fluxes and sources), convection coefficient times
    /// area, and ambient temperature.
    pub qext: Vec<f64>,
    pub hconv: Vec<f64>,
    pub tinf: Vec<f64>,
    /// Fixed temperature.
    pub tfix: Vec<i32>,
    /// Thermal pressurization: water volume per unit temperature change
    /// that expands into the pores of each grid point (empty: none; the
    /// device's flow data then give the undrained response).
    pub tw: Vec<f64>,
}

/// Links of structural nodes to the zones they lie in (see `link_gather`
/// and `link_node` in the kernels); the same links, in the same order, on
/// every rank.
#[derive(Clone, Debug, Default)]
pub struct LinkData {
    /// Per link: the local zone if this rank owns it (-1: another rank's),
    /// the weights of its 8 corners, and the element tangent (lines) or
    /// twice its normal (surfaces).
    pub lzone: Vec<i32>,
    pub lw: Vec<f64>,
    pub lt: Vec<f64>,
    /// Local grid points of the links' zones and their entries
    /// `ent[off[m]..off[m + 1]]` (link) with weights `ew`.
    pub nodes: Vec<i32>,
    pub off: Vec<i32>,
    pub ent: Vec<i32>,
    pub ew: Vec<f64>,
}

impl LinkData {
    pub fn link_count(&self) -> usize {
        self.lzone.len()
    }
}

/// Local grid points of the large-sliding contacts (see `contact`), in the
/// order of the contacts' points: their velocities and pore pressures are
/// gathered every step (`node_pick` in the kernels) and the contact forces
/// added to them (`link_node`, one entry each).
#[derive(Clone, Debug, Default)]
pub struct ContactData {
    pub nodes: Vec<i32>,
    pub off: Vec<i32>,
    pub ent: Vec<i32>,
    pub ew: Vec<f64>,
}

impl ContactData {
    pub fn new(nodes: Vec<i32>) -> ContactData {
        let n = nodes.len() as i32;
        ContactData {
            off: (0..=n).collect(),
            ent: (0..n).collect(),
            ew: vec![1.0; nodes.len()],
            nodes,
        }
    }
}

/// Interface springs of a stage (see `interface_pair` in the kernels).
#[derive(Clone, Debug, Default)]
pub struct InterfaceData {
    /// Local grid points of each pair (first side, second side).
    pub pairs: Vec<i32>,
    /// Per pair: unit normal from the first side to the second, and area (0:
    /// inactive).
    pub geom: Vec<f64>,
    /// Per pair: IP_STRIDE properties.
    pub prop: Vec<f64>,
    /// Grid points of the pairs and their entries `ent[off[m]..off[m + 1]]`
    /// (2 * pair + side).
    pub nodes: Vec<i32>,
    pub off: Vec<i32>,
    pub ent: Vec<i32>,
}

impl InterfaceData {
    pub fn pair_count(&self) -> usize {
        self.pairs.len() / 2
    }
}

/// Grid-point pore pressure conditions (see `node_flow` in the kernels).
pub const PF_FREE: i32 = 0;
pub const PF_FIXED: i32 = 1;
pub const PF_SEEPAGE: i32 = 2;

/// Data of a fluid flow calculation.
#[derive(Clone, Debug, Default)]
pub struct FlowData {
    /// PF_FREE, PF_FIXED or PF_SEEPAGE per grid point.
    pub pfix: Vec<i32>,
    /// Pore pressure change per unit inflow volume (time step / storage) and
    /// saturation change per unit inflow volume (time step / pore volume).
    pub fa: Vec<f64>,
    pub fb: Vec<f64>,
    /// The same per unit volume of water expelled by the skeleton in an
    /// undrained mechanical step (1 / storage and 1 / pore volume).
    pub ua: Vec<f64>,
    pub ub: Vec<f64>,
    /// Water density times gravity.
    pub w: [f64; 3],
    /// Water entering each grid point from wells and recharge (volume per
    /// unit time; negative: pumped out).
    pub qsrc: Vec<f64>,
    /// Retention curve of each grid point: alpha (0: none), n, residual
    /// saturation and smallest effective saturation (empty: no grid point
    /// has one).
    pub ret: Vec<f64>,
    /// Steady-state flow (local pseudo time steps).
    pub steady: bool,
    /// The flow the weight of the water drives through the grid points at
    /// full permeability (summed over the model): with the gross flows, the
    /// scale of the flow ratio, so that a state without flow converges.
    pub scale: f64,
}

/// Data of a dynamic stage (see `node_dynamic` in the kernels).
#[derive(Clone, Debug, Default)]
pub struct DynamicData {
    /// Rayleigh damping: mass- and stiffness-proportional coefficients.
    pub ra: f64,
    pub beta: f64,
    /// Quiet boundaries: the dashpot matrix (see `node_update` in the
    /// kernels), and the input force per unit motion value and its motion
    /// (-1: none) per grid point.
    pub qd: Vec<f64>,
    pub qin: Vec<f64>,
    pub qmot: Vec<i32>,
    /// Time-varying load and its motion per grid point.
    pub fdyn: Vec<f64>,
    pub fmot: Vec<i32>,
    /// Motion of the prescribed velocity per grid point.
    pub vmot: Vec<i32>,
    /// Free field: column level below each grid point (-1: none), the
    /// fraction of the way to the next level, the area vector and dashpot
    /// matrix of its side faces (one entry when there is no free field),
    /// and where the column's values start among the motion values.
    pub ffl: Vec<i32>,
    pub ffw: Vec<f64>,
    pub ffa: Vec<f64>,
    pub ffd: Vec<f64>,
    pub ffo: i32,
}

/// Mechanical state of a subdomain.
#[derive(Clone, Debug, Default)]
pub struct State {
    pub vel: Vec<f64>,
    pub disp: Vec<f64>,
    /// Stress of every tetrahedron: MAX_TETS x 6 per zone.
    pub zsig: Vec<f64>,
    pub zstate: Vec<i32>,
    /// History variables: ZV_STRIDE per zone.
    pub zvar: Vec<f64>,
    /// Pore pressure (compression positive) and saturation of every grid
    /// point.
    pub pp: Vec<f64>,
    pub sat: Vec<f64>,
    /// Interface state: IV_STRIDE per pair.
    pub ivar: Vec<f64>,
    /// State of the structural elements (the same on every rank; kept by
    /// the solver, not the device).
    pub sel: Vec<f64>,
    /// State of the large-sliding contacts (see `contact`; the same on
    /// every rank, kept by the solver).
    pub cvar: Vec<f64>,
    /// Coordinates of the grid points (they move in large strain).
    pub pos: Vec<f64>,
    /// Temperatures of the grid points, and those of the zones that their
    /// stresses last saw (for thermal strains).
    pub temp: Vec<f64>,
    pub ztemp: Vec<f64>,
}

impl State {
    pub fn zeros(sub: &Part) -> State {
        State {
            ivar: vec![0.0; IV_STRIDE * sub.ipairs.len()],
            sel: Vec::new(),
            cvar: Vec::new(),
            vel: vec![0.0; 3 * sub.node_count()],
            disp: vec![0.0; 3 * sub.node_count()],
            zsig: vec![0.0; MAX_TETS * 6 * sub.zone_count()],
            zstate: vec![0; sub.zone_count()],
            zvar: vec![0.0; ZV_STRIDE * sub.zone_count()],
            pp: vec![0.0; sub.node_count()],
            sat: vec![0.0; sub.node_count()],
            pos: sub.pos.clone(),
            temp: vec![0.0; sub.node_count()],
            ztemp: vec![0.0; sub.zone_count()],
        }
    }
}

pub trait Device {
    fn describe(&self) -> String;
    fn set_stage(&mut self, s: &StageData) -> Result<()>;
    /// Take over the state (the caller keeps no copy during the stage).
    fn set_state(&mut self, s: State) -> Result<()>;
    fn get_state(&mut self) -> Result<State>;
    /// The state at the end of a stage; the device need not keep it (the
    /// next stage sets a state again).
    fn take_state(&mut self) -> Result<State> {
        self.get_state()
    }
    fn get_displacement(&mut self) -> Result<Vec<f64>>;
    fn get_velocity(&mut self) -> Result<Vec<f64>>;
    /// Coordinates of the grid points.
    fn get_positions(&mut self) -> Result<Vec<f64>>;
    /// Bounds on the zones' stress magnitudes (see `stress_norms`).
    fn stress_norms(&mut self) -> Result<Vec<f64>>;
    /// Grid-point force sums of the last step (fx, fy, fz, |f| per point).
    fn get_forces(&mut self) -> Result<Vec<f64>>;
    /// Zone update and per-grid-point sums of this rank's zones.
    fn compute_forces(&mut self) -> Result<()>;
    /// Copy the forces of the zone corners at shared grid points into `buf`
    /// (see `partition::Assembly`).
    fn pack(&mut self, buf: &mut [f64]) -> Result<()>;
    /// Totals at shared grid points with the neighbors' corner forces in
    /// `buf`, added in global zone order.
    fn combine(&mut self, buf: &[f64]) -> Result<()>;
    /// Add the forces of the interface springs to the grid-point sums
    /// (after `combine`), updating the springs for the step.
    fn interface_forces(&mut self) -> Result<()>;
    /// Add the forces of the structural links (3 per link) to the
    /// grid-point sums.
    fn link_forces(&mut self, f: &[f64]) -> Result<()>;
    /// Velocity and confining stress at the links of the zones this rank
    /// owns (4 per link, 0 for the others).
    fn link_gather(&mut self) -> Result<Vec<f64>>;
    /// Velocity and pore pressure of the contacts' grid points (4 each).
    fn contact_gather(&mut self) -> Result<Vec<f64>>;
    /// Add the contact forces (3 per contact grid point).
    fn contact_forces(&mut self, f: &[f64]) -> Result<()>;
    fn update_nodes(&mut self) -> Result<()>;
    /// Sums of unbalanced and applied force magnitudes over owned grid points
    /// (after a flow step: of net and gross inflows).
    fn ratio_sums(&mut self) -> Result<(f64, f64)>;
    fn set_flow(&mut self, f: &FlowData) -> Result<()>;
    /// Zone inflows and their per-grid-point sums of this rank's zones
    /// (`pack` and `combine` then work on these instead of forces).
    fn compute_flow(&mut self) -> Result<()>;
    /// The same for the water the skeleton expels in the coming mechanical
    /// step (undrained).
    fn compute_volume_change(&mut self) -> Result<()>;
    /// Pore pressures and saturation from the sums: of a flow step, or
    /// (`undrained`) of the skeleton's volume change.
    fn update_pressures(&mut self, undrained: bool) -> Result<()>;
    fn get_pore_pressure(&mut self) -> Result<Vec<f64>>;
    /// Dynamic stage data (none: a static stage).
    fn set_dynamic(&mut self, d: Option<&DynamicData>) -> Result<()>;
    /// Current values of the motions (dynamic stages).
    fn set_motion(&mut self, values: &[f64]) -> Result<()>;
    fn set_thermal(&mut self, t: &ThermalData) -> Result<()>;
    /// Zone heat inflows and their per-grid-point sums of this rank's zones
    /// (`pack` and `combine` then work on these instead of forces).
    fn compute_heat(&mut self) -> Result<()>;
    /// Temperatures from the heat sums of a conduction step.
    fn update_temperatures(&mut self) -> Result<()>;
    fn get_temperature(&mut self) -> Result<Vec<f64>>;
    /// Creep time per mechanical step (0: creep models respond elastically).
    fn set_creep_step(&mut self, dt: f64) -> Result<()>;
}

#[derive(Clone, Copy)]
struct Ptr<T>(*mut T);
unsafe impl<T> Send for Ptr<T> {}
unsafe impl<T> Sync for Ptr<T> {}
impl<T> Ptr<T> {
    fn get(self) -> *mut T {
        self.0
    }
}

/// Work items per parallel task: zone updates take about a microsecond each,
/// grid-point sums and updates a few nanoseconds.
const ZONE_CHUNK: usize = 256;
const NODE_CHUNK: usize = 16384;

pub struct CpuDevice {
    ztype: Vec<i32>,
    znodes: Vec<i32>,
    off: Vec<i64>,
    adj: Vec<i64>,
    owned: Vec<i32>,
    asm: crate::partition::Assembly,
    stage: StageData,
    flow: FlowData,
    thermal: ThermalData,
    dynamic: Option<DynamicData>,
    mval: Vec<f64>,
    /// The corner and grid-point sums hold inflows, not forces.
    fluid: bool,
    st: State,
    zf: Vec<f64>,
    fsum: Vec<f64>,
    unb: Vec<f64>,
    iforce: Vec<f64>,
    creep_dt: f64,
}

impl CpuDevice {
    pub fn new(sub: &Part) -> CpuDevice {
        CpuDevice {
            ztype: sub.ztype.clone(),
            znodes: sub.znodes.clone(),
            off: sub.off.clone(),
            adj: sub.adj.clone(),
            owned: sub.owned.clone(),
            asm: sub.assembly(),
            stage: StageData::default(),
            flow: FlowData::default(),
            thermal: ThermalData::default(),
            dynamic: None,
            mval: vec![0.0],
            fluid: false,
            st: State::zeros(sub),
            zf: vec![0.0; ZF_STRIDE * sub.zone_count()],
            fsum: vec![0.0; 4 * sub.node_count()],
            unb: vec![0.0; sub.node_count()],
            iforce: vec![0.0; 3 * sub.ipairs.len()],
            creep_dt: 0.0,
        }
    }
}

/// Run `f` on index ranges of at most `chunk` items, in parallel when there
/// is more than one range.
fn for_chunks(n: usize, chunk: usize, f: impl Fn(i32, i32) + Sync + Send) {
    if n <= chunk {
        f(0, n as i32);
        return;
    }
    (0..n.div_ceil(chunk))
        .into_par_iter()
        .for_each(|c| f((c * chunk) as i32, ((c + 1) * chunk).min(n) as i32));
}

impl Device for CpuDevice {
    fn describe(&self) -> String {
        format!("CPU ({} threads)", rayon::current_num_threads())
    }
    fn set_stage(&mut self, s: &StageData) -> Result<()> {
        self.stage = s.clone();
        Ok(())
    }
    fn set_state(&mut self, s: State) -> Result<()> {
        self.st = s;
        Ok(())
    }
    fn get_state(&mut self) -> Result<State> {
        Ok(self.st.clone())
    }
    fn take_state(&mut self) -> Result<State> {
        Ok(std::mem::take(&mut self.st))
    }
    fn get_displacement(&mut self) -> Result<Vec<f64>> {
        Ok(self.st.disp.clone())
    }
    fn get_velocity(&mut self) -> Result<Vec<f64>> {
        Ok(self.st.vel.clone())
    }
    fn get_positions(&mut self) -> Result<Vec<f64>> {
        Ok(self.st.pos.clone())
    }
    fn stress_norms(&mut self) -> Result<Vec<f64>> {
        let nz = self.ztype.len();
        let mut out = vec![0.0; nz];
        let o = Ptr(out.as_mut_ptr());
        let pp = Ptr(if self.stage.water { self.st.pp.as_ptr() } else { std::ptr::null() } as *mut f64);
        let (ztype, znodes, zsig) = (&self.ztype, &self.znodes, &self.st.zsig);
        for_chunks(nz, ZONE_CHUNK, |a, b| unsafe {
            ffi::vt_zone_stress_norm(a, b, ztype.as_ptr(), znodes.as_ptr(), zsig.as_ptr(), pp.get(), o.get())
        });
        Ok(out)
    }
    fn get_forces(&mut self) -> Result<Vec<f64>> {
        Ok(self.fsum.clone())
    }
    fn compute_forces(&mut self) -> Result<()> {
        self.fluid = false;
        let nz = self.ztype.len();
        let (zsig, zstate, zvar, zf) = (
            Ptr(self.st.zsig.as_mut_ptr()),
            Ptr(self.st.zstate.as_mut_ptr()),
            Ptr(self.st.zvar.as_mut_ptr()),
            Ptr(self.zf.as_mut_ptr()),
        );
        let s = &self.stage;
        let (ztype, znodes, pos, vel) = (&self.ztype, &self.znodes, &self.st.pos, &self.st.vel);
        let pp = Ptr(if s.water { self.st.pp.as_mut_ptr() } else { std::ptr::null_mut() });
        let sat = Ptr(if s.water { self.st.sat.as_mut_ptr() } else { std::ptr::null_mut() });
        let (temp, ztemp) = if s.thermal_strain {
            (Ptr(self.st.temp.as_mut_ptr()), Ptr(self.st.ztemp.as_mut_ptr()))
        } else {
            (Ptr(std::ptr::null_mut()), Ptr(std::ptr::null_mut()))
        };
        let beta = self.dynamic.as_ref().map_or(0.0, |d| d.beta);
        let dynamic = self.dynamic.is_some() as i32;
        let cdt = self.creep_dt;
        // Each chunk writes only the entries of its own zones.
        for_chunks(nz, ZONE_CHUNK, |a, b| unsafe {
            ffi::vt_zone_update(
                a,
                b,
                ztype.as_ptr(),
                znodes.as_ptr(),
                s.zmat.as_ptr(),
                s.mat.as_ptr(),
                s.tab.as_ptr(),
                pos.as_ptr(),
                vel.as_ptr(),
                pp.get(),
                beta,
                zsig.get(),
                zstate.get(),
                zvar.get(),
                zf.get(),
                s.dt,
                s.large_strain as i32,
                dynamic,
                temp.get(),
                ztemp.get(),
                cdt,
                sat.get(),
            )
        });
        let nn = self.off.len() - 1;
        let fsum = Ptr(self.fsum.as_mut_ptr());
        let (off, adj, zf, fext) = (&self.off, &self.adj, &self.zf, &self.stage.fext);
        for_chunks(nn, NODE_CHUNK, |a, b| unsafe {
            ffi::vt_node_gather(
                a,
                b,
                off.as_ptr(),
                adj.as_ptr(),
                zf.as_ptr(),
                fext.as_ptr(),
                fsum.get(),
            )
        });
        Ok(())
    }
    fn pack(&mut self, buf: &mut [f64]) -> Result<()> {
        self.asm.pack(&self.zf, buf);
        Ok(())
    }
    fn combine(&mut self, buf: &[f64]) -> Result<()> {
        let a = &self.asm;
        let fext = if self.fluid { std::ptr::null() } else { self.stage.fext.as_ptr() };
        unsafe {
            ffi::vt_node_combine(
                0,
                a.nodes.len() as i32,
                a.nodes.as_ptr(),
                a.off.as_ptr(),
                a.src.as_ptr(),
                fext,
                self.zf.as_ptr(),
                buf.as_ptr(),
                self.fsum.as_mut_ptr(),
            )
        };
        Ok(())
    }
    fn interface_forces(&mut self) -> Result<()> {
        let d = &self.stage.iface;
        let np = d.pair_count();
        if np == 0 {
            return Ok(());
        }
        let (ivar, iforce) = (Ptr(self.st.ivar.as_mut_ptr()), Ptr(self.iforce.as_mut_ptr()));
        let pp = if self.stage.water { self.st.pp.as_ptr() } else { std::ptr::null() };
        let pp = Ptr(pp as *mut f64);
        let (vel, dt) = (&self.st.vel, self.stage.dt);
        for_chunks(np, NODE_CHUNK, |a, b| unsafe {
            ffi::vt_interface_pair(
                a,
                b,
                d.pairs.as_ptr(),
                d.geom.as_ptr(),
                d.prop.as_ptr(),
                vel.as_ptr(),
                pp.get(),
                dt,
                ivar.get(),
                iforce.get(),
            )
        });
        let fsum = Ptr(self.fsum.as_mut_ptr());
        let iforce = &self.iforce;
        for_chunks(d.nodes.len(), NODE_CHUNK, |a, b| unsafe {
            ffi::vt_interface_node(
                a,
                b,
                d.nodes.as_ptr(),
                d.off.as_ptr(),
                d.ent.as_ptr(),
                iforce.as_ptr(),
                fsum.get(),
            )
        });
        Ok(())
    }
    fn link_forces(&mut self, f: &[f64]) -> Result<()> {
        let d = &self.stage.links;
        let fsum = Ptr(self.fsum.as_mut_ptr());
        for_chunks(d.nodes.len(), NODE_CHUNK, |a, b| unsafe {
            ffi::vt_link_node(
                a,
                b,
                d.nodes.as_ptr(),
                d.off.as_ptr(),
                d.ent.as_ptr(),
                d.ew.as_ptr(),
                f.as_ptr(),
                fsum.get(),
            )
        });
        Ok(())
    }
    fn contact_gather(&mut self) -> Result<Vec<f64>> {
        let d = &self.stage.contact;
        let pp = if self.stage.water { Some(&self.st.pp) } else { None };
        let mut out = vec![0.0; 4 * d.nodes.len()];
        for (o, &n) in out.chunks_mut(4).zip(&d.nodes) {
            let n = n as usize;
            o[..3].copy_from_slice(&self.st.vel[3 * n..3 * n + 3]);
            o[3] = pp.map_or(0.0, |p| p[n]);
        }
        Ok(out)
    }
    fn contact_forces(&mut self, f: &[f64]) -> Result<()> {
        let d = &self.stage.contact;
        let fsum = Ptr(self.fsum.as_mut_ptr());
        for_chunks(d.nodes.len(), NODE_CHUNK, |a, b| unsafe {
            ffi::vt_link_node(a, b, d.nodes.as_ptr(), d.off.as_ptr(), d.ent.as_ptr(), d.ew.as_ptr(), f.as_ptr(), fsum.get())
        });
        Ok(())
    }
    fn link_gather(&mut self) -> Result<Vec<f64>> {
        let d = &self.stage.links;
        let mut out = vec![0.0; 4 * d.link_count()];
        let o = Ptr(out.as_mut_ptr());
        let (ztype, znodes, vel, zsig) = (&self.ztype, &self.znodes, &self.st.vel, &self.st.zsig);
        for_chunks(d.link_count(), NODE_CHUNK, |a, b| unsafe {
            ffi::vt_link_gather(
                a,
                b,
                d.lzone.as_ptr(),
                d.lw.as_ptr(),
                d.lt.as_ptr(),
                ztype.as_ptr(),
                znodes.as_ptr(),
                vel.as_ptr(),
                zsig.as_ptr(),
                o.get(),
            )
        });
        Ok(out)
    }
    fn update_nodes(&mut self) -> Result<()> {
        let nn = self.off.len() - 1;
        let (vel, disp, unb) = (
            Ptr(self.st.vel.as_mut_ptr()),
            Ptr(self.st.disp.as_mut_ptr()),
            Ptr(self.unb.as_mut_ptr()),
        );
        let s = &self.stage;
        let pos = Ptr(if s.large_strain { self.st.pos.as_mut_ptr() } else { std::ptr::null_mut() });
        let mval = &self.mval;
        if let Some(d) = &self.dynamic {
            let fsum = Ptr(self.fsum.as_mut_ptr());
            for_chunks(nn, NODE_CHUNK, |a, b| unsafe {
                ffi::vt_node_dynamic(
                    a,
                    b,
                    fsum.get(),
                    vel.get(),
                    s.mass.as_ptr(),
                    d.ra,
                    d.qin.as_ptr(),
                    d.qmot.as_ptr(),
                    d.fdyn.as_ptr(),
                    d.fmot.as_ptr(),
                    mval.as_ptr(),
                    d.ffl.as_ptr(),
                    d.ffw.as_ptr(),
                    d.ffa.as_ptr(),
                    d.ffd.as_ptr(),
                    d.ffo,
                )
            });
        }
        let d = self.dynamic.as_ref();
        let vmot = Ptr(d.map_or(std::ptr::null(), |d| d.vmot.as_ptr()) as *mut i32);
        let qd = Ptr(d.map_or(std::ptr::null(), |d| d.qd.as_ptr()) as *mut f64);
        let fsum = &self.fsum;
        for_chunks(nn, NODE_CHUNK, |a, b| unsafe {
            ffi::vt_node_update(
                a,
                b,
                vel.get(),
                disp.get(),
                fsum.as_ptr(),
                s.mass.as_ptr(),
                s.fix.as_ptr(),
                s.vfix.as_ptr(),
                vmot.get(),
                mval.as_ptr(),
                qd.get(),
                s.dt,
                s.damping,
                unb.get(),
                pos.get(),
            )
        });
        Ok(())
    }
    fn ratio_sums(&mut self) -> Result<(f64, f64)> {
        let mut u = 0.0;
        let mut a = 0.0;
        for n in 0..self.unb.len() {
            if self.owned[n] != 0 {
                u += self.unb[n];
                a += self.fsum[4 * n + 3];
            }
        }
        Ok((u, a))
    }
    fn set_flow(&mut self, f: &FlowData) -> Result<()> {
        self.flow = f.clone();
        Ok(())
    }
    fn compute_flow(&mut self) -> Result<()> {
        self.fluid = true;
        let nz = self.ztype.len();
        let zf = Ptr(self.zf.as_mut_ptr());
        let (s, w) = (&self.stage, self.flow.w);
        let (ztype, znodes, pos, pp, sat) =
            (&self.ztype, &self.znodes, &self.st.pos, &self.st.pp, &self.st.sat);
        for_chunks(nz, ZONE_CHUNK, |a, b| unsafe {
            ffi::vt_zone_flow(
                a,
                b,
                ztype.as_ptr(),
                znodes.as_ptr(),
                s.zmat.as_ptr(),
                s.mat.as_ptr(),
                pos.as_ptr(),
                pp.as_ptr(),
                sat.as_ptr(),
                w[0],
                w[1],
                w[2],
                zf.get(),
            )
        });
        let nn = self.off.len() - 1;
        let fsum = Ptr(self.fsum.as_mut_ptr());
        let (off, adj, zf) = (&self.off, &self.adj, &self.zf);
        for_chunks(nn, NODE_CHUNK, |a, b| unsafe {
            ffi::vt_node_gather(a, b, off.as_ptr(), adj.as_ptr(), zf.as_ptr(), std::ptr::null(), fsum.get())
        });
        Ok(())
    }
    fn compute_volume_change(&mut self) -> Result<()> {
        self.fluid = true;
        let nz = self.ztype.len();
        let zf = Ptr(self.zf.as_mut_ptr());
        let s = &self.stage;
        let (ztype, znodes, pos, vel) = (&self.ztype, &self.znodes, &self.st.pos, &self.st.vel);
        for_chunks(nz, ZONE_CHUNK, |a, b| unsafe {
            ffi::vt_zone_volume(
                a,
                b,
                ztype.as_ptr(),
                znodes.as_ptr(),
                s.zmat.as_ptr(),
                s.mat.as_ptr(),
                pos.as_ptr(),
                vel.as_ptr(),
                s.dt,
                zf.get(),
            )
        });
        let nn = self.off.len() - 1;
        let fsum = Ptr(self.fsum.as_mut_ptr());
        let (off, adj, zf) = (&self.off, &self.adj, &self.zf);
        for_chunks(nn, NODE_CHUNK, |a, b| unsafe {
            ffi::vt_node_gather(a, b, off.as_ptr(), adj.as_ptr(), zf.as_ptr(), std::ptr::null(), fsum.get())
        });
        Ok(())
    }
    fn get_pore_pressure(&mut self) -> Result<Vec<f64>> {
        Ok(self.st.pp.clone())
    }
    fn set_dynamic(&mut self, d: Option<&DynamicData>) -> Result<()> {
        self.dynamic = d.cloned();
        Ok(())
    }
    fn set_motion(&mut self, values: &[f64]) -> Result<()> {
        self.mval.clear();
        self.mval.extend_from_slice(values);
        if self.mval.is_empty() {
            self.mval.push(0.0);
        }
        Ok(())
    }
    fn set_thermal(&mut self, t: &ThermalData) -> Result<()> {
        self.thermal = t.clone();
        Ok(())
    }
    fn compute_heat(&mut self) -> Result<()> {
        self.fluid = true;
        let nz = self.ztype.len();
        let zf = Ptr(self.zf.as_mut_ptr());
        let s = &self.stage;
        let (ztype, znodes, pos, temp) = (&self.ztype, &self.znodes, &self.st.pos, &self.st.temp);
        for_chunks(nz, ZONE_CHUNK, |a, b| unsafe {
            ffi::vt_zone_heat(
                a,
                b,
                ztype.as_ptr(),
                znodes.as_ptr(),
                s.zmat.as_ptr(),
                s.mat.as_ptr(),
                pos.as_ptr(),
                temp.as_ptr(),
                zf.get(),
            )
        });
        let nn = self.off.len() - 1;
        let fsum = Ptr(self.fsum.as_mut_ptr());
        let (off, adj, zf) = (&self.off, &self.adj, &self.zf);
        for_chunks(nn, NODE_CHUNK, |a, b| unsafe {
            ffi::vt_node_gather(a, b, off.as_ptr(), adj.as_ptr(), zf.as_ptr(), std::ptr::null(), fsum.get())
        });
        Ok(())
    }
    fn update_temperatures(&mut self) -> Result<()> {
        let nn = self.off.len() - 1;
        let (temp, fsum, unb) = (
            Ptr(self.st.temp.as_mut_ptr()),
            Ptr(self.fsum.as_mut_ptr()),
            Ptr(self.unb.as_mut_ptr()),
        );
        let t = &self.thermal;
        let f = &self.flow;
        let water = !t.tw.is_empty();
        let null = std::ptr::null_mut::<f64>();
        let (tw, pp, sat) = if water {
            (Ptr(t.tw.as_ptr() as *mut f64), Ptr(self.st.pp.as_mut_ptr()), Ptr(self.st.sat.as_mut_ptr()))
        } else {
            (Ptr(null), Ptr(null), Ptr(null))
        };
        let ret = Ptr(if f.ret.is_empty() { null } else { f.ret.as_ptr() as *mut f64 });
        let (ua, ub, pfix) = if water {
            (Ptr(f.ua.as_ptr() as *mut f64), Ptr(f.ub.as_ptr() as *mut f64), Ptr(f.pfix.as_ptr() as *mut i32))
        } else {
            (Ptr(null), Ptr(null), Ptr(std::ptr::null_mut()))
        };
        for_chunks(nn, NODE_CHUNK, |a, b| unsafe {
            ffi::vt_node_heat(
                a,
                b,
                temp.get(),
                fsum.get(),
                t.ta.as_ptr(),
                t.qext.as_ptr(),
                t.hconv.as_ptr(),
                t.tinf.as_ptr(),
                t.tfix.as_ptr(),
                unb.get(),
                tw.get(),
                pp.get(),
                sat.get(),
                ua.get(),
                ub.get(),
                pfix.get(),
                ret.get(),
            )
        });
        Ok(())
    }
    fn get_temperature(&mut self) -> Result<Vec<f64>> {
        Ok(self.st.temp.clone())
    }
    fn set_creep_step(&mut self, dt: f64) -> Result<()> {
        self.creep_dt = dt;
        Ok(())
    }
    fn update_pressures(&mut self, undrained: bool) -> Result<()> {
        let nn = self.off.len() - 1;
        let (pp, sat, unb) = (
            Ptr(self.st.pp.as_mut_ptr()),
            Ptr(self.st.sat.as_mut_ptr()),
            Ptr(self.unb.as_mut_ptr()),
        );
        let f = &self.flow;
        let (fa, fb) = if undrained { (&f.ua, &f.ub) } else { (&f.fa, &f.fb) };
        let fsum = &self.fsum;
        // (Undrained steps change the pore pressures by the skeleton's
        // volume change only.)
        let qsrc = if undrained || f.qsrc.is_empty() { std::ptr::null() } else { f.qsrc.as_ptr() };
        let qsrc = Ptr(qsrc as *mut f64);
        let ret = Ptr(if f.ret.is_empty() { std::ptr::null_mut() } else { f.ret.as_ptr() as *mut f64 });
        let steady = (f.steady && !undrained) as i32;
        for_chunks(nn, NODE_CHUNK, |a, b| unsafe {
            ffi::vt_node_flow(
                a,
                b,
                pp.get(),
                sat.get(),
                fsum.as_ptr(),
                fa.as_ptr(),
                fb.as_ptr(),
                f.pfix.as_ptr(),
                unb.get(),
                qsrc.get(),
                ret.get(),
                steady,
            )
        });
        Ok(())
    }
}
